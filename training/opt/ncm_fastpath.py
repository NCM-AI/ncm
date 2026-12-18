"""FASTPATH de TREINO do NCM xattn (exp22/exp6) — mesma matematica, execucao rapida.

Levers de implementacao (nenhum muda arquitetura/loss; paridade de CE checada em
`exp/bench_ncm_b200.py`):

  1. `loss_fn_fast`: versao rapida de `exp6_text_xattn.loss_fn` —
     * cross-attention via SDPA explicito com K/V projetados **1x por chamada**
       (a producao projeta K/V dos 16 tokens CLIP em cada camada de cada um dos
       7 passes: 7x trabalho de GEMMs minusculos + launches; aqui 1x, mesmo grafo);
     * upsample nearest inteiro (`repeat_interleave`) em vez de
       `F.interpolate(float)` (mesmos indices, sem cast float->long);
     * tabela `lev+pos` fundida 1x por chamada (`PL = lev(lev_table)+pos(pos_ids[1:])`,
       fatiada por escala/prefixo) em vez de 2 gathers+2 adds por bloco;
     * `--ce-chunk` opcional: CE somada em fatias (menor workspace do log_softmax;
       nao muda o valor alem de arredondamento da soma fp32).
     O peso por escala (`--scale-weight token|sqrt|equal`) e a formula sao
     **copiados** de `exp6_text_xattn.loss_fn` (o `exp24_xattn_opt` NAO tem
     scale-weight nem o `net.ln` atual — nao usar como drop-in).
  2. `FastData`: codes uint8/toks fp16 pinados; batch = index pinado -> H2D
     nao-bloqueante em stream lateral -> cast long/bf16 **na GPU** (a producao
     faz `.long()` e `.bfloat16()` na CPU, pageable, a cada step). Com
     `prefetch=True`, o proximo batch e' montado/copiado enquanto a GPU computa
     o atual (double-buffer + evento). Ordem do gerador (idx -> mascara de
     text-drop) preservada.
  3. `compile_loss`: `torch.compile` com warmup protegido — se o Inductor falhar
     na primeira chamada (na producao a falha estoura no meio do treino), cai
     para eager com log, sem perder o run.
  4. `sdpa_ctx`: forca backend SDPA (`flash|mem_eff|math`) via `sdpa_kernel`.

O que NAO esta aqui (de proposito): ln nativo bf16 (no-op em AMP: o residual e'
fp32; so' aceleraria mudando a numerica), grad-checkpointing (ver bench: so'
vale se travar o bs), no-clip no caminho quente (muda a trajetoria se o clip
atuar — lever de treino, nao de implementacao; medido <=0,6% antes).
"""
from __future__ import annotations

import contextlib
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("HF_TOKEN", "")          # exp6_text_xattn le no import

import numpy as np                              # noqa: E402
import torch                                    # noqa: E402
import torch.nn.functional as F                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "_opt"), os.path.join(ROOT, "exp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from par_train_fast import _ln, _sdpa           # noqa: E402  (mesmas primitivas da producao)

SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = 256
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s


def log(*a):
    print(*a, flush=True)


# ===================================================================================== #
# loss rapida (mesma matematica de exp6_text_xattn.logits/loss_fn)                       #
# ===================================================================================== #
def _ce(logits, tgt, chunk):
    if not chunk or tgt.numel() <= chunk:
        return F.cross_entropy(logits.reshape(-1, K), tgt, reduction="sum")
    lg = logits.reshape(-1, K)
    total = lg.new_zeros(())
    for a in range(0, tgt.numel(), chunk):
        b = min(a + chunk, tgt.numel())
        total = total + F.cross_entropy(lg[a:b], tgt[a:b], reduction="sum")
    return total


def _up_int(codes_prev, sp, s):
    """nearest 2x inteiro — mesmos indices que F.interpolate(mode='nearest')."""
    B = codes_prev.shape[0]
    f = s // sp
    m = codes_prev.reshape(B, sp, sp)
    m = torch.repeat_interleave(m, f, dim=1)
    m = torch.repeat_interleave(m, f, dim=2)
    return m.reshape(B, s * s)


def _xattn_kv(tc, tok, nh, dtype=None):
    """K/V de cross-attention por camada, projetados 1x (usados nos 7 passes).

    Matematica identica a `nn.MultiheadAttention(kv, kv, need_weights=False)`:
    in_proj fatiado em q/k/v (so' k/v aqui), out_proj aplicado na query.
    """
    kv = tc.kv(tok)                                  # (B,16,d), como na producao
    if dtype is not None:
        kv = kv.to(dtype)
    B, nt, d = kv.shape
    hd = d // nh
    out = []
    for xa in tc.xa:
        ca = xa.ca
        W = ca.in_proj_weight
        b = ca.in_proj_bias
        wk, bk = W[d:2 * d], (b[d:2 * d] if b is not None else None)
        wv, bv = W[2 * d:], (b[2 * d:] if b is not None else None)
        kk = F.linear(kv, wk, bk).view(B, nt, nh, hd).transpose(1, 2)
        vv = F.linear(kv, wv, bv).view(B, nt, nh, hd).transpose(1, 2)
        out.append((kk, vv))
    return out


def _layer_fast(x, layer, xa, xkv_i, P, bf16, contig):
    B, L, d = x.shape
    nh = layer.self_attn.num_heads
    hd = d // nh
    n = _ln(layer.norm1, x, bf16)
    qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
    q, k, v = qkv.chunk(3, -1)
    q = q.view(B, L, nh, hd).transpose(1, 2)
    k = k.view(B, L, nh, hd).transpose(1, 2)
    v = v.view(B, L, nh, hd).transpose(1, 2)
    if contig:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    y = _sdpa(q, k, v, P)
    x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
    ca = xa.ca
    W, b = ca.in_proj_weight, ca.in_proj_bias
    nq = xa.norm(x)
    q2 = F.linear(nq, W[:d], (b[:d] if b is not None else None))
    q2 = q2.view(B, L, nh, hd).transpose(1, 2)
    if contig:
        q2 = q2.contiguous()
    kk, vv = xkv_i
    y2 = F.scaled_dot_product_attention(q2, kk, vv)
    x = x + F.linear(y2.transpose(1, 2).reshape(B, L, d),
                     ca.out_proj.weight, ca.out_proj.bias)
    h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
    return x + h


def _encode_fast(net, tc, x, P, xkv, pl=None, bf16_res=False, contig=False, grad_ckpt=False):
    """Mesmo encode de `exp6_text_xattn.encode_prefix_xattn`, com xattn-SDPA.

    bf16_res=True: stream residual em bf16 (corta ~6.8GB de ativacoes fp32 em bs8 533M).
    contig=True: q/k/v contiguos antes do SDPA (flash kernel friendly).
    grad_ckpt=True: gradient checkpointing por camada (menos VRAM, +recompute).
    """
    if bf16_res and x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    layers = net.blocks.layers
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    use_ckpt = grad_ckpt and torch.is_grad_enabled()
    if use_ckpt:
        from torch.utils.checkpoint import checkpoint
    for i, layer in enumerate(layers):
        if use_ckpt:
            x = checkpoint(_layer_fast, x, layer, tc.xa[i], xkv[i], P, bf16, contig,
                           use_reentrant=False)
        else:
            x = _layer_fast(x, layer, tc.xa[i], xkv[i], P, bf16, contig)
    return x


def logits_fast(net, tc, x, tok, bf16_res=False, contig=False, grad_ckpt=False):
    """Logits por escala — identicos a `exp6_text_xattn.logits` (inclui `net.ln`)."""
    nh = net.blocks.layers[0].self_attn.num_heads
    xkv = _xattn_kv(tc, tok, nh, dtype=torch.bfloat16 if bf16_res else None)
    B = x.shape[0]
    # tabela lev+pos fundida 1x: pl[p] = lev(lev_table[p]) + pos(pos_ids[p+1])
    pl = net.lev(net.lev_table) + net.pos(net.pos_ids[1:])
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    if bf16_res:
        cls = cls.to(torch.bfloat16)
    h = _encode_fast(net, tc, cls, 1, xkv, bf16_res=bf16_res, contig=contig, grad_ckpt=grad_ckpt)
    outs = [net.head(net.ln(h))[:, 0:1]]
    prefix = cls
    for si in range(1, len(SCALES)):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        ce = net.tok(x[:, prev_off:off]) + pl[prev_off:off][None]
        if bf16_res:
            ce = ce.to(torch.bfloat16)
        prefix = torch.cat([prefix, ce], 1)
        up = _up_int(x[:, prev_off:off], prev, SCALES[si])
        q = net.tok(up) + pl[off:off + Ls][None]
        if bf16_res:
            q = q.to(torch.bfloat16)
        P = prefix.shape[1]
        h = _encode_fast(net, tc, torch.cat([prefix, q], 1), P, xkv, bf16_res=bf16_res,
                         contig=contig, grad_ckpt=grad_ckpt)
        outs.append(net.head(net.ln(h))[:, P:])
    return outs


def loss_fn_fast(net, tc, x, tok, scale_weight="token", ce_chunk=0,
                 bf16_res=False, contig=False, grad_ckpt=False):
    """CE identica a `exp6_text_xattn.loss_fn` (mesma formula/pesos por escala)."""
    outs = logits_fast(net, tc, x, tok, bf16_res=bf16_res, contig=contig, grad_ckpt=grad_ckpt)
    B = x.shape[0]
    per = []
    o = 0
    for lg, s in zip(outs, SCALES):
        n = s * s
        per.append((_ce(lg, x[:, o:o + n].reshape(-1), ce_chunk), n))
        o += n
    if scale_weight == "token":
        return sum(ce for ce, _ in per) / (B * LSUM)
    total = 0.0
    wsum = 0.0
    for ce, n in per:
        mean_ce = ce / (B * n)
        w = 1.0 if scale_weight == "equal" else (n ** 0.5)
        total = total + w * mean_ce
        wsum += w
    return total / wsum


# ===================================================================================== #
# compile com warmup protegido + backend SDPA                                            #
# ===================================================================================== #
def sdpa_ctx(name):
    if name in (None, "", "auto"):
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception:
        return contextlib.nullcontext()
    m = {"flash": SDPBackend.FLASH_ATTENTION,
         "mem_eff": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}
    return sdpa_kernel([m[name]]) if name in m else contextlib.nullcontext()


def compile_loss(fn, mode, warmup_args, params, opt=None):
    """torch.compile(fn) + 1 fwd/bwd de aquecimento; se falhar, volta p/ eager.

    `warmup_args` = tupla (net, tc, x, tk) ja em device/dtype de treino (autocast
    e' responsabilidade do chamador: passe um callable que devolva a loss).
    Retorna (fn_util, nome). Nao faz step do otimizador no warmup.
    """
    if mode in ("off", "", None):
        return fn, "eager"
    try:
        cfn = torch.compile(fn, mode=mode, dynamic=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = cfn(*warmup_args)
        loss.backward()
        for p in params:
            if p.grad is not None:
                p.grad = None
        torch.cuda.synchronize()
        return cfn, "compile:%s" % mode
    except Exception as e:
        log("COMPILE falhou (%s) -> eager" % str(e)[:200])
        for p in params:
            if p.grad is not None:
                p.grad = None
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return fn, "eager"


# ===================================================================================== #
# dados: uint8 pinado + H2D em stream lateral + prefetch (double-buffer)                 #
# ===================================================================================== #
class FastData:
    """Amostrador de batches identico em ordem ao trainer de producao.

    Producao (por step, CPU): randint -> fancy-index numpy -> .long() CPU ->
    .bfloat16() CPU -> H2D pageable (non_blocking vira no-op/sem overlap).
    Aqui: indice num tensor pinado -> copia H2D em stream lateral (prefetch)
    -> cast na GPU. Com `prefetch=False` o H2D e' sincrono no stream default
    (ainda elimina os casts na CPU).
    """

    def __init__(self, codes_np, toks_np, device, bs, seed=0, text_drop=0.0,
                 prefetch=False):
        self.device = device
        self.bs = int(bs)
        self.N = int(codes_np.shape[0])
        self.text_drop = float(text_drop)
        self.prefetch = bool(prefetch) and str(device).startswith("cuda")
        self.gen = torch.Generator().manual_seed(seed)
        self.cuda = str(device).startswith("cuda")
        self.toks_dtype = torch.from_numpy(np.asarray(toks_np)).dtype
        if self.cuda:
            self.codes_t = torch.from_numpy(np.ascontiguousarray(codes_np)).pin_memory()
            self.toks_t = torch.from_numpy(np.ascontiguousarray(toks_np)).pin_memory()
        else:
            self.codes_t = torch.from_numpy(np.ascontiguousarray(codes_np))
            self.toks_t = torch.from_numpy(np.ascontiguousarray(toks_np))
        self._slot = 0
        self._pend = None          # (buf_x, buf_t, evento, mascara_gpu|None)
        if self.prefetch:
            self.stream = torch.cuda.Stream()
            nt = toks_np.shape[1:]
            self.stage_x = torch.empty(self.bs, codes_np.shape[1], dtype=torch.uint8).pin_memory()
            self.stage_t = torch.empty((self.bs,) + nt, dtype=self.toks_dtype).pin_memory()
            self.stage_m = torch.zeros(self.bs, dtype=torch.bool).pin_memory()
            self.bufs = [
                (torch.empty_like(self.stage_x, device=device),
                 torch.empty_like(self.stage_t, device=device))
                for _ in range(2)]
            self._prepare_next()
        self.n_prepared = 0

    # -- sorteio (idx -> mascara), mesma ordem sequencia do trainer de producao --
    def _draw(self):
        idx = torch.randint(0, self.N, (self.bs,), generator=self.gen)
        mask = None
        if self.text_drop > 0:
            mask = torch.rand(self.bs, generator=self.gen) < self.text_drop
        return idx, mask

    def _prepare_next(self):
        idx, mask = self._draw()
        bx, bt = self.bufs[self._slot]
        with torch.cuda.stream(self.stream):
            torch.index_select(self.codes_t, 0, idx, out=self.stage_x)
            torch.index_select(self.toks_t, 0, idx, out=self.stage_t)
            bx.copy_(self.stage_x, non_blocking=True)
            bt.copy_(self.stage_t, non_blocking=True)
            mg = None
            if mask is not None:
                self.stage_m.copy_(mask)
                mg = self.stage_m.to(self.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
        self._pend = (bx, bt, ev, mg)
        self._slot = 1 - self._slot
        self.n_prepared += 1

    def get(self):
        """(x long, tk bf16, mascara|None) do proximo batch; dispara o prefetch seguinte."""
        if self.prefetch:
            bx, bt, ev, mg = self._pend
            torch.cuda.current_stream().wait_event(ev)
            x = bx.long()
            tk = bt.bfloat16() if bt.dtype != torch.bfloat16 else bt
            if mg is not None and bool(mg.any()):
                tk = tk.clone()
                tk[mg] = 0
            self._prepare_next()
            return x, tk
        idx, mask = self._draw()
        x = self.codes_t[idx].to(self.device, non_blocking=True).long()
        tk = self.toks_t[idx].to(self.device, non_blocking=True)
        if tk.dtype != torch.bfloat16:
            tk = tk.bfloat16()
        mg = None
        if mask is not None:
            mg = mask.to(self.device)
            if bool(mg.any()):
                tk = tk.clone()
                tk[mg] = 0
        return x, tk


def mem_batch(codes_np, toks_np, idx, device, text_drop=0.0, gen=None):
    """Caminho de producao (numpy -> long/bf16 na CPU -> H2D), p/ A/B e paridade."""
    x = torch.from_numpy(codes_np[idx]).long().to(device, non_blocking=True)
    tk = torch.from_numpy(toks_np[idx]).bfloat16().to(device, non_blocking=True)
    if text_drop > 0 and gen is not None:
        m = torch.rand(tk.shape[0], generator=gen).to(tk.device) < text_drop
        if bool(m.any()):
            tk = tk.clone()
            tk[m] = 0
    return x, tk


# ===================================================================================== #
# roofline analitico (FLOPs/sample, treino = fwd+2x bwd)                                 #
# ===================================================================================== #
def flops_per_sample(d, nl, tc_nl, nh):
    """FLOPs de treino/sample (GEMM+atencao+cabeca) e contagens — independe de HW."""
    toks, pairs = 0, 0
    P = 1
    for si, s in enumerate(SCALES):
        Q = s * s
        L = 1 if si == 0 else P + Q
        toks += L
        if si == 0:
            pairs += 1
        else:
            pairs += P * (P + 1) // 2 + Q * (P + Q)
        P += Q
    tx_gemm_mac = toks * nl * 12 * d * d                    # in 3d2 + out d2 + mlp 8d2
    xa_gemm_mac = toks * tc_nl * 2 * d * d                  # q d2 + out d2 (k/v: 16 tok/passos, desprezivel)
    xa_kv_mac = 7 * tc_nl * 16 * 2 * d * d               # 7 passes x nl x 16 tok x 2d2 (desprezivel)
    attn_mac = pairs * nl * 2 * d                           # QK + AV
    head_mac = LSUM * K * d
    fwd = 2.0 * (tx_gemm_mac + xa_gemm_mac + xa_kv_mac + attn_mac + head_mac)
    return dict(tokens=toks, pairs_per_layer=pairs,
                fwd_tflop=fwd / 1e12, train_tflop=3.0 * fwd / 1e12,
                tx_gemm_tflop=2 * tx_gemm_mac / 1e12, attn_tflop=2 * attn_mac / 1e12,
                xa_gemm_tflop=2 * (xa_gemm_mac + xa_kv_mac) / 1e12)
