"""FASTPATH2 do NCM xattn — prefixo computado 1x (KV cacheado), queries isoladas.

Mesma arquitetura/loss de `exp6_text_xattn` e de `opt/ncm_fastpath.py`.
Ideia (exata em matematica): no prefix-LM, os tokens do prefixo NUNCA veem as
queries (mascara block-causal: prefixo causal, queries veem tudo). Logo a saida
do tronco do prefixo e' identica em todo passe, e so' muda quando um bloco novo
de codigos VERDADEIROS entra no prefixo. O caminho atual reprocessa o prefixo
inteiro em cada uma das 7 escalas (ln/qkv/xattn/mlp sobre P tokens, P ate 1365)
e descarta a saida; aqui:

  * 1 tronco de prefixo (CLS + codigos verdadeiros das escalas 1..32 = 1366 tok)
    roda UMA vez, causal, guardando K/V por camada (`_prefix_kv`);
  * cada escala roda so' as Q queries (up-sampled), atendendo a
    [K/V_prefixo_cacheados[:P] | K/V_queries] numa unica SDPA;
  * o logit da escala 1 (CLS) sai do tronco (posicao 0 causal == passe solo).

Economia (contagem exata, d=1280/nl=20/bs livre):
  * token-passes GEMM: 7279 -> 6826 (-6,2%): prefixo reprocessado 1818 -> 1366;
  * pares de atencao do prefixo: soma P(P+1)/2 ~= 0,99M -> 1366*1367/2 ~= 0,93M
    por camada (-2,5% dos pares totais; o resto e' Q x (P+Q), inalterado);
  * launches: 1 tronco + 6 passes-query ~= mesmos do caminho atual (ganho e'
    de FLOPs/MAIOR M nos GEMMs grandes nao muda); o ganho real e' medido no
    bench170 — se <2%, nao vale a diferenca numerica de shape de GEMM.

Paridade: mesgrafo a menos de shapes de GEMM (M do prefixo muda entre passes).
Em fp32 o CE deve bater a <1e-6; em bf16 autocast medir (criterio no bench:
reportar |dCE| vs `loss_fn_fast`; usar em producao so' se <= ~1e-4).

Tambem expoe `xattn_core` (SDPA explicito ja' usado no fastpath) p/ microbench.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("HF_TOKEN", "")

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "_opt"), os.path.join(ROOT, "opt"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from par_train_fast import _ln, _sdpa  # noqa: E402
import ncm_fastpath as NF  # noqa: E402

SCALES = NF.SCALES
LSUM = NF.LSUM
K = NF.K
OFFS = NF.OFFS
N_PRE_CODES = OFFS[-1]          # 1365 codigos verdadeiros (escalas 1..32)
N_PRE = N_PRE_CODES + 1         # + CLS = 1366

_ce = NF._ce
_up_int = NF._up_int
_xattn_kv = NF._xattn_kv

PAD128 = False   # experimento MFU: pad hd 80->128 p/ SDPA flash (kernel nativo hd128)
CONTIG_SDP = False  # q/k/v contiguos antes do SDPA (compile+cuDNN meta-kernel exige)


def _pad_hd(t):
    return F.pad(t, (0, 128 - t.shape[-1])) if t.shape[-1] < 128 else t


def _sdpa_self(q, k, v, P):
    """Self-attention igual a `_sdpa`; com PAD128, projeta hd80->128 (flash eficiente)."""
    if CONTIG_SDP and not PAD128:
        L = q.shape[2]
        if P >= L:
            return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(),
                                                  v.contiguous(), is_causal=True)
        if P <= 0:
            return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        y1 = F.scaled_dot_product_attention(q[:, :, :P].contiguous(), k[:, :, :P].contiguous(),
                                            v[:, :, :P].contiguous(), is_causal=True)
        y2 = F.scaled_dot_product_attention(q[:, :, P:].contiguous(), k.contiguous(), v.contiguous())
        return torch.cat([y1, y2], 2)
    if not PAD128 or q.shape[-1] >= 128:
        return _sdpa(q, k, v, P)
    L = q.shape[2]
    if P >= L:
        y = F.scaled_dot_product_attention(_pad_hd(q), _pad_hd(k), _pad_hd(v), is_causal=True)
    elif P <= 0:
        y = F.scaled_dot_product_attention(_pad_hd(q), _pad_hd(k), _pad_hd(v))
    else:
        y1 = F.scaled_dot_product_attention(_pad_hd(q[:, :, :P]), _pad_hd(k[:, :, :P]),
                                            _pad_hd(v[:, :, :P]), is_causal=True)
        y2 = F.scaled_dot_product_attention(_pad_hd(q[:, :, P:]), _pad_hd(k), _pad_hd(v))
        y = torch.cat([y1, y2], 2)
    return y[..., :q.shape[-1]]


def _sdpa_full(q, k, v):
    if CONTIG_SDP and not PAD128:
        return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
    if not PAD128 or q.shape[-1] >= 128:
        return F.scaled_dot_product_attention(q, k, v)
    y = F.scaled_dot_product_attention(_pad_hd(q), _pad_hd(k), _pad_hd(v))
    return y[..., :q.shape[-1]]


def _layers(net):
    return net.blocks.layers


def _mlp_xa(tc, i, layer, x, xkv, nh, hd):
    """Cross-attention (KV pre-projetado) + MLP — identico a `_encode_fast`."""
    B, L, d = x.shape
    xa = tc.xa[i]
    ca = xa.ca
    W, b = ca.in_proj_weight, ca.in_proj_bias
    nq = xa.norm(x)
    q2 = F.linear(nq, W[:d], (b[:d] if b is not None else None))
    q2 = q2.view(B, L, nh, hd).transpose(1, 2)
    kk, vv = xkv[i]
    if CONTIG_SDP:
        y2 = F.scaled_dot_product_attention(q2.contiguous(), kk.contiguous(), vv.contiguous())
    else:
        y2 = F.scaled_dot_product_attention(q2, kk, vv)
    x = x + F.linear(y2.transpose(1, 2).reshape(B, L, d),
                     ca.out_proj.weight, ca.out_proj.bias)
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
    return x + h


def _prefix_kv(net, tc, pre, xkv):
    """Tronco causal do prefixo; devolve (hidden_final, [(K,V) por camada])."""
    B, L, d = pre.shape
    layers = _layers(net)
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = pre.dtype in (torch.bfloat16, torch.float16)
    x = pre
    cache = []
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        cache.append((k, v))
        y = _sdpa_self(q, k, v, L)               # P>=L -> causal puro (1 SDPA)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = _mlp_xa(tc, i, layer, x, xkv, nh, hd)
    return x, cache


def _query_encode(net, tc, q_in, xkv, kv_cache, P):
    """So' as queries da escala, atendendo [prefixo cacheado[:P] | queries]."""
    B, L, d = q_in.shape
    layers = _layers(net)
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = q_in.dtype in (torch.bfloat16, torch.float16)
    x = q_in
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        kp, vp = kv_cache[i]
        kk = torch.cat([kp[:, :, :P], k], 2)
        vv = torch.cat([vp[:, :, :P], v], 2)
        y = _sdpa_full(q, kk, vv)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = _mlp_xa(tc, i, layer, x, xkv, nh, hd)
    return x


def logits_fast2(net, tc, x, tok):
    """Identico a `ncm_fastpath.logits_fast` (inclui `net.ln`), prefixo 1x."""
    nh = _layers(net)[0].self_attn.num_heads
    xkv = _xattn_kv(tc, tok, nh)
    B = x.shape[0]
    pl = net.lev(net.lev_table) + net.pos(net.pos_ids[1:])
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    pre = torch.cat([cls, net.tok(x[:, :N_PRE_CODES]) + pl[:N_PRE_CODES][None]], 1)
    h_pre, kv_cache = _prefix_kv(net, tc, pre, xkv)
    outs = [net.head(net.ln(h_pre))[:, 0:1]]
    for si in range(1, len(SCALES)):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        up = _up_int(x[:, prev_off:off], prev, SCALES[si])
        q = net.tok(up) + pl[off:off + Ls][None]
        h = _query_encode(net, tc, q, xkv, kv_cache, 1 + off)
        outs.append(net.head(net.ln(h)))
    return outs


class FastData2(NF.FastData):
    """FastData sem sync por step: o `get` da producao faz `bool(mg.any())`
    (GPU->CPU) a cada step p/ decidir o text-drop, drenando a fila de launches
    (pior em vCPU fraca do Zo). Aqui: masked_fill incondicional (1 kernel, sem
    sync); resultado identico (linhas nao-mascara intactas).
    Tambem corrige bug do FastData original: `--prefetch` chamava
    `_prepare_next()` (que faz `n_prepared += 1`) antes de `n_prepared` ser
    criado no __init__ -> AttributeError na primeira construcao com prefetch.
    """

    def __init__(self, *args, **kw):
        self.n_prepared = 0          # antes do super(): _prepare_next incrementa
        super().__init__(*args, **kw)

    def get(self):
        if self.prefetch:
            bx, bt, ev, mg = self._pend
            torch.cuda.current_stream().wait_event(ev)
            x = bx.long()
            tk = bt.bfloat16() if bt.dtype != torch.bfloat16 else bt
            if mg is not None:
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
            tk = tk.clone()
            tk[mg] = 0
        return x, tk


def loss_fn_fast2(net, tc, x, tok, scale_weight="token", ce_chunk=0):
    """CE identica a `loss_fn_fast` (mesma formula/pesos), execucao prefixo-1x."""
    outs = logits_fast2(net, tc, x, tok)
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
