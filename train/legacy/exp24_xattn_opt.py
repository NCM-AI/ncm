"""exp24 — NCM xattn (prefix-LM paralelo) OTIMIZADO: treino + benchmark reproducible.

Objetivo: acelerar o treino do modelo de IMAGEM do NCM (prefix-LM paralelo, 7 escalas,
cross-attention nos 16 tokens do CLIP) SEM mudar o objetivo quando o lever e' de
implementacao (torch.compile / ln nativo / fp16 / caminho de dado / CE fatiada / clip).

Este arquivo e' AUTOCONTIDO (so' torch/numpy): o mesmo arquivo roda no Kaggle T4, numa
GPU ROCm/CUDA qualquer e no CPU (parity numerica). A arquitetura (TX/TextCond/encode) e'
copia fiel de `exp/exp6_text_xattn.py` + `_opt/infer_opt.py::TX`; a paridade e' checada
por `parity` contra o proprio `exp6_text_xattn.loss_fn` (quando importavel).

========================================================================================
O QUE E' CADA LEVER (e o que muda o objetivo)
========================================================================================
Implementacao (CE identica; provado por `parity`):
  * --ln-half      LayerNorm nativa no dtype de compute (bf16/fp16) em vez do upcast
                   fp32 do autocast. (medido antes: 2,5x por chamada / 1,06x no step)
  * --compile M    torch.compile(loss) (default|reduce-overhead|max-autotune).
  * --amp fp16     fp16+autocast+GradScaler (T4/Volta nao acelera bf16).
  * --ce-chunk N   CE fatiada (menos VRAM -> permite bs maior); NAO muda o valor.
  * --data fast    codes uint8 H2D + cast para long NA GPU (evita CPU long 8x).
  * --no-clip      pula clip_grad_norm_ (medido <=0,6% num step de 683 ms).
  * --graph        CUDA graph do fwd+bwd (1 launch/step). Risco de VRAM.
Arquitetura (MUDAM o modelo — CE por escala tem de ser reportada, nao "paridade"):
  * --latent d16   computa a piramide so' ate 32x32 (1365 tokens; 4x menos tokens,
                   16x menos pares). Saida de 32x32 -> decoder precisa de outro modelo.
  * --fine-depth K hybrid: escalas grossas com TODAS as camadas; a escala 64x64 roda so'
                   K camadas (modelo mais raso no fino) -> MANTEM a saida 64x64.
  * --subpix       hybrid: tronco ate 32x32 (1365 tokens) + cabeca `Linear(d, 4K)` que
                   emite os 4 codigos de cada bloco 2x2 -> saida 64x64 a custo de D16.

Uso:
  # parity (CPU, fp32) — implementation levers tem de bater exatamente
  python exp/exp24_xattn_opt.py parity --sz-d 128 --sz-nl 2 --sz-nh 2 --bs 2 \\
      --allow-cpu

  # benchmark completo (GPU) — baseline vs cada lever vs combinado
  python exp/exp24_xattn_opt.py bench --d 1024 --nl 16 --nh 16 --tc_nl 16 --bs 2 \\
      --iters 4 --out results/bench_t4.json

  # treino real (mesma recipe do exp22; so' as flags de aceleracao mudam)
  HF_TOKEN=... python exp/exp24_xattn_opt.py train --bs 16 --d 1280 --nl 20 --nh 16 \\
      --tc_nl 20 --compile default --ln-half --amp bf16 --ce-chunk 1e6 --data fast

Labels de honestidade: cada linha do bench diz se o lever muda o objetivo (`math=`).
Nada de numero GPU inventado: se roda so' no CPU, o JSON marca `"device":"cpu"`.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import time
from dataclasses import dataclass, field, replace, asdict

# --- env ROCm/CUDA ANTES de importar torch (nao muda a matematica) --------------------
# (pyTORCH_CUDA_ALLOC_CONF precisa vir antes do import de torch para valer)
os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 256
NT = 16
SCALES_D8 = [1, 2, 4, 8, 16, 32, 64]
SCALES_D16 = [1, 2, 4, 8, 16, 32]
LSUM = 5461


def _offs(scales):
    o, r = 0, []
    for s in scales:
        r.append(o)
        o += s * s
    return r


OFFS_D8 = _offs(SCALES_D8)
OFFS_D16 = _offs(SCALES_D16)


def log(*a):
    print(*a, flush=True)


# ===================================================================================== #
# primitivas (fieis ao exp6_text_xattn / par_train_fast)                                #
# ===================================================================================== #
def _ln(norm, x, native):
    """LayerNorm. `native=True` roda no dtype de x (bf16/fp16) com pesos no mesmo dtype.

    Fora isso, deixa o autocast fazer o upcast fp32 (como o exp22 de producao).
    """
    if not native or x.dtype not in (torch.bfloat16, torch.float16):
        return norm(x)
    w = norm.weight
    b = norm.bias
    w = w.to(x.dtype) if w is not None else None
    b = b.to(x.dtype) if b is not None else None
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x, norm.normalized_shape, w, b, norm.eps)


def _sdpa(q, k, v, P):
    """Atencao prefix-LM: posicoes < P causais; >= P vêem tudo (sem mascara materializada)."""
    L = q.shape[2]
    if P <= 0:
        return F.scaled_dot_product_attention(q, k, v)
    if P >= L:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y_pre = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P],
                                           is_causal=True)
    y_q = F.scaled_dot_product_attention(q[:, :, P:], k, v)
    return torch.cat([y_pre, y_q], dim=2)


class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)

    def forward(self, x, kv):
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]


class TextCond(nn.Module):
    def __init__(self, d=1024, nh=16, nl=16, nt=NT):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])

    def kv(self, tok):
        return self.proj(tok.float()) + self.pos[None]


class TX(nn.Module):
    """prefix-LM transformer coarse->fine (copia de infer_opt.TX)."""

    def __init__(self, k, scales, lsum, d=1024, nl=16, nh=16):
        super().__init__()
        self.K = k
        self.lsum = lsum
        self.tok = nn.Embedding(k + 1, d)
        self.lev = nn.Embedding(len(scales), d)
        self.pos = nn.Embedding(lsum + 1, d)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, nl)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, k)
        lev = torch.cat([torch.full((s * s,), j) for j, s in enumerate(scales)]).long()
        self.register_buffer("lev_table", lev, persistent=False)
        self.register_buffer("pos_ids", torch.arange(lsum + 1), persistent=False)


class SubpixHead(nn.Module):
    """Cabeca 2x: d -> 4*K, rearranjada para o grid 64x64 (intercalada por bloco 2x2)."""

    def __init__(self, d=1024, k=K):
        super().__init__()
        self.proj = nn.Linear(d, 4 * k)

    def forward(self, h, side):
        # h: (B, side*side, d) -> logits (B, (2*side)^2, K)
        B, n, d = h.shape
        lg = self.proj(h).view(B, side, side, 2, 2, -1)
        lg = lg.permute(0, 1, 3, 2, 4, 5).reshape(B, (2 * side) ** 2, -1)
        return lg


# ===================================================================================== #
# config de levers                                                                      #
# ===================================================================================== #
@dataclass
class Cfg:
    # dados / tamanho
    d: int = 1024
    nl: int = 16
    nh: int = 16
    tc_nl: int = 16
    bs: int = 2
    accum: int = 1
    lr: float = 1e-4
    # implementacao
    amp: str = "bf16"                 # none | bf16 | fp16
    fused: bool = True
    matmul_high: bool = True
    ln_half: bool = False             # LayerNorm nativa no dtype de compute
    compile: str = "off"              # off | default | reduce-overhead | max-autotune
    compile_fullgraph: bool = False
    ce_chunk: int = 0                 # 0 = CE inteira; N>0 = fatia de N elementos
    data: str = "mem"                 # mem | fast
    clip: float = 1.0                 # 0/None desliga
    graph: bool = False
    sdpa_backend: str = "auto"        # auto | flash | mem_eff | math
    # arquitetura
    latent: str = "d8"                # d8 | d16
    fine_depth: int = 0               # 0 = todas; K>0 = escala 64x64 com K camadas
    subpix: bool = False              # tronco D16 + cabeca 2x -> saida 64x64
    # meta
    tag: str = ""

    @property
    def scales(self):
        return SCALES_D16 if self.latent == "d16" else SCALES_D8

    @property
    def offs(self):
        return OFFS_D16 if self.latent == "d16" else OFFS_D8

    @property
    def lsum(self):
        return sum(s * s for s in self.scales)

    def as_dict(self):
        return {k: v for k, v in asdict(self).items()}

    def summary(self):
        bits = [f"d{self.d}/L{self.nl}/H{self.nh}",
                f"tc{self.tc_nl}", f"bs{self.bs}x{self.accum}", self.amp]
        if self.ln_half:      bits.append("ln_half")
        if self.compile != "off": bits.append("compile:" + self.compile)
        if self.ce_chunk:     bits.append("ce_chunk")
        if self.data == "fast": bits.append("data:fast")
        if not self.clip:     bits.append("no_clip")
        if self.graph:        bits.append("graph")
        if self.latent != "d8": bits.append("latent:" + self.latent)
        if self.fine_depth:   bits.append(f"fine_depth:{self.fine_depth}")
        if self.subpix:       bits.append("subpix")
        return " ".join(bits)


# ===================================================================================== #
# forward / loss                                                                        #
# ===================================================================================== #
def encode_prefix_xattn(net, x, P, kv, xa, cfg: Cfg, depth=None):
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    native = cfg.ln_half
    nlay = len(layers) if not depth else min(int(depth), len(layers))
    for i in range(nlay):
        layer = layers[i]
        n = _ln(layer.norm1, x, native)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        if i < len(xa):
            x = xa[i](x, kv)
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, native))))
        x = x + h
    return x


def _ce(logits, tgt, chunk):
    n = tgt.numel()
    if not chunk or n <= chunk:
        return F.cross_entropy(logits.reshape(-1, K), tgt, reduction="sum")
    logits = logits.reshape(-1, K)
    total = logits.new_zeros(())
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        total = total + F.cross_entropy(logits[a:b], tgt[a:b], reduction="sum")
    return total


def logits(net, tc, x, tok, cfg: Cfg, head_sp=None):
    """Lista de logits por escala. `net` e' o tronco; `head_sp` a cabeca 2x (se subpix).

    Para `subpix` o tronco PARA na escala anterior ao 64x64 e a cabeca 2x emite o
    64x64 a partir do hidden da escala 32x32 (bem mais barato: sem self-attn 4096^2).
    """
    kv = tc.kv(tok)
    B = x.shape[0]
    scales = cfg.scales
    offs = cfg.offs
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    h = encode_prefix_xattn(net, cls, 1, kv, tc.xa, cfg)
    outs = [net.head(h)[:, 0:1]]
    prefix = cls
    h_last = None
    n_run = len(scales) - 1 if cfg.subpix else len(scales)
    for si in range(1, n_run):
        off = offs[si]
        Ls = scales[si] ** 2
        prev_off = offs[si - 1]
        prev = scales[si - 1]
        ce = (net.tok(x[:, prev_off:off]) + net.lev(net.lev_table[prev_off:off])[None]
              + net.pos(net.pos_ids[prev_off + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce], 1)
        up = F.interpolate(x[:, prev_off:off].reshape(B, prev, prev).float()[:, None],
                           size=(scales[si], scales[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        is_last = (si == n_run - 1)
        depth = cfg.fine_depth if (is_last and cfg.fine_depth and not cfg.subpix) else None
        h = encode_prefix_xattn(net, torch.cat([prefix, q], 1), P, kv, tc.xa, cfg, depth=depth)
        h_q = h[:, P:]
        outs.append(net.head(h_q))
        if is_last and cfg.subpix:
            h_last = h_q
    if cfg.subpix and head_sp is not None:
        outs.append(head_sp(h_last, scales[-2]))     # 2x a partir do pai (32 -> 64)
    return outs


def loss_fn(net, tc, x, tok, cfg: Cfg, head_sp=None):
    total = 0
    o = 0
    lg_list = logits(net, tc, x, tok, cfg, head_sp)
    for lg, s in zip(lg_list, cfg.scales):
        n = s * s
        total = total + _ce(lg, x[:, o:o + n].reshape(-1), cfg.ce_chunk)
        o += n
    return total / (x.shape[0] * cfg.lsum)


def build_model(cfg: Cfg, device="cpu"):
    net = TX(K, cfg.scales, LSUM, d=cfg.d, nl=cfg.nl, nh=cfg.nh)
    tc = TextCond(d=cfg.d, nh=cfg.nh, nl=cfg.tc_nl)
    head_sp = SubpixHead(cfg.d) if cfg.subpix else None
    net.to(device)
    tc.to(device)
    if head_sp is not None:
        head_sp.to(device)
    return net, tc, head_sp


def all_params(net, tc, head_sp=None):
    ps = list(net.parameters()) + list(tc.parameters())
    if head_sp is not None:
        ps += list(head_sp.parameters())
    return ps


# ===================================================================================== #
# contabilidade de trabalho (independente de hardware)                                  #
# ===================================================================================== #
def work_model(cfg: Cfg):
    """Contagem de trabalho (tokens de GEMM no tronco + pares de atenção), por img.

    Independente de hardware. Para `subpix` a escala fina nao roda o tronco; a cabeca 2x
    custa ~`pai` tokens de GEMM (Linear d->4K num grid pai), incluido em `tokens`.
    """
    scales = cfg.scales
    toks, pairs, head_toks = 0, 0, 0
    for si, s in enumerate(scales):
        P = cfg.offs[si]
        Q = s * s
        last = (si == len(scales) - 1)
        if cfg.subpix and last:
            head_toks += cfg.offs[si] - cfg.offs[si - 1]     # tokens do grid pai
            continue
        depth = cfg.nl
        if last and cfg.fine_depth:
            depth = cfg.fine_depth
        toks += (P + Q) * depth
        pairs += (P * (P + 1) // 2 + Q * (P + Q)) * depth
    return dict(tokens=toks, pairs=pairs, head_tokens=head_toks,
                tokens_total=toks + head_toks,
                sumP_Q=sum(cfg.offs) + sum(s * s for s in scales))


# ===================================================================================== #
# trainer                                                                               #
# ===================================================================================== #
class Trainer:
    def __init__(self, cfg: Cfg, codes=None, toks=None, device="cpu", seed=0, n=64,
                 model=None):
        self.cfg = cfg
        self.device = device
        torch.manual_seed(seed)
        np.random.seed(seed)
        if cfg.matmul_high:
            torch.set_float32_matmul_precision("high")
        if model is not None:
            self.net, self.tc, self.head_sp = model
        else:
            self.net, self.tc, self.head_sp = build_model(cfg, device)
        self.params = all_params(self.net, self.tc, self.head_sp)
        try:
            self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=(0.9, 0.95),
                                         weight_decay=0.01, fused=bool(cfg.fused))
        except Exception as e:
            log("[opt] fused AdamW indisponivel (%s) -> foreach" % str(e)[:60])
            self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=(0.9, 0.95),
                                         weight_decay=0.01)
        # dados
        if codes is None:
            codes = np.random.randint(0, K, size=(n, LSUM)).astype(np.uint8)
        if toks is None:
            toks = np.random.randn(n, NT, 512).astype(np.float16)
        self.codes_np, self.toks_np = codes, toks
        self.N = codes.shape[0]
        # AMP
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                          "none": None}.get(cfg.amp)
        self.scaler = None
        if cfg.amp == "fp16" and device.startswith("cuda"):
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except TypeError:
                self.scaler = torch.cuda.amp.GradScaler()
        # dados "fast": tensores pre-convertidos
        if cfg.data == "fast":
            self.codes_t = torch.from_numpy(np.ascontiguousarray(codes))          # uint8
            self.toks_t = torch.from_numpy(np.ascontiguousarray(toks))            # fp16
            if device.startswith("cuda"):
                self.codes_t = self.codes_t.pin_memory()
                self.toks_t = self.toks_t.pin_memory()
        self.gen = torch.Generator().manual_seed(seed + 1)
        self._kctx = _kernel_ctx(cfg.sdpa_backend)
        self._fn = self._loss_raw
        self.compile_ok = None
        if cfg.compile and cfg.compile != "off":
            try:
                self._fn = torch.compile(self._loss_raw, mode=cfg.compile, dynamic=False,
                                         fullgraph=bool(cfg.compile_fullgraph))
                self.compile_ok = True
            except Exception as e:
                self.compile_ok = str(e)[:200]
                self._fn = self._loss_raw
        self._fixed = None
        if cfg.graph and device.startswith("cuda"):
            log("WARNING: --graph (CUDA graph) NAO implementado neste harness; ignorado "
                "(medido antes em par_train_fast: 1.09x; nao afeta a matematica)")

    # ------------------------------------------------------------------ #
    def _batch(self):
        if self._fixed is not None:
            idx = self._fixed
        else:
            idx = torch.randint(0, self.N, (self.cfg.bs,), generator=self.gen)
        if self.cfg.data == "fast":
            x = self.codes_t[idx].to(self.device, non_blocking=True).long()
            tk = self.toks_t[idx].to(self.device, non_blocking=True)
            if self.amp_dtype == torch.bfloat16:
                tk = tk.bfloat16()
            elif self.amp_dtype == torch.float16:
                tk = tk.to(torch.float16)
        else:
            idx = idx.numpy()
            x = torch.from_numpy(self.codes_np[idx]).long().to(self.device, non_blocking=True)
            tk = torch.from_numpy(self.toks_np[idx])
            if self.amp_dtype is torch.bfloat16:
                tk = tk.bfloat16()
            elif self.amp_dtype is torch.float16:
                tk = tk.to(torch.float16)
            else:
                tk = tk.float()
            tk = tk.to(self.device, non_blocking=True)
        return x, tk

    def _loss_raw(self, x, tk):
        return loss_fn(self.net, self.tc, x, tk, self.cfg, self.head_sp)

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.split(":")[0], dtype=self.amp_dtype)

    def step(self):
        cfg = self.cfg
        self.opt.zero_grad(set_to_none=True)
        last = 0.0
        for _ in range(max(1, cfg.accum)):
            x, tk = self._batch()
            with self._kctx, self._autocast():
                loss = self._fn(x, tk) / cfg.accum
            last = float(loss.detach()) * cfg.accum
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
        if cfg.clip:
            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.params, cfg.clip)
        if self.scaler is not None:
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.opt.step()
        return last

    def ce_at(self, idx):
        """CE exata num lote fixo (parity / diagnostico)."""
        self._fixed = torch.as_tensor(idx, dtype=torch.long)
        try:
            with torch.no_grad():
                x, tk = self._batch()
                with self._autocast():
                    return float(loss_fn(self.net, self.tc, x, tk, self.cfg, self.head_sp))
        finally:
            self._fixed = None

    def measure(self, iters=4, warmup=2):
        self.net.train(); self.tc.train()
        if self.head_sp is not None:
            self.head_sp.train()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        # warmup (dispara compile/graph)
        t0 = time.perf_counter()
        for _ in range(warmup):
            self.step()
        _sync(self.device)
        warm_s = time.perf_counter() - t0
        n = 0
        t0 = time.perf_counter()
        for _ in range(iters):
            self.step()
            n += 1
        _sync(self.device)
        dt = time.perf_counter() - t0
        sps = n / dt
        samp = sps * self.cfg.bs * self.cfg.accum
        peak = (torch.cuda.max_memory_reserved() / 1e9
                if self.device.startswith("cuda") else 0.0)
        return dict(step_s=sps, samp_s=samp, ms_step=1000.0 / sps, warmup_s=warm_s,
                    peak_gb=peak, ce=self.step())


def _kernel_ctx(name):
    if name in (None, "", "auto"):
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception:
        return contextlib.nullcontext()
    m = {"flash": SDPBackend.FLASH_ATTENTION, "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH}
    return sdpa_kernel([m[name]]) if name in m else contextlib.nullcontext()


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


# ===================================================================================== #
# parity (CPU, fp32) — levers de implementacao tem de dar a MESMA CE                    #
# ===================================================================================== #
def _brute_work(cfg: Cfg):
    """Re-derivacao independente (confere com work_model) — sem a cabeca 2x."""
    scales = cfg.scales
    toks, pairs = 0, 0
    for si, s in enumerate(scales):
        P = cfg.offs[si]
        Q = s * s
        last = (si == len(scales) - 1)
        if cfg.subpix and last:
            continue
        depth = cfg.nl
        if last and cfg.fine_depth:
            depth = cfg.fine_depth
        toks += (P + Q) * depth
        pairs += (P * (P + 1) // 2 + Q * (P + Q)) * depth
    return toks, pairs


def parity_main(a):
    global SCALES_D8, SCALES_D16, OFFS_D8, OFFS_D16, LSUM
    device = "cuda" if (a.device == "auto" and torch.cuda.is_available()) else (
        a.device if a.device != "auto" else "cpu")
    if device == "cpu" and not a.allow_cpu:
        log("parity no CPU exige --allow-cpu"); return 1
    if getattr(a, "tiny", False):
        SCALES_D8 = [1, 2, 4, 8]
        SCALES_D16 = [1, 2, 4]
        OFFS_D8 = _offs(SCALES_D8)
        OFFS_D16 = _offs(SCALES_D16)
        LSUM = sum(s * s for s in SCALES_D8)
        log("TINY pyramid", SCALES_D8, "LSUM", LSUM)
    base = Cfg(d=a.sz_d, nl=a.sz_nl, nh=a.sz_nh, tc_nl=a.sz_nl, bs=a.bs, amp="none",
               fused=False, matmul_high=False, latent="d8")
    codes = np.random.randint(0, K, size=(a.bs, LSUM)).astype(np.uint8)
    toks = np.random.randn(a.bs, NT, 512).astype(np.float16)

    # --- um unico modelo, comparado pela referencia de PRODUCAO (exp6) ---------------
    torch.manual_seed(0)
    net, tc, _ = build_model(base, "cpu")
    x = torch.from_numpy(codes).long()
    tk32 = torch.from_numpy(toks).float()
    results = {}
    ref = None
    try:
        HERE = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "_opt"))
        import exp6_text_xattn as E6
        if getattr(a, "tiny", False):
            E6.SCALES = SCALES_D8
            E6.OFFS = OFFS_D8
            E6.LSUM = LSUM
        with torch.no_grad():
            ref = float(E6.loss_fn(net, tc, x, tk32))
        log("parity exp6_ref   ce=%.6f  (producao exp6_text_xattn.loss_fn)" % ref)
    except Exception as e:
        log("ref exp6 indisponivel (%s)" % str(e)[:120])
    results["exp6_ref"] = ref

    def ce_of(cfg, tk):
        with torch.no_grad():
            return float(loss_fn(net, tc, x, tk, cfg))

    mine = ce_of(base, tk32)
    results["mine_fp32"] = mine
    log("parity mine_fp32  ce=%.6f" % mine)
    for name, over in [("ln_half_fp32", dict(ln_half=True)),
                       ("ce_chunk", dict(ce_chunk=5000))]:
        v = ce_of(replace(base, **over), tk32)
        results[name] = v
        log("parity %-12s ce=%.6f  |dCE|=%.2e" % (name, v, abs(v - mine)))
    # bf16 + ln_half (o caso real) — informativo
    tkb = tk32.bfloat16()
    try:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            a_off = float(loss_fn(net, tc, x, tkb, base))
            a_on = float(loss_fn(net, tc, x, tkb, replace(base, ln_half=True)))
        results["bf16_ln_fp32"] = a_off
        results["bf16_ln_half"] = a_on
        log("parity bf16 ln_fp32=%.6f ln_half=%.6f |dCE|=%.2e" % (a_off, a_on, abs(a_off - a_on)))
    except Exception as e:
        log("bf16 parity pulado (%s)" % str(e)[:80])
    # arquitetura: CE muda (objetivos diferentes) — so' confirma que roda e a conta bate
    for name, over in [("subpix", dict(subpix=True)),
                       ("fine_depth1", dict(fine_depth=1)),
                       ("latent_d16", dict(latent="d16"))]:
        cfg = replace(base, **over)
        sp = SubpixHead(base.d) if cfg.subpix else None
        with torch.no_grad():
            v = float(loss_fn(net, tc, x, tk32, cfg, sp))
        results[name] = v
        wm = work_model(cfg)
        bt, bp = _brute_work(cfg)
        log("parity %-12s ce=%.6f  tokens=%d pairs=%d (bruto %d/%d)"
            % (name, v, wm["tokens"], wm["pairs"], bt, bp))
    # veredito de implementacao
    ok = True
    if ref is not None and abs(mine - ref) > 1e-4:
        ok = False
        log("  FALHA: mine_fp32 != exp6_ref (|d|=%.2e)" % abs(mine - ref))
    for k in ("ln_half_fp32", "ce_chunk"):
        if abs(results[k] - mine) > 1e-4:
            ok = False
            log("  FALHA: %s != baseline" % k)
    log("PARITY_IMPL_%s" % ("OK" if ok else "FAIL"))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"device": device, "base": asdict(base), "ce": results,
                   "impl_ok": ok}, open(a.out, "w"), indent=1)
        log("WROTE", a.out)
    return 0 if ok else 1


# ===================================================================================== #
# bench (GPU preferred)                                                                 #
# ===================================================================================== #
LADDER = [
    # (name, overrides, math_change)
    # baseline = producao exp22: bf16 autocast + LayerNorm nativa bf16 + dropout 0 +
    # fused AdamW + matmul high, EAGER (exp6/exp22 ja fazem tudo isso).
    ("baseline",     {},                                        False),
    ("ln_off",       dict(ln_half=False),                       False),
    ("ce_chunk",     dict(ce_chunk=200000),                     False),
    ("data_fast",    dict(data="fast"),                         False),
    ("no_clip",      dict(clip=0.0),                            False),
    ("fp16",         dict(amp="fp16"),                          False),
    ("compile",      dict(compile="default"),                   False),
    ("compile_max",  dict(compile="max-autotune"),              False),
    ("combined_impl", dict(ce_chunk=200000, data="fast", clip=0.0,
                           compile="default"),                  False),
    ("A_subpix",     dict(subpix=True),                         True),
    ("A_fine4",      dict(fine_depth=4),                        True),
    ("A_fine1",      dict(fine_depth=1),                        True),
    ("A_d16",        dict(latent="d16"),                        True),
    ("A_subpix_fast", dict(subpix=True, data="fast", clip=0.0,
                           compile="default"),                  True),
]


def _base_cfg(a):
    return Cfg(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl, bs=a.bs, accum=a.accum,
               amp=a.amp, matmul_high=True, fused=True, latent="d8", ln_half=True)


def bench_main(a):
    global SCALES_D8, SCALES_D16, OFFS_D8, OFFS_D16, LSUM
    if getattr(a, "tiny", False):
        SCALES_D8 = [1, 2, 4, 8, 16, 32]
        SCALES_D16 = [1, 2, 4, 8, 16]
        OFFS_D8 = _offs(SCALES_D8)
        OFFS_D16 = _offs(SCALES_D16)
        LSUM = sum(s * s for s in SCALES_D8)
        log("TINY pyramid", SCALES_D8, "LSUM", LSUM)
    if not a.allow_cpu and not torch.cuda.is_available():
        log("bench de throughput exige GPU (use --allow-cpu p/ smoke no CPU)"); return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("device=%s torch=%s cuda=%s" % (device, torch.__version__, torch.cuda.is_available()))
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        log("gpu=%s sm=%s vram=%.1fGB" % (p.name, p.major * 10 + p.minor, p.total_memory / 1e9))
    n = a.n
    codes = np.random.randint(0, K, size=(n, LSUM)).astype(np.uint8)
    toks = np.random.randn(n, NT, 512).astype(np.float16)
    base = _base_cfg(a)
    rows = []
    only = set(a.only.split(",")) if a.only else None
    for name, over, math_change in LADDER:
        if only and name not in only:
            continue
        cfg = replace(base, **over)
        wm = work_model(cfg)
        log("--- %-14s %s | math=%s" % (name, cfg.summary(), "MUDOU" if math_change else "igual"))
        tr = None
        try:
            tr = Trainer(cfg, codes=codes, toks=toks, device=device, seed=0, n=n)
            ce_fixed = tr.ce_at(list(range(cfg.bs)))
            m = tr.measure(iters=a.iters, warmup=a.warmup)
            m.update(name=name, math_change=math_change, cfg=cfg.as_dict(),
                     work=wm, compile_ok=tr.compile_ok, ce_fixed=ce_fixed)
            log("    %.1f ms/step  %.2f step/s  %.2f samp/s  peak %.1fGB  ce_fixed %.4f"
                % (m["ms_step"], m["step_s"], m["samp_s"], m["peak_gb"], ce_fixed))
            rows.append(m)
        except Exception as e:
            log("    FALHA: %s" % str(e)[:180])
            rows.append(dict(name=name, math_change=math_change, error=str(e)[:180]))
        finally:
            # libera o modelo/otimizador DESTA variante antes da proxima (T4 = 14.5 GB)
            try:
                del tr
            except Exception:
                pass
            if device == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
    # baseline ratio
    b = next((r for r in rows if r["name"] == "baseline" and "samp_s" in r), None)
    if b:
        for r in rows:
            if "samp_s" in r:
                r["x_vs_base"] = r["samp_s"] / b["samp_s"]
        log("\n=== RESUMO (samples/s, x vs baseline) ===")
        for r in rows:
            if "samp_s" in r:
                log("  %-14s %7.2f samp/s  x%.2f  %s" % (r["name"], r["samp_s"],
                    r["x_vs_base"], "MATH" if r["math_change"] else ""))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"device": device, "torch": torch.__version__,
                   "gpu": (torch.cuda.get_device_name(0) if device == "cuda" else "cpu"),
                   "base_cfg": asdict(base), "rows": rows}, open(a.out, "w"), indent=1)
        log("WROTE", a.out)
    return 0


# ===================================================================================== #
# profile — quebra do tempo por categoria de op (atenção / GEMM / elementwise)          #
# ===================================================================================== #
def _classify(name):
    n = name.lower()
    if ("attention" in n or "sdpa" in n or "flash" in n or "_efficient_attention" in n
            or "scaled_dot_product" in n):
        return "attention"
    if n in ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul",
             "aten::linear"):
        return "gemm"
    if n.startswith("aten::"):
        return "elementwise"
    return "other"


def profile_main(a):
    global SCALES_D8, SCALES_D16, OFFS_D8, OFFS_D16, LSUM
    if getattr(a, "tiny", False):
        SCALES_D8 = [1, 2, 4, 8]
        SCALES_D16 = [1, 2, 4]
        OFFS_D8 = _offs(SCALES_D8)
        OFFS_D16 = _offs(SCALES_D16)
        LSUM = sum(s * s for s in SCALES_D8)
        log("TINY pyramid", SCALES_D8, "LSUM", LSUM)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not a.allow_cpu:
        log("profile exige GPU (use --allow-cpu)"); return 1
    cfg = replace(_base_cfg(a), compile=a.compile, data=a.data, latent=a.latent,
                  fine_depth=a.fine_depth, subpix=a.subpix, ln_half=bool(a.ln_half))
    n = a.n
    codes = np.random.randint(0, K, size=(n, LSUM)).astype(np.uint8)
    toks = np.random.randn(n, NT, 512).astype(np.float16)
    tr = Trainer(cfg, codes=codes, toks=toks, device=device, seed=0, n=n)
    tr.net.train(); tr.tc.train()
    for _ in range(a.warmup):
        tr.step()
    _sync(device)
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU]
    if device == "cuda":
        acts.append(ProfilerActivity.CUDA)
    with profile(activities=acts) as prof:
        for _ in range(a.iters):
            tr.step()
        _sync(device)
    agg = {}
    total = 0.0
    rows = []
    for ev in prof.key_averages():
        t = getattr(ev, "device_time_total", 0.0) or ev.self_device_time_total or 0.0
        if not t and device == "cpu":
            t = ev.self_cpu_time_total
        if t <= 0:
            continue
        c = _classify(ev.key)
        agg[c] = agg.get(c, 0.0) + t
        total += t
        rows.append((t, ev.key, c))
    rows.sort(reverse=True)
    log("=== profile (%s), %d steps, total %.1f ms ===" % (device, a.iters, total / 1000))
    for c in ("attention", "gemm", "elementwise", "other"):
        if c in agg:
            log("  %-12s %8.1f ms  %5.1f%%" % (c, agg[c] / 1000, 100 * agg[c] / max(1, total)))
    log("  top ops:")
    for t, key, c in rows[:12]:
        log("    %8.1f ms %5.1f%%  %-10s %s" % (t / 1000, 100 * t / max(1, total), c, key[:60]))
    out = {"device": device, "total_ms": total / 1000,
           "by_class": {c: agg.get(c, 0.0) / 1000 for c in ("attention", "gemm",
                                                            "elementwise", "other")},
           "top": [{"ms": t / 1000, "op": key, "class": c} for t, key, c in rows[:15]]}
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        log("WROTE", a.out)
    return 0


# ===================================================================================== #
# train (producao) — mesma receita do exp22, com os levers de aceleracao                #
# ===================================================================================== #
def _copy_block(dst, src):
    if dst.shape == src.shape:
        dst.copy_(src)
        return
    n = min(dst.dim(), src.dim())
    sl = tuple(slice(0, min(dst.shape[i], src.shape[i])) for i in range(n))
    dst[sl].copy_(src[sl])


def partial_warm(net, tc, head_sp, sd):
    """Warm start entre tamanhos (d/nl/tc_nl diferentes). Copia o que sobrepoe."""
    pairs = [(net.state_dict(), sd["tx"], "tx")]
    if "textcond" in sd:
        pairs.append((tc.state_dict(), sd["textcond"], "tc"))
    if head_sp is not None and "head_sp" in sd:
        pairs.append((head_sp.state_dict(), sd["head_sp"], "hsp"))
    copied = skipped = total = 0
    for dst_sd, src_sd, tag in pairs:
        for name, dst in dst_sd.items():
            total += 1
            src = src_sd.get(name)
            if src is None:
                skipped += 1
                continue
            try:
                src = src.to(dst.dtype)
                if "in_proj_weight" in name and dst.shape != src.shape:
                    for d_, s_ in zip(dst.chunk(3, 0), src.chunk(3, 0)):
                        _copy_block(d_, s_)
                else:
                    _copy_block(dst, src)
                copied += 1
            except Exception as e:
                log("warm-skip %s/%s %s" % (tag, name, str(e)[:50]))
                skipped += 1
    return copied, total, skipped


def _load_data_hf(tok, cache_dir, limit, prefixes, tag):
    """Carrega codes uint8 [N,5461] + toks fp16 [N,16,512] do HF (como o exp22)."""
    from huggingface_hub import HfApi, hf_hub_download
    cpath = os.path.join(cache_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(cache_dir, "toks_%s.npy" % tag)
    if os.path.exists(cpath) and os.path.exists(tpath):
        t0 = time.time()
        c, t = np.load(cpath), np.load(tpath)
        log("cache", c.shape, t.shape, "%.1fs" % (time.time() - t0))
        return c, t
    files = HfApi(token=tok).list_repo_files("jyrrj/ncm-codes-land-text",
                                             repo_type="dataset")
    parts = sorted(n for n in files if n.endswith("_codes.npy") and "/part_" in n
                   and any(n.startswith(p + "/") for p in prefixes))
    if limit:
        parts = parts[:limit]
    log("parts", len(parts))
    from concurrent.futures import ThreadPoolExecutor

    def _dl(args):
        repo, path = args
        return np.load(hf_hub_download(repo, path, repo_type="dataset", token=tok))
    jobs = [("jyrrj/ncm-codes-land-text", p) for p in parts] + \
           [("jyrrj/ncm-codes-land-text", p.replace("_codes.npy", "_tokens.npy"))
            for p in parts]
    with ThreadPoolExecutor(8) as ex:
        arrs = list(ex.map(_dl, jobs))
    codes = np.concatenate(arrs[:len(parts)], 0)
    toks = np.concatenate(arrs[len(parts):], 0)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cpath, codes)
        np.save(tpath, toks)
    except Exception as e:
        log("cache-write", str(e)[:80])
    return codes, toks


def train_main(a):
    cfg = Cfg(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl, bs=a.bs, accum=a.accum, lr=a.lr,
               amp=a.amp, fused=bool(a.fused), matmul_high=bool(a.matmul_high),
               ln_half=a.ln_half, compile=a.compile, ce_chunk=a.ce_chunk, data=a.data,
               clip=(0.0 if a.no_clip else a.clip), graph=a.graph, latent=a.latent,
               fine_depth=a.fine_depth, subpix=a.subpix, tag=a.tag)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("SIZE %s | %s" % (cfg.summary(), device))
    if a.min_free_gb and device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        if free / 1e9 < a.min_free_gb:
            raise SystemExit("ABORTA: %.1f GB livres (< --min-free-gb %.0f)"
                             % (free / 1e9, a.min_free_gb))
    tok = os.environ.get("HF_TOKEN", "")
    codes, toks = _load_data_hf(tok, a.cache_dir, a.limit,
                                tuple(p.strip() for p in a.data_prefixes.split(",") if p.strip()),
                                a.cache_tag)
    net, tc, head_sp = build_model(cfg, "cpu")
    n_tx = sum(p.numel() for p in net.parameters())
    n_tc = sum(p.numel() for p in tc.parameters())
    log("params TX %.1fM + TextCond %.1fM = %.1fM"
        % (n_tx / 1e6, n_tc / 1e6, (n_tx + n_tc) / 1e6))
    start = 0
    if a.warm and a.warm_mode != "skip" and tok:
        try:
            from huggingface_hub import hf_hub_download
            sd = torch.load(hf_hub_download("jyrrj/ncm-codes-land-pure", a.warm,
                                            repo_type="dataset", token=tok),
                            map_location="cpu", weights_only=False)
            same = (sd["tx"]["tok.weight"].shape == net.state_dict()["tok.weight"].shape)
            if same and a.warm_mode in ("slice", "exact"):
                net.load_state_dict(sd["tx"], strict=False)
                if "textcond" in sd:
                    tc.load_state_dict(sd["textcond"], strict=False)
                    start = int(sd.get("step", 0))
                log("warm exact", a.warm)
            elif a.warm_mode == "slice":
                c, t, s = partial_warm(net, tc, head_sp, sd)
                log("warm slice %s -> %d/%d tensores (%d skip)" % (a.warm, c, t, s))
        except Exception as e:
            log("warm falhou (%s) -> do zero" % str(e)[:120])
    if a.resume_local and os.path.exists(a.resume_local):
        sd = torch.load(a.resume_local, map_location="cpu", weights_only=False)
        net.load_state_dict(sd["tx"], strict=False)
        if "textcond" in sd:
            tc.load_state_dict(sd["textcond"], strict=False)
        if head_sp is not None and "head_sp" in sd:
            head_sp.load_state_dict(sd["head_sp"])
        start = int(sd.get("step", 0))
        log("resume local", a.resume_local, "step", start)
    net.to(device).train()
    tc.to(device).train()
    if head_sp is not None:
        head_sp.to(device)
    tr = Trainer(cfg, codes=codes, toks=toks, device=device, seed=a.seed,
                 n=len(codes), model=(net, tc, head_sp))
    if tr.compile_ok is False:
        log("compile indisponivel -> eager")
    os.makedirs(a.save_dir, exist_ok=True)
    api = None
    if not a.no_hf and tok:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=tok)
        except Exception:
            api = None
    t0 = time.time()
    tw = time.time()
    for step in range(start + 1, a.steps + 1):
        loss = tr.step()
        if a.log_every and step % a.log_every == 0:
            _sync(device)
            now = time.time()
            sps = a.log_every / (now - tw)
            tw = now
            bs_tot = cfg.bs * cfg.accum
            log("step %d ce %.4f %.2f step/s %.2f samp/s vram %.1fGB"
                % (step, loss, sps, sps * bs_tot,
                   (torch.cuda.max_memory_reserved() / 1e9) if device == "cuda" else 0.0))
        if step % a.save_every == 0 or step == a.steps:
            path = os.path.join(a.save_dir, a.out)
            d = {"tx": net.state_dict(), "textcond": tc.state_dict(), "step": step,
                 "xattn": True, "aligned": True, "d": a.d, "nl": a.nl, "nh": a.nh,
                 "tc_nl": a.tc_nl, "latent": a.latent, "subpix": a.subpix,
                 "fine_depth": a.fine_depth}
            if head_sp is not None:
                d["head_sp"] = head_sp.state_dict()
            torch.save(d, path)
            if api is not None:
                try:
                    api.upload_file(path_or_fileobj=path, path_in_repo="ckpt/" + a.out,
                                    repo_id="jyrrj/ncm-codes-land-pure", repo_type="dataset")
                except Exception as e:
                    log("hf", str(e)[:80])
            log("SAVED", a.out, step, "%.1f min" % ((time.time() - t0) / 60))
    log("EXP24_TRAIN_DONE")


def _device_default():
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(description="exp24 xattn optimizado: parity | bench | train")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("parity")
    p.add_argument("--sz-d", type=int, default=128)
    p.add_argument("--sz-nl", type=int, default=2)
    p.add_argument("--sz-nh", type=int, default=2)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--tiny", action="store_true", help="piramide pequena p/ parity rapida")
    p.add_argument("--out", default="")

    b = sub.add_parser("bench")
    b.add_argument("--d", type=int, default=1024)
    b.add_argument("--nl", type=int, default=16)
    b.add_argument("--nh", type=int, default=16)
    b.add_argument("--tc_nl", type=int, default=16)
    b.add_argument("--bs", type=int, default=2)
    b.add_argument("--accum", type=int, default=1)
    b.add_argument("--amp", default="bf16")
    b.add_argument("--iters", type=int, default=4)
    b.add_argument("--warmup", type=int, default=2)
    b.add_argument("--n", type=int, default=64)
    b.add_argument("--only", default="")
    b.add_argument("--allow-cpu", action="store_true")
    b.add_argument("--tiny", action="store_true", help="piramide pequena (smoke rapido)")
    b.add_argument("--out", default="")

    t = sub.add_parser("train")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--bs", type=int, default=8)
    t.add_argument("--accum", type=int, default=1)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--d", type=int, default=1024)
    t.add_argument("--nl", type=int, default=16)
    t.add_argument("--nh", type=int, default=16)
    t.add_argument("--tc_nl", type=int, default=16)
    t.add_argument("--compile", default="off",
                   choices=["off", "default", "reduce-overhead", "max-autotune"])
    t.add_argument("--compile-fullgraph", type=int, default=0)
    t.add_argument("--ln-half", action="store_true")
    t.add_argument("--amp", default="bf16", choices=["none", "bf16", "fp16"])
    t.add_argument("--ce-chunk", type=int, default=0)
    t.add_argument("--data", default="mem", choices=["mem", "fast"])
    t.add_argument("--no-clip", action="store_true")
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--graph", action="store_true")
    t.add_argument("--fused", type=int, default=1)
    t.add_argument("--matmul-high", type=int, default=1)
    t.add_argument("--latent", default="d8", choices=["d8", "d16"])
    t.add_argument("--fine-depth", type=int, default=0)
    t.add_argument("--subpix", action="store_true")
    t.add_argument("--tag", default="")
    t.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    t.add_argument("--warm-mode", default="slice", choices=["slice", "exact", "skip"])
    t.add_argument("--resume-local", default="")
    t.add_argument("--out", default="hirespar_512_xattn_opt.pt")
    t.add_argument("--save-dir", default="/marimo")
    t.add_argument("--no-hf", type=int, default=0)
    t.add_argument("--cache-dir", default=os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "cache"))
    t.add_argument("--cache-tag", default="2m")
    t.add_argument("--data-prefixes", default="aligned,aligned2m")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--min-free-gb", type=float, default=0.0)

    # profile subcommand
    pr = sub.add_parser("profile")
    pr.add_argument("--d", type=int, default=1024)
    pr.add_argument("--nl", type=int, default=16)
    pr.add_argument("--nh", type=int, default=16)
    pr.add_argument("--tc_nl", type=int, default=16)
    pr.add_argument("--bs", type=int, default=4)
    pr.add_argument("--accum", type=int, default=1)
    pr.add_argument("--amp", default="bf16")
    pr.add_argument("--iters", type=int, default=3)
    pr.add_argument("--warmup", type=int, default=2)
    pr.add_argument("--n", type=int, default=32)
    pr.add_argument("--compile", default="off")
    pr.add_argument("--ln-half", type=int, default=1)
    pr.add_argument("--data", default="mem")
    pr.add_argument("--latent", default="d8")
    pr.add_argument("--fine-depth", type=int, default=0)
    pr.add_argument("--subpix", action="store_true")
    pr.add_argument("--allow-cpu", action="store_true")
    pr.add_argument("--tiny", action="store_true")
    pr.add_argument("--out", default="")

    a = ap.parse_args()
    if a.cmd == "parity":
        return parity_main(a)
    if a.cmd == "bench":
        return bench_main(a)
    if a.cmd == "profile":
        return profile_main(a)
    if a.cmd == "train":
        return train_main(a)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
