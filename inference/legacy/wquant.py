"""WQUANT — quantizacao de PESOS do NCM paralelo (prefix-LM, `TX` d1024/L16).

Arquivo ADITIVO: nao toca em `_opt/`. Reusa `_opt/infer_opt.py` (TX/VQ),
`_opt/scale_par.py` (ParGen/par_ce_loss) e `_opt/par_train_fast.py` (ParFast)
apenas como *import* (leitura).

O que quantiza: **so' os pesos das matmuls do transformer** (in_proj QKV, out_proj,
linear1, linear2, head). Embeddings (`tok`/`lev`/`pos` = 6,9 M dos 207,67 M) e
LayerNorm ficam em bf16/fp32 — padrao de weight-only quantization (norm/embedding nao
ganham nada em ser ternarios).

Variantes (weight-only; ativacoes em fp32 no CPU / bf16 no GPU):

  fp32      : referencia exata.
  bf16      : arredonda o peso para bf16 (BASELINE de deploy).
  ternary   : w ~ s * {-1,0,+1}, s por tensor / canal / grupo (BitNet/TWN).
              entropia log2(3) = 1,585 bits/peso.
  int2      : 4 niveis uniformes affine (qmin=0, qmax=3), s+zp por canal/grupo.
  int3      : 8 niveis uniformes affine (qmin=0, qmax=7), s+zp por canal/grupo.

Encodings (mudam so' o ARMAZENAMENTO; os valores sao os mesmos -> CE identica):
  ternary "plain" (2-bit) : 4 trits/byte                  = 2,00 bits/peso
  ternary "plain3" (3-bit): 8 trits em 3 bytes            = 3,00 bits/peso
  ternary "trit5"         : 5 trits/byte (base 3, 3^5=243) = 1,60 bits/peso (~1,58)

Modos de execucao (a diferenca HONESTA que importa):
  dequant_forward (stream): guarda EMPACOTADO no device, desempacota+dequantiza a
      CADA matmul. Memoria persistente cai de verdade; latencia piora.
  dequant_cached (cached) : dequantiza 1x no load e guarda bf16. Memoria de runtime =
      bf16 (so' o arquivo/dump encolhe); latencia = a do bf16.

Uso:
    python opt/wquant.py equiv
    python opt/wquant.py survey  --variants all
    python opt/wquant.py quality --seq data/real/shards/part_00000.u8.npy --n 16
    python opt/wquant.py speed   --n 3
    python opt/wquant.py gen     --decode --save-png --out opt/samples_quant
    python opt/wquant.py quality --device cuda ...     # no molab (opt/run_gpu_quant.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_OPT = os.path.join(ROOT, "_opt")
for _p in (HERE, _OPT, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

K_HIRES = 256


# ===================================================================================== #
# 1) PACKING (bitstream)                                                                #
# ===================================================================================== #
def pack_codes(codes: torch.Tensor, bits: int = 2, enc: str = "plain") -> torch.Tensor:
    """codes (qualquer shape, valores < 2**bits) -> uint8 1-D empacotado.

    enc="trit5": base-3, 5 trits por byte (1,6 bits/peso); bits deve ser 2.
    """
    c = codes.reshape(-1).to(torch.int64)
    if enc == "trit5":
        pad = (-c.numel()) % 5
        if pad:
            c = torch.cat([c, torch.zeros(pad, dtype=c.dtype)])
        c = c.reshape(-1, 5)
        v = c[:, 0] + 3 * c[:, 1] + 9 * c[:, 2] + 27 * c[:, 3] + 81 * c[:, 4]
        return v.to(torch.uint8)
    if bits == 2:
        pad = (-c.numel()) % 4
        if pad:
            c = torch.cat([c, torch.zeros(pad, dtype=c.dtype)])
        c = c.reshape(-1, 4)
        v = c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)
        return v.to(torch.uint8)
    if bits == 3:
        pad = (-c.numel()) % 8
        if pad:
            c = torch.cat([c, torch.zeros(pad, dtype=c.dtype)])
        c = c.reshape(-1, 8)
        v = (c[:, 0] | (c[:, 1] << 3) | (c[:, 2] << 6) | (c[:, 3] << 9)
             | (c[:, 4] << 12) | (c[:, 5] << 15) | (c[:, 6] << 18) | (c[:, 7] << 21))
        b = torch.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], dim=1)
        return b.to(torch.uint8).reshape(-1)
    if bits == 4:
        pad = (-c.numel()) % 2
        if pad:
            c = torch.cat([c, torch.zeros(pad, dtype=c.dtype)])
        c = c.reshape(-1, 2)
        return (c[:, 0] | (c[:, 1] << 4)).to(torch.uint8)
    if bits == 8:
        return c.to(torch.uint8)
    raise ValueError("bits=%d sem packing" % bits)


def unpack_codes(packed: torch.Tensor, bits: int, n: int, enc: str = "plain"):
    """uint8 empacotado -> uint8 de `n` codigos (device-agnostic, so' ops torch)."""
    p = packed.reshape(-1)
    if enc == "trit5":
        v = p.to(torch.int32)
        out = torch.empty(v.numel() * 5, dtype=torch.uint8, device=p.device)
        for k in range(5):
            out[k::5] = (v % 3).to(torch.uint8)
            v = torch.div(v, 3, rounding_mode="floor")
        return out[:n]
    if bits == 2:
        b = p.to(torch.int16)
        q = torch.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], dim=1).reshape(-1)
        return q[:n].to(torch.uint8)
    if bits == 3:
        b = p.reshape(-1, 3).to(torch.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        q = torch.stack([(v >> (3 * k)) & 7 for k in range(8)], dim=1).reshape(-1)
        return q[:n].to(torch.uint8)
    if bits == 4:
        b = p.to(torch.int16)
        q = torch.stack([b & 15, (b >> 4) & 15], dim=1).reshape(-1)
        return q[:n].to(torch.uint8)
    if bits == 8:
        return p[:n]
    raise ValueError("bits=%d sem unpacking" % bits)


# ===================================================================================== #
# 2) QUANTIZACAO (valores)                                                              #
# ===================================================================================== #
@dataclass
class QSpec:
    mode: str = "ternary"           # fp32 | bf16 | ternary | int2 | int3
    gran: str = "channel"           # tensor | channel | group
    group: int = 128                # so' gran=group
    enc: str = "plain"              # plain (2-bit) | plain3 (3-bit) | trit5
    ternary_scale: str = "absmean"  # absmean (BitNet) | ls (minimos quadrados)
    int_scale: str = "minmax"       # minmax (afim padrao) | ls (refita s dado zp)
    parts: str = "all"              # all | mlp | attn (o resto fica bf16)

    # bits de VALOR (nao de armazenamento); ver storage_bits()
    @property
    def bits(self):
        return {"fp32": 32, "bf16": 16, "ternary": 2, "int2": 2, "int3": 3}[self.mode]

    def storage_bits(self):
        if self.mode == "bf16":
            return 16
        if self.mode == "fp32":
            return 32
        if self.mode == "ternary" and self.enc == "plain3":
            return 3
        if self.mode == "ternary" and self.enc == "trit5":
            return 1.6
        return self.bits

    def pack_bits(self):
        """bits usados no bitstream (ternary plain3 = 3 bits por trit)."""
        if self.mode == "ternary" and self.enc == "plain3":
            return 3
        return self.bits

    def tag(self):
        if self.mode in ("fp32", "bf16"):
            return self.mode
        head = "%s/%s%s" % (self.mode, self.gran,
                            ("g%d" % self.group) if self.gran == "group" else "")
        if self.mode == "ternary" and self.enc != "plain":
            head += "/" + self.enc
        if self.mode == "ternary" and self.ternary_scale != "absmean":
            head += "/" + self.ternary_scale
        if self.mode in ("int2", "int3") and self.int_scale != "minmax":
            head += "/" + self.int_scale
        if self.parts != "all":
            head += "-" + self.parts
        return head


def _reduce(x: torch.Tensor, spec: QSpec) -> torch.Tensor:
    if spec.gran == "tensor":
        return x.reshape(1, -1)
    if spec.gran == "channel":
        return x
    if spec.gran == "group":
        out, inn = x.shape
        assert inn % spec.group == 0, "in=%d nao divide group=%d" % (inn, spec.group)
        return x.reshape(out, inn // spec.group, spec.group)
    raise ValueError(spec.gran)


def quantize_weight(w: torch.Tensor, spec: QSpec) -> dict:
    """-> {codes uint8 (shape original), scale, zp, shape, spec}."""
    w32 = w.detach().float()
    shape = tuple(w32.shape)
    if spec.mode in ("bf16", "fp32"):
        keep = w32.to(torch.bfloat16) if spec.mode == "bf16" else w32
        return {"codes": None, "scale": None, "zp": None, "shape": shape,
                "spec": spec, "w": keep}
    x = _reduce(w32, spec)
    if spec.mode == "ternary":
        s = x.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)          # absmean
        q = torch.round(x / s).clamp(-1, 1)
        if spec.ternary_scale == "ls":                                  # refino L2
            num = (x * q).sum(dim=-1, keepdim=True)
            den = (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            s = (num / den).abs().clamp(min=1e-8)
            q = torch.round(x / s).clamp(-1, 1)
        codes = (q + 1).to(torch.uint8)                                 # {0,1,2}
        zp = None
    elif spec.mode in ("int2", "int3"):
        qmax = (1 << spec.bits) - 1
        mn = x.amin(dim=-1, keepdim=True)
        mx = x.amax(dim=-1, keepdim=True)
        s = ((mx - mn) / qmax).clamp(min=1e-8)
        zp = torch.round(-mn / s).clamp(0, qmax)
        codes = (torch.round(x / s) + zp).clamp(0, qmax).to(torch.uint8)
        zp = zp.to(torch.int16)
        if spec.int_scale == "ls":
            # refita a escala por minimos quadrados dado o zp (nao muda os codigos)
            c = codes.float() - zp.float()
            num = (x * c).sum(dim=-1, keepdim=True)
            den = (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            s = (num / den).clamp(min=1e-8)
    else:
        raise ValueError(spec.mode)
    return {"codes": codes.reshape(shape), "scale": s, "zp": zp, "shape": shape,
            "spec": spec}


def dequant_weight(q: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    spec: QSpec = q["spec"]
    if spec.mode in ("bf16", "fp32"):
        return q["w"].to(dtype)
    shape = q["shape"]
    out, inn = shape
    if spec.gran == "group":
        v = q["codes"].reshape(out, inn // spec.group, spec.group).float()
    else:
        v = q["codes"].reshape(shape).float()
    v = v - 1.0 if spec.mode == "ternary" else v
    if q["zp"] is not None:
        v = v - q["zp"].float()
    return (v * q["scale"].float()).reshape(shape).to(dtype)


# ===================================================================================== #
# 3) MODULOS DE INFERENCIA                                                              #
# ===================================================================================== #
class QTensor(nn.Module):
    """Um peso quantizado: codigos empacotados + escala(+zp) + cache opcional.

    E' um `nn.Module` para que `.to(device)` mova os tensores e para que a memoria
    apareca em `net.buffers()` (sem isso o `packed` fica invisivel e o `.to()` nao
    move — bug pego pelo survey).
    """

    def __init__(self, w: torch.Tensor, spec: QSpec, cache: bool = False,
                 device="cpu", compute_dtype=torch.float32):
        super().__init__()
        self.spec = spec
        self.shape = tuple(w.shape)
        self.n = w.numel()
        self.compute_dtype = compute_dtype
        self.device = device
        q = quantize_weight(w, spec)
        if spec.mode in ("bf16", "fp32"):
            self.register_buffer("w16", q["w"].to(device))
            self.register_buffer("packed", None)
            self.register_buffer("scale", None)
            self.register_buffer("zp", None)
            self.register_buffer("_cache", None)
            self.storage_bytes = self.w16.numel() * self.w16.element_size()
            return
        self.register_buffer("w16", None)
        self.register_buffer("packed", pack_codes(q["codes"], spec.pack_bits(),
                                                 spec.enc).to(device))
        self.register_buffer("scale", q["scale"].to(device))
        self.register_buffer("zp", None if q["zp"] is None else q["zp"].to(device))
        self.storage_bytes = (self.packed.numel() * self.packed.element_size()
                              + self.scale.numel() * self.scale.element_size()
                              + (0 if self.zp is None else self.zp.numel() * 2))
        if cache:
            self.register_buffer("_cache", self._dequant().to(compute_dtype))
        else:
            self.register_buffer("_cache", None)

    @torch.no_grad()
    def _dequant(self) -> torch.Tensor:
        spec = self.spec
        if spec.mode in ("bf16", "fp32"):
            return self.w16
        v = unpack_codes(self.packed, spec.pack_bits(), self.n, spec.enc).to(torch.float32)
        out, inn = self.shape
        if spec.gran == "group":
            v = v.reshape(out, inn // spec.group, spec.group)
        else:
            v = v.reshape(self.shape)
        v = v - 1.0 if spec.mode == "ternary" else v
        if self.zp is not None:
            v = v - self.zp.float()
        return (v * self.scale.float()).reshape(self.shape)

    def dequant(self) -> torch.Tensor:
        w = self._cache if self._cache is not None else self._dequant()
        if w.dtype != self.compute_dtype:
            w = w.to(self.compute_dtype)
        return w

    def cache_bytes(self) -> int:
        return 0 if self._cache is None else self._cache.numel() * self._cache.element_size()


class QuantLinear(nn.Module):
    """`nn.Linear` com peso quantizado (dequant -> F.linear)."""

    def __init__(self, lin: nn.Linear, spec: QSpec, cache: bool = False,
                 compute_dtype=torch.float32, device="cpu"):
        super().__init__()
        self.q = QTensor(lin.weight, spec, cache=cache, device=device,
                         compute_dtype=compute_dtype)
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        w = self.q.dequant()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        b = self.bias
        if b is not None and b.dtype != x.dtype:
            b = b.to(x.dtype)
        return F.linear(x, w, b)

    def extra_repr(self):
        return "in=%d out=%d %s" % (self.in_features, self.out_features,
                                    self.q.spec.tag())


class QuantMHA(nn.Module):
    """`nn.MultiheadAttention` (self-attn, batch_first) com in_proj/out_proj
    quantizados. Reproduz `F.multi_head_attention_forward` no caso usado pelo NCM
    (Q=K=V, sem key_padding_mask, batch_first). Expoe `.in_proj_weight` como
    PROPRIEDADE porque `scale_par_fast.encoder_sdpa` e `par_train_fast` leem esse
    atributo diretamente.
    """

    def __init__(self, mha: nn.MultiheadAttention, spec: QSpec, cache: bool = False,
                 compute_dtype=torch.float32, device="cpu"):
        super().__init__()
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.head_dim = mha.embed_dim // mha.num_heads
        self.batch_first = True
        self.dropout = 0.0
        self._qkv = QTensor(mha.in_proj_weight, spec, cache=cache, device=device,
                            compute_dtype=compute_dtype)
        if mha.in_proj_bias is not None:
            self.in_proj_bias = nn.Parameter(mha.in_proj_bias.detach().clone(),
                                             requires_grad=False)
        else:
            self.register_parameter("in_proj_bias", None)
        self.out_proj = QuantLinear(mha.out_proj, spec, cache=cache,
                                    compute_dtype=compute_dtype, device=device)

    @property
    def in_proj_weight(self):
        return self._qkv.dequant()

    def extra_repr(self):
        return "embed=%d heads=%d %s" % (self.embed_dim, self.num_heads,
                                         self._qkv.spec.tag())

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None,
                need_weights=False, is_causal=False, average_attn_weights=True, **kw):
        assert query is key and key is value, "QuantMHA so' faz self-attention"
        assert key_padding_mask is None, "key_padding_mask nao suportado"
        B, T, _ = query.shape
        w = self.in_proj_weight
        if w.dtype != query.dtype:
            w = w.to(query.dtype)
        b = self.in_proj_bias
        if b is not None and b.dtype != query.dtype:
            b = b.to(query.dtype)
        qkv = F.linear(query, w, b)
        q, k, v = qkv.chunk(3, dim=-1)
        nh, hd = self.num_heads, self.head_dim
        q = q.view(B, T, nh, hd).transpose(1, 2)
        k = k.view(B, T, nh, hd).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=0.0, is_causal=is_causal)
        y = y.transpose(1, 2).reshape(B, T, self.embed_dim)
        y = self.out_proj(y)
        return (y, None) if need_weights else (y, None)


# ===================================================================================== #
# 4) STE (fake-quant para QAT / fine-tune)                                              #
# ===================================================================================== #
def fake_quant_ste(w: torch.Tensor, spec: QSpec) -> torch.Tensor:
    """Quantiza no forward, gradiente DIRETO no backward (BitNet/TWN STE)."""

    class _F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, ww):
            with torch.no_grad():
                return dequant_weight(quantize_weight(ww, spec), dtype=ww.dtype)

        @staticmethod
        def backward(ctx, g):
            return g

    return _F.apply(w)


class FakeQuantLinear(nn.Module):
    """Linear com STE no forward (treino/QAT). Pesos fp32; nao empacota."""

    def __init__(self, lin: nn.Linear, spec: QSpec):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.weight = nn.Parameter(lin.weight.detach().clone())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().clone())
        self.spec = spec

    def forward(self, x):
        return F.linear(x, fake_quant_ste(self.weight, self.spec), self.bias)


# ===================================================================================== #
# 5) aplicar no modelo / memoria / erro                                                 #
# ===================================================================================== #
def apply_quant(net: nn.Module, spec: QSpec, cache: bool = False,
                compute_dtype=torch.float32, device="cpu") -> nn.Module:
    """Quantiza attn/mlp/head conforme `spec.parts` (o resto fica em `spec_bf16`)."""
    bf16 = QSpec(mode="bf16")
    attn_spec = spec if spec.parts in ("all", "attn") else bf16
    mlp_spec = spec if spec.parts in ("all", "mlp") else bf16
    head_spec = spec if spec.parts == "all" else bf16
    for layer in net.blocks.layers:
        layer.self_attn = QuantMHA(layer.self_attn, attn_spec, cache=cache,
                                  compute_dtype=compute_dtype, device=device)
        layer.linear1 = QuantLinear(layer.linear1, mlp_spec, cache=cache,
                                    compute_dtype=compute_dtype, device=device)
        layer.linear2 = QuantLinear(layer.linear2, mlp_spec, cache=cache,
                                    compute_dtype=compute_dtype, device=device)
    net.head = QuantLinear(net.head, head_spec, cache=cache, compute_dtype=compute_dtype,
                           device=device)
    return net


def model_bytes(net: nn.Module) -> dict:
    """Contabilidade de bytes. `total_MB` = params + buffers, e `packed/scales/cache`
    sao COMPONENTES de `buffers` (nao somar de novo — bug pego na revisao: a versao
    anterior contava escala e cache duas vezes)."""
    params = buffers = packed = scales = cache = 0
    nq = 0
    for m in net.modules():
        if isinstance(m, QTensor):
            nq += 1
            if m.packed is not None:
                packed += m.packed.numel() * m.packed.element_size()
            if m.scale is not None:
                scales += m.scale.numel() * m.scale.element_size()
            if m.zp is not None:
                scales += m.zp.numel() * m.zp.element_size()
            cache += m.cache_bytes()
    for p in net.parameters():
        params += p.numel() * p.element_size()
    for b in net.buffers():
        buffers += b.numel() * b.element_size()
    total = params + buffers
    return {"params_MB": params / 1e6, "buffers_MB": buffers / 1e6,
            "packed_MB": packed / 1e6, "scales_MB": scales / 1e6,
            "cache_MB": cache / 1e6, "total_MB": total / 1e6,
            "durable_MB": (total - cache) / 1e6,
            "n_quant": nq,
            "nonquant_buffer_MB": (buffers - packed - scales - cache) / 1e6}


@torch.no_grad()
def quant_stats_ref(net, ref_sd: dict) -> dict:
    """rel_rmse / cosine dos pesos quantizados vs state_dict original (fp32)."""
    tot_se = tot_var = tot_dot = tot_a = tot_b = 0.0
    per = {}
    groups = [("attn", ("in_proj_weight", "out_proj")),
              ("mlp", ("linear1", "linear2")), ("head", ("head",))]

    def acc(keyname, wref, wd):
        nonlocal tot_se, tot_var, tot_dot, tot_a, tot_b
        wd = wd.detach().float().cpu()
        wref = wref.detach().float().cpu()
        d = wd - wref
        se = float((d * d).sum())
        var = float((wref ** 2).sum())
        dot = float((wd.flatten() * wref.flatten()).sum())
        a = float((wd ** 2).sum())
        b = float((wref ** 2).sum())
        tot_se += se; tot_var += var; tot_dot += dot; tot_a += a; tot_b += b
        for g, keys in groups:
            if keyname in keys:
                per.setdefault(g, [0.0, 0.0])
                per[g][0] += se; per[g][1] += var

    for name, m in net.named_modules():
        if isinstance(m, QuantLinear):
            k = name.split(".")[-1]
            if (name + ".weight") in ref_sd:
                wd = m.q.dequant().float()
                if wd.shape == ref_sd[name + ".weight"].shape:
                    acc(k, ref_sd[name + ".weight"], wd)
        elif isinstance(m, QuantMHA):
            base = name
            if (base + ".in_proj_weight") in ref_sd:
                acc("in_proj_weight", ref_sd[base + ".in_proj_weight"],
                    m._qkv.dequant())
            if (base + ".out_proj.weight") in ref_sd:
                acc("out_proj", ref_sd[base + ".out_proj.weight"],
                    m.out_proj.q.dequant())
    return {"w_rel_rmse": math.sqrt(tot_se / max(tot_var, 1e-30)),
            "w_cosine": tot_dot / max(math.sqrt(tot_a * tot_b), 1e-30),
            "w_rel_rmse_per": {k: math.sqrt(v[0] / max(v[1], 1e-30))
                               for k, v in per.items()}}


# ===================================================================================== #
# 6) modelo / dados                                                                     #
# ===================================================================================== #
def build_model(sz=512, down=8, d=1024, nl=16, nh=16, ckpt=None, device="cpu",
                dtype=torch.float32):
    from infer_opt import cfg_for, TX
    os.environ["HIRES_DOWN"] = str(down)
    cf = cfg_for(sz)
    net = TX(K_HIRES, cf["scales"], cf["lsum"], d=d, nl=nl, nh=nh)
    sd = None
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        st = sd["tx"] if "tx" in sd else sd
        net.load_state_dict(st)
    net = net.to(device=device)
    if dtype != torch.float32:
        net = net.to(dtype=dtype)
    net.eval()
    return cf, net, sd


def load_real_seqs(path, n=8, offset=0, lsum=None):
    import numpy as np
    if path.endswith(".npy"):
        a = np.load(path, mmap_mode="r")
        a = np.array(a[offset:offset + n], copy=True)
    else:
        t = torch.load(path, map_location="cpu")
        if isinstance(t, dict):
            t = t.get("seq", t.get("codes"))
        a = t[offset:offset + n].numpy()
    t = torch.from_numpy(np.ascontiguousarray(a)).long()
    if lsum and t.shape[1] != lsum:
        raise SystemExit("seq LSUM %d != %d" % (t.shape[1], lsum))
    return t


# ===================================================================================== #
# 7) QUALITY (CE teacher-forced)                                                        #
# ===================================================================================== #
@torch.no_grad()
def eval_ce(net, cf, seq):
    """CE media (identica a `par_ce_loss`) + CE por escala + logits por escala."""
    from par_train_fast import ParFast, FastCfg
    pf = ParFast(net, cf, FastCfg(amp="none", compile=False, attn_dropout=0.0))
    outs = pf.logits(seq)
    total = None
    per = []
    o = 0
    for lg, s in zip(outs, cf["scales"]):
        n = s * s
        ce_sum = F.cross_entropy(lg.reshape(-1, K_HIRES).float(),
                                 seq[:, o:o + n].reshape(-1), reduction="sum")
        per.append(float(ce_sum) / (seq.shape[0] * n))
        total = ce_sum if total is None else total + ce_sum
        o += n
    return {"ce": float(total) / (seq.shape[0] * cf["lsum"]),
            "ce_per_scale": per, "logits": outs}


# ===================================================================================== #
# 8) SPEED                                                                              #
# ===================================================================================== #
def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def timed_gen(net, cf, B=1, reps=3, warm=1, device="cpu"):
    from fast4 import ParGen4
    pg = ParGen4(net, cf)
    for _ in range(warm):
        codes = pg.gen(B=B, greedy=True, seed=0)
    _sync(device)
    ts = []
    for _ in range(reps):
        _sync(device)
        t0 = time.perf_counter()
        codes = pg.gen(B=B, greedy=True, seed=0)
        _sync(device)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[0], ts[len(ts) // 2], codes


@torch.no_grad()
def timed_forward(net, cf, seq, reps=2, warm=1, device="cpu"):
    from par_train_fast import ParFast, FastCfg
    pf = ParFast(net, cf, FastCfg(amp="none", compile=False))
    for _ in range(warm):
        pf.logits(seq)
    _sync(device)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        pf.logits(seq)
        _sync(device)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[0], ts[len(ts) // 2]


# ===================================================================================== #
# 9) variantes                                                                          #
# ===================================================================================== #
def all_specs():
    T = lambda **kw: QSpec(mode="ternary", **kw)
    return {
        "fp32": QSpec(mode="fp32"),
        "bf16": QSpec(mode="bf16"),
        "tern_pt": T(gran="tensor"),
        "tern_pc": T(gran="channel"),
        "tern_pg": T(gran="group", group=128),
        "tern_pc_ls": T(gran="channel", ternary_scale="ls"),
        "tern_pg_ls": T(gran="group", group=128, ternary_scale="ls"),
        "q2_pc": QSpec(mode="int2", gran="channel"),
        "q2_pc_ls": QSpec(mode="int2", gran="channel", int_scale="ls"),
        "q2_pg": QSpec(mode="int2", gran="group", group=128),
        "q2_pg_ls": QSpec(mode="int2", gran="group", group=128, int_scale="ls"),
        "q3_pc": QSpec(mode="int3", gran="channel"),
        "q3_pc_ls": QSpec(mode="int3", gran="channel", int_scale="ls"),
        "q3_pg": QSpec(mode="int3", gran="group", group=128),
        # misto (so' uma parte quantizada; a outra fica bf16)
        "tern_pc_mlp": T(gran="channel", parts="mlp"),
        "tern_pc_attn": T(gran="channel", parts="attn"),
        "q2_pc_mlp": QSpec(mode="int2", gran="channel", parts="mlp"),
        "q3_pc_mlp": QSpec(mode="int3", gran="channel", parts="mlp"),
        # mesma matematica ternaria, 3 encodings de armazenamento:
        "tern2_pc": T(gran="channel", enc="plain"),    # 2,00 bits
        "tern3_pc": T(gran="channel", enc="plain3"),   # 3,00 bits
        "tern5_pc": T(gran="channel", enc="trit5"),    # 1,60 bits
    }


def select_specs(which="all"):
    specs = all_specs()
    if which in (None, "", "all"):
        return specs
    keys = [k.strip() for k in which.split(",") if k.strip()]
    return {k: specs[k] for k in keys}


def maybe_decoder(a, cf):
    """Decoder VQ *padrao* (compativel com `VQ.dec`).

    ATENCAO: `hiresvq_512_strong.pt` NAO serve aqui — e' outra arquitetura
    (dec_ch=160, 2 resblocks; chaves `dec/inp/rin`, sem `vq`). O decoder forte do
    repo e' mais caro; esta analise quantiza SO' o transformer, entao usamos o
    decoder VQ padrao para as imagens.
    """
    from infer_opt import VQ
    cands = [a.vq] if a.vq else ["hiresvq_%d.pt" % a.sz, "hiresvq_512.pt"]
    for name in cands:
        p = name if os.path.isabs(name) else os.path.join(ROOT, "data", "ckpt", name)
        try:
            if not os.path.exists(p):
                from huggingface_hub import hf_hub_download
                p = hf_hub_download("jyrrj/ncm-checkpoints", name, repo_type="dataset",
                                    token=os.environ.get("HF_TOKEN") or None,
                                    local_dir=os.path.join(ROOT, "data", "ckpt"))
            sd = torch.load(p, map_location="cpu", weights_only=False)
            vq = VQ(cf)
            vq.load_state_dict(sd["vq"] if "vq" in sd else sd)
            print("  [gen] decoder %s" % os.path.basename(p), flush=True)
            return vq.eval()
        except Exception as e:                                    # noqa: BLE001
            print("  [gen] %s falhou (%s)" % (name, str(e)[:100]), flush=True)
    return None


# ===================================================================================== #
# 10) CLI                                                                               #
# ===================================================================================== #
def cmd_equiv(a):
    torch.manual_seed(0)
    ok = True
    print("== packing roundtrip ==", flush=True)
    for bits, enc, n in ((2, "plain", 1000), (3, "plain", 1000), (4, "plain", 999),
                         (2, "trit5", 1000)):
        hi = 3 if enc == "trit5" else 2 ** bits
        x = torch.randint(0, hi, (n,), dtype=torch.uint8)
        p = pack_codes(x, bits, enc)
        y = unpack_codes(p, bits, n, enc)
        same = bool(torch.equal(x, y))
        print("  bits=%d enc=%-5s n=%4d -> %4d B (%.3f bits/peso) roundtrip=%s"
              % (bits, enc, n, p.numel(), p.numel() * 8.0 / n, same), flush=True)
        ok &= same

    print("== quantize/dequantize (valores) ==", flush=True)
    w = torch.randn(64, 256) * 0.02
    ref = w
    for tag, spec in select_specs(
            "fp32,bf16,tern_pt,tern_pc,tern_pg,tern_pc_ls,q2_pc,q2_pg,q3_pc,q3_pg"
    ).items():
        wd = dequant_weight(quantize_weight(w, spec))
        err = (wd - ref).abs().max().item()
        rmse = ((wd - ref) ** 2).mean().sqrt().item() / w.std().item()
        print("  %-12s shape=%s max|d|=%.3e rel_rmse=%.4f"
              % (tag, tuple(wd.shape), err, rmse), flush=True)

    print("== tern2/tern3/tern5 tem os MESMOS valores? ==", flush=True)
    vals = {}
    for tag in ("tern2_pc", "tern3_pc", "tern5_pc"):
        spec = select_specs(tag)[tag]
        q = quantize_weight(w, spec)
        p = pack_codes(q["codes"], spec.pack_bits(), spec.enc)
        vals[tag] = (p.numel(), unpack_codes(p, spec.pack_bits(), w.numel(), spec.enc))
    a2, u2 = vals["tern2_pc"]
    a3, u3 = vals["tern3_pc"]
    a5, u5 = vals["tern5_pc"]
    same_vals = bool(torch.equal(u2, u3) and torch.equal(u2, u5))
    print("  bytes: 2-bit=%d  3-bit=%d  trit5=%d  | valores iguais=%s"
          % (a2, a3, a5, same_vals), flush=True)
    ok &= same_vals

    print("== QuantMHA vs nn.MultiheadAttention (fp32) ==", flush=True)
    mha = nn.MultiheadAttention(64, 4, batch_first=True)
    x = torch.randn(2, 5, 64)
    with torch.no_grad():
        ref = mha(x, x, x, need_weights=False)[0]
        qm = QuantMHA(mha, QSpec(mode="fp32"), compute_dtype=torch.float32)
        got = qm(x, x, x)[0]
    d = (ref - got).abs().max().item()
    print("  max|d| = %.3e" % d, flush=True)
    ok &= d < 1e-5

    T = 5
    mask = torch.zeros(T, T)
    mask[:3, :3] = torch.triu(torch.full((3, 3), float("-inf")), 1)
    mask[:3, 3:] = float("-inf")
    with torch.no_grad():
        ref2 = mha(x, x, x, attn_mask=mask, need_weights=False)[0]
        got2 = qm(x, x, x, attn_mask=mask)[0]
    d2 = (ref2 - got2).abs().max().item()
    print("  max|d| (mascara block-causal) = %.3e" % d2, flush=True)
    ok &= d2 < 1e-5

    print("== QuantLinear vs nn.Linear (fp32) ==", flush=True)
    lin = nn.Linear(128, 64)
    xi = torch.randn(3, 128)
    with torch.no_grad():
        r = lin(xi)
        g = QuantLinear(lin, QSpec(mode="fp32"), compute_dtype=torch.float32)(xi)
    dl = (r - g).abs().max().item()
    print("  max|d| = %.3e" % dl, flush=True)
    ok &= dl < 1e-6
    print("EQUIV_OK" if ok else "EQUIV_FAIL", flush=True)
    return ok


def _build_variant(a, spec, cache, dtype=None, device="cpu"):
    if dtype is None:
        dtype = torch.float32
    _, net, sd = build_model(a.sz, a.down, a.dw, a.nl, a.nh, a.ckpt, device="cpu",
                             dtype=dtype)
    ref_sd = sd["tx"] if sd else {}
    net = apply_quant(net, spec, cache=cache, compute_dtype=dtype, device="cpu")
    net = net.to(device)
    return net, ref_sd


def cmd_survey(a):
    specs = select_specs(a.variants)
    out = {}
    print("== survey (sem forward): bytes + erro de peso ==", flush=True)
    for tag, spec in specs.items():
        net, ref_sd = _build_variant(a, spec, cache=False)
        mb = model_bytes(net)
        st = ({} if spec.mode == "fp32" else quant_stats_ref(net, ref_sd))
        out[tag] = {"storage_bits": spec.storage_bits(), "total_MB": mb["total_MB"],
                    "packed_MB": mb["packed_MB"], "params_MB": mb["params_MB"],
                    **st}
        print("  %-12s %8.2f MB  packed %6.2f MB  %5.2f b/peso  rel_rmse %-8s cos %s"
              % (tag, mb["total_MB"], mb["packed_MB"], spec.storage_bits(),
                 ("%.4f" % st["w_rel_rmse"]) if st else "-",
                 ("%.6f" % st["w_cosine"]) if st else "-"), flush=True)
        del net
    if a.out:
        json.dump(out, open(a.out, "w"), indent=2)
        print("-> %s" % a.out, flush=True)
    print("SURVEY_DONE", flush=True)
    return out


def cmd_quality(a):
    torch.set_num_threads(a.threads or min(os.cpu_count() or 4, 8))
    from infer_opt import cfg_for
    os.environ["HIRES_DOWN"] = str(a.down)
    cf = cfg_for(a.sz)
    seq = load_real_seqs(a.seq, n=a.n, offset=a.offset, lsum=cf["lsum"])
    gpu = a.device == "cuda" and torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    print("== quality: %d seqs REAIS (%s) | LSUM=%d | device=%s =="
          % (seq.shape[0], os.path.basename(a.seq), cf["lsum"], device), flush=True)
    print("   protocolo: fp32 = tudo fp32; bf16/quant = pesos E ativacoes bf16 "
          "(deploy). Quant: dequant->bf16.", flush=True)
    specs = select_specs(a.variants)
    seq = seq.to(device)
    results = {}
    ref_fp32 = None
    ref_bf16 = None
    for tag, spec in specs.items():
        dtype = torch.float32 if (not gpu or spec.mode == "fp32") else torch.bfloat16
        t0 = time.time()
        net, ref_sd = _build_variant(a, spec, cache=True, dtype=dtype, device=device)
        st = ({} if spec.mode == "fp32" else quant_stats_ref(net, ref_sd))
        mb = model_bytes(net)
        r = eval_ce(net, cf, seq)
        lg = [x.float() for x in r["logits"]]
        if tag == "fp32":
            ref_fp32 = lg
        elif tag == "bf16":
            ref_bf16 = lg
        ref = ref_bf16 if ref_bf16 is not None else ref_fp32
        refname = "bf16" if ref_bf16 is not None else "fp32"
        dlog = agree = rms = None
        per_scale_agree = None
        if ref is not None and tag not in ("fp32", "bf16"):
            dmax = 0.0
            se = 0.0
            nval = 0
            match = 0
            ntok = 0
            per_scale_agree = []
            for a_, b_ in zip(ref, lg):
                d = a_ - b_
                dmax = max(dmax, float(d.abs().max()))
                se += float((d * d).sum())
                nval += d.numel()
                m = (a_.argmax(-1) == b_.argmax(-1))
                match += int(m.sum())
                ntok += m.numel()
                per_scale_agree.append(round(float(m.float().mean()), 4))
            dlog = dmax
            rms = math.sqrt(se / max(nval, 1))
            agree = match / max(ntok, 1)
        results[tag] = {"ce": r["ce"], "ce_per_scale": r["ce_per_scale"],
                        "storage_bits": spec.storage_bits(),
                        "compute_dtype": str(dtype).replace("torch.", ""),
                        "durable_MB": mb["durable_MB"], "packed_MB": mb["packed_MB"],
                        "scales_MB": mb["scales_MB"],
                        "spec": {"mode": spec.mode, "gran": spec.gran,
                                 "group": spec.group, "enc": spec.enc,
                                 "ternary_scale": spec.ternary_scale,
                                 "int_scale": spec.int_scale, "parts": spec.parts},
                        "secs": round(time.time() - t0, 1), **st}
        if dlog is not None:
            results[tag].update({"max_abs_dlogit_vs_" + refname: dlog,
                                 "rms_dlogit_vs_" + refname: rms,
                                 "top1_agree_vs_" + refname: agree,
                                 "top1_agree_per_scale": per_scale_agree})
        print("  %-12s CE %.5f  %6.2f b/peso  w_rmse %-7s dlogit(max/rm) %-8s/%-8s "
              "top1 %-7s %.1fs"
              % (tag, r["ce"], spec.storage_bits(),
                 ("%.4f" % st["w_rel_rmse"]) if st else "-",
                 ("%.1f" % dlog) if dlog is not None else "-",
                 ("%.3f" % rms) if rms is not None else "-",
                 ("%.4f" % agree) if agree is not None else "-",
                 time.time() - t0), flush=True)
        if per_scale_agree:
            print("      top1 por escala: %s" % per_scale_agree, flush=True)
        print("      per-scale CE: %s" % " ".join("%.3f" % x for x in r["ce_per_scale"]),
              flush=True)
        del net
        if gpu:
            torch.cuda.empty_cache()
    base_tag = "bf16" if "bf16" in results else "fp32"
    base = results[base_tag]["ce"]
    for tag in results:
        results[tag]["dce_vs_%s" % base_tag] = results[tag]["ce"] - base
        results[tag]["ppl_x_vs_%s" % base_tag] = math.exp(results[tag]["ce"] - base)
    print("  baseline = %s (CE %.5f)" % (base_tag, base), flush=True)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=2)
        print("-> %s" % a.out, flush=True)
    print("QUALITY_DONE", flush=True)
    return results


def cmd_speed(a):
    """Tempo de geracao (7 passes) e de 1 teacher-forced forward, INTERCALADO.

    Intercalar (ordem rotacionada) e' obrigatorio: a GPU e' compartilhada com o
    treino do 1M (outro processo) e a mesma variante varia 1,5-3x entre execucoes.
    """
    gpu = a.device == "cuda" and torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    torch.set_num_threads(a.threads or min(os.cpu_count() or 4, 8))
    from infer_opt import cfg_for
    os.environ["HIRES_DOWN"] = str(a.down)
    cf = cfg_for(a.sz)
    seq = load_real_seqs(a.seq, n=1, lsum=cf["lsum"]) if a.seq else None
    seq = seq.to(device) if seq is not None else None
    specs = select_specs(a.variants)
    from fast4 import ParGen4
    from par_train_fast import ParFast, FastCfg

    print("== speed: device=%s B=%d rounds=%d ==" % (device, a.batch, a.reps), flush=True)
    entries = []          # (key, net, mb, pg, pf)
    for tag, spec in specs.items():
        for cache in ([True, False] if spec.mode not in ("fp32", "bf16") else [True]):
            dtype = torch.float32 if (not gpu or spec.mode == "fp32") else torch.bfloat16
            net, _ = _build_variant(a, spec, cache=cache, dtype=dtype, device=device)
            net.eval()
            mb = model_bytes(net)
            pg = ParGen4(net, cf)
            pf = ParFast(net, cf, FastCfg(amp="none", compile=False))
            key = tag + ("/cached" if cache else "/stream")
            entries.append([key, net, mb, pg, pf, {"cache": cache}])
            print("  built %-24s mem %7.1f MB (packed %6.1f + cache %7.1f)"
                  % (key, mb["total_MB"], mb["packed_MB"], mb["cache_MB"]), flush=True)

    def run_gen(e):
        return e[3].gen(B=a.batch, greedy=True, seed=0)

    def run_fwd(e):
        return e[4].logits(seq)

    times_g = {e[0]: [] for e in entries}
    times_f = {e[0]: [] for e in entries}
    for e in entries:                       # warmup (aloca/compila nada, mas cachead)
        with torch.no_grad():
            run_gen(e)
    _sync(device)
    rounds = max(2, a.reps)
    for r in range(rounds):
        order = entries[r % len(entries):] + entries[:r % len(entries)]
        for e in order:
            with torch.no_grad():
                _sync(device); t0 = time.perf_counter(); run_gen(e); _sync(device)
                times_g[e[0]].append(time.perf_counter() - t0)
                if seq is not None and (r < 2 or len(times_g[e[0]]) <= rounds):
                    _sync(device); t0 = time.perf_counter(); run_fwd(e); _sync(device)
                    times_f[e[0]].append(time.perf_counter() - t0)
    res = {}
    for e in entries:
        key, mb, meta = e[0], e[2], e[5]
        g = sorted(times_g[key]); f = sorted(times_f[key]) if times_f[key] else None
        res[key] = {"gen_min_ms": g[0] * 1e3, "gen_med_ms": g[len(g) // 2] * 1e3,
                    "total_MB": mb["total_MB"], "durable_MB": mb["durable_MB"],
                    "packed_MB": mb["packed_MB"], "cache_MB": mb["cache_MB"], **meta}
        if f:
            res[key].update({"fwd_min_ms": f[0] * 1e3, "fwd_med_ms": f[len(f) // 2] * 1e3})
        print("  %-24s gen %5.1f ms (med %5.1f) | fwd %5.1f ms | mem %7.1f MB"
              % (key, res[key]["gen_min_ms"], res[key]["gen_med_ms"],
                 res[key].get("fwd_min_ms", float("nan")), res[key]["total_MB"]),
              flush=True)
    base = res.get("bf16/cached", res.get("fp32/cached"))
    if base:
        for k in res:
            res[k]["gen_speedup_vs_bf16"] = base["gen_min_ms"] / res[k]["gen_min_ms"]
            if "fwd_min_ms" in res[k] and "fwd_min_ms" in base:
                res[k]["fwd_speedup_vs_bf16"] = base["fwd_min_ms"] / res[k]["fwd_min_ms"]
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
        print("-> %s" % a.out, flush=True)
    print("SPEED_DONE", flush=True)
    return res


@torch.no_grad()
def cmd_gen(a):
    """Amostras greedy por variante: match de codigos (global + por escala) e,
    se `--decode`, PSNR da imagem decodificada vs a do baseline + PNG."""
    from fast4 import ParGen4
    from infer_opt import cfg_for
    os.environ["HIRES_DOWN"] = str(a.down)
    cf = cfg_for(a.sz)
    os.makedirs(a.out, exist_ok=True)
    specs = select_specs(a.variants)
    device = "cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
    vq = maybe_decoder(a, cf) if a.decode else None
    if vq is not None and device == "cuda":
        vq = vq.to(device)
    g = cf["g"]
    codes_ref = None
    ref_tag = None
    img_ref = None
    out = {}
    for tag, spec in specs.items():
        dtype = torch.float32 if (device == "cpu" or spec.mode == "fp32") else torch.bfloat16
        net, _ = _build_variant(a, spec, cache=True, dtype=dtype, device=device)
        pg = ParGen4(net, cf)
        codes = pg.gen(B=a.batch, greedy=True, seed=a.seed)
        rec = {"spec": {"mode": spec.mode, "gran": spec.gran, "enc": spec.enc,
                        "ternary_scale": spec.ternary_scale, "int_scale": spec.int_scale}}
        if codes_ref is None:
            codes_ref, ref_tag = codes, tag
            rec["code_match_vs_" + ref_tag] = 1.0
        else:
            rec["code_match_vs_" + ref_tag] = float((codes == codes_ref).float().mean())
            per = []
            o = 0
            for s in cf["scales"]:
                n = s * s
                per.append(round(float((codes[:, o:o + n] == codes_ref[:, o:o + n])
                                       .float().mean()), 4))
                o += n
            rec["code_match_per_scale"] = per
        out[tag] = rec
        print("  %-12s match vs %-6s = %s %s"
              % (tag, ref_tag, ("%.6f" % rec["code_match_vs_" + ref_tag]),
                 ("per-scale " + str(rec.get("code_match_per_scale", [])))
                 if "code_match_per_scale" in rec else ""), flush=True)
        if vq is not None:
            idx = codes[:, -g * g:].reshape(a.batch, g, g)
            img = vq.decode(idx).clamp(0, 1)
            if img_ref is None:
                img_ref = img.float()
                rec["img_psnr_vs_ref_db"] = float("inf")
            else:
                m = float(F.mse_loss(img.float(), img_ref))
                rec["img_psnr_vs_ref_db"] = (10 * math.log10(1.0 / m)) if m > 1e-12 else 999
            rec["img_std"] = float(img.float().std())
            print("      img std %.4f  psnr vs %s %.2f dB"
                  % (rec["img_std"], ref_tag, rec.get("img_psnr_vs_ref_db", 0)), flush=True)
            if a.save_png:
                try:
                    from PIL import Image
                    arr = (img[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype("uint8")
                    p = os.path.join(a.out, "gen_%s.png" % tag.replace("/", "_"))
                    Image.fromarray(arr).save(p)
                    rec["png"] = p
                except Exception as e:                            # noqa: BLE001
                    print("    png err %s" % str(e)[:80], flush=True)
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(a.out, "gen.json"), "w"), indent=2)
    print("GEN_DONE", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("equiv")
    p.add_argument("--threads", type=int, default=0)
    for name in ("quality", "speed", "gen", "survey"):
        p = sub.add_parser(name)
        p.add_argument("--sz", type=int, default=512)
        p.add_argument("--down", type=int, default=8)
        p.add_argument("--dw", type=int, default=1024)
        p.add_argument("--nl", type=int, default=16)
        p.add_argument("--nh", type=int, default=16)
        p.add_argument("--ckpt", default=os.path.join(ROOT, "data", "ckpt",
                                                      "hirespar_512.pt"))
        p.add_argument("--seq", default=os.path.join(ROOT, "data", "real", "shards",
                                                     "part_00000.u8.npy"))
        p.add_argument("--n", type=int, default=8)
        p.add_argument("--offset", type=int, default=0)
        p.add_argument("--variants", default="all")
        p.add_argument("--out", default=None)
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        p.add_argument("--batch", type=int, default=1)
        p.add_argument("--reps", type=int, default=3)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--decode", action="store_true")
        p.add_argument("--save-png", action="store_true")
        p.add_argument("--vq", default=None)
    a = ap.parse_args(argv)
    if getattr(a, "ckpt", None) and not os.path.exists(a.ckpt):
        alt = os.path.join(_OPT, os.path.basename(a.ckpt))
        if os.path.exists(alt):
            a.ckpt = alt
    if getattr(a, "seq", None) and not os.path.exists(a.seq):
        alt = os.path.join(ROOT, "seq_1m.npy")
        if os.path.exists(alt):
            a.seq = alt
    if getattr(a, "out", None) is None and a.cmd in ("quality", "speed", "survey"):
        a.out = os.path.join(HERE, "wquant_%s.json" % a.cmd)
    {"equiv": cmd_equiv, "quality": cmd_quality, "speed": cmd_speed,
     "gen": cmd_gen, "survey": cmd_survey}[a.cmd](a)


if __name__ == "__main__":
    main()
