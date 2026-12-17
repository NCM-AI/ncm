"""Kaggle CPU (sem GPU): perfil e otimizacao da INFERENCIA 512 do NCM pequeno.

Modelo: `ckpt/small512.pt` (d=512, nl=6, nh=8, tc_nl=6, 22,0 M + 6,6 M params)
do HF `jyrrj/ncm-codes-land-pure`, cross-attn nos 16 tokens do CLIP, 7 escalas
(1..64), decoder VQ `vq/hiresvq_512_perc.pt` (ch=160, nres=2).

Arquivo AUTOCONTIDO de proposito: num kernel CPU do Kaggle so' o proprio codigo
do kernel esta' garantido (o dataset `ncm-code` pode nao ter `opt/`). As classes
TX/TextCond/Dec/encode_prefix_xattn sao copias fieis de `exp/exp6_sample.py`
(mesmos state_dicts, mesma matematica) e o `gen_cfg` e' copia de
`exp/sample_cfg2.py`.

O que ele mede (N repeticoes, media +- desvio):
  * CLIP text encoder (prompt novo a cada rep)
  * cada uma das 7 escalas do transformer (0..6)
  * total da geracao (com CFG = 2 lotes, e sem CFG = 1 lote)
  * decode VQ (fp32 eager) + variantes
  * threads 2 vs 4
  * laminas: top-ops do torch.profiler

Uso (no kernel): python run.py            # matriz completa
                  KG_MODE=base python run.py   # so' baseline
                  KG_MODE=check python run.py  # sanidade local (1 rep, sem numeros)
"""
import json
import math
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HF_TOKEN = os.environ.get("HF_TOKEN")
PURE = "jyrrj/ncm-codes-land-pure"
MODE = os.environ.get("KG_MODE", "all")   # all | base | probe | check | final
# NB: o kernel do Kaggle nao recebe env — para rodar outro modo, troque o default acima
# ("final" = rodada curta: baseline + A/B do decoder; "base" = so baseline).
REPS = int(os.environ.get("KG_REPS", "5"))
OUT_DIR = os.environ.get("KG_OUT", "/kaggle/working")

K = 256
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = sum(s * s for s in SCALES)          # 5461
NT = 16
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s

PROMPTS = ["a beach with palm trees and blue ocean at sunset",
           "snowy mountains under a blue sky",
           "a forest lake at sunset",
           "a desert canyon with red rocks",
           "green hills and a river",
           "a rocky coast with turquoise water"]


# ============================================================================ #
# 1) modelos (copias fieis de exp/exp6_sample.py + _opt/infer_opt.py::TX)        #
# ============================================================================ #
def _ln(norm, x, bf16):
    if bf16:
        return norm(x)
    return norm(x.float()).to(x.dtype)


def _sdpa(q, k, v, P):
    """atencao prefix-LM: [0,P) causal, [P,L) ve tudo (sem mascara materializada)."""
    L = q.shape[2]
    if P <= 0:
        return F.scaled_dot_product_attention(q, k, v)
    if P >= L:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y_pre = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P],
                                           is_causal=True)
    y_q = F.scaled_dot_product_attention(q[:, :, P:], k, v)
    return torch.cat([y_pre, y_q], dim=2)


class TX(nn.Module):
    def __init__(self, k, scales, lsum, d=512, nl=6, nh=8):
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


class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)

    def forward(self, x, kv):
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]


class TextCond(nn.Module):
    def __init__(self, d=512, nh=8, nl=6, nt=NT):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])

    def kv(self, tok):
        return self.proj(tok.float()) + self.pos[None]


def encode_prefix_xattn(net, x, P, kv, xa):
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = xa[i](x, kv)
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
        x = x + h
    return x


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class Dec(nn.Module):
    def __init__(self, ch=160, nres=2):
        super().__init__()
        self.inp = nn.Conv2d(64, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(3):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


def load_all(device="cpu"):
    from huggingface_hub import hf_hub_download
    sd = torch.load(hf_hub_download(PURE, "ckpt/small512.pt", repo_type="dataset",
                                    token=HF_TOKEN), map_location="cpu", weights_only=False)
    d, nl, nh = int(sd.get("d", 1024)), int(sd.get("nl", 16)), int(sd.get("nh", 16))
    tcnl = int(sd.get("tc_nl", 16))
    net = TX(K, SCALES, LSUM, d=d, nl=nl, nh=nh)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(device).eval()
    tc = TextCond(d=d, nh=nh, nl=tcnl).to(device)
    tc.load_state_dict(sd["textcond"])
    tc.eval()
    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset",
                                    token=HF_TOKEN), map_location="cpu",
                    weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(device)
    cb.load_state_dict({"weight": vq["codebook.weight"]})
    sdd = torch.load(hf_hub_download(PURE, "vq/hiresvq_512_perc.pt", repo_type="dataset",
                                    token=HF_TOKEN), map_location="cpu", weights_only=False)
    dec = Dec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(device).eval()
    dec.load_state_dict(sdd["dec"])
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    meta = {"d": d, "nl": nl, "nh": nh, "tc_nl": tcnl, "step": sd.get("step"),
            "net_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
            "tc_M": round(sum(p.numel() for p in tc.parameters()) / 1e6, 2),
            "dec_M": round(sum(p.numel() for p in dec.parameters()) / 1e6, 2),
            "dec_ch": sdd.get("dec_ch", 160), "dec_nres": sdd.get("dec_nres", 2)}
    return net, tc, cb, dec, clip, cp, meta


# ============================================================================ #
# 2) geracao BASELINE (copia de exp/sample_cfg2.py::gen_cfg)                   #
# ============================================================================ #
def _pick(lg, topk, gen, softmax_k=False):
    if topk and topk < lg.shape[-1]:
        v, idx = torch.topk(lg, topk, dim=-1)
        v = v.float()
        p = torch.softmax(v if softmax_k else v.float(), -1)
        return idx.gather(-1, torch.multinomial(p, 1, generator=gen))
    return torch.multinomial(torch.softmax(lg.float(), -1), 1, generator=gen)


# --------------------------------------------------------------------------- #
# sondas de runtime (o que o CPU do Kaggle realmente acelera)                  #
# --------------------------------------------------------------------------- #
def probes(net, tc, tok, threads_max=4):
    """threads, backend do SDPA, matmul precision, bf16/fp16 (reps baixo: sao razoes)."""
    from torch.profiler import profile, ProfilerActivity
    out = {}
    kv = tc.kv(torch.cat([tok, torch.zeros_like(tok)], 0))
    x = torch.randn(2, 5462, 512, generator=torch.Generator().manual_seed(0)) * 0.1
    R = 2

    def t(fn, reps=R):
        with torch.no_grad():
            fn()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
        return {k: v for k, v in stats(ts).items()}

    def enc():
        return encode_prefix_xattn(net, x, 1366, kv, tc.xa)

    for nt in (1, 2, threads_max):
        torch.set_num_threads(nt)
        out["scale6_t%d" % nt] = t(enc)
    torch.set_num_threads(threads_max)

    # quais kernels de atencao o eager usa?
    try:
        with torch.no_grad():
            enc()
            with profile(activities=[ProfilerActivity.CPU]) as pr:
                enc()
        counts = {}
        for e in pr.key_averages():
            if any(s in e.key for s in ("scaled_dot_product", "bmm", "softmax", "addmm")):
                counts[e.key] = {"calls": e.count, "self_ms": e.self_cpu_time_total / 1000.0}
        out["attn_kernels"] = counts
    except Exception as e:
        out["attn_kernels"] = {"error": str(e)[:200]}

    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        for nm, be in (("flash", SDPBackend.FLASH_ATTENTION),
                       ("math", SDPBackend.MATH)):
            try:
                with sdpa_kernel([be]):
                    out["sdpa_" + nm] = t(enc)
            except Exception as e:
                out["sdpa_" + nm] = {"error": "%s: %s" % (type(e).__name__, str(e)[:120])}
    except Exception as e:
        out["sdpa_error"] = str(e)[:200]

    for prec in ("high", "highest"):
        torch.set_float32_matmul_precision(prec)
        out["matmul_" + prec] = t(enc)
    torch.set_float32_matmul_precision("highest")

    # bf16/fp16 no transformer (AMX/AVX512-BF16 => ganho; AVX2 => desastre)
    for nm, dt in (("bf16", torch.bfloat16),):
        try:
            xb, kvb = x.to(dt), kv.to(dt)
            net.to(dt)
            tc.to(dt)
            out["scale6_" + nm] = t(lambda: encode_prefix_xattn(net, xb, 1366, kvb, tc.xa),
                                    reps=1)
        except Exception as e:
            out["scale6_" + nm] = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
        finally:
            net.to(torch.float32)
            tc.to(torch.float32)
    return out


def gen_cfg_baseline(net, tc, tok, temp=0.7, topk=16, scale=1.0, seed=1, device="cpu",
                     per_scale=None, codes_in=None):
    """CFG: cond vs null(zeros). `codes_in` != None => teacher forcing (logits)."""
    B = tok.shape[0]
    kv = tc.kv(torch.cat([tok, torch.zeros_like(tok)], 0))
    g = torch.Generator(device=device).manual_seed(seed)
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(2 * B, 1, -1)
    t0 = time.perf_counter()
    h = encode_prefix_xattn(net, cls, 1, kv, tc.xa)
    lg = net.head(net.ln(h))[:, 0]
    c, u = lg[:B], lg[B:]
    lg = (u + scale * (c - u)) / temp
    if codes_in is not None:
        outs = [lg]
        codes = [codes_in[:, :1]]
    else:
        outs, codes = None, [_pick(lg, topk, g).reshape(B, 1)]
    if per_scale:
        per_scale(0, time.perf_counter() - t0)
    prefix = cls
    for si in range(1, len(SCALES)):
        t0 = time.perf_counter()
        off, Ls = OFFS[si], SCALES[si] ** 2
        po, prev = OFFS[si - 1], SCALES[si - 1]
        ce = (net.tok(codes[-1]) + net.lev(net.lev_table[po:off])[None]
              + net.pos(net.pos_ids[po + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce.repeat(2, 1, 1)], 1)
        up = F.interpolate(codes[-1].reshape(B, prev, prev).float()[:, None],
                           size=(SCALES[si], SCALES[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None]).repeat(2, 1, 1)
        P = prefix.shape[1]
        h = encode_prefix_xattn(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        lg = net.head(net.ln(h))[:, P:].reshape(2 * B * Ls, K)
        c, u = lg[:B * Ls], lg[B * Ls:]
        lg = (u + scale * (c - u)) / temp
        if outs is not None:
            outs.append(lg)
            codes.append(codes_in[:, off:off + Ls])
        else:
            codes.append(_pick(lg, topk, g).reshape(B, Ls))
        if per_scale:
            per_scale(si, time.perf_counter() - t0)
    return outs if outs is not None else torch.cat(codes, 1)


def gen_plain(net, tc, tok, temp=0.7, topk=16, seed=1, device="cpu", per_scale=None):
    """1 passe (sem CFG) -- a matematica do CFG com scale == 1."""
    B = tok.shape[0]
    kv = tc.kv(tok)
    g = torch.Generator(device=device).manual_seed(seed)
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    t0 = time.perf_counter()
    h = encode_prefix_xattn(net, cls, 1, kv, tc.xa)
    lg = net.head(net.ln(h))[:, 0] / temp
    codes = [_pick(lg, topk, g).reshape(B, 1)]
    if per_scale:
        per_scale(0, time.perf_counter() - t0)
    prefix = cls
    for si in range(1, len(SCALES)):
        t0 = time.perf_counter()
        off, Ls = OFFS[si], SCALES[si] ** 2
        po, prev = OFFS[si - 1], SCALES[si - 1]
        ce = (net.tok(codes[-1]) + net.lev(net.lev_table[po:off])[None]
              + net.pos(net.pos_ids[po + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce], 1)
        up = F.interpolate(codes[-1].reshape(B, prev, prev).float()[:, None],
                           size=(SCALES[si], SCALES[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        h = encode_prefix_xattn(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        lg = net.head(net.ln(h))[:, P:].reshape(B * Ls, K) / temp
        codes.append(_pick(lg, topk, g).reshape(B, Ls))
        if per_scale:
            per_scale(si, time.perf_counter() - t0)
    return torch.cat(codes, 1)


# ============================================================================ #
# 3) decoder baseline + fusao sub-pixel (exata)                               #
# ============================================================================ #
def decode_ref(cb, dec, codes):
    z = cb(codes[:, -4096:]).reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
    return dec(z.float()).clamp(0, 1)


def upconv_to_subpixel(W):
    """W (O,C,3,3) aplicado APOS Upsample(nearest,2) -> M (4O,C,3,3) + PixelShuffle."""
    O, C, _, _ = W.shape
    M = torch.zeros(O * 4, C, 3, 3, dtype=W.dtype, device=W.device)
    for a in range(2):
        for b in range(2):
            idx = a * 2 + b
            for p in range(3):
                di = (a + p - 1) // 2 + 1
                for q in range(3):
                    dj = (b + q - 1) // 2 + 1
                    M[idx::4, :, di, dj] += W[:, :, p, q]
    return M


@torch.no_grad()
def fuse_ups(seq):
    mods = list(seq)
    new, nf, i = [], 0, 0
    while i < len(mods):
        m = mods[i]
        if (isinstance(m, nn.Upsample) and i + 1 < len(mods)
                and isinstance(mods[i + 1], nn.Conv2d)):
            c = mods[i + 1]
            ok = (tuple(c.kernel_size) == (3, 3) and tuple(c.stride) == (1, 1)
                  and tuple(c.padding) == (1, 1) and c.groups == 1
                  and m.scale_factor == 2 and m.mode == "nearest")
            if ok:
                M = upconv_to_subpixel(c.weight.detach())
                nc = nn.Conv2d(c.in_channels, 4 * c.out_channels, 3, 1, 1,
                               bias=c.bias is not None)
                nc.weight.data.copy_(M)
                if c.bias is not None:
                    nc.bias.data.copy_(c.bias.detach().repeat_interleave(4))
                new += [nc, nn.PixelShuffle(2)]
                nf += 1
                i += 2
                continue
        new.append(m)
        i += 1
    return nn.Sequential(*new), nf


# ============================================================================ #
# 4) FAST: gerador com micro-otimizacoes exatas + decoder opcional             #
# ============================================================================ #
class _EncWrap(nn.Module):
    """`encode_prefix_xattn` como modulo com P fixo (torch.compile / trace)."""

    def __init__(self, net, xa, P):
        super().__init__()
        self.net = net
        self.xa = xa
        self.P = int(P)

    def forward(self, x, kv):
        return encode_prefix_xattn(self.net, x, self.P, kv, self.xa)


class FastGen:
    """Mesma matematica; corta overhead por escala.

    head_queries : LN+head so' nas queries (baseline aplica em todos os tokens)
    int_upsample : upsample nearest de inteiros por reshape/expand (exato)
    cache_lev    : lev+pos pre-computados por escala
    topk_softmax : softmax so' nas k entradas do top-k (distribuicao identica)
    compile      : torch.compile do encoder, 1 grafo por (shape, P)  [Inductor]
    trace        : torch.jit.trace do encoder por (shape, P)
    """

    def __init__(self, net, tc, head_queries=True, int_upsample=True, cache_lev=True,
                 topk_softmax=True, trace=False, compile=False, device="cpu"):
        self.net, self.tc, self.device = net, tc, device
        self.head_queries, self.int_upsample = head_queries, int_upsample
        self.cache_lev, self.topk_softmax = cache_lev, topk_softmax
        self.trace, self.compile = trace, compile
        self._pe = None
        self._tr = {}
        for p in self.net.parameters():
            p.requires_grad_(False)

    def _prep(self):
        if self._pe is not None:
            return
        net = self.net
        cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1)
        pre, q = {}, {}
        for si in range(1, len(SCALES)):
            off, Ls, po = OFFS[si], SCALES[si] ** 2, OFFS[si - 1]
            pre[si] = net.lev(net.lev_table[po:off]) + net.pos(net.pos_ids[po + 1:off + 1])
            q[si] = (net.lev(net.lev_table[off:off + Ls])
                     + net.pos(net.pos_ids[off + 1:off + 1 + Ls]))
        self._pe = (cls, pre, q)

    def _enc(self, x, P, kv):
        if not (self.trace or self.compile):
            return encode_prefix_xattn(self.net, x, P, kv, self.tc.xa)
        key = ("c" if self.compile else "t", tuple(x.shape), int(P))
        m = self._tr.get(key)
        if m is None:
            w = _EncWrap(self.net, self.tc.xa, P).eval()
            m = (torch.compile(w, dynamic=False) if self.compile
                 else torch.jit.trace(w, (x.detach(), kv.detach()), check_trace=False))
            self._tr[key] = m
        return m(x, kv)

    def _pick(self, lg, topk, g):
        return _pick(lg, topk, g, softmax_k=self.topk_softmax)

    @torch.no_grad()
    def generate(self, tok, temp=0.7, topk=16, scale=1.0, seed=1, use_cfg=True,
                 kv=None, per_scale=None, codes_in=None):
        net = self.net
        B = tok.shape[0]
        if kv is None:
            kv = self.tc.kv(torch.cat([tok, torch.zeros_like(tok)], 0) if use_cfg
                            else tok)
        two = use_cfg
        nb = 2 if two else 1
        self._prep()
        cls1, pe_pre, pe_q = self._pe
        cls = cls1.expand(nb * B, 1, -1)
        g = torch.Generator(device=self.device).manual_seed(seed)
        t0 = time.perf_counter()
        h = self._enc(cls, 1, kv)
        lg = net.head(net.ln(h))[:, 0]
        if two:
            c, u = lg[:B], lg[B:]
            lg = (u + scale * (c - u)) / temp
        else:
            lg = lg / temp
        outs = [lg] if codes_in is not None else None
        codes = ([codes_in[:, :1]] if codes_in is not None
                 else [self._pick(lg.contiguous(), topk, g).reshape(B, 1)])
        if per_scale:
            per_scale(0, time.perf_counter() - t0)
        prefix = cls
        for si in range(1, len(SCALES)):
            t0 = time.perf_counter()
            off, Ls, prev = OFFS[si], SCALES[si] ** 2, SCALES[si - 1]
            po = OFFS[si - 1]
            ce = net.tok(codes[-1]) + pe_pre[si]
            prefix = torch.cat([prefix, ce.repeat(nb, 1, 1)], 1)
            if self.int_upsample:
                f = SCALES[si] // prev
                up = (codes[-1].reshape(B, prev, 1, prev, 1)
                      .expand(B, prev, f, prev, f).reshape(B, Ls))
            else:
                up = F.interpolate(codes[-1].reshape(B, prev, prev).float()[:, None],
                                   size=(SCALES[si], SCALES[si]),
                                   mode="nearest")[:, 0].reshape(B, -1).long()
            q = (net.tok(up) + pe_q[si]).repeat(nb, 1, 1)
            P = prefix.shape[1]
            h = self._enc(torch.cat([prefix, q], 1), P, kv)
            if self.head_queries:
                lg = net.head(net.ln(h[:, P:])).reshape(nb * B * Ls, K)
            else:
                lg = net.head(net.ln(h))[:, P:].reshape(nb * B * Ls, K)
            if two:
                c, u = lg[:B * Ls], lg[B * Ls:]
                lg = (u + scale * (c - u)) / temp
            else:
                lg = lg / temp
            if outs is not None:
                outs.append(lg)
                codes.append(codes_in[:, off:off + Ls])
            else:
                codes.append(self._pick(lg.contiguous(), topk, g).reshape(B, Ls))
            if per_scale:
                per_scale(si, time.perf_counter() - t0)
        return outs if outs is not None else torch.cat(codes, 1)


class _DecWrap(nn.Module):
    """decoder + clamp como modulo (torch.jit.trace precisa dos params registrados)."""

    def __init__(self, dec, clamp=True):
        super().__init__()
        self.dec = dec
        self.clamp = clamp

    def forward(self, z):
        o = self.dec(z)
        return o.clamp(0, 1) if self.clamp else o


class FastDec:
    """Decoder com fusao sub-pixel (exata) e opcionais channels_last/trace/dtype."""

    def __init__(self, cb, dec, subpixel=True, channels_last=False, trace=False,
                 amp="none", clamp=True, device="cpu"):
        import copy
        self.cb = cb
        self.dec = copy.deepcopy(dec).eval()
        self.subpixel, self.cl, self.trace, self.amp = subpixel, channels_last, trace, amp
        self.dtype = {"none": torch.float32, "bf16": torch.bfloat16,
                      "fp16": torch.float16}[amp]
        self.clamp = clamp
        self.nfused = 0
        if subpixel:
            self.dec.ups, self.nfused = fuse_ups(self.dec.ups)
        if self.dtype != torch.float32:
            self.dec.to(self.dtype)
        if channels_last:
            self.dec = self.dec.to(memory_format=torch.channels_last)
        for p in self.dec.parameters():
            p.requires_grad_(False)
        self._fn = self._make()
        self._tr = None
        if trace:
            z = torch.zeros(1, 64, 64, 64)
            if channels_last:
                z = z.contiguous(memory_format=torch.channels_last)
            with torch.no_grad():
                self._tr = torch.jit.trace(_DecWrap(self.dec, clamp), z, check_trace=False)

    def _make(self):
        dec, cl, dt, clamp = self.dec, self.cl, self.dtype, self.clamp

        def fn(z):
            o = dec(z if dt == torch.float32 else z.to(dt))
            return o.clamp(0, 1) if clamp else o
        return fn

    @torch.no_grad()
    def __call__(self, codes):
        z = self.cb(codes[:, -4096:]).reshape(codes.shape[0], 64, 64, 64).permute(0, 3, 1, 2)
        if self.cl:
            z = z.contiguous(memory_format=torch.channels_last)
        o = self._tr(z) if self._tr is not None else self._fn(z)
        return o.float() if o.dtype != torch.float32 else o


# ============================================================================ #
# 5) metrica                                                                   #
# ============================================================================ #
def specs():
    d = {"python": platform.python_version(), "torch": torch.__version__,
         "cpu": platform.processor() or platform.machine(),
         "nproc": os.cpu_count(), "torch_threads_default": torch.get_num_threads(),
         "mkldnn": torch.backends.mkldnn.is_available(),
         "matmul_precision": torch.get_float32_matmul_precision()}
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemTotal"):
                    d["ram_gb"] = round(int(ln.split()[1]) / 1048576, 1)
                    break
    except Exception:
        pass
    try:
        d["cpu_model"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                          if l.startswith("model name")][0]
    except Exception:
        pass
    try:
        d["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:
        pass
    try:
        d["flags"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                      if l.startswith("flags")][0][:400]
    except Exception:
        pass
    return d


def ms(x):
    return x * 1e3


def stats(v):
    return {"n": len(v), "mean": statistics.fmean(v), "std": statistics.pstdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v)}


class Timers:
    """coleta por escala; cada rep produz um dict."""

    def __init__(self):
        self.reps = []

    def start(self):
        self.cur = {}

    def cb(self, si, dt):
        self.cur[si] = dt

    def end(self, total, dec=None, text=None):
        r = dict(self.cur)
        r["total_gen"] = total
        if dec is not None:
            r["decode"] = dec
        if text is not None:
            r["text"] = text
        self.reps.append(r)

    def summary(self):
        keys = sorted({k for r in self.reps for k in r}, key=lambda k: (isinstance(k, str), k))
        out = {}
        for k in keys:
            v = [r[k] for r in self.reps if k in r]
            out[str(k)] = stats(v)
        return out


def gen_cfg_as_plain(net, tc, tok, temp=0.7, topk=16, seed=1, device="cpu",
                     per_scale=None):
    """`gen_cfg_baseline` com a assinatura estilo `gen_plain` (p/ o harness)."""
    return gen_cfg_baseline(net, tc, tok, temp, topk, 1.0, seed=seed, device=device,
                            per_scale=per_scale)


def run_variant(name, net, tc, cb, dec, clip, cp, reps, device="cpu", gen=None,
                use_cfg=True, dec_kw=None, text_encoder=True):
    """mede: text encoder, gen (7 escalas), decode. Reps independentes.

    `gen` = FastGen (usa .generate) ou funcao estilo `gen_plain`.
    """
    plain_style = not isinstance(gen, FastGen)
    codebook_dec = FastDec(cb, dec, **(dec_kw or {})) if dec_kw is not None else None
    tm = Timers()
    for i in range(reps):
        prompt = PROMPTS[i % len(PROMPTS)]
        tt_in = cp(text=[prompt], return_tensors="pt", padding="max_length",
                   truncation=True, max_length=NT)
        t0 = time.perf_counter()
        tok = clip.text_model(**tt_in).last_hidden_state
        t_text = time.perf_counter() - t0
        tm.start()
        t0 = time.perf_counter()
        if plain_style:
            codes = gen(net, tc, tok, 0.7, 16, seed=1000 + i, device=device,
                        per_scale=tm.cb)
        else:
            codes = gen.generate(tok, 0.7, 16, 1.0, seed=1000 + i, use_cfg=use_cfg,
                                 per_scale=tm.cb)
        t_gen = time.perf_counter() - t0
        t0 = time.perf_counter()
        if codebook_dec is not None:
            img = codebook_dec(codes)
        else:
            img = decode_ref(cb, dec, codes)
        t_dec = time.perf_counter() - t0
        tm.end(t_gen, t_dec, t_text if text_encoder else None)
    return {"name": name, "rows": tm.summary(), "img_shape": list(img.shape)}


def main():
    print("KAGGLE_CPU_BENCH start", flush=True)
    sp = specs()
    print("SPECS", json.dumps(sp), flush=True)
    t0 = time.perf_counter()
    net, tc, cb, dec, clip, cp, meta = load_all()
    load_s = time.perf_counter() - t0
    print("META", json.dumps(meta), "load %.1fs" % load_s, flush=True)

    res = {"specs": sp, "meta": meta, "load_s": load_s, "mode": MODE,
           "variants": [], "parity": {}, "prof": {}}

    # ---------- paridade (teacher forcing) ---------- #
    tok = clip.text_model(**cp(text=[PROMPTS[0]], return_tensors="pt", padding="max_length",
                               truncation=True, max_length=NT)).last_hidden_state
    if os.environ.get("KG_SKIP_PARITY"):
        print("PARITY skipped", flush=True)
    else:
        with torch.no_grad():
            codes_b = gen_cfg_baseline(net, tc, tok, 0.7, 16, 1.0, seed=7)
            lg_b = gen_cfg_baseline(net, tc, tok, 0.7, 16, 1.0, seed=7, codes_in=codes_b)
            fg = FastGen(net, tc)
            lg_f = fg.generate(tok, 0.7, 16, 1.0, seed=7, codes_in=codes_b)
        par = {"n_scale": len(lg_b), "max_abs_d": [], "argmax_match": []}
        for si, (a, b) in enumerate(zip(lg_b, lg_f)):
            par["max_abs_d"].append(float((a - b).abs().max()))
            par["argmax_match"].append(float((a.argmax(-1) == b.argmax(-1)).float().mean()))
        par["code_match_seeded"] = float((gen_cfg_baseline(net, tc, tok, 0.7, 16, 1.0, seed=9)
                                          == fg.generate(tok, 0.7, 16, 1.0, seed=9)).float().mean())
        par["code_match_1x"] = float((gen_plain(net, tc, tok, 0.7, 16, seed=9)
                                      == fg.generate(tok, 0.7, 16, 1.0, seed=9, use_cfg=False)).float().mean())
        res["parity"] = par
        print("PARITY", json.dumps(par), flush=True)

        # ---------- decoder paridade ---------- #
        with torch.no_grad():
            img_ref = decode_ref(cb, dec, codes_b)
            for nm, kw in (("subpixel", {"subpixel": True}),
                           ("subpixel+cl", {"subpixel": True, "channels_last": True}),
                           ("trace", {"subpixel": True, "trace": True})):
                try:
                    fd = FastDec(cb, dec, **kw)
                    img = fd(codes_b)
                    mse = float(F.mse_loss(img, img_ref))
                    res["parity"]["dec_" + nm] = {
                        "psnr_db": (float("inf") if mse <= 1e-14
                                    else 10 * math.log10(1.0 / mse)),
                        "max_abs_d": float((img - img_ref).abs().max())}
                except Exception as e:
                    res["parity"]["dec_" + nm] = {
                        "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
        print("DEC_PARITY", json.dumps(res["parity"]), flush=True)

    if MODE == "check":
        print("CHECK_OK", flush=True)
        return

    # ---------- modo "final": A/B do decoder + melhor config exato ---------- #
    if MODE == "final":
        plan = [("base_cfg_t2", 2, gen_cfg_as_plain, True, None),
                ("fast_t2", 2, None, True, {"subpixel": False}),
                ("fast_t4", 4, None, True, {"subpixel": False}),
                ("fast_t4_subpix", 4, None, True, {"subpixel": True})]
        for name, nt, fn, use_cfg, dk in plan:
            torch.set_num_threads(nt)
            fgv = FastGen(net, tc) if fn is None else fn
            r = run_variant(name, net, tc, cb, dec, clip, cp, max(2, REPS),
                            gen=fgv, use_cfg=use_cfg, dec_kw=dk)
            r["threads"] = nt
            r["cfg"] = use_cfg
            r["opts"] = {"dec": dk}
            res["variants"].append(r)
            print("VARIANT %-18s gen %6.2f +- %.2f s | decode %6.2f +- %.2f s"
                  % (name, r["rows"]["total_gen"]["mean"], r["rows"]["total_gen"]["std"],
                     r["rows"]["decode"]["mean"], r["rows"]["decode"]["std"]), flush=True)
        emit(res)
        return

    # ---------- sondas de runtime (threads / sdpa / precision / bf16) ---------- #
    if MODE in ("all", "probe"):
        try:
            res["probes"] = probes(net, tc, tok)
            print("PROBES", json.dumps(res["probes"], default=float), flush=True)
        except Exception as e:
            res["probes"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:300])}
            print("PROBES FAILED", res["probes"]["error"], flush=True)
        if MODE == "probe":
            emit(res)
            return

    # ---------- matriz baseline: threads 2/4 x CFG on/off ---------- #
    n = max(2, REPS)
    only = [x for x in os.environ.get("KG_ONLY", "").split(",") if x]
    matrix = []
    for nt in (2, 4):
        matrix.append((f"base_cfg_t{nt}", nt, True, False))
        matrix.append((f"base_1x_t{nt}", nt, False, True))
    for name, nt, use_cfg, plain in matrix:
        if only and name not in only:
            continue
        torch.set_num_threads(nt)
        t = time.perf_counter()
        try:
            r = run_variant(name, net, tc, cb, dec, clip, cp, n,
                            use_cfg=use_cfg,
                            gen=(gen_plain if plain else gen_cfg_as_plain))
            r["threads"] = torch.get_num_threads()
            r["cfg"] = use_cfg
            r["wall_s"] = time.perf_counter() - t
            res["variants"].append(r)
            print("VARIANT %-18s gen %6.2f +- %.2f s | decode %6.2f s"
                  % (name, r["rows"]["total_gen"]["mean"], r["rows"]["total_gen"]["std"],
                     r["rows"]["decode"]["mean"]), flush=True)
        except Exception as e:
            print("VARIANT %s FAILED %s: %s" % (name, type(e).__name__, e), flush=True)

    if MODE == "base":
        emit(res)
        return

    # ---------- otimizados ---------- #
    opt = [
        ("fast_t2", dict(threads=2, gen={}, dec={"subpixel": False})),
        ("fast_t4", dict(threads=4, gen={}, dec={"subpixel": False})),
        ("fast_t4_subpix", dict(threads=4, gen={}, dec={"subpixel": True})),
        ("fast_t4_subpix_cl", dict(threads=4, gen={}, dec={"subpixel": True,
                                                          "channels_last": True})),
        ("fast_t4_subpix_trace", dict(threads=4, gen={}, dec={"subpixel": True,
                                                             "trace": True})),
        ("fast_t4_subpix_bf16", dict(threads=4, gen={}, dec={"subpixel": True,
                                                            "amp": "bf16"})),
        ("fast_t4_compile", dict(threads=4, gen={"compile": True},
                                 dec={"subpixel": True})),
        ("fast_t4_compile_1x", dict(threads=4, gen={"compile": True},
                                    dec={"subpixel": True}, cfg=False)),
        ("fast_t4_1x", dict(threads=4, gen={}, dec={"subpixel": True}, cfg=False)),
    ]
    for name, kw in opt:
        if only and name not in only:
            continue
        torch.set_num_threads(kw["threads"])
        try:
            fgv = FastGen(net, tc, **kw["gen"])
            if kw["gen"].get("compile") or kw["gen"].get("trace"):
                t_c = time.perf_counter()
                fgv.generate(tok, 0.7, 16, 1.0, seed=5, use_cfg=kw.get("cfg", True))
                print("  [%s] warmup compile/trace %.1fs"
                      % (name, time.perf_counter() - t_c), flush=True)
            r = run_variant(name, net, tc, cb, dec, clip, cp, max(3, REPS - 1),
                            gen=fgv, use_cfg=kw.get("cfg", True), dec_kw=kw["dec"])
            r["threads"] = kw["threads"]
            r["cfg"] = kw.get("cfg", True)
            r["opts"] = {k: v for k, v in kw.items() if k != "threads"}
            res["variants"].append(r)
            print("VARIANT %-22s gen %6.2f +- %.2f s | decode %6.2f +- %.2f s"
                  % (name, r["rows"]["total_gen"]["mean"], r["rows"]["total_gen"]["std"],
                     r["rows"]["decode"]["mean"], r["rows"]["decode"]["std"]), flush=True)
        except Exception as e:
            print("VARIANT %s FAILED %s: %s" % (name, type(e).__name__, e), flush=True)

    # ---------- int8 dinamico + compile: velocidade x qualidade ---------- #
    import copy
    torch.set_num_threads(4)

    def _bench(fn, reps=5, warm=1):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return stats(ts)

    quant = {}
    try:
        fgv = FastGen(net, tc)
        codes32 = fgv.generate(tok, 0.7, 16, 1.0, seed=21)
        img32 = decode_ref(cb, dec, codes32)
        z32 = cb(codes32[:, -4096:]).reshape(1, 64, 64, 64).permute(0, 3, 1, 2)
        quant["fp32_decode"] = _bench(lambda: dec(z32.float()))
        quant["fp32_gen"] = _bench(lambda: fgv.generate(tok, 0.7, 16, 1.0, seed=22))
    except Exception as e:
        quant["fp32_error"] = str(e)[:200]

    # decoder int8 (Conv2d qint8, fbgemm)
    try:
        import torch.ao.quantization as tq
        from torch import nn as _nn
        dq = tq.quantize_dynamic(copy.deepcopy(dec).eval(), {_nn.Conv2d},
                                 dtype=torch.qint8)
        with torch.no_grad():
            iq = dq(z32.float()).clamp(0, 1)
        mse = float(F.mse_loss(iq.float(), img32))
        quant["dec_int8"] = {
            "s": _bench(lambda: dq(z32.float()), reps=3),
            "psnr_db": (float("inf") if mse <= 1e-14 else 10 * math.log10(1.0 / mse)),
            "max_abs_d": float((iq.float() - img32).abs().max())}
    except Exception as e:
        quant["dec_int8"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:250])}

    # transformer int8 (Linear qint8; attn/in_proj ficam fp32)
    try:
        import torch.ao.quantization as tq
        from torch import nn as _nn
        nq = tq.quantize_dynamic(copy.deepcopy(net).eval(), {_nn.Linear},
                                 dtype=torch.qint8)
        fq = FastGen(nq, tc)
        cq = fq.generate(tok, 0.7, 16, 1.0, seed=22)
        quant["gen_int8"] = {
            "s": _bench(lambda: fq.generate(tok, 0.7, 16, 1.0, seed=23), reps=3),
            "code_match": float((cq == fgv.generate(tok, 0.7, 16, 1.0, seed=22)).float().mean())}
        iq2 = decode_ref(cb, dec, cq)
        mse2 = float(F.mse_loss(iq2, img32))
        quant["gen_int8"]["img_psnr_db_vs_fp32"] = (
            float("inf") if mse2 <= 1e-14 else 10 * math.log10(1.0 / mse2))
    except Exception as e:
        quant["gen_int8"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:250])}

    # decoder com torch.compile (Inductor funde conv+gelu na CPU)
    try:
        dc = torch.compile(copy.deepcopy(dec).eval(), dynamic=False)
        with torch.no_grad():
            ic = dc(z32.float()).clamp(0, 1)
        mse3 = float(F.mse_loss(ic.float(), img32))
        quant["dec_compile"] = {
            "s": _bench(lambda: dc(z32.float()), reps=3),
            "psnr_db": (float("inf") if mse3 <= 1e-14 else 10 * math.log10(1.0 / mse3))}
    except Exception as e:
        quant["dec_compile"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:250])}

    res["quant"] = quant
    print("QUANT", json.dumps(quant, default=float), flush=True)

    # ---------- torch.compile (pode nao existir compilador C no Kaggle CPU) ---- #
    torch.set_num_threads(4)
    try:
        fgc = FastGen(net, tc)
        fwd = torch.compile(lambda x, P, kv: encode_prefix_xattn(net, x, P, kv, tc.xa),
                            dynamic=False)
        x = torch.randn(2, 5462, 512) * 0.1
        kv = tc.kv(torch.cat([tok, torch.zeros_like(tok)], 0))
        with torch.no_grad():
            fwd(x, 1366, kv)
            t = time.perf_counter()
            fwd(x, 1366, kv)
            res["prof"]["compile_scale6_s"] = time.perf_counter() - t
            t = time.perf_counter()
            encode_prefix_xattn(net, x, 1366, kv, tc.xa)
            res["prof"]["eager_scale6_s"] = time.perf_counter() - t
        res["prof"]["compile_ok"] = True
    except Exception as e:
        res["prof"]["compile_ok"] = False
        res["prof"]["compile_error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    print("COMPILE", res["prof"].get("compile_ok"), res["prof"].get("compile_error", ""),
          flush=True)

    # ---------- torch.profiler: top ops ---------- #
    try:
        from torch.profiler import profile, ProfilerActivity
        with torch.no_grad():
            gen_plain(net, tc, tok, 0.7, 16, seed=3)
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                gen_plain(net, tc, tok, 0.7, 16, seed=4)
        res["prof"]["gen_ops"] = prof.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=25)
        with torch.no_grad():
            z = cb(codes_b[:, -4096:]).reshape(1, 64, 64, 64).permute(0, 3, 1, 2)
            dec(z.float())
            with profile(activities=[ProfilerActivity.CPU]) as prof2:
                dec(z.float())
        res["prof"]["dec_ops"] = prof2.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=20)
    except Exception as e:
        res["prof"]["error"] = "%s: %s" % (type(e).__name__, e)

    # ---------- sampler isolado ---------- #
    try:
        lg = torch.randn(2 * 4096, 256, generator=torch.Generator().manual_seed(0)) * 3
        gg = torch.Generator().manual_seed(0)

        def t_samp(fn, r=20):
            fn()
            ts = []
            for _ in range(r):
                t = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t)
            return stats(ts)

        res["prof"]["sampler_full_softmax"] = t_samp(
            lambda: torch.multinomial(torch.softmax(lg.float(), -1), 1, generator=gg))
        res["prof"]["sampler_topk16_softmax"] = t_samp(
            lambda: _pick(lg, 16, gg, softmax_k=True))
        res["prof"]["sampler_topk16_float"] = t_samp(
            lambda: _pick(lg, 16, gg, softmax_k=False))
    except Exception as e:
        res["prof"]["sampler_error"] = str(e)

    emit(res)


def emit(res):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "infer_small_cpu.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("WROTE", p, flush=True)
    print("RESULT_JSON_BEGIN", flush=True)
    print(json.dumps(res, default=float), flush=True)
    print("RESULT_JSON_END", flush=True)
    # tabela markdown pronta pro relatorio
    print("\n| variante | threads | CFG | gen (s) | decode (s) | e2e (s) |", flush=True)
    print("|---|---|---|---|---|---|", flush=True)
    for v in res["variants"]:
        g = v["rows"]["total_gen"]
        d = v["rows"]["decode"]
        print("| %s | %s | %s | %.2f +- %.2f | %.2f +- %.2f | %.2f |"
              % (v["name"], v.get("threads"), "sim" if v.get("cfg", True) else "nao",
                 g["mean"], g["std"], d["mean"], d["std"], g["mean"] + d["mean"]),
              flush=True)
    q = res.get("quant") or {}
    if q:
        print("\n| quant/compile | gen (s) | decode (s) | qualidade |", flush=True)
        print("|---|---|---|---|", flush=True)
        for k in ("fp32_gen", "fp32_decode", "gen_int8", "dec_int8", "dec_compile"):
            v = q.get(k)
            if not isinstance(v, dict):
                continue
            s = v.get("s", {})
            qual = []
            for qk in ("psnr_db", "code_match", "img_psnr_db_vs_fp32", "max_abs_d"):
                if qk in v:
                    qual.append("%s=%s" % (qk, round(v[qk], 4) if isinstance(v[qk], float) else v[qk]))
            print("| %s | %s | %s | %s |"
                  % (k, ("%.2f" % s["mean"]) if s else "-",
                     ("%.2f" % s["mean"]) if (s and "decode" in k) else "-",
                     ", ".join(qual) or ("ERR " + v.get("error", "")[:40])), flush=True)


if __name__ == "__main__":
    main()


