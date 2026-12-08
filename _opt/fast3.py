"""NCM imagem — geracao coarse-to-fine NITIDAMENTE mais rapida (fase 3).

Duas alavancas, ambas EXATAS (mesmos pesos, mesma matematica):

1) GraphParGen: substitui o `torch.compile(mode='reduce-overhead')` do
   `scale_par_fast.FastParGen` por CUDA GRAPHS MANUAIS (`torch.cuda.CUDAGraph`),
   um por escala. Elimina o custo de guarda/dynamo/cudagraph_trees por chamada
   (que domina porque cada escala e' um forward pequeno). O passo 0 (1 token) e'
   constante -> calculado 1x. Depois de capturado, cada escala e' 1 `replay()`.

2) FusedVQ: funde cada par `Upsample(nearest x2) + Conv2d(3x3)` do decoder VQ numa
   unica `Conv2d(3x3 -> 4*C) + PixelShuffle(2)`, derivando os pesos equivalentes.
   Remove a materializacao do tensor 2x upsampleado (banda de memoria) e roda a
   conv na resolucao BAIXA com 4x canais. Matematicamente IDENTICO ao original
   (upsample nearest e' fixo, logo a composicao e' linear nos pesos).

Uso:
    python _opt/fast3.py equiv   --sz 1024 --n 8
    python _opt/fast3.py vqbench --sz 1024 --runs 5 --profile
    python _opt/fast3.py bench   --sz 1024 --runs 5 [--compile] [--profile]
"""
import argparse
import copy
import gc
import json
import logging
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

logging.getLogger("torch._inductor").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import load_image_model, VQ, _amp_ctx, K_HIRES  # noqa: E402
from scale_par import ParGen  # noqa: E402
from scale_par_fast import FastParGen, encoder_sdpa, _scale_step  # noqa: E402
from prof_deep import _timeit, _profile_call  # noqa: E402


# --------------------------------------------------------------------------- #
# 1) GraphParGen: CUDA graphs manuais por escala                               #
# --------------------------------------------------------------------------- #
class GraphParGen(FastParGen):
    """Mesma matematica do FastParGen, mas com CUDA graph manual por escala."""

    def __init__(self, net, cf, amp="bf16", force_causal_q=False, B=1):
        super().__init__(net, cf, force_causal_q=force_causal_q, amp=amp,
                         compile_enc=False, compile_scale=False)
        self.B = B
        self._gs = {}            # si -> (graph, pc, uc, out)
        self._lg0 = None
        self._prep0(B)

    @torch.inference_mode()
    def _prep0(self, B):
        with _amp_ctx(self.dev.type, self.amp):
            lg0 = self.net.head(self._run_fast(self._cls(B), 1))[:, 0]
        self._lg0 = lg0.detach().clone()

    def _capture(self, si):
        net = self.net
        off = self.offs[si]
        Ls = self.scales[si] ** 2
        B = self.B
        pc = torch.zeros(B, off, dtype=torch.long, device=self.dev)
        uc = torch.zeros(B, Ls, dtype=torch.long, device=self.dev)

        def step():
            return _scale_step(net, pc, uc, off, self.force_causal_q)

        ss = torch.cuda.Stream()
        ss.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ss):
            for _ in range(3):
                with torch.inference_mode(), _amp_ctx(self.dev.type, self.amp):
                    out = step()
        torch.cuda.current_stream().wait_stream(ss)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.inference_mode(), _amp_ctx(self.dev.type, self.amp):
                out = step()
        self._gs[si] = (g, pc, uc, out)
        return self._gs[si]

    def _ensure(self, si):
        if si not in self._gs:
            self._capture(si)
        return self._gs[si]

    def _maybe_rebuild(self, B):
        if B != self.B:
            self.B = B
            self._gs = {}
            self._prep0(B)

    def _sample(self, logits, temp, greedy):
        if greedy:
            return logits.argmax(-1)
        return torch.multinomial(torch.softmax(logits / temp, -1), 1).squeeze(-1)

    @torch.no_grad()
    def gen(self, B=1, temp=1.0, greedy=False, seed=None):
        self._maybe_rebuild(B)
        if seed is not None:
            torch.manual_seed(seed)
        codes = [None] * len(self.scales)
        codes[0] = self._sample(self._lg0 / temp, temp, greedy).reshape(B, 1)
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            Ls = s * s
            sp = self.scales[si - 1]
            f = s // sp
            g, pc, uc, out = self._ensure(si)
            prefix = torch.cat(codes[:si], 1)
            pc.copy_(prefix)
            up = self._upsample(codes[si - 1], sp, s, f)
            uc.copy_(up)
            g.replay()
            codes[si] = self._sample(out.reshape(-1, out.shape[-1]) / temp, temp, greedy).reshape(B, Ls)
        return torch.cat(codes, 1)

    @torch.no_grad()
    def gen_timed(self, B=1, seed=None, greedy=True):
        cu = self.dev.type == "cuda"
        if seed is not None:
            torch.manual_seed(seed)
        self._maybe_rebuild(B)
        codes = [None] * len(self.scales)
        ts = []
        t0 = time.perf_counter()
        codes[0] = self._sample(self._lg0, 1.0, greedy).reshape(B, 1)
        if cu:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
        for si in range(1, len(self.scales)):
            s = self.scales[si]; Ls = s * s
            sp = self.scales[si - 1]; f = s // sp
            g, pc, uc, out = self._ensure(si)
            if cu:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pc.copy_(torch.cat(codes[:si], 1))
            uc.copy_(self._upsample(codes[si - 1], sp, s, f))
            g.replay()
            codes[si] = self._sample(out.reshape(-1, out.shape[-1]), 1.0, greedy).reshape(B, Ls)
            if cu:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return torch.cat(codes, 1), ts


# --------------------------------------------------------------------------- #
# 2) VQ decoder fundido: Upsample(nearest x2)+Conv3x3 -> Conv(4C)+PixelShuffle  #
# --------------------------------------------------------------------------- #
def _upconv_to_subpixel(W):
    """W (O,C,3,3) do conv aplicado APOS upsample nearest x2.
    Devolve M (4O,C,3,3) tal que pixel_shuffle(conv(x,M)) == conv(upsample2(x),W).
    Ordem dos canais de saida: o*4 + a*2 + b  (a,b = subpixel vertical/horizontal)."""
    O, C, _, _ = W.shape
    M = torch.zeros(O * 4, C, 3, 3, dtype=W.dtype, device=W.device)
    for a in range(2):
        for bb in range(2):
            idx = a * 2 + bb
            for p in range(3):
                di = (a + p - 1) // 2 + 1
                for q in range(3):
                    dj = (bb + q - 1) // 2 + 1
                    M[idx::4, :, di, dj] += W[:, :, p, q]
    return M


@torch.no_grad()
def fuse_decoder(dec):
    """Reconstroi o decoder com pares (Upsample, conv3x3) fundidos em sub-pixel."""
    mods = list(dec)
    new = []
    i = 0
    nfused = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Upsample) and i + 1 < len(mods):
            blk = mods[i + 1]
            sub = list(blk) if isinstance(blk, nn.Sequential) else [blk]
            conv = next((x for x in sub if isinstance(x, nn.Conv2d)), None)
            ok = (conv is not None and tuple(conv.kernel_size) == (3, 3)
                  and tuple(conv.stride) == (1, 1) and tuple(conv.padding) == (1, 1))
            if ok:
                W = conv.weight.detach()
                M = _upconv_to_subpixel(W)
                nc = nn.Conv2d(conv.in_channels, 4 * conv.out_channels, 3, 1, 1)
                nc.weight.data.copy_(M)
                if conv.bias is not None:
                    nc.bias.data.copy_(conv.bias.detach().repeat_interleave(4))
                seq = [nc, nn.PixelShuffle(2)] + [x for x in sub if not isinstance(x, nn.Conv2d)]
                new.append(nn.Sequential(*seq))
                nfused += 1
                i += 2
                continue
        new.append(m)
        i += 1
    return nn.Sequential(*new), nfused


@torch.no_grad()
def build_fused_vq(vq, cf, device, dtype=None, channels_last=False, compile_mode=None):
    v2 = VQ(cf)                       # CPU
    v2.load_state_dict(vq.state_dict())
    dec, nf = fuse_decoder(v2.dec)    # funde ainda na CPU (convs novas nascem na CPU)
    v2.dec = dec
    v2.eval()
    v2 = v2.to(device)                # move TUDO (inclusive as convs fundidas) p/ a GPU
    if dtype is not None:
        v2 = v2.to(dtype)
    if channels_last and next(v2.dec.parameters()).dtype in (torch.float16, torch.bfloat16):
        v2 = v2.to(memory_format=torch.channels_last)
    if compile_mode:
        try:
            v2.dec = torch.compile(v2.dec, mode=compile_mode, dynamic=False)
        except Exception as e:
            print("[fast3] compile vq falhou %s" % str(e)[:80], flush=True)
    return v2, nf


@torch.inference_mode()
def fused_decode(vq, codes, g, cl=False):
    idx = codes[:, -g * g:].reshape(-1, g, g)
    m = vq.to_map(vq.codebook(idx))
    if cl:
        m = m.contiguous(memory_format=torch.channels_last)
    return vq.dec(m).clamp(0, 1)


# --------------------------------------------------------------------------- #
# qual/bench                                                                   #
# --------------------------------------------------------------------------- #
def psnr(a, b):
    import math
    m = F.mse_loss(a.float(), b.float()).item()
    if m <= 1e-12:
        return float("inf")
    return 10 * math.log10(1.0 / m)


@torch.no_grad()
def verify(sz=1024, n=8, device="cuda"):
    cf, vq, net = load_image_model(sz, device)
    vq.eval(); net.eval()
    pg = ParGen(net, cf)
    ref = pg.gen(B=n, temp=1.0, greedy=True, seed=0)
    gg = GraphParGen(net, cf, amp=None, B=n)
    got = gg.gen(B=n, temp=1.0, greedy=True, seed=0)
    match = (ref == got).float().mean().item()
    print("  GraphParGen(fp32) greedy code match=%.6f" % match, flush=True)
    g, nf = fuse_decoder(vq.dec)
    vq2 = VQ(cf); vq2.load_state_dict(vq.state_dict()); vq2.dec = g; vq2.eval().to(device)
    d_ref = vq.decode(ref[:, -cf["g"] ** 2:].reshape(-1, cf["g"], cf["g"])).clamp(0, 1)
    d_fus = fused_decode(vq2, ref, cf["g"])
    print("  fused decoder: max|d|=%.3e  PSNR=%.1f dB  (nfused=%d)" %
          ((d_ref - d_fus).abs().max().item(), psnr(d_ref, d_fus), nf), flush=True)
    # bf16 graph quality
    gb = GraphParGen(net, cf, amp="bf16", B=n)
    cb = gb.gen(B=n, temp=1.0, greedy=True, seed=0)
    mb = (ref == cb).float().mean().item()
    img_ref = vq.decode(ref[:, -cf["g"] ** 2:].reshape(-1, cf["g"], cf["g"])).clamp(0, 1)
    img_b = vq.decode(cb[:, -cf["g"] ** 2:].reshape(-1, cf["g"], cf["g"])).clamp(0, 1)
    print("  GraphParGen(bf16) greedy match=%.6f  PSNR=%.2f dB" % (mb, psnr(img_ref, img_b)), flush=True)
    # bf16 WEIGHTS (sem autocast)
    net16 = copy.deepcopy(net).to(torch.bfloat16)
    gw = GraphParGen(net16, cf, amp=None, B=n)
    cw = gw.gen(B=n, temp=1.0, greedy=True, seed=0)
    mw = (ref == cw).float().mean().item()
    img_w = vq.decode(cw[:, -cf["g"] ** 2:].reshape(-1, cf["g"], cf["g"])).clamp(0, 1)
    print("  GraphParGen(bf16w) greedy match=%.6f  PSNR=%.2f dB" % (mw, psnr(img_ref, img_w)), flush=True)
    return match, mb, psnr(d_ref, d_fus), mw


def bench(sz, runs, compile_flag, profile, device="cuda"):
    from prof_deep import _profile_call
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    cf, vq, net = load_image_model(sz, device)
    vq.eval(); net.eval()
    lsum, g = cf["lsum"], cf["g"]
    res = {"sz": sz, "lsum": lsum, "device": torch.cuda.get_device_name(0)}
    print("=== fast3 sz=%d LSUM=%d G=%d runs=%d ===" % (sz, lsum, g, runs), flush=True)

    pg = ParGen(net, cf)
    t_par = _timeit(lambda: pg.gen(B=1, seed=0), max(runs, 3))
    res["pargen_ms"] = t_par * 1e3
    print("  ParGen fp32            : %9.3f ms  %8.0f codes/s" % (t_par * 1e3, lsum / t_par), flush=True)

    fgb = FastParGen(net, cf, compile_scale=True, compile_mode="reduce-overhead", amp="bf16")
    def run_fgb():
        with _amp_ctx(device, "bf16"):
            return fgb.gen(B=1, seed=0)
    t_fgb = _timeit(run_fgb, max(runs, 5))
    res["compile_graph_ms"] = t_fgb * 1e3
    print("  FastParGen(compile+CG): %9.3f ms  %8.0f codes/s  (%.2fx)" %
          (t_fgb * 1e3, lsum / t_fgb, t_par / t_fgb), flush=True)

    gp = GraphParGen(net, cf, amp="bf16", B=1)
    gp.gen(B=1, seed=0)                    # captura os grafos
    t_gp = _timeit(lambda: gp.gen(B=1, seed=0), max(runs, 5))
    res["manual_graph_ms"] = t_gp * 1e3
    print("  GraphParGen(manual)   : %9.3f ms  %8.0f codes/s  (%.2fx vs par, %.2fx vs compile)" %
          (t_gp * 1e3, lsum / t_gp, t_par / t_gp, t_fgb / t_gp), flush=True)
    if profile:
        _, ts = gp.gen_timed(B=1, seed=0)
        res["per_scale_manual_ms"] = ts
        print("  per-scale (manual)    : %s sum=%.2f" %
              (["%.2f" % x for x in ts], sum(ts)), flush=True)
        res["prof_manual_graph"] = _profile_call(lambda: gp.gen(B=1, seed=0), 8, "manual_graph")

    # GraphParGen com PESOS bf16 (sem autocast -> sem kernels de cast)
    gp16 = None
    try:
        net16 = copy.deepcopy(net).to(torch.bfloat16)
        gp16 = GraphParGen(net16, cf, amp=None, B=1)
        gp16.gen(B=1, seed=0)
        t_gp16 = _timeit(lambda: gp16.gen(B=1, seed=0), max(runs, 5))
        res["manual_graph_bf16w_ms"] = t_gp16 * 1e3
        print("  GraphParGen(bf16 wts) : %9.3f ms  %8.0f codes/s  (%.2fx vs par, %.2fx vs compile)" %
              (t_gp16 * 1e3, lsum / t_gp16, t_par / t_gp16, t_fgb / t_gp16), flush=True)
        if profile:
            res["prof_manual_graph_bf16w"] = _profile_call(lambda: gp16.gen(B=1, seed=0), 8, "mg16w")
    except Exception as e:
        import traceback; traceback.print_exc()
        print("  bf16w graph FALHOU %s" % str(e)[:100], flush=True)

    # escolhe o melhor gerador (custo de codigo) p/ o e2e
    gen_best_tag, gen_best_ms = "manual_graph", res["manual_graph_ms"]
    if "manual_graph_bf16w_ms" in res and res["manual_graph_bf16w_ms"] < gen_best_ms:
        gen_best_tag, gen_best_ms = "manual_graph_bf16w", res["manual_graph_bf16w_ms"]

    codes = gp.gen(B=1, seed=0)
    # VQ variants
    with torch.inference_mode():
        t = _timeit(lambda: vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1), 5)
    res["vq_fp32_ms"] = t * 1e3
    ref_img = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1).float()
    print("  VQ fp32               : %9.3f ms" % (t * 1e3), flush=True)
    if profile:
        res["prof_vq_fp32"] = _profile_call(
            lambda: vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1), 3, "vq3_fp32")

    combos = [
        ("vq_half_auto2", dict(dtype=torch.float16, channels_last=True,
                               compile_mode="max-autotune-no-cudagraphs"), False),
        ("vq_fused_half_auto2", dict(dtype=torch.float16, channels_last=True,
                                     compile_mode="max-autotune-no-cudagraphs"), True),
        ("vq_fused_half_eager", dict(dtype=torch.float16, channels_last=True), True),
        ("vq_fused_bf16_auto2", dict(dtype=torch.bfloat16, channels_last=True,
                                     compile_mode="max-autotune-no-cudagraphs"), True),
    ]
    best = ("vq_fp32_ms", None, res["vq_fp32_ms"])
    for tag, kw, fused in combos:
        try:
            if fused:
                v2, nf = build_fused_vq(vq, cf, device, **kw)
            else:
                v2 = VQ(cf).to(device)
                v2.load_state_dict(vq.state_dict())
                v2.eval()
                if kw.get("dtype") is not None:
                    v2 = v2.to(kw["dtype"])
                if kw.get("channels_last"):
                    v2 = v2.to(memory_format=torch.channels_last)
                if kw.get("compile_mode"):
                    v2.dec = torch.compile(v2.dec, mode=kw["compile_mode"], dynamic=False)
            cl = bool(kw.get("channels_last"))
            fn = lambda _v=v2, _cl=cl: fused_decode(_v, codes, g, _cl)
            t2 = _timeit(fn, 5)
            o2 = fn().float()
            mae = (o2 - ref_img).abs().mean().item()
            p = psnr(o2, ref_img)
            res[tag + "_ms"] = t2 * 1e3
            res[tag + "_psnr"] = p
            res[tag + "_mae"] = mae
            print("  %-22s: %9.3f ms  (PSNR %.1f dB, mae %.2e)  %.2fx" %
                  (tag, t2 * 1e3, p, mae, res["vq_fp32_ms"] / (t2 * 1e3)), flush=True)
            if profile and tag == "vq_fused_half_auto2":
                res["prof_" + tag] = _profile_call(fn, 3, tag)
            if t2 * 1e3 < best[2]:
                best = (tag + "_ms", tag, t2 * 1e3)
            del v2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  %-22s: FALHOU %s" % (tag, str(e)[:90]), flush=True)

    # e2e: gen + best VQ
    res["e2e_pargen_fp32_ms"] = res["pargen_ms"] + res["vq_fp32_ms"]
    res["e2e_compile_ms"] = res["compile_graph_ms"] + res["vq_fp32_ms"]
    res["e2e_best_ms"] = gen_best_ms + best[2]
    res["e2e_speedup_vs_pargen"] = res["e2e_pargen_fp32_ms"] / res["e2e_best_ms"]
    print("--- fim-a-fim (ger + VQ) ---", flush=True)
    print("  ParGen+VQfp32         : %9.3f ms" % res["e2e_pargen_fp32_ms"], flush=True)
    print("  compile-graph+VQfp32  : %9.3f ms  (%.2fx vs ParGen)" %
          (res["e2e_compile_ms"], res["e2e_pargen_fp32_ms"] / res["e2e_compile_ms"]), flush=True)
    print("  %s + %s : %9.3f ms  (%.2fx vs ParGen+VQfp32)" %
          (gen_best_tag, best[1] or "vq_fp32", res["e2e_best_ms"], res["e2e_speedup_vs_pargen"]), flush=True)
    out = os.environ.get("FAST3_OUT", "/tmp/fast3.json")
    try:
        json.dump(res, open(out, "w"), indent=2)
        print("-> %s" % out, flush=True)
    except Exception:
        pass
    print("FAST3_JSON " + json.dumps(res), flush=True)
    return res


def bench_vq(sz, runs, profile, device="cuda"):
    """Mede SO o VQ decode (rapido): fp32 vs fp16/CL/inductor vs FUSED. Sem geracao."""
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    cf, vq, net = load_image_model(sz, device)
    vq.eval()
    g = cf["g"]
    if profile:
        pass
    codes = torch.randint(0, 256, (1, cf["lsum"]), device=device)
    codes[:, -g * g:] = torch.randint(0, 256, (1, g * g), device=device)
    res = {"sz": sz, "device": torch.cuda.get_device_name(0)}
    with torch.inference_mode():
        t = _timeit(lambda: vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1), 5)
    res["vq_fp32_ms"] = t * 1e3
    ref_img = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1).float()
    print("=== vqbench sz=%d G=%d ===  VQ fp32: %.3f ms" % (sz, g, t * 1e3), flush=True)
    combos = [
        ("vq_half_auto2", dict(dtype=torch.float16, channels_last=True,
                               compile_mode="max-autotune-no-cudagraphs"), False),
        ("vq_fused_half_auto2", dict(dtype=torch.float16, channels_last=True,
                                     compile_mode="max-autotune-no-cudagraphs"), True),
        ("vq_fused_half_eager", dict(dtype=torch.float16, channels_last=True), True),
        ("vq_fused_bf16_auto2", dict(dtype=torch.bfloat16, channels_last=True,
                                     compile_mode="max-autotune-no-cudagraphs"), True),
    ]
    best = ("vq_fp32", res["vq_fp32_ms"])
    for tag, kw, fused in combos:
        try:
            if fused:
                v2, nf = build_fused_vq(vq, cf, device, **kw)
            else:
                v2 = VQ(cf).to(device); v2.load_state_dict(vq.state_dict()); v2.eval()
                if kw.get("dtype") is not None:
                    v2 = v2.to(kw["dtype"])
                if kw.get("channels_last"):
                    v2 = v2.to(memory_format=torch.channels_last)
                if kw.get("compile_mode"):
                    v2.dec = torch.compile(v2.dec, mode=kw["compile_mode"], dynamic=False)
            cl = bool(kw.get("channels_last"))
            fn = lambda _v=v2, _cl=cl: fused_decode(_v, codes, g, _cl)
            t2 = _timeit(fn, 5)
            o2 = fn().float()
            p = psnr(o2, ref_img)
            res[tag + "_ms"] = t2 * 1e3
            res[tag + "_psnr"] = p
            print("  %-22s: %9.3f ms  (PSNR %.1f dB)  %.2fx" %
                  (tag, t2 * 1e3, p, res["vq_fp32_ms"] / (t2 * 1e3)), flush=True)
            if profile and tag in ("vq_half_auto2", "vq_fused_half_auto2"):
                from prof_deep import _profile_call
                res["prof_" + tag] = _profile_call(fn, 3, tag)
            if t2 * 1e3 < best[1]:
                best = (tag, t2 * 1e3)
            del v2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  %-22s: FALHOU %s" % (tag, str(e)[:90]), flush=True)
    res["best_vq"] = best[0]
    res["best_vq_ms"] = best[1]
    print("--- VQ decode ---")
    print("  fp32: %.3f ms | %s: %.3f ms  (%.2fx)" %
          (res["vq_fp32_ms"], best[0], best[1], res["vq_fp32_ms"] / best[1]), flush=True)
    print("VQBENCH_JSON " + json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["equiv", "bench", "vqbench"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "equiv":
        verify(a.sz, a.n, device)
    elif a.cmd == "vqbench":
        bench_vq(a.sz, a.runs, a.profile, device)
    else:
        bench(a.sz, a.runs, a.compile, a.profile, device)
    print("FAST3_DONE", flush=True)


if __name__ == "__main__":
    main()