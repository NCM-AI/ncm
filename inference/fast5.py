"""FAST5 — o gargalo REAL do end-to-end NCM é o DECODER VQ (não a geração).

Medido (`_opt/prof_infer5.py`, e bench_fast4 no GPU):

  * CPU 1024px: geração 866 ms (**8%**) + decoder VQ fp32 9655 ms (**92%**).
  * RTX PRO 6000 1024px: geração 4,3 ms (graph4+inductor) + decoder fp32 ~62 ms (**~93%**).

⇒ acelerar a geração já deu o que tinha de dar (4,3×). O próximo ≥3× do **e2e** só
existe atacando o decoder. Este módulo faz isso — e só isso — sem tocar em nenhum
arquivo existente.

## O que o decoder faz (e porque é caro)

`VQ.decode` = `codebook(idx)` → mapa g×g × 64 → 2 convs 3×3 + `nd` × [`Upsample(2)`,
`conv(128,128)`+GroupNorm+GELU] → `conv(128,3)`. Para 1024px (g=32, nd=5):

| stage | resolução | FLOPs (2·out·in·9·px) |
|---|---|---|
| conv 64→128 + conv 128→128 | 32² | 0,45 GFLOP |
| 5 × [upsample + conv 128→128] | 64²…1024² | **418 GFLOP** (97% no último par) |
| conv 128→3 | 1024² | 7,2 GFLOP |

O trabalho é **fixo** (não dá para "cortar FLOPs" sem mudar o modelo). O que dá:

1. **Fusão sub-pixel `Upsample(2)+Conv3x3` → `Conv(4C,3x3)+PixelShuffle`** — matemática
   idêntica, mas **elimina o tensor upsampled** (a 1024² com 128 canais são **537 MB**
   que eram escritos e relidos) e roda o GEMM a meia resolução com 4× mais canais
   (mais eficiente). `fuse_decoder` (mesma construção de `fast3._upconv_to_subpixel`,
   aqui sem depender de `prof_deep`).
2. **`channels_last` + fp16/bf16 (GPU)** — o decoder é **memory-bound** em fp32
   (134 M ativações por camada); fp16 corta a banda pela metade e liga os tensor cores.
3. **Inductor** (`max-autotune-no-cudagraphs`): funde GroupNorm/GELU/clamp nos epílogos
   das convs (menos kernels e menos materialização).
4. **1 CUDA graph para o decode inteiro** (formas 100% estáticas: B e g fixos) — zero
   overhead de despacho e zero alocação por chamada.
5. **Batch** (`B=8`) — o decode de 8 imagens custa quase o mesmo que 1.

E, para a geração, `FullGraphGen`: **um único CUDA graph para os 7 passes** (argmax e
upsample são ops de device ⇒ dá para capturar o loop inteiro; some o Python entre
passes). Ganho de **latência** em B=1.

## Paridade (honesta, 3 níveis)

  * **A — exato**: mesma arquitetura de decoder (`subpixel=False`), fp32, 1 CUDA graph.
    Saída **bit-idêntica** ao `vq.decode` eager (`max|d| = 0`, PSNR = inf).
  * **B — fusão sub-pixel fp32**: re-associa somas de pesos na fusão ⇒ diferença de
    **arredondamento fp32** (medida e reportada; PSNR típico > 90 dB).
  * **C — fp16/bf16**: PSNR reportado (tipicamente 45–70 dB). **Não** é bit-exato.

Os **códigos greedy da geração** são idênticos em A/B/C (o decode não realimenta).
O padrão do bench é A e B (exatos ou ~1e-6) e C é opcional (`--amp`).

Uso:
    python _opt/fast5.py prof   --sz 1024            # divisão por escala / camada (CPU ou GPU)
    python _opt/fast5.py equiv  --sz 1024 --n 4      # paridade (códigos + decoder)
    python _opt/fast5.py dec    --sz 1024 --batch 1  # só o decoder: baseline vs variantes
    python _opt/fast5.py dec    --sz 1024 --batch 8 --amp
    python _opt/fast5.py gen    --sz 1024 --batch 1 --gpu
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import load_image_model, VQ, K_HIRES  # noqa: E402


# --------------------------------------------------------------------------- #
# utilidades                                                                   #
# --------------------------------------------------------------------------- #
def dev_name():
    if torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda"
    return "cpu"


def sync(device="cpu"):
    if torch.cuda.is_available() and device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device="cpu", reps=3, warm=1):
    for _ in range(warm):
        fn()
    sync(device)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[0], ts[len(ts) // 2]


def psnr(a, b):
    m = F.mse_loss(a.float(), b.float()).item()
    if m <= 1e-14:
        return float("inf")
    return 10 * math.log10(1.0 / m)


def exact_report(ref, got):
    d = (ref - got).abs().max().item()
    return {"max_abs_d": d,
            "bit_identical": bool(torch.equal(ref, got)),
            "psnr_db": psnr(ref, got)}


# --------------------------------------------------------------------------- #
# 1) DECODER: fusão Upsample(2)+Conv3x3 -> Conv(4C)+PixelShuffle               #
# --------------------------------------------------------------------------- #
def upconv_to_subpixel(W):
    """W (O,C,3,3) de um conv aplicado APÓS `Upsample(nearest,2)`.

    Devolve M (4O,C,3,3) tal que `pixel_shuffle(conv(x,M,padding=1),2)` ==
    `conv(upsample2(x),W,padding=1)`, com canal de saída `c*4 + a*2 + b` (ordem do
    PixelShuffle) correspondendo ao pixel (2i+a, 2j+b).

    Derivação: out[2i+a, 2j+b] = Σ_{p,q} W[p,q]·x[i + (a+p-1)//2, j + (b+q-1)//2].
    Vários (p,q) caem no mesmo pixel de x ⇒ os pesos somam (2×2 blocos do kernel 3×3).
    """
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
def fuse_decoder(dec):
    """Substitui cada par (Upsample(2), Conv3x3+GN+GELU) por (Conv4x+PixelShuffle+GN+GELU).

    Devolve (novo nn.Sequential, nº de pares fundidos). Matemática equivalente; a única
    diferença numérica é a re-associação `Σ(w)·x` vs `Σ(w·x)` (erro de arredondamento
    fp32/fp16 — medido em `verify`).
    """
    mods = list(dec)
    new, nf, i = [], 0, 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Upsample) and i + 1 < len(mods):
            blk = mods[i + 1]
            sub = list(blk) if isinstance(blk, nn.Sequential) else [blk]
            conv = next((x for x in sub if isinstance(x, nn.Conv2d)), None)
            ok = (conv is not None and tuple(conv.kernel_size) == (3, 3)
                  and tuple(conv.stride) == (1, 1) and tuple(conv.padding) == (1, 1)
                  and m.scale_factor == 2 and m.mode == "nearest")
            if ok:
                M = upconv_to_subpixel(conv.weight.detach())
                nc = nn.Conv2d(conv.in_channels, 4 * conv.out_channels, 3, 1, 1,
                               bias=conv.bias is not None)
                nc.weight.data.copy_(M)
                if conv.bias is not None:
                    nc.bias.data.copy_(conv.bias.detach().repeat_interleave(4))
                rest = [x for x in sub if not isinstance(x, nn.Conv2d)]
                new.append(nn.Sequential(nc, nn.PixelShuffle(2), *rest))
                nf += 1
                i += 2
                continue
        new.append(m)
        i += 1
    return nn.Sequential(*new), nf


# --------------------------------------------------------------------------- #
# 2) FastVQ: decoder rápido (sub-pixel / channels_last / dtype / compile / graph)
# --------------------------------------------------------------------------- #
class FastVQ:
    """`VQ.decode` acelerado, com as mesmas entradas/saídas (códigos → imagem 0..1).

    Parâmetros:
      subpixel      : funde Upsample+Conv (recomendado; matemática equivalente)
      dtype         : torch.float32 | bfloat16 | float16 (GPU)
      channels_last : layout NHWC (melhor p/ conv na GPU)
      compile_mode  : None | "max-autotune-no-cudagraphs" | "reduce-overhead" (Inductor)
      cudagraph     : captura o decode inteiro (formas estáticas: B e g fixos)
      clamp         : aplica `.clamp(0,1)` (o `decode_img` do bench aplica)
    """

    def __init__(self, vq, cf, device="cpu", dtype=torch.float32, channels_last=None,
                 subpixel=True, compile_mode=None, cudagraph=False, B=1, clamp=True,
                 verbose=True):
        self.cf = dict(cf)
        self.device = device
        self.dtype = dtype
        self.clamp = clamp
        self.B = B
        self.g = cf["g"]
        self.cudagraph = cudagraph
        self.compile_mode = compile_mode
        if channels_last is None:
            channels_last = (device == "cuda")
        self.cl = bool(channels_last)
        self.vq = self._clone_vq(vq, subpixel)
        self.nfused = self._nfused
        self._fn = self._make_fn()
        self._g = None
        self._img = None
        self._idx = None
        if cudagraph:
            assert device == "cuda", "cudagraph exige CUDA"
        if verbose:
            print("  [FastVQ] subpixel=%s nfused=%d dtype=%s cl=%s compile=%s graph=%s"
                  % (subpixel, self.nfused, str(dtype).replace("torch.", ""), self.cl,
                     compile_mode, cudagraph), flush=True)

    # ---- construção ------------------------------------------------------- #
    @torch.no_grad()
    def _clone_vq(self, vq, subpixel):
        v2 = VQ(self.cf)                                    # nasce na CPU
        v2.load_state_dict(vq.state_dict())
        self._nfused = 0
        if subpixel:
            v2.dec, self._nfused = fuse_decoder(v2.dec)
        v2.eval()
        v2 = v2.to(self.device)
        if self.dtype != torch.float32:
            v2 = v2.to(self.dtype)
        if self.cl:
            v2 = v2.to(memory_format=torch.channels_last)
        return v2

    def _make_fn(self):
        vq, cl, clamp = self.vq, self.cl, self.clamp

        def fwd(idx):
            m = vq.to_map(vq.codebook(idx))
            if cl:
                m = m.contiguous(memory_format=torch.channels_last)
            img = vq.dec(m)
            return img.clamp(0, 1) if clamp else img

        if cl and self.dtype == torch.float32:
            # fp32 NCHW é o caminho do baseline; channels_last fp32 só se pedido
            pass
        if self.compile_mode:
            try:
                torch._dynamo.config.recompile_limit = max(
                    getattr(torch._dynamo.config, "recompile_limit", 8), 64)
                torch._dynamo.config.cache_size_limit = max(
                    getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
            except Exception:
                pass
            try:
                fwd = torch.compile(fwd, mode=self.compile_mode, dynamic=False,
                                    fullgraph=False)
            except Exception as e:                            # pragma: no cover
                print("  [FastVQ] compile indisponivel (%s)" % str(e)[:90], flush=True)
        return fwd

    # ---- execução --------------------------------------------------------- #
    @torch.inference_mode()
    def _capture(self, B):
        self._idx = torch.zeros(B, self.g, self.g, dtype=torch.long, device=self.device)
        self._fn(self._idx)                                   # warmup das alocações
        ss = torch.cuda.Stream()
        ss.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ss):
            for _ in range(3):
                self._fn(self._idx)
        torch.cuda.current_stream().wait_stream(ss)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._img = self._fn(self._idx)
        self._g = g
        self.B = B

    @torch.inference_mode()
    def decode(self, codes):
        """codes (B, LSUM) -> imagem (B, 3, sz, sz) em 0..1 (o mesmo contrato de `decode_img`)."""
        B = codes.shape[0]
        idx = codes[:, -self.g * self.g:].reshape(B, self.g, self.g)
        if self.cudagraph:
            if self._g is None or B != self.B:
                self._capture(B)
            self._idx.copy_(idx)
            self._g.replay()
            return self._img
        return self._fn(idx)

    @torch.inference_mode()
    def decode_map(self, x):
        """x (B, g, g, 64) já no espaço de código (pula o embedding)."""
        m = self.vq.to_map(x)
        if self.cl:
            m = m.contiguous(memory_format=torch.channels_last)
        out = self.vq.dec(m)
        return out.clamp(0, 1) if self.clamp else out


# --------------------------------------------------------------------------- #
# 3) Geração: UM CUDA graph para os 7 passes (argmax/upsample ficam no device)    #
# --------------------------------------------------------------------------- #
def _build_full_graph_gen(ParGen4, scale_step4):
    class FullGraphGen(ParGen4):
        """`ParGen4` com um ÚNICO `CUDAGraph` cobrindo as N escalas.

        `GraphParGen4` faz 1 replay por escala + Python (cat/upsample/argmax/copy)
        entre eles. Aqui tudo fica dentro do grafo: o prefixo é uma VIEW do buffer de
        códigos (`codes[:, :off]`), o upsample e o `argmax` são ops de device, e o
        resultado é escrito no mesmo buffer. ⇒ 1 replay, zero gaps de host.

        Requer B fixo (shape estático). Matemática idêntica (`scale_step4`).
        """

        def __init__(self, net, cf, B=1, force_causal_q=False, compile_=False,
                     compile_mode="max-autotune-no-cudagraphs"):
            super().__init__(net, cf, force_causal_q=force_causal_q)
            assert self.dev.type == "cuda", "FullGraphGen requer CUDA"
            self.B = B
            self.compile_ = compile_
            self.compile_mode = compile_mode
            if compile_:
                try:
                    torch._dynamo.config.recompile_limit = max(
                        getattr(torch._dynamo.config, "recompile_limit", 8), 64)
                    torch._dynamo.config.cache_size_limit = max(
                        getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
                except Exception:
                    pass
            self._codes = torch.zeros(B, self.lsum, dtype=torch.long, device=self.dev)
            self._g = None
            self._scale_steps = None

        def _step_fn(self, si):
            net, off = self.net, self.offs[si]
            pl_pre, pl_q, cls_vec, force = (self.pl_pre[si], self.pl_q[si],
                                            self.cls_vec, self.force_causal_q)

            def step(prefix_codes, up_codes):
                return scale_step4(net, prefix_codes, up_codes, off, pl_pre, pl_q,
                                   cls_vec, force)
            if self.compile_:
                step = torch.compile(step, mode=self.compile_mode, dynamic=False,
                                     fullgraph=False)
            return step

        @torch.inference_mode()
        def _capture(self, B):
            if B != self._codes.shape[0] or self._g is None:
                self._codes = torch.zeros(B, self.lsum, dtype=torch.long, device=self.dev)
            codes = self._codes
            net = self.net
            force = self.force_causal_q
            steps = {si: self._step_fn(si) for si in range(1, len(self.scales))}

            def run():
                # escala 0: [CLS] -> 1 código
                from scale_par_fast import encoder_sdpa
                h0 = encoder_sdpa(net, self.cls_vec.expand(B, 1, -1), 1, force)
                codes[:, 0] = net.head(net.ln(h0))[:, 0].argmax(-1)
                for si in range(1, len(self.scales)):
                    s = self.scales[si]
                    sp = self.scales[si - 1]
                    Ls = s * s
                    off = self.offs[si]
                    offp = self.offs[si - 1]
                    f = s // sp
                    prev = codes[:, offp:off].reshape(B, sp, 1, sp, 1)
                    up = prev.expand(B, sp, f, sp, f).reshape(B, Ls)
                    lg = steps[si](codes[:, :off], up)         # view do prefixo!
                    codes[:, off:off + Ls] = lg.argmax(-1).reshape(B, Ls)
                return codes

            for _ in range(2):
                run()
            ss = torch.cuda.Stream()
            ss.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(ss):
                for _ in range(2):
                    run()
            torch.cuda.current_stream().wait_stream(ss)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = run()
            self._g = g
            self._scale_steps = steps
            self.B = B
            return out

        @torch.no_grad()
        def gen(self, B=1, temp=1.0, greedy=False, seed=None):
            if self._g is None or B != self.B:
                self._capture(B)
            self._g.replay()
            return self._codes.clone()

        @torch.no_grad()
        def gen_timed(self, B=1, seed=None, greedy=True):
            """Tempo de 1 geração completa (replay) e a soma dos 7 passes (sem Python)."""
            if self._g is None or B != self.B:
                self._capture(B)
            times = []
            for _ in range(5):
                sync("cuda")
                t0 = time.perf_counter()
                self._g.replay()
                sync("cuda")
                times.append((time.perf_counter() - t0) * 1e3)
            times.sort()
            return self._codes.clone(), times
    return FullGraphGen


def _full_graph_gen():
    from fast4 import ParGen4, scale_step4
    return _build_full_graph_gen(ParGen4, scale_step4)


# --------------------------------------------------------------------------- #
# 4) verificação (paridade)                                                    #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify(sz=1024, device="cpu", n=4, seed=0, verbose=True, try_cuda_extras=None):
    from scale_par import ParGen
    from fast4 import ParGen4
    cf, vq, net = load_image_model(sz, device)
    vq.eval(); net.eval()
    pg = ParGen(net, cf)
    p4 = ParGen4(net, cf)
    ref = pg.gen(B=n, temp=1.0, greedy=True, seed=seed)
    got = p4.gen(B=n, temp=1.0, greedy=True, seed=seed)
    out = {"code_match_pargen4": (ref == got).float().mean().item(), "decoder": {}}

    lg_ref = pg.teacher_logits(ref)
    lg_new = p4.teacher_logits(ref)
    out["max_abs_dlogit"] = max((a - b).abs().max().item() for a, b in zip(lg_ref, lg_new))

    img_ref = vq.decode(ref[:, -cf["g"] ** 2:].reshape(-1, cf["g"], cf["g"])).clamp(0, 1)
    # A) decoder idêntico (sem fusão) em fp32
    va = FastVQ(vq, cf, device, dtype=torch.float32, channels_last=False, subpixel=False,
                cudagraph=False, B=n, verbose=False)
    out["decoder"]["A_same_arch_fp32"] = exact_report(img_ref, va.decode(ref))
    # B) fusão sub-pixel fp32
    vb = FastVQ(vq, cf, device, dtype=torch.float32, channels_last=False, subpixel=True,
                cudagraph=False, B=n, verbose=False)
    out["decoder"]["B_subpixel_fp32"] = exact_report(img_ref, vb.decode(ref))
    if device == "cuda":
        # A' / B' com 1 CUDA graph (deve ser bit-idêntico ao mesmo caminho sem grafo)
        va_g = FastVQ(vq, cf, device, dtype=torch.float32, channels_last=False,
                      subpixel=False, cudagraph=True, B=n, verbose=False)
        out["decoder"]["A_same_arch_fp32_graph"] = exact_report(
            img_ref, va_g.decode(ref).clone())
        vb_g = FastVQ(vq, cf, device, dtype=torch.float32, channels_last=False,
                      subpixel=True, cudagraph=True, B=n, verbose=False)
        out["decoder"]["B_subpixel_fp32_graph"] = exact_report(
            img_ref, vb_g.decode(ref).clone())
        for dt, tag in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
            try:
                vc = FastVQ(vq, cf, device, dtype=dt, subpixel=True, cudagraph=True, B=n,
                            verbose=False)
                out["decoder"]["C_subpixel_%s_graph" % tag] = exact_report(
                    img_ref, vc.decode(ref).clone())
            except Exception as e:
                out["decoder"]["C_subpixel_%s_graph" % tag] = {"error": str(e)[:120]}
        # FullGraphGen: 7 passes num só grafo
        try:
            FG = _full_graph_gen()
            fg = FG(net, cf, B=n)
            cg = fg.gen(B=n, greedy=True, seed=seed)
            out["code_match_fullgraph"] = (ref == cg).float().mean().item()
        except Exception as e:
            out["code_match_fullgraph"] = {"error": str(e)[:200]}
        if try_cuda_extras:
            try:
                from fast4 import GraphParGen4
                g4 = GraphParGen4(net, cf, B=n,
                                  compile_=bool(try_cuda_extras.get("compile")))
                out["code_match_graph4"] = (ref == g4.gen(B=n, greedy=True, seed=seed)
                                            ).float().mean().item()
            except Exception as e:
                out["code_match_graph4"] = {"error": str(e)[:120]}
    if verbose:
        print("  ParGen vs ParGen4 : code match=%.6f  max|dlogit|=%.3e"
              % (out["code_match_pargen4"], out["max_abs_dlogit"]), flush=True)
        for k, v in out["decoder"].items():
            if "error" in v:
                print("  decoder %-28s ERRO %s" % (k, v["error"]), flush=True)
            else:
                print("  decoder %-28s max|d|=%.3e  bit-id=%s  psnr=%.1f dB"
                      % (k, v["max_abs_d"], v["bit_identical"], v["psnr_db"]), flush=True)
        if "code_match_fullgraph" in out:
            print("  ParGen vs FullGraph: %s" % str(out["code_match_fullgraph"])[:120],
                  flush=True)
        if "code_match_graph4" in out:
            print("  ParGen vs Graph4   : %s" % str(out["code_match_graph4"])[:120],
                  flush=True)
    return out


# --------------------------------------------------------------------------- #
# 5) bench do decoder: variantes intercaladas                                   #
# --------------------------------------------------------------------------- #
def bench_decoder(sz=1024, B=1, device="cpu", rounds=3, amp=False, codes=None, verbose=True,
                  only=None, vq=None, cf=None):
    """Compara variantes do decoder com rodadas INTERCALADAS (ordem rotacionada).

    Intercalar é obrigatório aqui: a GPU é compartilhada (outro tenant roda em
    time-slicing) e a mesma variante varia 2–4× entre execuções. A razão PAREADA por
    rodada é a contraprova robusta; `min` é o melhor caso (menos contaminado).
    """
    if vq is None or cf is None:
        cf, vq, _net = load_image_model(sz, device)
    vq.eval()
    if codes is None:
        torch.manual_seed(0)
        codes = torch.randint(0, K_HIRES, (B, cf["lsum"]), device=device)
    g = cf["g"]

    def base_fn():
        return vq.decode(codes[:, -g * g:].reshape(B, g, g)).clamp(0, 1)

    ref = base_fn()
    plan = [
        ("fp32_subpixel", dict(subpixel=True, channels_last=False)),
        ("fp32_cl", dict(subpixel=True, channels_last=True)),
    ]
    if device == "cuda":
        plan += [
            ("fp32_exact_samearch_graph", dict(subpixel=False, channels_last=False,
                                               cudagraph=True)),
            ("fp32_plain_graph+inductor", dict(subpixel=False, channels_last=False,
                                               cudagraph=True,
                                               compile_mode="max-autotune-no-cudagraphs")),
            ("fp32_subpixel_graph", dict(subpixel=True, channels_last=False, cudagraph=True)),
            ("fp32_cl_graph", dict(subpixel=True, channels_last=True, cudagraph=True)),
            ("fp32_cl_graph+inductor", dict(subpixel=True, channels_last=True,
                                            cudagraph=True,
                                            compile_mode="max-autotune-no-cudagraphs")),
            ("fp16_cl_graph", dict(subpixel=True, channels_last=True, cudagraph=True,
                                   dtype=torch.float16)),
        ]
        if amp:
            plan += [
                ("fp16_cl_graph+inductor", dict(subpixel=True, channels_last=True,
                                                cudagraph=True, dtype=torch.float16,
                                                compile_mode="max-autotune-no-cudagraphs")),
                ("fp16_plain_graph+inductor", dict(subpixel=False, channels_last=False,
                                                   cudagraph=True, dtype=torch.float16,
                                                   compile_mode="max-autotune-no-cudagraphs")),
                ("bf16_cl_graph+inductor", dict(subpixel=True, channels_last=True,
                                                cudagraph=True, dtype=torch.bfloat16,
                                                compile_mode="max-autotune-no-cudagraphs")),
            ]
    else:
        plan += [("fp32_nosubpixel_cl", dict(subpixel=False, channels_last=True))]

    # ---- constroi tudo ANTES de medir (compilação/captura não poluem o tempo) -- #
    fns = [("fp32_eager (baseline)", base_fn, None)]
    res = {}
    for tag, kw in plan:
        if only and not any(o in tag for o in only):
            continue
        try:
            fv = FastVQ(vq, cf, device, B=B, verbose=False, **kw)
            out = fv.decode(codes)                       # warmup (compila/captura)
            rep = exact_report(ref, out.clone() if torch.is_tensor(out) else out)
            del out
            fns.append((tag, (lambda fv=fv: fv.decode(codes)), rep))
            res[tag] = {"psnr": rep["psnr_db"], "bit": rep["bit_identical"],
                        "max_abs_d": rep["max_abs_d"], "kw": {k: str(v) for k, v in kw.items()}}
        except Exception as e:
            res[tag] = {"error": str(e)[:180]}
            if verbose:
                print("  %-26s FALHOU (%s)" % (tag, str(e)[:110]), flush=True)

    # ---- rodadas intercaladas (ordem rotacionada) ---------------------------- #
    times = {tag: [] for tag, _, _ in fns}
    ok = {tag: True for tag, _, _ in fns}
    for r in range(max(2, rounds)):
        order = fns[r % len(fns):] + fns[:r % len(fns)]
        for tag, fn, _ in order:
            if not ok[tag]:
                continue
            try:
                times[tag].append(timed(fn, device, reps=1, warm=0)[0])
            except Exception as e:
                ok[tag] = False
                res[tag]["error"] = str(e)[:150]

    for tag, _, rep in fns:
        ts = sorted(times[tag])
        if not ts:
            continue
        r0 = res.setdefault(tag, {})
        r0.update({"min_ms": ts[0] * 1e3, "median_ms": ts[len(ts) // 2] * 1e3,
                   "ms_per_img": ts[0] * 1e3 / B, "n": len(ts)})
    base_ts = times["fp32_eager (baseline)"]
    if base_ts:
        for tag in times:
            if not times[tag]:
                continue
            rs = sorted(a / b for a, b in zip(base_ts, times[tag]))
            res[tag]["ratio_vs_baseline_paired_median"] = rs[len(rs) // 2]
            res[tag]["ratio_vs_baseline_min"] = res["fp32_eager (baseline)"]["min_ms"] / \
                res[tag]["min_ms"]
    if verbose:
        for tag, _, _ in fns:
            r0 = res.get(tag, {})
            if "min_ms" not in r0:
                continue
            print("  %-26s min %9.2f ms  mediana %9.2f ms | %8.2f ms/img | "
                  "%.2fx (pareado %.2fx) | psnr %6.1f dB%s"
                  % (tag, r0["min_ms"], r0["median_ms"], r0["ms_per_img"],
                     r0["ratio_vs_baseline_min"], r0.get("ratio_vs_baseline_paired_median",
                                                         float("nan")),
                     r0.get("psnr", float("nan")),
                     " BIT-ID" if r0.get("bit") else ""), flush=True)
        cand = [res[t]["min_ms"] for t in res if "min_ms" in res and t != "fp32_eager (baseline)"]
        if cand and res.get("fp32_eager (baseline)", {}).get("min_ms"):
            print("  => melhor decoder %.2fx vs fp32_eager (%.2f ms/img)"
                  % (res["fp32_eager (baseline)"]["min_ms"] / min(cand), min(cand) / B),
                  flush=True)
    return res, codes


# --------------------------------------------------------------------------- #
# 6) bench da geração                                                          #
# --------------------------------------------------------------------------- #
def bench_gen(sz=1024, B=1, device="cuda", rounds=5, compile_=True, amp=False):
    from scale_par import ParGen
    from fast4 import ParGen4, GraphParGen4
    cf, vq, net = load_image_model(sz, device)
    net.eval()
    pg = ParGen(net, cf)
    p4 = ParGen4(net, cf)
    res = {}
    src = net
    if amp:
        import copy
        src = copy.deepcopy(net).to(torch.bfloat16).eval()
        p4 = ParGen4(src, cf)
    cands = [("scale_par", lambda: pg.gen(B=B, greedy=True, seed=0)),
             ("pargen4", lambda: p4.gen(B=B, greedy=True, seed=0))]
    if device == "cuda":
        g4 = GraphParGen4(src, cf, B=B, compile_=compile_)
        cands.append(("graph4" + ("+inductor" if compile_ else ""),
                      lambda: g4.gen(B=B, greedy=True, seed=0)))
        try:
            FG = _full_graph_gen()
            fg = FG(src, cf, B=B, compile_=compile_)
            fg.gen(B=B, greedy=True, seed=0)
            cands.append(("fullgraph" + ("+inductor" if compile_ else ""),
                          lambda: fg.gen(B=B, greedy=True, seed=0)))
        except Exception as e:
            res["fullgraph"] = {"error": str(e)[:200]}
            if verbose:
                print("  fullgraph FALHOU: %s" % str(e)[:150], flush=True)
    ref = None
    times = {tag: [] for tag, _ in cands}
    codes = {}
    for tag, fn in cands:                                   # warmup + paridade
        try:
            codes[tag] = fn()
        except Exception as e:
            res[tag] = {"error": str(e)[:150]}
    ref = codes.get("scale_par")
    for r in range(max(2, rounds)):                         # intercalado (ordem rotacionada)
        order = cands[r % len(cands):] + cands[:r % len(cands)]
        for tag, fn in order:
            if tag in res and "error" in res[tag]:
                continue
            try:
                t0 = time.perf_counter()
                fn()
                sync(device)
                times[tag].append(time.perf_counter() - t0)
            except Exception as e:
                res[tag] = {"error": str(e)[:150]}
    base = sorted(times.get("scale_par", [1e9]))[0]
    for tag, _ in cands:
        ts = sorted(times.get(tag, []))
        if not ts:
            continue
        r0 = res.setdefault(tag, {})
        r0.update({"min_ms": ts[0] * 1e3, "median_ms": ts[len(ts) // 2] * 1e3,
                   "ms_per_img": ts[0] * 1e3 / B, "speedup_vs_scale_par": base / ts[0],
                   "code_match": ((ref == codes[tag]).float().mean().item()
                                  if ref is not None and tag in codes else None)})
        print("  %-18s min %8.2f ms  mediana %8.2f ms | %7.2f ms/img | %.2fx | match %s"
              % (tag, r0["min_ms"], r0["median_ms"], r0["ms_per_img"],
                 r0["speedup_vs_scale_par"], r0["code_match"]), flush=True)
    return res


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="equiv",
                    choices=["equiv", "dec", "gen", "prof"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--amp", action="store_true", help="inclui fp16/bf16 no decoder")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    if a.gpu and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available():
        torch.set_num_threads(min(os.cpu_count() or 1, 8))
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    print("=== fast5 cmd=%s sz=%d B=%d device=%s torch=%s ==="
          % (a.cmd, a.sz, a.batch, dev_name(), torch.__version__), flush=True)

    if a.cmd == "equiv":
        r = verify(a.sz, device, n=max(a.n, 1))
    elif a.cmd == "dec":
        r, _ = bench_decoder(a.sz, a.batch, device, a.rounds, amp=a.amp)
    elif a.cmd == "gen":
        r = bench_gen(a.sz, a.batch, device, a.rounds, compile_=not a.no_compile,
                      amp=a.amp)
    else:
        import subprocess
        cmd = [sys.executable, os.path.join(HERE, "prof_infer5.py"),
               "--sz", str(a.sz), "--batch", str(a.batch), "--reps", str(a.rounds)]
        sys.exit(subprocess.call(cmd))

    out = a.out or os.path.join(HERE, "fast5_%s_%d_b%d_%s.json" % (a.cmd, a.sz, a.batch, device))
    with open(out, "w") as f:
        json.dump(r, f, indent=2)
    print("-> %s" % out, flush=True)
    print("FAST5_DONE", flush=True)


if __name__ == "__main__":
    main()
