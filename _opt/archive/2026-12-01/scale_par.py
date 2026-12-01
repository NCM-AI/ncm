"""PARALELO-POR-ESCALA (VAR-style) para o modelo de imagem hires (256/1024).

Problema: `train/image_hires.py::sample()` (e `infer_opt.sample_cached`) geram os
~1365 codigos de 1024px UM A UM (AR token-a-token). O modelo JA' e' coarse->fine
com embeddings de nivel (`lev`) + posicao (`pos`): 1280 dos 1365 tokens estao nas
escalas finas [16, 32] (256 + 1024). A previsao dessas escalas pode ser PARALELA:
um unico forward preve o mapa INTEIRO da escala a partir das anteriores.

Este arquivo:
  * reusa os MESMOS pesos (`hiresvq/hirestx`) via `infer_opt`;
  * implementa a decodificacao paralela-por-escala (`ParGen`): ~6 forwards (um por
    escala) em vez de 1365;
  * mede o breakdown do tempo (forwards, VQ decode, overhead Python);
  * fine-tuna o trunk p/ a previsao next-scale (objetivo identico ao de inferencia)
    e salva `hirespar_<SZ>.pt` no HF;
  * compara qualidade: acuracia de codigo por escala (teacher-forced) e imagem.

Uso (no pod):
  python _opt/scale_par.py bench  --sz 1024 [--batch 1] [--runs 3]
  python _opt/scale_par.py profile --sz 1024
  python _opt/scale_par.py train  --sz 1024 [--steps 4000] [--bs 16] [--lr 1e-4]
  python _opt/scale_par.py gen    --sz 1024 [--n 4]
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
from infer_opt import (cfg_for, load_image_model, TX, K_HIRES, sample_baseline,
                       sample_cached, build_cached, _timeit, _amp_ctx,
                       resolve_weight)  # noqa: E402

REPO = "migueldbsfnz/ncm-vision"


def hf_up(path, name):
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(REPO, repo_type="dataset", exist_ok=True)
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=REPO,
                        repo_type="dataset")
        print("[hf] up %s" % name, flush=True)
        return True
    except Exception as e:
        print("[hf] up err %s" % str(e)[:80], flush=True)
        return False


# --------------------------------------------------------------------------- #
# dados procedurais (os MESMOS de train/image_hires.py)                        #
# --------------------------------------------------------------------------- #
def make_gen_images(sz, dev, seed=None):
    _y = torch.linspace(0, 1, sz, device=dev).view(1, sz, 1)
    _x = torch.linspace(0, 1, sz, device=dev).view(1, 1, sz)
    NS = 4
    if seed is not None:
        torch.manual_seed(seed)

    def gen(n):
        c0 = torch.rand(n, 3, 1, 1, device=dev)
        c1 = torch.rand(n, 3, 1, 1, device=dev)
        img = c0 + (c1 - c0) * (0.5 * (_y + _x))
        for _ in range(NS):
            cy = 0.15 + 0.7 * torch.rand(n, 1, 1, device=dev)
            cx = 0.15 + 0.7 * torch.rand(n, 1, 1, device=dev)
            col = torch.rand(n, 3, 1, 1, device=dev)
            if torch.rand(1).item() < 0.5:
                r = 0.05 + 0.35 * torch.rand(n, 1, 1, device=dev)
                d2 = (_y - cy) ** 2 + (_x - cx) ** 2
                m = (d2 < r ** 2).float().unsqueeze(1)
            else:
                h = 0.05 + 0.30 * torch.rand(n, 1, 1, device=dev)
                w = 0.05 + 0.30 * torch.rand(n, 1, 1, device=dev)
                m = (((_y - cy).abs() < h / 2) & ((_x - cx).abs() < w / 2)).float().unsqueeze(1)
            img = img * (1 - m) + col * m
        return img.clamp(0, 1)
    return gen


def to_scales(idx, G, scales):
    """idx (N, G*G) -> lista de (N, s*s) coarse->fine (igual image_hires.to_scales)."""
    m = idx.reshape(-1, G, G).float()
    return [F.adaptive_avg_pool2d(m[:, None], s).reshape(idx.shape[0], -1).round().long()
            for s in scales]


@torch.no_grad()
def build_codes(vq, gen, cf, n):
    G = cf["g"]
    chunks = []
    for s in range(0, n, 16):
        e = min(s + 16, n)
        chunks.append(vq.encode(gen(e - s))[0].reshape(e - s, G * G))
    idx_all = torch.cat(chunks)
    seq = torch.cat(to_scales(idx_all, G, cf["scales"]), 1)
    return seq


# --------------------------------------------------------------------------- #
# GERACAO PARALELA-POR-ESCALA                                                  #
# --------------------------------------------------------------------------- #
class ParGen:
    """Decodificacao VAR-style: um forward por escala, prevendo o mapa inteiro.

    Reusa o `TX` treinado (mesmos pesos). Para a escala `s`:
      * prefixo = [CLS] + codigos VERDADEIROS das escalas < s (com lev+pos);
      * queries = mapa da escala s (s x s) cujo input e' o mapa da escala s-1
        (up-sample nearest) projetado por `tok` + lev(s) + pos(offset);
      * mascara block-causal: prefixo causal entre si; queries veem TODO o prefixo
        (e entre si), prefixo NAO ve as queries;
      * amostra o mapa inteiro de uma vez (multinomial por posicao).
    """

    def __init__(self, net, cf, force_causal_q=False):
        self.net = net
        self.cf = cf
        self.scales = list(cf["scales"])
        self.lsum = cf["lsum"]
        self.offs = []
        o = 0
        for s in self.scales:
            self.offs.append(o)
            o += s * s
        self.dev = net.tok.weight.device
        self.dt = net.tok.weight.dtype
        self.K = K_HIRES
        self.force_causal_q = force_causal_q

    def _cls(self, B):
        net = self.net
        return (net.tok.weight[self.K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1).to(self.dt)

    def _prefix_emb(self, codes):
        net = self.net
        L = codes.shape[1]
        B = codes.shape[0]
        if L == 0:
            return self._cls(B)
        ce = net.tok(codes) + net.lev(net.lev_table[:L])[None] + net.pos(net.pos_ids[1:L + 1])[None]
        return torch.cat([self._cls(B), ce], 1)

    def _mask(self, P, Q):
        m = torch.zeros(P + Q, P + Q, device=self.dev, dtype=self.dt)
        m[:P, :P] = torch.triu(torch.full((P, P), float("-inf"), device=self.dev, dtype=self.dt),
                               diagonal=1)
        m[:P, P:] = float("-inf")
        if self.force_causal_q:
            m[P:, P:] = torch.triu(torch.full((Q, Q), float("-inf"), device=self.dev, dtype=self.dt),
                                   diagonal=1)
        return m

    def _run(self, x, mask):
        h = self.net.blocks(x, mask=mask) if mask is not None else self.net.blocks(x)
        return self.net.ln(h)

    def _sample(self, logits, temp, greedy):
        if greedy:
            return logits.argmax(-1)
        return torch.multinomial(torch.softmax(logits / temp, -1), 1).squeeze(-1)

    @torch.no_grad()
    def gen(self, B=1, temp=1.0, greedy=False, seed=None):
        net = self.net
        if seed is not None:
            torch.manual_seed(seed)
        codes = [None] * len(self.scales)
        h = self._run(self._cls(B), None)
        lg = net.head(h)[:, 0] / temp
        codes[0] = self._sample(lg, temp, greedy).reshape(B, 1)
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            Ls = s * s
            prefix = torch.cat(codes[:si], 1)
            pre = self._prefix_emb(prefix)
            sp = self.scales[si - 1]
            up = F.interpolate(codes[si - 1].reshape(B, sp, sp).float()[:, None],
                               size=(s, s), mode="nearest")[:, 0].reshape(B, -1).long()
            off = self.offs[si]
            q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
                 + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
            P = pre.shape[1]
            x = torch.cat([pre, q], 1)
            h = self._run(x, self._mask(P, Ls))
            lg = net.head(h)[:, P:] / temp
            codes[si] = self._sample(lg.reshape(-1, lg.shape[-1]), temp, greedy).reshape(B, Ls)
        return torch.cat(codes, 1)

    # ---- logits teacher-forced por escala (para metrica de qualidade) -------- #
    def teacher_logits(self, seq):
        """seq (B, LSUM) verdadeiro. Devolve lista de logits (B, s*s, K) por escala."""
        net = self.net
        B = seq.shape[0]
        outs = []
        h = self._run(self._cls(B), None)
        outs.append(net.head(h)[:, 0:1])
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            Ls = s * s
            off = self.offs[si]
            pre = self._prefix_emb(seq[:, :off])
            sp = self.scales[si - 1]
            up = F.interpolate(seq[:, self.offs[si - 1]:self.offs[si]].reshape(B, sp, sp).float()[:, None],
                               size=(s, s), mode="nearest")[:, 0].reshape(B, -1).long()
            q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
                 + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
            P = pre.shape[1]
            hh = self._run(torch.cat([pre, q], 1), self._mask(P, Ls))
            outs.append(net.head(hh)[:, P:])
        return outs


def par_ce_loss(net, cf, seq):
    """Loss de treino next-scale (identica ao objetivo da inferencia paralela).

    Concatena os logits de todas as escalas -> CE por token (a escala fina domina,
    como no objetivo AR original)."""
    pg = ParGen(net, cf)
    outs = pg.teacher_logits(seq)
    lg = torch.cat([o.reshape(seq.shape[0], -1, K_HIRES) for o in outs], 1)
    return F.cross_entropy(lg.reshape(-1, K_HIRES), seq.reshape(-1))


# --------------------------------------------------------------------------- #
# per-scale accuracy teacher-forced (AR vs paralelo)                           #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ar_teacher_logits(net, seq):
    lg = net(seq[:, :-1])            # (B, LSUM, K)
    return lg


def per_scale_acc(cf, pred_full, seq):
    """pred_full (B, LSUM) inteiro -> acc por escala."""
    accs = {}
    o = 0
    for s in cf["scales"]:
        n = s * s
        accs[s] = (pred_full[:, o:o + n] == seq[:, o:o + n]).float().mean().item()
        o += n
    return accs


# --------------------------------------------------------------------------- #
def dev_name():
    if torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda?"
    return "cpu"


# --------------------------------------------------------------------------- #
def cmd_profile(cf, vq, net, args, device):
    lsum, g = cf["lsum"], cf["g"]
    print("=== PROFILE sz=%d LSUM=%d G=%d device=%s ===" % (cf["sz"], lsum, g, dev_name()), flush=True)
    gen = make_gen_images(cf["sz"], device)
    seq = build_codes(vq, gen, cf, 32)

    # 1) forward completo teacher-forced (LSUM-1 tokens) = custo de ~1 forward grande
    full = seq[:1, :-1]
    t_full = _timeit(lambda: net(full), 5, device)
    print("  forward LSUM-1=%d      : %8.3f ms  (forward causal de sequencia cheia)" %
          (full.shape[1], t_full * 1e3), flush=True)

    # 2) baseline AR (token-a-token, recomputa prefixo)
    t_base = _timeit(lambda: sample_baseline(net, B=1, seed=0, device=device), 1, device)
    print("  baseline AR (%d fwd)   : %8.3f s  -> %.2f ms/token  (%.3f ms/forward)" %
          (lsum, t_base, t_base * 1e3 / lsum, t_base * 1e3 / lsum), flush=True)

    # 3) AR + KV cache
    dec = build_cached(net)
    t_cache = _timeit(lambda: sample_cached(dec, B=1, seed=0), 3, device)
    print("  AR + KV cache          : %8.3f s  -> %.3f ms/token" % (t_cache, t_cache * 1e3 / lsum), flush=True)

    # 4) VQ decode
    with torch.inference_mode():
        codes = sample_cached(dec, B=1, seed=0)
        t_vq = _timeit(lambda: vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1), 3, device)
    print("  VQ decode %dx%d         : %8.3f ms" % (cf["sz"], cf["sz"], t_vq * 1e3), flush=True)

    # 5) overhead Python puro (lsum multinomials pequenos)
    lg = torch.randn(256, device=device)
    def py_loop():
        o = 0
        for j in range(lsum):
            o += torch.multinomial(torch.softmax(lg, -1), 1).sum().item()
        return o
    t_py = _timeit(py_loop, 1, device)
    print("  overhead Python %d mult: %8.3f s  -> %.3f ms/token (piso de lancamento)" %
          (lsum, t_py, t_py * 1e3 / lsum), flush=True)

    # 6) paralelo-por-escala (zero-shot, pesos AR)
    pg = ParGen(net, cf)
    t_par = _timeit(lambda: pg.gen(B=1, seed=0), 5, device)
    print("  PARALELO-por-escala    : %8.3f s  (%d forwards)  speedup %.1fx vs baseline" %
          (t_par, len(cf["scales"]), t_base / t_par), flush=True)

    out = {"full_fwd_ms": t_full * 1e3, "baseline_s": t_base, "cached_s": t_cache,
           "vq_decode_ms": t_vq * 1e3, "py_overhead_s": t_py, "parallel_s": t_par,
           "speedup_parallel": t_base / t_par, "speedup_cached": t_base / t_cache,
           "device": dev_name(), "sz": cf["sz"]}
    json.dump(out, open(HERE + "/prof_%d.json" % cf["sz"], "w"), indent=2)
    print("  -> prof_%d.json" % cf["sz"], flush=True)
    return out


def cmd_bench(cf, vq, net, args, device):
    lsum, g = cf["lsum"], cf["g"]
    print("=== BENCH sz=%d LSUM=%d batch=%d runs=%d device=%s ===" %
          (cf["sz"], lsum, args.batch, args.runs, dev_name()), flush=True)
    res = {"sz": cf["sz"], "lsum": lsum, "device": dev_name()}

    if not args.no_baseline:
        t = _timeit(lambda: sample_baseline(net, B=args.batch, seed=0, device=device), args.runs, device)
        res["baseline_s"] = t
        print("  baseline AR          : %8.3f s / %d img = %7.3f s/img" % (t, args.batch, t / args.batch), flush=True)

    dec = build_cached(net)
    t = _timeit(lambda: sample_cached(dec, B=args.batch, seed=0), args.runs, device)
    res["cached_s"] = t
    print("  AR + KV cache        : %8.3f s / %d img = %7.3f s/img" % (t, args.batch, t / args.batch), flush=True)

    # paralelo (zero-shot e fine-tuned, se existir)
    for tag, netv in [("par(AR)", net)] + ([("par(ft)", args.net_ft)] if getattr(args, "net_ft", None) is not None else []):
        pg = ParGen(netv, cf)
        t = _timeit(lambda: pg.gen(B=args.batch, seed=0), max(args.runs, 3), device)
        res["par_%s_s" % tag] = t
        print("  %-18s : %8.3f s / %d img = %7.3f s/img" % (tag, t, args.batch, t / args.batch), flush=True)

    # amp bf16 do paralelo
    if device == "cuda":
        try:
            pg = ParGen(net, cf)
            def run16():
                with _amp_ctx(device, "bf16"):
                    return pg.gen(B=args.batch, seed=0)
            t = _timeit(run16, max(args.runs, 3), device)
            res["par_bf16_s"] = t
            print("  par(AR) bf16         : %8.3f s / %d img = %7.3f s/img" % (t, args.batch, t / args.batch), flush=True)
        except Exception as e:
            print("  par bf16 falhou (%s)" % str(e)[:80], flush=True)

    # VQ decode (fp32 / bf16 / fp16)
    codes = ParGen(net, cf).gen(B=args.batch, seed=0)
    t = _timeit(lambda: vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1), 3, device)
    res["vq_decode_s"] = t
    print("  VQ decode fp32       : %8.3f s / %d img = %7.4f s/img" % (t, args.batch, t / args.batch), flush=True)
    if device == "cuda":
        ref = None
        with torch.inference_mode():
            ref = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1).float()
        for dtag, ddt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
            try:
                vq2 = type(vq)(cf).to(device)
                vq2.load_state_dict(vq.state_dict())
                vq2.eval()
                def run_d():
                    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=ddt):
                        return vq2.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)
                t2 = _timeit(run_d, 3, device)
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=ddt):
                    out2 = vq2.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1).float()
                mae = (out2 - ref).abs().mean().item()
                res["vq_decode_%s_s" % dtag] = t2
                print("  VQ decode %-4s       : %8.3f s / %d img = %7.4f s/img  (mae %.4f vs fp32)" %
                      (dtag, t2, args.batch, t2 / args.batch, mae), flush=True)
                del vq2
            except Exception as e:
                print("  VQ decode %s falhou (%s)" % (dtag, str(e)[:70]), flush=True)
        # VQ decode + torch.compile
        try:
            vqc = type(vq)(cf).to(device)
            vqc.load_state_dict(vq.state_dict())
            vqc.eval()
            vqc.dec = torch.compile(vqc.dec, mode="reduce-overhead", dynamic=False)
            ref_codes = codes[:, -g * g:].reshape(-1, g, g)
            def run_c():
                return vqc.decode(ref_codes).clamp(0, 1)
            t3 = _timeit(run_c, 3, device)
            res["vq_decode_compile_s"] = t3
            print("  VQ decode compile    : %8.3f s / %d img = %7.4f s/img" % (t3, args.batch, t3 / args.batch), flush=True)
            del vqc
        except Exception as e:
            print("  VQ decode compile falhou (%s)" % str(e)[:70], flush=True)

    if "baseline_s" in res:
        for k, v in res.items():
            if k.endswith("_s") and k != "baseline_s":
                print("  speedup %-14s %.2fx" % (k, res["baseline_s"] / v), flush=True)
    json.dump(res, open(HERE + "/bench_par_%d.json" % cf["sz"], "w"), indent=2)
    print("  -> bench_par_%d.json" % cf["sz"], flush=True)
    return res


def quality_report(cf, vq, net, net_ft, device, n=256):
    gen = make_gen_images(cf["sz"], device)
    seq = build_codes(vq, gen, cf, n)
    print("=== QUALIDADE (teacher-forced, n=%d) ===" % n, flush=True)
    # AR
    ar_lg = ar_teacher_logits(net, seq)          # (B, LSUM, K)
    ar_pred = ar_lg.argmax(-1)
    acc_ar = per_scale_acc(cf, ar_pred, seq)
    ar_ce = F.cross_entropy(ar_lg.reshape(-1, K_HIRES), seq.reshape(-1)).item()
    print("  AR        : ce %.4f | " % ar_ce + " ".join("%d:%.1f%%" % (s, 100 * a) for s, a in acc_ar.items()), flush=True)
    rep = {"AR": {"ce": ar_ce, "acc": acc_ar}}
    for tag, netv in [("par(AR)", net)] + ([("par(ft)", net_ft)] if net_ft is not None else []):
        pg = ParGen(netv, cf)
        with torch.no_grad():
            outs = pg.teacher_logits(seq)
        pred = torch.cat([o.argmax(-1).reshape(seq.shape[0], -1) for o in outs], 1)
        acc = per_scale_acc(cf, pred, seq)
        lg = torch.cat([o.reshape(seq.shape[0], -1, K_HIRES) for o in outs], 1)
        ce = F.cross_entropy(lg.reshape(-1, K_HIRES), seq.reshape(-1)).item()
        print("  %-9s : ce %.4f | " % (tag, ce) + " ".join("%d:%.1f%%" % (s, 100 * a) for s, a in acc.items()), flush=True)
        rep[tag] = {"ce": ce, "acc": acc}
    json.dump(rep, open(HERE + "/quality_%d.json" % cf["sz"], "w"), indent=2)
    return rep


@torch.no_grad()
def free_gen_sharpness(cf, vq, net, device, n=8, seed=1):
    g = cf["g"]
    pg = ParGen(net, cf)
    codes = pg.gen(B=n, seed=seed)
    img = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)
    std = img.reshape(n, -1).std(1).mean().item()
    return std


def cmd_gen(cf, vq, net, args, device):
    g = cf["g"]
    net_ft = args.net_ft
    variants = [("parAR", net), ("parft", net_ft)] if net_ft is not None else [("parAR", net)]
    for tag, nv in variants:
        pg = ParGen(nv, cf)
        with torch.no_grad():
            codes = pg.gen(B=args.n, seed=args.seed)
            img = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)
        std = img.reshape(args.n, -1).std(1).mean().item()
        m = img.mean().item()
        print("  [%s] variancia (nitidez) = %.4f  mean = %.3f" % (tag, std, m), flush=True)
        try:
            from PIL import Image
            arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            out = HERE + "/gen_par_%d_%s.png" % (cf["sz"], tag)
            Image.fromarray(arr).save(out)
            hf_up(out, "gen_par_%d_%s.png" % (cf["sz"], tag))
        except Exception as e:
            print("  png err %s" % str(e)[:60], flush=True)
    # AR verdadeiro (token-a-token com KV cache)
    dec = build_cached(net)
    with torch.inference_mode():
        codes = sample_cached(dec, B=args.n, seed=args.seed)
        img = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)
    print("  [ar_true] variancia (nitidez) = %.4f  mean = %.3f" % (img.reshape(args.n, -1).std(1).mean().item(), img.mean().item()), flush=True)
    try:
        from PIL import Image
        arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
        Image.fromarray(arr).save(HERE + "/gen_par_%d_artrue.png" % cf["sz"])
        hf_up(HERE + "/gen_par_%d_artrue.png" % cf["sz"], "gen_par_%d_artrue.png" % cf["sz"])
    except Exception as e:
        print("  png err %s" % str(e)[:60], flush=True)


@torch.no_grad()
def _quick_eval(cf, vq, net, eval_seq, n=4, seed=7):
    pg = ParGen(net, cf)
    outs = pg.teacher_logits(eval_seq)
    pred = torch.cat([o.argmax(-1).reshape(eval_seq.shape[0], -1) for o in outs], 1)
    acc = per_scale_acc(cf, pred, eval_seq)
    g = cf["g"]
    codes = pg.gen(B=n, seed=seed)
    img = vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)
    std = img.reshape(n, -1).std(1).mean().item()
    return {"acc": acc, "std": std, "lsum": cf["lsum"]}


def cmd_train(cf, vq, net, args, device):
    lsum, g = cf["lsum"], cf["g"]
    print("=== TRAIN paralelo sz=%d steps=%d bs=%d lr=%g ===" % (cf["sz"], args.steps, args.bs, args.lr), flush=True)
    gen = make_gen_images(cf["sz"], device)
    NV = args.nv
    print("  gerando %d seqs de codigos..." % NV, flush=True)
    seq_all = build_codes(vq, gen, cf, NV)
    print("  codigos prontos %s" % (tuple(seq_all.shape),), flush=True)

    step0 = 0
    p = None
    try:
        p = resolve_weight("hirespar_%d.pt" % cf["sz"])
    except Exception:
        p = None
    if p:
        sd = torch.load(p, map_location="cpu", weights_only=False)
        net.load_state_dict(sd["tx"])
        step0 = int(sd.get("step", 0))
        print("  RESUME par %d" % step0, flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
    # conjunto de avaliacao fixo (teacher-forced) p/ acompanhar a qualidade
    eval_seq = build_codes(vq, gen, cf, 256)
    net.train()
    t0 = time.time()
    for step in range(step0 + 1, args.steps + 1):
        b = torch.randint(0, NV, (args.bs,), device=device)
        seq = seq_all[b]
        loss = par_ce_loss(net, cf, seq)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == step0 + 1:
            sps = (step - step0) / (time.time() - t0)
            print("  par step %d ce %.4f  %.1f step/s" % (step, loss.item(), sps), flush=True)
        if step % args.save_every == 0:
            torch.save({"tx": net.state_dict(), "step": step, "cf": cf, "mode": "parallel"},
                       HERE + "/hirespar_%d.pt" % cf["sz"])
            hf_up(HERE + "/hirespar_%d.pt" % cf["sz"], "hirespar_%d.pt" % cf["sz"])
            # eval teacher-forced + amostra gerada
            try:
                net.eval()
                acc = _quick_eval(cf, vq, net, eval_seq)
                print("  [eval %d] acc %s | vq_std %.4f" %
                      (step, " ".join("%d:%.1f%%" % (s, 100 * a) for s, a in acc["acc"].items()),
                       acc["std"]), flush=True)
                json.dump(acc, open(HERE + "/par_eval_%d.json" % cf["sz"], "w"), indent=2)
                hf_up(HERE + "/par_eval_%d.json" % cf["sz"], "par_eval_%d.json" % cf["sz"])
                net.train()
            except Exception as e:
                print("  eval err %s" % str(e)[:80], flush=True)
    net.eval()
    torch.save({"tx": net.state_dict(), "step": args.steps, "cf": cf, "mode": "parallel"},
               HERE + "/hirespar_%d.pt" % cf["sz"])
    hf_up(HERE + "/hirespar_%d.pt" % cf["sz"], "hirespar_%d.pt" % cf["sz"])
    print("PAR_TRAIN_DONE", flush=True)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "bench", "train", "gen", "quality"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--nv", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    cf, vq, net = load_image_model(a.sz, device)
    net_ft = None
    if a.cmd in ("bench", "quality", "gen"):
        try:
            pp = resolve_weight("hirespar_%d.pt" % a.sz)
            sd = torch.load(pp, map_location="cpu", weights_only=False)
            cf2, vq2, net_ft = load_image_model(a.sz, device)
            net_ft.load_state_dict(sd["tx"])
            net_ft.eval()
            print("[scale_par] hirespar_%d.pt carregado (step %s)" % (a.sz, sd.get("step")), flush=True)
        except Exception as e:
            print("[scale_par] sem hirespar (%s) -> so' zero-shot" % str(e)[:80], flush=True)
            net_ft = None
    a.net_ft = net_ft

    if a.cmd == "profile":
        cmd_profile(cf, vq, net, a, device)
    elif a.cmd == "bench":
        cmd_bench(cf, vq, net, a, device)
    elif a.cmd == "train":
        cmd_train(cf, vq, net, a, device)
    elif a.cmd == "gen":
        cmd_gen(cf, vq, net, a, device)
    elif a.cmd == "quality":
        quality_report(cf, vq, net, net_ft, device)


if __name__ == "__main__":
    main()
