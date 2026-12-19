"""A — MASKED ITERATIVE PARALLEL DECODING na escala fina (64) do NCM.

Hipótese (ver docs/OPTIONS-SHARP.md §4.1): a "aquarela" vem de amostrar cada token
fino de forma independente, condicionado só no grosso. Refinar em rodadas — amostra,
apaga as posições de menor confiança, re-prediz com atenção bidirecional sobre o que
já existe — deve devolver textura COM FASE, sem AR e sem segundo modelo.

Este script NÃO treina. Ele:
  1. mede teacher-forced acc/CE/entropia por escala (D0 item 3);
  2. paired eval: grosso REAL 1..32 -> fino 64 one-shot vs refinado, comparando com a
     reconstrução dos códigos REAIS (PSNR/LPIPS-proxy/HF/code-acc);
  3. geração livre (grosso amostrado) one-shot vs refinado + grade PNG.

Se o probe (inference-only, com o embedding CLS como máscara) não mover nada, o
fine-tune mascarado é a próxima etapa (receita em docs/OPTIONS-SHARP.md §6.1). O
checkpoint fine-tunado pode trazer um parâmetro `mask`; se existir, ele é usado.

Uso:
  HF_TOKEN=... python exp/exp1_refine.py --n 64 --rounds 8 --out exp/out_a
  HF_TOKEN=... python exp/exp1_refine.py --n 8 --rounds 0        # baseline
  python exp/exp1_refine.py --dry-run
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
import torch.nn.functional as F                                 # noqa: E402
from PIL import Image                                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
from infer_opt import K_HIRES, TX, cfg_for                         # noqa: E402

G, D, ND, K = 64, 64, 3, K_HIRES


# --------------------------------------------------------------------------- #
# decoder forte (cópia de opt/pipeline2x/sample_land.py)
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class StrongDec(nn.Module):
    def __init__(self, ch=160, nres=2):
        super().__init__()
        self.inp = nn.Conv2d(D, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(ND):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


# --------------------------------------------------------------------------- #
# métricas (mesmas do exp2)
# --------------------------------------------------------------------------- #
def psnr(a, b):
    return -10.0 * math.log10(max(F.mse_loss(a, b).item(), 1e-12))


def grad_rms(x):
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return (dx.square().mean(dim=(1, 2, 3)) + dy.square().mean(dim=(1, 2, 3))).clamp_min(0).sqrt()


def hf_ratio(a, b):
    return (grad_rms(a) / grad_rms(b).clamp_min(1e-8)).mean().item()


def code_acc(pred, real):
    return (pred == real).float().mean().item()


def entropy(logits):
    p = torch.softmax(logits.float(), -1)
    return float(-(p * (p + 1e-12).log()).sum(-1).mean().item())


# --------------------------------------------------------------------------- #
class Refiner:
    """Amostragem hierárquica + refinamento mascarado da última escala."""

    def __init__(self, net, cf):
        self.net = net
        self.scales = list(cf["scales"])
        self.lsum = cf["lsum"]
        self.offs = []
        o = 0
        for s in self.scales:
            self.offs.append(o)
            o += s * s
        self.dev = net.tok.weight.device
        self.dt = net.tok.weight.dtype
        self.K = K
        m = getattr(net, "mask", None)
        self.mask_emb = (m.detach() if m is not None else net.tok.weight[self.K].detach())

    # -- blocos ------------------------------------------------------------
    def _cls(self, B):
        n = self.net
        return (n.tok.weight[self.K] + n.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1).to(self.dt)

    def _prefix_emb(self, codes):
        n = self.net
        if codes.shape[1] == 0:
            return self._cls(codes.shape[0])
        e = n.tok(codes) + n.lev(n.lev_table[:codes.shape[1]])[None] \
            + n.pos(n.pos_ids[1:codes.shape[1] + 1])[None]
        return torch.cat([self._cls(codes.shape[0]), e], 1)

    def _mask(self, P, Q):
        m = torch.zeros(P + Q, P + Q, device=self.dev, dtype=self.dt)
        m[:P, :P] = torch.triu(torch.full((P, P), float("-inf"), device=self.dev, dtype=self.dt),
                               diagonal=1)
        m[:P, P:] = float("-inf")
        return m

    def _run(self, x, mask):
        return self.net.ln(self.net.blocks(x, mask=mask))

    def _sample(self, logits, temp, greedy, topk=0):
        if greedy:
            return logits.argmax(-1)
        if topk > 0:
            v, _ = torch.topk(logits, topk, dim=-1)
            logits = logits.masked_fill(logits < v[..., -1:], float("-inf"))
        return torch.multinomial(torch.softmax(logits / max(temp, 1e-5), -1), 1).squeeze(-1)

    def _q_fine(self, up_codes, cur=None, masked=None):
        """embedding das queries da escala fina (up do grosso, ou código atual/máscara)."""
        n = self.net
        s, Ls = self.scales[-1], self.scales[-1] ** 2
        off = self.offs[-1]
        if cur is None:
            e = n.tok(up_codes)
        else:
            e = n.tok(cur)
            mt = self.mask_emb.view(1, 1, -1).expand_as(e).to(e.dtype)
            e = torch.where(masked.unsqueeze(-1), mt, e)
        return e + n.lev(n.lev_table[off:off + Ls])[None] \
            + n.pos(n.pos_ids[off + 1:off + 1 + Ls])[None]

    def _up(self, codes, B, sp, s):
        return F.interpolate(codes.reshape(B, sp, sp).float()[:, None],
                             size=(s, s), mode="nearest")[:, 0].reshape(B, -1).long()

    def fine_logits(self, coarse, cur, masked):
        pre = self._prefix_emb(coarse)
        P = pre.shape[1]
        Ls = self.scales[-1] ** 2
        q = self._q_fine(None, cur, masked)
        h = self._run(torch.cat([pre, q], 1), self._mask(P, Ls))
        return self.net.head(h)[:, P:]

    # -- geração -----------------------------------------------------------
    @torch.no_grad()
    def sample_coarse(self, B, temp, greedy, topk=0, seed=None):
        n = self.net
        if seed is not None:
            torch.manual_seed(seed)
        codes = [None] * (len(self.scales) - 1)
        h = self._run(self._cls(B), None)
        codes[0] = self._sample(n.head(h)[:, 0], temp, greedy, topk).reshape(B, 1)
        for si in range(1, len(self.scales) - 1):
            s = self.scales[si]
            Ls = s * s
            pre = self._prefix_emb(torch.cat(codes[:si], 1))
            up = self._up(codes[si - 1], B, self.scales[si - 1], s)
            q = (n.tok(up) + n.lev(n.lev_table[self.offs[si]:self.offs[si] + Ls])[None]
                 + n.pos(n.pos_ids[self.offs[si] + 1:self.offs[si] + 1 + Ls])[None])
            P = pre.shape[1]
            h = self._run(torch.cat([pre, q], 1), self._mask(P, Ls))
            codes[si] = self._sample(n.head(h)[:, P:].reshape(-1, K), temp, greedy, topk).reshape(B, Ls)
        return torch.cat(codes, 1)

    @torch.no_grad()
    def fine_one_shot(self, coarse, temp, greedy, topk=0, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        B = coarse.shape[0]
        pre = self._prefix_emb(coarse)
        P = pre.shape[1]
        Ls = self.scales[-1] ** 2
        up = self._up(coarse[:, self.offs[-2]:], B, self.scales[-2], self.scales[-1])
        h = self._run(torch.cat([pre, self._q_fine(up)], 1), self._mask(P, Ls))
        lg = self.net.head(h)[:, P:]
        cur = self._sample(lg.reshape(-1, K), temp, greedy, topk).reshape(B, Ls)
        return cur, lg

    @torch.no_grad()
    def fine_refine(self, coarse, cur, logits, rounds, temp, frac0, frac1,
                    greedy=False, topk=0, start="oneshot"):
        """cur/logits: saída do one-shot. rounds=0 devolve o baseline.

        start="mask": ignora o one-shot e começa com TODAS as posições mascaradas
        (é o modo para o checkpoint fine-tunado; o one-shot usa `up`, que não é
        treinado no fine-tune mascarado).
        """
        if rounds <= 0:
            return cur, []
        B, Ls = cur.shape
        if start == "mask":
            m0 = torch.ones_like(cur, dtype=torch.bool)
            logits = self.fine_logits(coarse, cur, m0)
            cur = self._sample(logits.reshape(-1, K), temp, greedy, topk).reshape(B, Ls)
        conf = torch.softmax(logits.float(), -1).max(-1).values
        hist = []
        for r in range(rounds):
            frac = frac0 * (frac1 / frac0) ** (r / max(1, rounds - 1))
            k = max(1, int(frac * Ls))
            thr = conf.kthvalue(k, dim=1, keepdim=True).values
            m = conf <= thr
            lg = self.fine_logits(coarse, cur, m)
            new = self._sample(lg.reshape(-1, K), temp, greedy, topk).reshape(B, Ls)
            cur = torch.where(m, new, cur)
            # confiança: atualiza só onde re-amostrou (nas demais mantém a antiga)
            newconf = torch.softmax(lg.float(), -1).max(-1).values
            conf = torch.where(m, newconf, conf)
            hist.append(dict(round=r, frac=round(frac, 3), masked=int(m.sum().item()),
                             acc=float("nan")))
        return cur, hist

    # -- teacher-forced ----------------------------------------------------
    @torch.no_grad()
    def teacher_logits(self, seq):
        n = self.net
        B = seq.shape[0]
        outs = []
        h = self._run(self._cls(B), None)
        outs.append(n.head(h)[:, 0:1])
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            Ls = s * s
            off = self.offs[si]
            pre = self._prefix_emb(seq[:, :off])
            up = self._up(seq[:, self.offs[si - 1]:off], B, self.scales[si - 1], s)
            q = (n.tok(up) + n.lev(n.lev_table[off:off + Ls])[None]
                 + n.pos(n.pos_ids[off + 1:off + 1 + Ls])[None])
            P = pre.shape[1]
            h = self._run(torch.cat([pre, q], 1), self._mask(P, Ls))
            outs.append(n.head(h)[:, P:])
        return outs


# --------------------------------------------------------------------------- #
def build(ckpt, device, dry=False):
    cf = cfg_for(512)
    if dry:
        cb = nn.Embedding(K, D).to(device).eval()
        dec = StrongDec().to(device).eval()
        net = TX(K, cf["scales"], cf["lsum"], d=64, nl=1, nh=2).to(device).eval()
        return net, cf, cb, dec

    from huggingface_hub import hf_hub_download
    tok = os.environ["HF_TOKEN"]
    repo = "jyrrj/ncm-checkpoints"

    sd = torch.load(hf_hub_download(repo, "hiresvq_512.pt", repo_type="dataset", token=tok),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(K, D).to(device).eval()
    cb.load_state_dict({"weight": sd["codebook.weight"]})

    sdd = torch.load(hf_hub_download(repo, "hiresvq_512_strong.pt", repo_type="dataset", token=tok),
                     map_location="cpu", weights_only=False)
    dec = StrongDec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(device).eval()
    dec.load_state_dict(sdd["dec"])

    cf = cfg_for(512)
    net = TX(K, cf["scales"], cf["lsum"], d=1024, nl=16, nh=16)
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        txsd = ck.get("tx", ck)
        if "mask" in txsd:
            net.mask = nn.Parameter(txsd["mask"].clone())
        miss, unexp = net.load_state_dict(txsd, strict=False)
        print("ckpt %s step %s | missing %d unexpected %d"
              % (ckpt, ck.get("step"), len(miss), len(unexp)), flush=True)
        if any("mask" in k for k in miss):
            print("  (checkpoint sem `mask` -> usando CLS como máscara)", flush=True)
    elif ckpt:
        print("AVISO: ckpt local não encontrado (%s); pesos aleatórios" % ckpt, flush=True)
    net.to(device).eval()
    return net, cf, cb, dec


def to_img(codes, cb, dec, bs=8):
    out = []
    with torch.no_grad():
        for i in range(0, len(codes), bs):
            z = cb(codes[i:i + bs].long()).reshape(-1, G, G, D).permute(0, 3, 1, 2)
            out.append(dec(z.float()).clamp(0, 1))
    return torch.cat(out)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="hirespar_512_landpure.pt")
    ap.add_argument("--val", default="val_landpure.npy")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4, help="chunk de batch na atenção da escala 64")
    ap.add_argument("--temp-coarse", type=float, default=0.70)
    ap.add_argument("--temp-fine", type=float, default=0.90)
    ap.add_argument("--frac0", type=float, default=0.90)
    ap.add_argument("--frac1", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--start", choices=["oneshot", "mask"], default="oneshot",
                    help="mask = use com checkpoint fine-tunado (todas mascaradas na rodada 0)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--free", type=int, default=4, help="imagens de geração livre")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="exp/out_a")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    net, cf, cb, dec = build(args.ckpt, dev, dry=args.dry_run)
    rf = Refiner(net, cf)
    res = {"ckpt": args.ckpt, "rounds": args.rounds, "temp_coarse": args.temp_coarse,
           "temp_fine": args.temp_fine, "frac0": args.frac0, "frac1": args.frac1}

    if args.dry_run:
        seq = torch.randint(0, K, (1, cf["lsum"]), device=dev)
        outs = rf.teacher_logits(seq)
        coarse = rf.sample_coarse(1, 0.7, True)
        cur, lg = rf.fine_one_shot(coarse, 0.9, True)
        cur2, _ = rf.fine_refine(coarse, cur, lg, 2, 0.9, 0.5, 0.1)
        print("teacher outs", [tuple(o.shape) for o in outs], "fine", tuple(cur2.shape))
        print("DRY_RUN_OK")
        return

    if not os.path.exists(args.val):
        raise SystemExit("val não encontrado: %s (baixe val_landpure.npy do HF)" % args.val)
    val = np.load(args.val, mmap_mode="r")
    n = min(args.n, len(val))
    seq = torch.from_numpy(np.asarray(val[:n])).long().to(dev)
    Ls = cf["scales"][-1] ** 2
    full = seq

    # ---- D0 item 3: acc/CE/entropia por escala (4 imagens; é indicativo) ----
    try:
        m = min(n, 4)
        outs = rf.teacher_logits(full[:m])
        per = {}
        o = 0
        for si, s in enumerate(cf["scales"]):
            L = s * s
            lg = outs[si].reshape(-1, K)
            tgt = full[:m, o:o + L].reshape(-1)
            per[str(s)] = dict(acc=code_acc(lg.argmax(-1), tgt),
                               ce=float(F.cross_entropy(lg, tgt).item()),
                               H=entropy(lg))
            o += L
        res["teacher_per_scale"] = per
        print("teacher-forced:", json.dumps(per), flush=True)
    except Exception as e:
        res["teacher_error"] = str(e)[:200]
        print("teacher falhou:", str(e)[:160], flush=True)

    # ---- paired: grosso REAL -> fino gerado (one-shot vs refinado) ----
    # B pequeno: a atenção da escala 64 é 5462²; chunk=4 cabe folgado em 96 GB.
    coarse = full[:, :-Ls]
    real_fine = full[:, -Ls:]
    ref_img = to_img(real_fine, cb, dec)
    base_parts, ref_parts, hist = [], [], []
    for i in range(0, n, args.bs):
        c = coarse[i:i + args.bs]
        b, lg = rf.fine_one_shot(c, args.temp_fine, args.greedy, args.topk,
                                 seed=args.seed + i)
        r, h = rf.fine_refine(c, b, lg, args.rounds, args.temp_fine,
                              args.frac0, args.frac1, args.greedy, args.topk,
                              start=args.start)
        base_parts.append(b)
        ref_parts.append(r)
        if h:
            hist = h
    base = torch.cat(base_parts)
    refd = torch.cat(ref_parts)
    img_b = to_img(base, cb, dec)
    img_r = to_img(refd, cb, dec)

    res["paired"] = {
        "one_shot": dict(psnr=psnr(img_b, ref_img), hf=hf_ratio(img_b, ref_img),
                         acc=code_acc(base, real_fine)),
        "refined": dict(psnr=psnr(img_r, ref_img), hf=hf_ratio(img_r, ref_img),
                        acc=code_acc(refd, real_fine)),
        "hist": hist,
    }
    try:
        from exp2_codec_audit import PerceptualProxy
        proxy = PerceptualProxy(dev)
        pn = min(32, n)
        res["paired"]["one_shot"]["lpips_proxy"] = proxy.dist(img_b[:pn], ref_img[:pn])
        res["paired"]["refined"]["lpips_proxy"] = proxy.dist(img_r[:pn], ref_img[:pn])
    except Exception as e:
        res["lpips_error"] = str(e)[:200]
    print("PAIRED one-shot:", json.dumps(res["paired"]["one_shot"]), flush=True)
    print("PAIRED refined :", json.dumps(res["paired"]["refined"]), flush=True)

    # ---- geração livre ------------------------------------------------------
    if args.free > 0:
        f1s, f2s = [], []
        for i in range(0, args.free, args.bs):
            b = min(args.bs, args.free - i)
            cc = rf.sample_coarse(b, args.temp_coarse, args.greedy, args.topk,
                                  seed=args.seed + 7 + i)
            a, lgf = rf.fine_one_shot(cc, args.temp_fine, args.greedy, args.topk,
                                      seed=args.seed + 11 + i)
            z, _ = rf.fine_refine(cc, a, lgf, args.rounds, args.temp_fine,
                                  args.frac0, args.frac1, args.greedy, args.topk,
                                  start=args.start)
            f1s.append(a)
            f2s.append(z)
        f1, f2 = torch.cat(f1s), torch.cat(f2s)
        im1, im2 = to_img(f1, cb, dec), to_img(f2, cb, dec)
        res["free"] = {"hf_one_shot": grad_rms(im1).mean().item(),
                       "hf_refined": grad_rms(im2).mean().item()}
        print("FREE hf one-shot %.4f refined %.4f" % (res["free"]["hf_one_shot"],
                                                      res["free"]["hf_refined"]), flush=True)
    else:
        im1 = im2 = None

    # ---- painel: real | recon | one-shot | refinado (linhas), free se houver --
    try:
        k = min(4, n)
        rows = [torch.cat([ref_img[i] for i in range(k)], 2),
                torch.cat([img_b[i] for i in range(k)], 2),
                torch.cat([img_r[i] for i in range(k)], 2)]
        labels = ["recon_real", "one_shot", "refined"]
        if im1 is not None and len(im1) >= k:
            rows.append(torch.cat([im1[i] for i in range(k)], 2))
            rows.append(torch.cat([im2[i] for i in range(k)], 2))
            labels += ["free_one_shot", "free_refined"]
        g = np.ascontiguousarray(torch.stack(rows).permute(0, 2, 3, 1).cpu().numpy())
        im = Image.new("RGB", (512 * k, 512 * len(rows)), (255, 255, 255))
        for i in range(len(rows)):
            im.paste(Image.fromarray((g[i] * 255).astype("uint8")), (0, i * 512))
        p = os.path.join(args.out, "panel.png")
        im.save(p)
        res["panel"], res["panel_rows"] = p, labels
        print("panel:", p, labels, flush=True)
    except Exception as e:
        print("panel falhou:", str(e)[:120], flush=True)

    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:4000])
    print("EXP1_DONE")


if __name__ == "__main__":
    main()
