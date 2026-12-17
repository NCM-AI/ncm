"""D0 — AUDITORIA DO CODEC: onde nasce o teto de 22,7 dB?

Responde, num único run (~20-40 min numa GPU):
  1. reconstrução com códigos reais (baseline 22,7 dB) -> PSNR/LPIPS-proxy/HF
  2. decode do latente CONTINUO normalizado z/||z|| (sem VQ) -> quanto a quantização custa
  3. k-means ESFÉRICO K=256/512/1024/2048 (mesma métrica do codebook)
     -> conserta o confundidor do cloud/_vq_rd.py (k-means euclidiano, centroides
        não normalizados, alimentados num decoder treinado na esfera unitária)
  4. sensibilidade: substitui x% dos códigos por códigos errados -> PSNR/HF
  5. utilização do codebook (perplexity) e #códigos mortos

Não treina nada. Não toca no molab. Uso:
  HF_TOKEN=... python exp/exp2_codec_audit.py --n 600 --out exp/out_d0
  python exp/exp2_codec_audit.py --images C:/dados/land --n 300 --out exp/out_d0
  python exp/exp2_codec_audit.py --dry-run          # valida shapes em CPU

Saída: <out>/audit.json + <out>/panel.png (real | recon | z-decode | K=2048).
"""
import argparse
import io
import json
import math
import os
import re
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# --------------------------------------------------------------------------- #
# arquitetura — CÓPIA EXATA de cloud/_vq_rd.py / cloud/dec_strong.py
# (definida aqui para não executar os scripts de treino ao importar)
# --------------------------------------------------------------------------- #
SZ, G, D, ND = 512, 64, 64, 3
K = 256


class VQEnc(nn.Module):
    def __init__(self):
        super().__init__()
        enc = [nn.Conv2d(3, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.GELU()]
        c = 64
        for _ in range(ND - 1):
            enc += [nn.Conv2d(c, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU()]
            c = 128
        enc += [nn.Conv2d(c, D, 1)]
        self.enc = nn.Sequential(*enc)

    def forward(self, x):
        return self.enc(x)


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
# métricas
# --------------------------------------------------------------------------- #
def psnr(a, b):
    return -10.0 * math.log10(max(F.mse_loss(a, b).item(), 1e-12))


def grad_rms(x):
    """energia de gradiente por imagem; x (N,3,H,W) -> (N,)."""
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return (dx.square().mean(dim=(1, 2, 3)) + dy.square().mean(dim=(1, 2, 3))).clamp_min(0).sqrt()


def hf_ratio(a, b):
    """energia de gradiente da imagem 'a' relativa ao real 'b' (média por imagem)."""
    return (grad_rms(a) / grad_rms(b).clamp_min(1e-8)).mean().item()


def lap_var(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=x.device)
    k = k.view(1, 1, 3, 3).expand(3, 1, 3, 3)
    y = F.conv2d(x.reshape(-1, 3, x.shape[-2], x.shape[-1]), k, padding=1, groups=3)
    return y.flatten(1).var(1).mean().item()


class PerceptualProxy(nn.Module):
    """LPIPS-proxy sem o pacote `lpips`: distância de cosseno em 4 estágios do AlexNet.

    Não é o LPIPS oficial (faltam os pesos lineares por camada), mas é monotônico com
    ele e serve para A/B relativo. Se `lpips` estiver instalado, prefira-o.
    """

    def __init__(self, device):
        super().__init__()
        from torchvision.models import AlexNet_Weights, alexnet
        m = alexnet(weights=AlexNet_Weights.DEFAULT).features.to(device).eval()
        # estágios ~ relu1..relu4
        self.slices = nn.ModuleList([m[:2], m[2:5], m[5:8], m[8:10]])
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        h = x * 2.0 - 1.0
        feats = []
        for s in self.slices:
            h = s(h)
            feats.append(F.normalize(h.flatten(2).mean(-1), dim=-1))
        return feats

    @torch.no_grad()
    def dist(self, a, b, size=256):
        # redimensiona os dois lados igualmente (mais rápido; comparação relativa justa)
        if a.shape[-1] != size:
            a = F.interpolate(a, size=(size, size), mode="bilinear", align_corners=False)
            b = F.interpolate(b, size=(size, size), mode="bilinear", align_corners=False)
        fa, fb = self.forward(a), self.forward(b)
        return float(np.mean([(1.0 - (u * v).sum(-1)).mean().item() for u, v in zip(fa, fb)]))


# --------------------------------------------------------------------------- #
# k-means esférico (mesma métrica do codebook: cosseno, centroides unitários)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sph_kmeans(X, k, iters=30, seed=0, chunk=50000, train_n=600000):
    g = torch.Generator(device=X.device).manual_seed(seed)
    n = min(train_n, len(X))
    Xt = X[torch.randperm(len(X), generator=g, device=X.device)[:n]]
    C = F.normalize(Xt[torch.randperm(len(Xt), generator=g, device=X.device)[:k]], dim=-1)
    for _ in range(iters):
        lab = torch.empty(len(Xt), dtype=torch.long, device=X.device)
        for i in range(0, len(Xt), chunk):
            lab[i:i + chunk] = (Xt[i:i + chunk] @ C.t()).argmax(1)
        Cn = torch.zeros_like(C)
        Cn.index_add_(0, lab, Xt)
        cnt = torch.bincount(lab, minlength=k).float()
        dead = (cnt == 0).nonzero().flatten()
        if dead.numel():
            rid = torch.randint(0, len(Xt), (dead.numel(),), device=X.device)
            Cn[dead] = Xt[rid]
            cnt[dead] = 1.0
        C = F.normalize(Cn / cnt[:, None], dim=-1)
    return C


@torch.no_grad()
def assign(X, C, chunk=100000):
    out = torch.empty(len(X), dtype=torch.long, device=X.device)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = (X[i:i + chunk] @ C.t()).argmax(1)
    return out


# --------------------------------------------------------------------------- #
# imagens
# --------------------------------------------------------------------------- #
SCENE = re.compile(r"\b(landscapes?|mountains?|valley|lakes?|rivers?|beaches?|coast(line)?|"
                   r"oceans?|seas?|forests?|woods|deserts?|canyons?|cliffs?|islands?|"
                   r"glaciers?|countryside|meadows?|hills?|scenery|panorama|national park)\b",
                   re.I)


def load_images(n, images_dir=None):
    if images_dir:
        exts = (".jpg", ".jpeg", ".png", ".webp")
        paths = [os.path.join(images_dir, f) for f in sorted(os.listdir(images_dir))
                 if f.lower().endswith(exts)][:n]
        out = []
        for p in paths:
            try:
                out.append(np.asarray(Image.open(p).convert("RGB").resize((SZ, SZ)), np.uint8))
            except Exception:
                pass
        return out
    from huggingface_hub import hf_hub_download
    tok = os.environ["HF_TOKEN"]
    out = []
    for shard_i in range(60):
        f = "cc12m-train-%04d.tar" % shard_i
        try:
            p = hf_hub_download("pixparse/cc12m-wds", f, repo_type="dataset", token=tok)
        except Exception:
            continue
        pending = None
        with tarfile.open(p, "r|") as t:
            for m in t:
                low = m.name.lower()
                if low.endswith((".jpg", ".jpeg", ".png")):
                    pending = t.extractfile(m).read()
                elif low.endswith(".json") and pending is not None:
                    try:
                        cap = json.loads(t.extractfile(m).read()).get("caption") or ""
                    except Exception:
                        cap = ""
                    if SCENE.search(cap):
                        try:
                            out.append(np.asarray(Image.open(io.BytesIO(pending)).convert("RGB")
                                                  .resize((SZ, SZ)), np.uint8))
                        except Exception:
                            pass
                    pending = None
                    if len(out) >= n:
                        break
        os.remove(p)
        if len(out) >= n:
            break
        print("  pool %d" % len(out), flush=True)
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--images", default="")
    ap.add_argument("--out", default="exp/out_d0")
    ap.add_argument("--ks", default="256,512,1024,2048")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="só valida shapes em CPU")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    if args.dry_run:
        e = VQEnc().to(dev).eval()
        d = StrongDec().to(dev).eval()
        x = torch.rand(2, 3, SZ, SZ, device=dev)
        with torch.no_grad():
            z = e(x).permute(0, 2, 3, 1)
            print("enc", tuple(z.shape), "dec", tuple(d(z.permute(0, 3, 1, 2)).shape))
        print("DRY_RUN_OK")
        return

    from huggingface_hub import hf_hub_download
    tok = os.environ["HF_TOKEN"]
    repo = "jyrrj/ncm-checkpoints"

    # encoder + codebook (VQ)
    sd = torch.load(hf_hub_download(repo, "hiresvq_512.pt", repo_type="dataset", token=tok),
                    map_location="cpu", weights_only=False)["vq"]
    enc = VQEnc().to(dev).eval()
    enc.load_state_dict({k: v for k, v in sd.items() if k.startswith("enc.")})
    cb = nn.Embedding(K, D).to(dev).eval()
    cb.load_state_dict({"weight": sd["codebook.weight"]})
    CB = F.normalize(cb.weight.detach(), dim=-1)

    # decoder forte
    sdd = torch.load(hf_hub_download(repo, "hiresvq_512_strong.pt", repo_type="dataset", token=tok),
                     map_location="cpu", weights_only=False)
    dec = StrongDec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(dev).eval()
    dec.load_state_dict(sdd["dec"])
    print("decoder forte: step=%s ch=%s nres=%s"
          % (sdd.get("step"), sdd.get("dec_ch"), sdd.get("dec_nres")), flush=True)

    t0 = time.time()
    imgs = load_images(args.n, args.images or None)
    if len(imgs) < 8:
        raise SystemExit("poucas imagens (%d) — use --images ou cheque o HF_TOKEN" % len(imgs))
    X = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
    n = len(X)
    print("imgs %d (%.0fs)" % (n, time.time() - t0), flush=True)

    @torch.no_grad()
    def fwd_enc(x, bs):
        out = []
        for i in range(0, len(x), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out.append(enc(x[i:i + bs]).permute(0, 2, 3, 1).float())
        return torch.cat(out)

    @torch.no_grad()
    def fwd_dec(e, bs):
        out = []
        for i in range(0, len(e), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out.append(dec(e[i:i + bs].permute(0, 3, 1, 2)).float().clamp(0, 1))
        return torch.cat(out)

    z = fwd_enc(X, args.batch)                      # N,64,64,64
    Z = z.reshape(-1, D)
    print("latentes %d x %d" % (len(Z), D), flush=True)

    res = {"n_img": n, "decoder": {"step": sdd.get("step"),
                                   "ch": sdd.get("dec_ch"),
                                   "nres": sdd.get("dec_nres")}, "runs": {}}
    pan = {}

    # 1) baseline: codebook EMA (cosseno)
    q0 = assign(Z, CB)
    rec0 = fwd_dec(CB[q0].reshape(-1, G, G, D), args.batch)
    res["runs"]["ema_K256"] = dict(psnr=psnr(rec0, X), hf=hf_ratio(rec0, X),
                                   lapvar=lap_var(rec0))
    pan["recon"] = rec0
    print("EMA K=256   PSNR %.2f  HF %.3f" % (res["runs"]["ema_K256"]["psnr"],
                                             res["runs"]["ema_K256"]["hf"]), flush=True)

    # 2) decode do latente contínuo normalizado (sem quantização)
    zn = F.normalize(z, dim=-1)
    recz = fwd_dec(zn, args.batch)
    res["runs"]["z_norm"] = dict(psnr=psnr(recz, X), hf=hf_ratio(recz, X), lapvar=lap_var(recz))
    pan["z_norm"] = recz
    print("z/||z||     PSNR %.2f  HF %.3f" % (res["runs"]["z_norm"]["psnr"],
                                             res["runs"]["z_norm"]["hf"]), flush=True)
    del recz, zn
    torch.cuda.empty_cache() if dev.type == "cuda" else None

    # 3) k-means esférico — controle K=256 + 512/1024/2048
    for k in [int(s) for s in args.ks.split(",") if s.strip()]:
        t = time.time()
        C = sph_kmeans(Z, k)
        q = assign(Z, C)
        rec = fwd_dec(C[q].reshape(-1, G, G, D), args.batch)
        hist = torch.bincount(q, minlength=k).float()
        p = hist / hist.sum()
        perp = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
        dead = int((hist == 0).sum().item())
        res["runs"]["sphk_K%d" % k] = dict(psnr=psnr(rec, X), hf=hf_ratio(rec, X),
                                           lapvar=lap_var(rec), perplexity=perp,
                                           dead_codes=dead, sec=round(time.time() - t, 1))
        if k == 2048:
            pan["sphk2048"] = rec
        print("sphk K=%-5d PSNR %.2f  HF %.3f  ppl %.0f  dead %d (%.0fs)"
              % (k, res["runs"]["sphk_K%d" % k]["psnr"], res["runs"]["sphk_K%d" % k]["hf"],
                 perp, dead, time.time() - t), flush=True)
        del rec, C, q
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    # 4) sensibilidade do decoder a erros de código
    rng = torch.Generator(device=dev).manual_seed(0)
    for frac in (0.05, 0.10, 0.20, 0.40):
        qb = q0.clone()
        m = torch.rand(len(qb), generator=rng, device=dev) < frac
        qb[m] = torch.randint(0, K, (int(m.sum()),), generator=rng, device=dev)
        rec = fwd_dec(CB[qb].reshape(-1, G, G, D), args.batch)
        res["runs"]["corrupt_%02d" % int(frac * 100)] = dict(
            psnr=psnr(rec, X), hf=hf_ratio(rec, X))
        print("corrupt %2d%%  PSNR %.2f  HF %.3f" % (frac * 100,
                                                     res["runs"]["corrupt_%02d" % int(frac * 100)]["psnr"],
                                                     res["runs"]["corrupt_%02d" % int(frac * 100)]["hf"]), flush=True)
        del rec, qb
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    # 5) LPIPS-proxy (128 imagens; é o mais caro)
    try:
        proxy = PerceptualProxy(dev)
        pn = min(128, n)
        Xp = X[:pn]
        recs = {"ema_K256": rec0[:pn]}
        if pan.get("z_norm") is not None:
            recs["z_norm"] = pan["z_norm"][:pn]
        if pan.get("sphk2048") is not None:
            recs["sphk_K2048"] = pan["sphk2048"][:pn]
        for nm, r in recs.items():
            res["runs"].setdefault(nm, {})["lpips_proxy"] = proxy.dist(r, Xp)
        print("LPIPS-proxy ok (%d imgs)" % pn, flush=True)
    except Exception as e:
        res["lpips_error"] = str(e)[:200]
        print("LPIPS-proxy indisponível: %s" % str(e)[:120], flush=True)

    # painel
    try:
        cols = [X, rec0]
        labels = ["real", "recon(K256)"]
        if pan.get("z_norm") is not None:
            cols.append(pan["z_norm"]); labels.append("z/||z||")
        if pan.get("sphk2048") is not None:
            cols.append(pan["sphk2048"]); labels.append("sphk2048")
        r = min(4, n)
        rows = []
        for c in cols:
            rows.append(torch.cat([c[i] for i in range(r)], 2))
        grid = np.ascontiguousarray(torch.stack(rows).permute(0, 2, 3, 1).cpu().numpy())
        im = Image.new("RGB", (SZ * r, SZ * len(rows)), (255, 255, 255))
        for i in range(len(rows)):
            im.paste(Image.fromarray((grid[i] * 255).astype("uint8")), (0, i * SZ))
        p = os.path.join(args.out, "panel.png")
        im.save(p)
        res["panel"] = p
        res["panel_rows"] = labels
        print("panel:", p, labels, flush=True)
    except Exception as e:
        print("panel falhou:", str(e)[:120], flush=True)

    with open(os.path.join(args.out, "audit.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:4000])
    print("D0_DONE")


if __name__ == "__main__":
    main()
