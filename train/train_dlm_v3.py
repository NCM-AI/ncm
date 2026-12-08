"""DLM de TEXTO v3 — difusao discreta (estado absorvente) sobre tokens GPT-2, com DDP (4x A10G),
contexto P=512 (prefixo limpo) + T=256 (alvo ruidoso), e mistura de dados:
  - base LM: stream de texto real (FineWeb-Edu + codigo + instrucoes)
  - skills: registros (prompt -> resposta) de JSON / tool calling / lost-in-the-middle

Novidades vs v2:
  * DDP (nproc_per_node=4), loss por AMOSTRA (nao por token) -> skills nao se diluem
  * prompt left-padded a P (permite prompts curtos de instrucao)
  * tie embeddings opcional -> 124M == gpt2
  * checkpoints atomicos + eval de held-out (acc por t, ELBO bpt, amostras)
  * bench embutido (DLM_BENCH_ONLY=1)

Uso: torchrun --standalone --nproc_per_node=4 train/train_dlm_v3.py <steps>
"""
import json
import math
import os
import sys
import time
from contextlib import nullcontext

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HOME = os.path.expanduser("~")


def env(k, d):
    return os.environ.get(k, d)


NCM = env("NCM", HOME + "/ncm")
if os.path.isdir(NCM):
    sys.path.insert(0, NCM)
    os.chdir(NCM)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.suppress_errors = True
except Exception:
    pass

VOCAB = 50257
MASK = 50257
PAD = 50256

RANK = int(env("RANK", "0"))
WORLD = int(env("WORLD_SIZE", "1"))
LOCAL = int(env("LOCAL_RANK", "0"))
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else int(env("DLM_STEPS", "60000"))
D = int(env("DLM_D", "768")); NL = int(env("DLM_NL", "12")); NH = int(env("DLM_NH", "12"))
PL = int(env("DLM_P", "384")); TL = int(env("DLM_T", "384"))
DROP = float(env("DLM_DROP", "0.1"))
TIE = env("DLM_TIE", "1") == "1"
BS = int(env("DLM_BS", "16")); ACCUM = int(env("DLM_ACCUM", "1"))
LR = float(env("DLM_LR", "3e-4")); WARMUP = int(env("DLM_WARMUP", "1500"))
LR_SCHED = env("DLM_LR_SCHED", "cosine").lower()
WD = float(env("DLM_WD", "0.01"))
AMP = env("DLM_AMP", "bf16").lower()
COMPILE = env("DLM_COMPILE", "1") == "1"
EVAL = int(env("DLM_EVAL", "4000"))
SAVE_EVERY = int(env("DLM_SAVE_EVERY", "2000"))
MINUTES = float(env("DLM_MINUTES", "600"))
OUT = env("DLM_OUT", "/out/runV3")
WORKERS = int(env("DLM_WORKERS", "4"))
CFG_DROP = float(env("DLM_CFG_DROP", "0.1"))
LW = env("DLM_LW", "none").lower()
BASE_PATH = env("DLM_BASE", "/tmp/base.bin")
SKILLS_DIR = env("DLM_SKILLS", "/tmp/skills")
SKILL_FRAC = float(env("DLM_SKILL_FRAC", "0.16"))
STRIDE = int(env("DLM_STRIDE", str(min(256, TL))))
RESUME = env("DLM_RESUME", "")
N_EVAL = int(env("DLM_NEVAL", "64"))
GENN = int(env("DLM_GENN", "8"))
KSTEP = int(env("DLM_K", "32"))
TEMP = float(env("DLM_TEMP", "1.0"))
REP = float(env("DLM_REP", "1.1"))
CFG = float(env("DLM_CFG", "0.0"))
TOPK = int(env("DLM_TOPK", "0"))
TOPP = float(env("DLM_TOPP", "1.0"))

os.makedirs(OUT, exist_ok=True)
is_main = RANK == 0
USE_CUDA = torch.cuda.is_available() and env("DLM_CPU", "0") != "1"
AMP_DEV = "cuda" if USE_CUDA else "cpu"
if WORLD > 1 and USE_CUDA:
    dist.init_process_group("nccl", rank=RANK, world_size=WORLD,
                            device_id=torch.device("cuda", LOCAL))
if USE_CUDA:
    torch.cuda.set_device(LOCAL)
dev = torch.device("cuda", LOCAL) if USE_CUDA else torch.device("cpu")


def log(*a):
    if is_main:
        try:
            print(*a, flush=True)
        except Exception:
            print(str(a[0] if a else "").encode("ascii", "replace").decode() if a else "", flush=True)


# ---------------- tokenizer GPT-2 offline (Python puro) ----------------
def _read_maybe_dir(path):
    if os.path.isdir(path):
        return b"".join(open(os.path.join(path, p), "rb").read() for p in sorted(os.listdir(path)))
    return open(path, "rb").read()


def _gpt2_byte_decoder():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) +
          list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_ID2S = {}


def _load_gpt2():
    global _ID2S
    for d in [env("DLM_GPT2", ""), "/tmp/gpt2", "/data/gpt2"]:
        if not d:
            continue
        vj = os.path.join(d, "vocab.json")
        if os.path.exists(vj):
            try:
                _ID2S = {int(i): s for s, i in json.loads(_read_maybe_dir(vj).decode("utf-8")).items()}
                log("gpt2 offline vocab", vj, len(_ID2S))
                return True
            except Exception as e:
                log("vocab falhou", str(e)[:80])
    return False


_BD = _gpt2_byte_decoder()
_HAVE_TOK = _load_gpt2()


def decode(ids):
    ids = [int(x) for x in ids if int(x) not in (PAD, MASK)]
    if not _HAVE_TOK:
        return " ".join(str(i) for i in ids)
    s = "".join(_ID2S.get(i, "") for i in ids)
    return bytes(_BD.get(c, ord(c) & 0xFF) for c in s).decode("utf-8", errors="replace")


# ---------------- modelo ----------------
class DLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.P = PL
        self.wte = nn.Embedding(VOCAB + 1, D)
        self.wpe = nn.Embedding(PL + TL, D)
        self.temb = nn.Sequential(nn.Linear(1, D), nn.GELU(), nn.Linear(D, D))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(D, NH, 4 * D, batch_first=True,
                                  norm_first=True, dropout=DROP, activation="gelu") for _ in range(NL)])
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, bias=False) if not TIE else None
        # init estilo GPT-2: OBRIGATORIO quando ha tying (senao o head herda std=1 do
        # embedding de entrada -> logits com std ~28 -> CE inicial ~45 e aprendizado trava
        # no otimo unigram). Ver docs/RELATORIO-DLM-TEXTO-v3.md secao 7.
        self.apply(self._init)
        nn.init.normal_(self.wpe.weight, 0.0, 0.01)
        for blk in self.blocks:
            nn.init.normal_(blk.self_attn.out_proj.weight, 0.0, 0.02 / math.sqrt(2 * NL))
            nn.init.normal_(blk.linear2.weight, 0.0, 0.02 / math.sqrt(2 * NL))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def hidden(self, seq, t):
        L = seq.shape[1]
        x = self.wte(seq) + self.wpe(torch.arange(L, device=seq.device))[None] + \
            self.temb(t.view(-1, 1)).unsqueeze(1)
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x[:, self.P:])

    def logits(self, h):
        if self.head is None:
            return F.linear(h, self.wte.weight[:VOCAB])
        return self.head(h)

    def forward_all(self, seq, t):
        return self.logits(self.hidden(seq, t))

    def logits_range(self, seq, t, a, b):
        return self.logits(self.hidden(seq, t)[:, a:b])


model = DLM().to(dev)
if RESUME and os.path.exists(RESUME):
    sd = torch.load(RESUME, map_location="cpu", weights_only=False)
    m = sd.get("model", sd)
    missing = model.load_state_dict(m, strict=False)
    log("RESUME %s step=%s missing=%s" % (RESUME, sd.get("step", "?"), str(missing)[:120]))
N_PARAM = sum(p.numel() for p in model.parameters())
log("params %.2fM | D=%d NL=%d NH=%d tie=%s P=%d T=%d BS=%d x accum %d x world %d" %
    (N_PARAM / 1e6, D, NL, NH, TIE, PL, TL, BS, ACCUM, WORLD))

model_raw = model
hidden_fn = model_raw.hidden
if COMPILE:
    try:
        hidden_fn = torch.compile(model_raw.hidden, dynamic=False)
        log("torch.compile(hidden) ON")
    except Exception as e:
        log("compile wrap falhou", str(e)[:80])

if WORLD > 1:
    model = nn.parallel.DistributedDataParallel(model_raw, device_ids=[LOCAL], find_unused_parameters=False)

# ---------------- dados ----------------
class MixedDS(torch.utils.data.Dataset):
    """base stream (contiguo) + registros de skills com spans (prefixo/target controlados)."""

    def __init__(self, base_path, skills_dir, P, T, stride, skill_frac):
        self.P, self.T = P, T
        self.stride = stride
        self.base = np.memmap(base_path, dtype=np.uint16, mode="r")
        self.nB = max(1, (len(self.base) - P - T) // stride)
        try:
            self.sp = np.load(os.path.join(skills_dir, "spans.npy"))
            self.sk = np.memmap(os.path.join(skills_dir, "tokens.bin"), dtype=np.uint16, mode="r")
            if len(self.sp) == 0:
                raise ValueError("empty spans")
        except Exception as e:
            print("SKILLS ausente/ruim (%s) -> fallback 1 span no base" % str(e)[:60], flush=True)
            self.sp = np.array([[0, P, P + T]], dtype=np.int32)
            self.sk = self.base
        self.nS = len(self.sp)
        self.rep = max(1, int(round(skill_frac * self.nB / max(self.nS, 1))))
        self.n = self.nB + self.rep * self.nS

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        P, T = self.P, self.T
        if i < self.nB:
            s = i * self.stride
            p = self.base[s:s + P].astype(np.int64)
            t = self.base[s + P:s + P + T].astype(np.int64)
            v = np.ones(T, dtype=np.float32)
            return p, t, v
        j = (i - self.nB) % self.nS
        a, b, c = self.sp[j]
        pr = self.sk[a:b].astype(np.int64)
        if len(pr) > P:
            pr = pr[-P:]
        tg = self.sk[b:min(c, b + T)].astype(np.int64)
        p = np.full(P, PAD, dtype=np.int64)
        p[P - len(pr):] = pr
        t = np.full(T, PAD, dtype=np.int64)
        t[:len(tg)] = tg
        v = np.zeros(T, dtype=np.float32)
        v[:len(tg)] = 1
        return p, t, v


def collate(b):
    return (torch.from_numpy(np.stack([x[0] for x in b])),
            torch.from_numpy(np.stack([x[1] for x in b])),
            torch.from_numpy(np.stack([x[2] for x in b])))


ds = MixedDS(BASE_PATH, SKILLS_DIR, PL, TL, STRIDE, SKILL_FRAC)
log("dataset: base windows=%d skills=%d rep=%d total=%d (skill frac ~%.2f)" %
    (ds.nB, ds.nS, ds.rep, len(ds), ds.rep * ds.nS / len(ds)))
dl = torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=True, num_workers=WORKERS,
                                 pin_memory=True, drop_last=True, collate_fn=collate,
                                 persistent_workers=(WORKERS > 0),
                                 prefetch_factor=(4 if WORKERS > 0 else None))

# held-out: ultimas N_EVAL janelas do stream base
_evs = []
for i in range(ds.nB - N_EVAL, ds.nB):
    s = int(i) * STRIDE
    _evs.append(torch.from_numpy(np.concatenate([
        ds.base[s:s + PL].astype(np.int64),
        ds.base[s + PL:s + PL + TL].astype(np.int64)])))
_ev = torch.stack(_evs).to(dev)
EVP, EVT = _ev[:, :PL], _ev[:, PL:]
EVM = (EVT != PAD)
log("held-out %d janelas | max idx %d" % (N_EVAL, ds.nB - 1))

_opt_kw = dict(lr=LR, betas=(0.9, 0.95), weight_decay=WD)
if env("DLM_OPT", "fused") == "fused":
    try:
        opt = torch.optim.AdamW(model_raw.parameters(), fused=True, **_opt_kw)
        log("AdamW fused ON")
    except Exception:
        opt = torch.optim.AdamW(model_raw.parameters(), **_opt_kw)
else:
    opt = torch.optim.AdamW(model_raw.parameters(), **_opt_kw)


def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / max(1, WARMUP)
    if LR_SCHED == "const":
        return LR
    return LR * (0.10 + 0.90 * 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(1, STEPS - WARMUP))))


AMP_DTYPE = {"fp16": torch.float16, "fp32": torch.float32}.get(AMP, torch.bfloat16)
SCALER = torch.amp.GradScaler(AMP_DEV, enabled=(AMP == "fp16"))


def make_batch(prompt, target, valid):
    B = target.shape[0]
    tt = torch.rand(B, device=dev)
    m = (torch.rand_like(target, dtype=torch.float32) < tt[:, None]) & (valid > 0)
    # garante >=1 posicao mascarada por amostra
    any_m = m.any(1, keepdim=True)
    fix = (~any_m) & (valid > 0)
    m = m | fix
    ans = torch.where(m, torch.full_like(target, MASK), target)
    if CFG_DROP > 0:
        drop = (torch.rand(B, 1, device=dev) < CFG_DROP)
        prompt = torch.where(drop, torch.full_like(prompt, PAD), prompt)
    return torch.cat([prompt, ans], 1), tt, m, target


def compute_loss(seq, tt, m, target):
    with torch.autocast(AMP_DEV, dtype=AMP_DTYPE):
        h = hidden_fn(seq, tt)
        hm = h[m]
        lg = model_raw.logits(hm).float()
    ce = F.cross_entropy(lg, target[m], reduction="none")
    if LW == "invt":
        w = (1.0 / tt.clamp_min(0.02))[:, None].expand_as(m)[m]
        ce = ce * w
    else:
        w = None
    B = target.shape[0]
    bs = m.nonzero(as_tuple=False)[:, 0]
    sums = torch.zeros(B, device=ce.device).index_add_(0, bs, ce)
    if w is not None:
        cnts = torch.zeros(B, device=ce.device).index_add_(0, bs, w)
    else:
        cnts = torch.zeros(B, device=ce.device).index_add_(0, bs, torch.ones_like(ce))
    return (sums / cnts.clamp_min(1e-6)).mean(), ce.mean().item()


# ---------------- sampler ----------------
@torch.no_grad()
def sample(prefix, Tcur=None, K=None, temp=None, cfg=None, rep=None, topk=None, topp=None, greedy=False):
    Tcur = TL if Tcur is None else Tcur
    K = KSTEP if K is None else K
    tp = TEMP if temp is None else temp
    cg = CFG if cfg is None else cfg
    rp = REP if rep is None else rep
    tk = TOPK if topk is None else topk
    tpp = TOPP if topp is None else topp
    B = prefix.shape[0]
    ans = torch.full((B, Tcur), MASK, device=dev, dtype=torch.long)
    nullp = torch.full_like(prefix, PAD)
    for r in range(K):
        tglob = (ans == MASK).float().mean(1).clamp_min(1e-4)
        seq = torch.cat([prefix, ans], 1)
        with torch.autocast(AMP_DEV, dtype=AMP_DTYPE):
            lg = model_raw.logits_range(seq, tglob, 0, Tcur).float()
            if cg > 0:
                lgu = model_raw.logits_range(torch.cat([nullp, ans], 1), tglob, 0, Tcur).float()
        if cg > 0:
            lg = lgu + cg * (lg - lgu)
        if rp and rp > 0:
            idx = ans.clamp(0, VOCAB - 1)
            seen = (ans != MASK).float()
            cnt = torch.zeros(B, VOCAB, device=dev)
            cnt.scatter_add_(1, idx, seen)
            lg = lg - rp * cnt[:, None, :]
        lg = lg / max(tp, 1e-3)
        if tk and tk > 0:
            k = min(int(tk), lg.shape[-1])
            kth = lg.topk(k, dim=-1).values[..., -1:]
            lg = lg.masked_fill(lg < kth, float("-inf"))
        if tpp and tpp < 1.0:
            sl, si = torch.sort(lg, dim=-1, descending=True)
            sp = torch.softmax(sl, -1)
            cum = sp.cumsum(-1) - sp
            sl = sl.masked_fill(cum >= tpp, float("-inf"))
            lg = torch.full_like(lg, float("-inf")).scatter(-1, si, sl)
        probs = torch.softmax(lg, -1)
        if greedy:
            pred = probs.argmax(-1)
        else:
            pred = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).view(B, Tcur)
        conf = probs.gather(-1, pred[..., None]).squeeze(-1)
        cur_ok = ans != MASK
        cur_conf = probs.gather(-1, ans.clamp(0, VOCAB - 1)[..., None]).squeeze(-1)
        conf_all = torch.where(cur_ok, cur_conf, conf)
        val = torch.where(cur_ok, ans, pred)
        prog = 1 - math.cos(math.pi / 2 * (r + 1) / K)
        n_keep = max(1, min(Tcur, int(round(Tcur * prog))))
        topi = conf_all.topk(n_keep, dim=1).indices
        new = torch.full((B, Tcur), MASK, device=dev, dtype=torch.long)
        new.scatter_(1, topi, val.gather(1, topi))
        ans = new
    return ans


@torch.no_grad()
def acc_by_t(ts=(0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9), reps=2, bsz=16):
    model_raw.eval()
    out = {}
    for tt in ts:
        acc = 0.0
        for _ in range(reps):
            correct = 0; total = 0
            for i0 in range(0, EVP.shape[0], bsz):
                p = EVP[i0:i0 + bsz]; tgt = EVT[i0:i0 + bsz]; vm = EVM[i0:i0 + bsz]
                t = torch.full((p.shape[0],), tt, device=dev)
                m = (torch.rand_like(tgt, dtype=torch.float32) < tt) & vm
                if m.sum() == 0:
                    continue
                ans = torch.where(m, torch.full_like(tgt, MASK), tgt)
                with torch.autocast(AMP_DEV, dtype=AMP_DTYPE):
                    lg = model_raw.logits(model_raw.hidden(torch.cat([p, ans], 1), t)[m]).float()
                pred = lg.argmax(-1)
                correct += (pred == tgt[m]).sum().item(); total += int(m.sum())
            acc += correct / max(total, 1)
        out[tt] = acc / reps
    model_raw.train()
    return out


@torch.no_grad()
def bpt(out_elbo=True):
    """ELBO 1/t (upper bound NLL) e CE plana, em bpt."""
    model_raw.eval()
    el = 0.0; ed = 0; fl = 0.0; fd = 0
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        for _ in range(3):
            for i0 in range(0, EVP.shape[0], 16):
                p = EVP[i0:i0 + 16]; tgt = EVT[i0:i0 + 16]; vm = EVM[i0:i0 + 16]
                tt = torch.full((p.shape[0],), t, device=dev)
                m = (torch.rand_like(tgt, dtype=torch.float32) < t) & vm
                if m.sum() == 0:
                    continue
                ans = torch.where(m, torch.full_like(tgt, MASK), tgt)
                with torch.autocast(AMP_DEV, dtype=AMP_DTYPE):
                    lg = model_raw.logits(model_raw.hidden(torch.cat([p, ans], 1), tt)[m]).float()
                ce = F.cross_entropy(lg, tgt[m], reduction="none")
                el += (1.0 / t) * ce.sum().item(); ed += int(vm.sum())
                fl += ce.sum().item(); fd += int(m.sum())
    model_raw.train()
    return (el / max(ed, 1) / math.log(2), fl / max(fd, 1) / math.log(2))


@torch.no_grad()
def evaluate(tag):
    model_raw.eval()
    accs = acc_by_t()
    line = " ".join("t=%.2f %.1f%%" % (k, 100 * v) for k, v in accs.items())
    b1, b2 = bpt()
    msg = "[%s] acc: %s | bpt ELBO=%.4f CE=%.4f" % (tag, line, b1, b2)
    gn = min(GENN, EVP.shape[0])
    t0 = time.time()
    gen = sample(EVP[:gn])
    dt = max(time.time() - t0, 1e-6)
    evt = EVT[:gn]; evm = EVM[:gn]
    match = (((gen == evt) & evm).sum(1).float() / evm.sum(1).clamp(1)).mean().item()
    msg += " | GEN match=%.1f%% | %.0f tok/s" % (100 * match, gn * TL / dt)
    log(msg)
    for i in range(min(2, gn)):
        log("   P[%d] ...%s" % (i, decode(EVP[i, :PL])[-260:].replace("\n", " ")))
        log("   G[%d] %s" % (i, decode(gen[i]).replace("\n", " ")[:420]))
    try:
        with open(os.path.join(OUT, "samples.txt"), "a") as f:
            f.write("== %s ==\n%s\n" % (tag, msg))
            for i in range(min(2, gn)):
                f.write("P[%d] ...%s\nG[%d] %s\n\n" % (
                    i, decode(EVP[i, :PL])[-300:].replace("\n", " "),
                    i, decode(gen[i]).replace("\n", " ")))
    except Exception:
        pass
    model_raw.train()


def push(cur):
    if not is_main:
        return
    p = os.path.join(OUT, "dlmtext.pt")
    tmp = p + ".tmp"
    try:
        sd = model_raw.state_dict()
        torch.save({"model": sd, "step": cur, "P": PL, "T": TL, "D": D, "NL": NL, "NH": NH,
                    "tie": TIE, "params": N_PARAM}, tmp)
        os.replace(tmp, p)
        log("ckpt @ %d -> %s (%.0f MB)" % (cur, p, os.path.getsize(p) / 1e6))
    except Exception as e:
        log("save falhou", str(e)[:100])


# ---------------- bench ----------------
if env("DLM_BENCH_ONLY", "0") == "1":
    model_raw.train()
    steps = int(env("DLM_BENCH_STEPS", "12"))
    it = iter(dl)
    for _ in range(3):
        p, t, v = next(it); p = p.to(dev); t = t.to(dev); v = v.to(dev)
        seq, tt, m, tgt = make_batch(p, t, v)
        loss, _ = compute_loss(seq, tt, m, tgt)
        SCALER.scale(loss).backward()
        SCALER.unscale_(opt)
        opt.step(); SCALER.update(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        p, t, v = next(it); p = p.to(dev); t = t.to(dev); v = v.to(dev)
        seq, tt, m, tgt = make_batch(p, t, v)
        loss, _ = compute_loss(seq, tt, m, tgt)
        SCALER.scale(loss).backward()
        SCALER.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0)
        SCALER.step(opt); SCALER.update(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = time.time() - t0
    stream_tok = steps * BS * (PL + TL) * WORLD
    tgt_tok = steps * BS * TL * WORLD
    log("BENCH %d steps: %.0f stream tok/s | %.0f target tok/s | %.3f s/step | %.1f GB peak" %
        (steps, stream_tok / dt, tgt_tok / dt, dt / steps, (torch.cuda.max_memory_allocated() / 1e9 if USE_CUDA else 0)))
    print("DLM_BENCH_DONE", flush=True)
    raise SystemExit(0)

# ---------------- treino ----------------
step = int(torch.load(RESUME, map_location="cpu", weights_only=False).get("step", 0)) if (
    RESUME and os.path.exists(RESUME)) else 0
if env("DLM_RESET_STEP", "0") == "1":
    log("DLM_RESET_STEP -> step=0 (pesos carregados, agendador reiniciado)")
    step = 0
_it = iter(dl)


def next_batch():
    global _it
    for _ in range(4):
        try:
            return next(_it)
        except StopIteration:
            _it = iter(dl)
        except Exception as e:
            log("dl err", str(e)[:90]); time.sleep(1)
    return next(_it)


log("TRAIN start step=%d STEPS=%d MINUTES=%.0f" % (step, STEPS, MINUTES))
t0 = time.time(); tprev = t0; tok = 0; loss_acc = 0.0; nb = 0
loss_ema = None
while step < STEPS and (time.time() - t0) < MINUTES * 60:
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    opt.zero_grad(set_to_none=True)
    ls = 0.0
    for _a in range(ACCUM):
        p, t, v = next_batch()
        p = p.to(dev, non_blocking=True); t = t.to(dev, non_blocking=True); v = v.to(dev, non_blocking=True)
        seq, tt, m, tgt = make_batch(p, t, v)
        loss, ce_flat = compute_loss(seq, tt, m, tgt)
        _ctx = model.no_sync() if (WORLD > 1 and _a < ACCUM - 1) else nullcontext()
        with _ctx:
            try:
                SCALER.scale(loss / ACCUM).backward()
            except Exception as e:
                if hidden_fn is not model_raw.hidden:
                    log("compile falhou -> eager:", str(e)[:140])
                    hidden_fn = model_raw.hidden
                    opt.zero_grad(set_to_none=True)
                    loss, ce_flat = compute_loss(seq, tt, m, tgt)
                    SCALER.scale(loss / ACCUM).backward()
                else:
                    raise
        ls += loss.item(); tok += int(m.sum()) * WORLD
    SCALER.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0)
    SCALER.step(opt); SCALER.update(); step += 1
    loss_acc += ls / ACCUM; nb += 1
    if step % 25 == 0:
        now = time.time()
        loss_ema = loss_acc / max(nb, 1)
        log("step %d loss %.4f | %.0f tok/s (alvo) | %.0f tok/s (stream) | lr %.2e | gnorm %.1f" %
            (step, loss_ema, tok / max(now - tprev, 1e-6), tok * (PL + TL) / TL / max(now - tprev, 1e-6),
             lr_at(step), float(gn)))
        tprev = now; tok = 0; loss_acc = 0.0; nb = 0
    if EVAL > 0 and step % EVAL == 0:
        if is_main:
            evaluate("step %d" % step)
        if WORLD > 1:
            dist.barrier()
    if SAVE_EVERY > 0 and step % SAVE_EVERY == 0:
        push(step)
        if WORLD > 1:
            dist.barrier()

push(step)
if is_main:
    evaluate("final")
log("DLM_TEXT_DONE step=%d" % step)
if WORLD > 1:
    dist.barrier()
    dist.destroy_process_group()