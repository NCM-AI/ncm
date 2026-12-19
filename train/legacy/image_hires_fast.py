"""ALTA RESOLUCAO - versao RAPIDA (>=2x) do train/image_hires.py.

Mesma receita (VQ-VAE + transformer coarse->fine sobre os codigos), mas o loop de TX
usa, sem mudar a matematica:
  - bf16/fp16 (autocast + GradScaler) em vez de fp32;
  - SDPA causal (flash/mem-efficient) em vez da mascara densa -inf;
  - torch.compile (HIRES_COMPILE=1);
  - AdamW fused;
  - batch maior (HIRES_BATCH) + acumulo de gradiente (HIRES_ACCUM);
  - overhead minimo por step (sem .item() a cada step, indice no device, seq_all na GPU);
  - DDP opcional (4x A10G) via torchrun, com seq_all/VQ broadcast (todos os ranks veem
    o MESMO dataset).

Uso: python train/image_hires_fast.py <SZ> <steps_vq> <steps_tx> [DOWN] [DATA] [DW] [NL] [NH]
Env: HIRES_AMP=bf16|fp16|none (padrao bf16)  HIRES_COMPILE=0|1 (padrao 0)
     HIRES_BATCH (padrao 16)  HIRES_ACCUM (padrao 1)  HIRES_OUT  HIRES_SEED
     HIRES_MODE=default|max-autotune-no-cudagraphs|reduce-overhead (compile)
     HIRES_CLIP=0|1 (padrao 1; 0 remove o clip_grad_norm_ -> +0,7% medido)
     HIRES_SDPA=mem_eff|flash|default|math (padrao mem_eff; ROCm flash bwd e' lento)
     HIRES_ATTN_DROPOUT (padrao 0; dropout nas probs L^2 do SDPA custa +0,64s/step no ROCm)
Melhor config MI300X medida (2x vs baseline): HIRES_AMP=fp16 HIRES_SDPA=mem_eff
     HIRES_ATTN_DROPOUT=0 HIRES_COMPILE=1 HIRES_MODE=default HIRES_BATCH=32 -> 1,1 step/s

Equivalencia: train/bench_train_fast.py mede o mesmo CE no mesmo passo; o forward rapido
reusa os parametros do TX original (SDPA == mascara causal), so muda a implementacao.
"""
import math
import os
import sys
import time

# DDP: cada rank com seu proprio cache do inductor (evita corrida de lock em 3 processos)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_rank%s" % os.environ.get("LOCAL_RANK", "0"))
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

SZ = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
SVQ = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
STX = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
DOWN = int(sys.argv[4]) if len(sys.argv) > 4 else (32 if SZ >= 1024 else 16)
DATA = sys.argv[5] if len(sys.argv) > 5 else os.environ.get("HIRES_DATA", "proc")
DW = int(sys.argv[6]) if len(sys.argv) > 6 else 384
NL = int(sys.argv[7]) if len(sys.argv) > 7 else 6
NH = int(sys.argv[8]) if len(sys.argv) > 8 else 6

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAIN = (RANK == 0)
OUT = os.environ.get("HIRES_OUT", "/root")
SEED = int(os.environ.get("HIRES_SEED", "1234"))
AMP = os.environ.get("HIRES_AMP", "bf16")
if DEV != "cuda":
    AMP = "none"
USE_AMP = AMP in ("fp16", "bf16")
AMP_DT = torch.float16 if AMP == "fp16" else torch.bfloat16
COMPILE = os.environ.get("HIRES_COMPILE", "0") == "1"
MODE = os.environ.get("HIRES_MODE", "default")
MASK = os.environ.get("HIRES_MASK", "causal")
SDPA = os.environ.get("HIRES_SDPA", "mem_eff")   # mem_eff|flash|default|math
# Dropout nas PROBS de atencao (matrix L^2): no ROCm custa +0.64s/step (1.50 vs 0.86s)!
# dropout residual/MLP (dpm) e' barato (~1.2ms cada). Padrao 0 (mantem o dpm=0.1).
ATTN_DO = float(os.environ.get("HIRES_ATTN_DROPOUT", "0"))
BS = int(os.environ.get("HIRES_BATCH", "16"))
ACCUM = int(os.environ.get("HIRES_ACCUM", "1"))
HF = os.environ.get("HF_TOKEN", "")
SAVE_EVERY = int(os.environ.get("HIRES_SAVE_EVERY", "2000"))
REPO = os.environ.get("HIRES_REPO", "migueldbsfnz/ncm-vision")
TAG = os.environ.get("HIRES_TAG", "")   # sufixo unico p/ DiLoCo multi-worker (ckpts distintos no stage)

if WORLD > 1:
    import datetime
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=6))
if DEV == "cuda":
    torch.cuda.set_device(LOCAL)
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception as _e:
        print("backend flags skip:", str(_e)[:60], flush=True)
    # ROCm: o backend FLASH do SDPA tem BACKWARD lento (42% do step medido na MI300X);
    # mem_efficient (CK FMHA) e' ~1.6x mais rapido na atencao -> +29% e2e. Exato (diff 7e-7).
    try:
        if SDPA == "mem_eff":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        elif SDPA == "flash":
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        elif SDPA == "math":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if MAIN:
            print("SDPA backend=%s flash=%s memeff=%s math=%s" % (
                SDPA, torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.math_sdp_enabled()), flush=True)
    except Exception as _e:
        print("sdpa flags skip:", str(_e)[:60], flush=True)
torch.manual_seed(SEED + RANK)     # +RANK: cada rank le um stream de dados diferente no DDP
np.random.seed(SEED + RANK)

scaler = torch.amp.GradScaler("cuda", enabled=(AMP == "fp16" and DEV == "cuda"))
G = SZ // DOWN
ND = int(round(math.log2(DOWN)))
SCALES = [1 << i for i in range(0, int(round(math.log2(G))) + 1)]
LSUM = sum(s * s for s in SCALES)
SR = os.environ.get("HIRES_SR", "0") == "1"
COARSE = sum(s * s for s in SCALES[:-1])   # tokens dos niveis grossos (LR) no modo SR (1365)
CH = 3
K = 256
D = 64
NS = 4
CLS = K
if MAIN:
    print("FAST SZ=%d DOWN=%d G=%d scales=%s LSUM=%d amp=%s mask=%s sdpa=%s attn_do=%g compile=%s bs=%d accum=%d world=%d"
          % (SZ, DOWN, G, SCALES, LSUM, AMP, MASK, SDPA, ATTN_DO, COMPILE, BS, ACCUM, WORLD), flush=True)


def hf_dl(name):
    if os.environ.get("HIRES_NO_HF") == "1":
        return None
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, name, repo_type="dataset", token=(HF or None))
    except Exception as e:
        print("hf_dl err", str(e)[:60], flush=True)
        return None


def hf_up(path, name):
    if os.environ.get("HIRES_NO_HF") == "1":
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=(HF or None))
        api.create_repo(REPO, repo_type="dataset", exist_ok=True)
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=REPO, repo_type="dataset")
    except Exception as e:
        print("up err", str(e)[:60], flush=True)


_y = torch.linspace(0, 1, SZ, device=DEV).view(1, SZ, 1)
_x = torch.linspace(0, 1, SZ, device=DEV).view(1, 1, SZ)

if DATA.startswith("hfpt:") or DATA.startswith("file:"):
    _paths = ([DATA.split("hfpt:", 1)[1]] if DATA.startswith("hfpt:") else DATA.split("file:", 1)[1].split(","))
    _XC = [None]  # cache do dataset (lazy: so carrega se gen_images for chamado)

    def _load_X():
        if _XC[0] is not None:
            return _XC[0]
        _arrs = []
        for _pp in _paths:
            if not _pp.endswith(".npy"):
                _arrs.append(torch.load(_pp, map_location="cpu").numpy())
                continue
            try:
                _arrs.append(np.load(_pp))  # uint8 (N,3,S,S)
            except Exception:
                import struct
                _d = open(_pp, "rb").read()
                _off = 10 + struct.unpack("<H", _d[8:10])[0]
                _a = np.frombuffer(_d[_off:], dtype=np.uint8)
                I = 3 * SZ * SZ
                _n = len(_a) // I
                _arrs.append(_a[:_n * I].reshape(_n, 3, SZ, SZ))
                print("RECOVER %s -> %s (truncado)" % (_pp, _arrs[-1].shape), flush=True)
        _arr = np.concatenate(_arrs, 0) if len(_arrs) > 1 else _arrs[0]
        if _arr.dtype != np.uint8:
            _arr = _arr.astype("uint8")
        t = torch.from_numpy(_arr)  # uint8 -> 4x menos RAM que float
        if t.shape[-1] != SZ:
            t = F.interpolate(t.float() / 255.0, size=(SZ, SZ), mode="bilinear", align_corners=False)
        _XC[0] = t
        print("dataset %s imgs=%d dtype=%s" % (",".join(str(x) for x in _paths), t.shape[0], t.dtype), flush=True)
        return t

    def gen_images(n):
        # DDP: imagens so no rank0. Lazy: so carrega o dataset se for realmente usado
        # (com seq cache, gen_images nunca e' chamado -> pula dataset inteiro).
        if not MAIN:
            return None
        x = _load_X()
        b = x[torch.randint(0, x.shape[0], (n,))]
        if b.dtype == torch.uint8:
            b = b.float() / 255.0
        return b.to(DEV)
else:
    def gen_images(n):
        c0 = torch.rand(n, 3, 1, 1, device=DEV)
        c1 = torch.rand(n, 3, 1, 1, device=DEV)
        img = c0 + (c1 - c0) * (0.5 * (_y + _x))
        for _ in range(NS):
            cy = 0.15 + 0.7 * torch.rand(n, 1, 1, device=DEV)
            cx = 0.15 + 0.7 * torch.rand(n, 1, 1, device=DEV)
            col = torch.rand(n, 3, 1, 1, device=DEV)
            if torch.rand(1).item() < 0.5:
                r = 0.05 + 0.35 * torch.rand(n, 1, 1, device=DEV)
                d2 = (_y - cy) ** 2 + (_x - cx) ** 2
                m = (d2 < r ** 2).float().unsqueeze(1)
            else:
                h = 0.05 + 0.30 * torch.rand(n, 1, 1, device=DEV)
                w = 0.05 + 0.30 * torch.rand(n, 1, 1, device=DEV)
                m = (((_y - cy).abs() < h / 2) & ((_x - cx).abs() < w / 2)).float().unsqueeze(1)
            img = img * (1 - m) + col * m
        return img.clamp(0, 1)


def conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.GroupNorm(8, o), nn.GELU())


class VQ(nn.Module):
    def __init__(self):
        super().__init__()
        enc = [nn.Conv2d(CH, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.GELU()]
        c = 64
        for i in range(ND - 1):
            enc += [nn.Conv2d(c, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU()]
            c = 128
        enc += [nn.Conv2d(c, D, 1)]
        self.enc = nn.Sequential(*enc)
        dec = [conv(D, 128), conv(128, 128)]
        for i in range(ND):
            dec += [nn.Upsample(scale_factor=2), conv(128, 128)]
        dec += [nn.Conv2d(128, CH, 3, 1, 1)]
        self.dec = nn.Sequential(*dec)
        self.codebook = nn.Embedding(K, D)
        self.codebook.weight.data = F.normalize(self.codebook.weight.data, dim=-1)
        self.register_buffer("ema_n", torch.zeros(K))
        self.register_buffer("ema_w", self.codebook.weight.data.clone())

    def encode(self, x):
        z = self.enc(x).permute(0, 2, 3, 1).reshape(-1, D)
        idx = (F.normalize(z, dim=-1) @ F.normalize(self.codebook.weight, dim=-1).t()).argmax(1)
        return idx, z

    def to_map(self, flat):
        return flat.reshape(-1, G, G, D).permute(0, 3, 1, 2)

    def decode(self, idx):
        return self.dec(self.to_map(self.codebook(idx)))

    @torch.no_grad()
    def ema(self, zn, idx, decay=0.99):
        oh = F.one_hot(idx, K).float()
        n = oh.sum(0)
        self.ema_n.mul_(decay).add_(n, alpha=1 - decay)
        self.ema_w.mul_(decay).add_(oh.t() @ zn, alpha=1 - decay)
        w = F.normalize(self.ema_w / (self.ema_n[:, None] + 1e-8), dim=-1)
        dead = (n == 0).nonzero().squeeze(1)
        if dead.numel() > 0:
            rid = torch.randint(0, zn.shape[0], (dead.numel(),), device=zn.device)
            w[dead] = F.normalize(zn[rid], dim=-1)
            self.ema_n[dead] = 1.0
            self.ema_w[dead] = w[dead]
        self.codebook.weight.data.copy_(w)


# ---------------- VQ (rank0 treina; broadcast do estado) ----------------
vq = VQ().to(DEV)
vs = 0
if MAIN:
    p = os.environ.get("HIRES_VQ_FILE") or hf_dl("hiresvq_%d.pt" % SZ)
    if p and os.path.exists(p):
        sd = torch.load(p, map_location="cpu", weights_only=False)
        vq.load_state_dict(sd["vq"])
        vs = int(sd.get("step", 0))
        print("RESUME vq %d" % vs, flush=True)
if WORLD > 1:
    for q in vq.parameters():
        dist.broadcast(q.data, 0)
    for b in vq.buffers():
        dist.broadcast(b.data, 0)

_seq_all = None
if os.environ.get("HIRES_SEQ_CACHE", "1") == "1":
    _sp = hf_dl("seq512.pt")
    if not _sp:
        _sf = os.environ.get("HIRES_SEQ_FILE")
        if _sf and os.path.exists(_sf):
            try:
                _seq_all = torch.from_numpy(np.load(_sf))
                _sl = os.environ.get("HIRES_SEQ_SLICE")
                if _sl:
                    _a, _b = (int(x) for x in _sl.split(":"))
                    _seq_all = _seq_all[_a:_b]
                vs = SVQ
                if MAIN:
                    print("SEQ file %s %s slice=%s" % (_sf, tuple(_seq_all.shape), os.environ.get("HIRES_SEQ_SLICE", "-")), flush=True)
            except Exception as _e:
                _seq_all = None
                print("seq file err", str(_e)[:60], flush=True)
    if _sp:
        try:
            _seq_all = torch.load(_sp, map_location="cpu", weights_only=False)["seq"]
            if _seq_all.dtype != torch.uint8:
                _seq_all = _seq_all.to(torch.uint8)  # economiza 8x de VRAM (0..255)
            vs = SVQ
            if MAIN:
                print("SEQ cache carregado %s -> pula dataset/VQ" % (tuple(_seq_all.shape),), flush=True)
        except Exception as _e:
            _seq_all = None
            print("seq cache err", str(_e)[:60], flush=True)

if MAIN and not os.environ.get("HIRES_EVAL") == "1":
    optq = torch.optim.AdamW([q for n, q in vq.named_parameters() if not n.startswith("codebook")], lr=3e-4)
    vq.train()
    t0 = time.time()
    for step in range(vs + 1, SVQ + 1):
        im = gen_images(8 if SZ >= 512 else 16)
        with torch.autocast("cuda", dtype=AMP_DT, enabled=USE_AMP):
            cod, z = vq.encode(im)
            zq = vq.codebook(cod)
            rec = F.mse_loss(vq.dec(vq.to_map(z + (zq - z).detach())), im)
            loss = rec + 0.25 * F.mse_loss(zq.detach(), z)
        optq.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optq)
        scaler.update()
        vq.ema(F.normalize(z.float(), dim=-1), cod)
        if step % 500 == 0:
            print("VQ step %d rec %.4f  %.1f step/s" % (step, rec.item(), (step - vs) / (time.time() - t0)), flush=True)
        if step % SAVE_EVERY == 0:
            _ck = OUT + "/hiresvq_fast_%d.pt" % SZ
            torch.save({"vq": vq.state_dict(), "step": step}, _ck)
            hf_up(_ck, "hiresvq_%d.pt" % SZ)
if WORLD > 1:
    for q in vq.parameters():
        dist.broadcast(q.data, 0)
    for b in vq.buffers():
        dist.broadcast(b.data, 0)
vq.eval()

LEV = torch.cat([torch.full((s * s,), k) for k, s in enumerate(SCALES)]).long().to(DEV)
POS = torch.arange(LSUM + 1).to(DEV)


class TX(nn.Module):
    def __init__(self, d=DW, nl=NL, nh=NH):
        super().__init__()
        self.tok = nn.Embedding(K + 1, d)
        self.lev = nn.Embedding(len(SCALES), d)
        self.pos = nn.Embedding(LSUM + 1, d)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, nl)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, K)

    def forward(self, codes):
        B, L = codes.shape
        ce = self.tok(codes) + self.lev(LEV)[None, :L] + self.pos(POS[1:L + 1])[None]
        cl = (self.tok.weight[CLS] + self.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
        x = torch.cat([cl, ce], 1)
        mask = torch.triu(torch.full((L + 1, L + 1), float("-inf"), device=codes.device), diagonal=1)
        return self.head(self.ln(self.blocks(x, mask=mask)))


def _fast_block(layer, x, am=None):
    h = layer.norm1(x)
    B, L, _ = h.shape
    nh = layer.self_attn.num_heads
    qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(B, L, nh, -1).transpose(1, 2)
    k = k.view(B, L, nh, -1).transpose(1, 2)
    v = v.view(B, L, nh, -1).transpose(1, 2)
    dp = (getattr(layer.self_attn, "dropout", layer.dropout1.p)) if layer.training else 0.0
    if am is None:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
    else:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=dp)
    y = y.transpose(1, 2).reshape(B, L, -1)
    y = layer.self_attn.out_proj(y)
    x = x + layer.dropout1(y)
    h = layer.norm2(x)
    h = layer.linear2(layer.dropout(layer.activation(layer.linear1(h))))
    x = x + layer.dropout2(h)
    return x


def build_attn_mask(mode, L, device):
    """HIRES_MASK: causal (padrao, == baseline) | scale (block-causal por escala) |
    prefix (cada escala so ve as escalas mais grossas -> gera a escala em paralelo)."""
    if mode in ("causal", "none", ""):
        return None
    N = L + 1
    lev = LEV[:L]
    m = torch.zeros(N, N, dtype=torch.bool, device=device)
    m[0, 0] = True
    li = lev.view(-1, 1).expand(L, L)
    lj = lev.view(1, -1).expand(L, L)
    blk = (lj <= li) if mode == "scale" else (lj < li)
    m[1:, 1:] = blk
    return m


class FastTX(nn.Module):
    """Mesmos parametros do TX, atencao SDPA (causal por padrao)."""

    def __init__(self, base, am=None):
        super().__init__()
        self.tok = base.tok
        self.lev = base.lev
        self.pos = base.pos
        self.blocks = base.blocks
        self.ln = base.ln
        self.head = base.head
        if am is None:
            self.am = None
        else:
            self.register_buffer("am", am)

    def forward(self, codes):
        B, L = codes.shape
        ce = self.tok(codes) + self.lev(LEV)[None, :L] + self.pos(POS[1:L + 1])[None]
        cl = (self.tok.weight[CLS] + self.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
        x = torch.cat([cl, ce], 1)
        am = self.am
        if am is not None and am.shape[0] != L + 1:
            am = am[:L + 1, :L + 1]   # sample() usa prefixos crescentes
        for layer in self.blocks.layers:
            x = _fast_block(layer, x, am)
        return self.head(self.ln(x))


NV = int(os.environ.get("HIRES_NV", "2000" if SZ >= 1024 else "4000"))
if _seq_all is not None:
    seq_all = _seq_all.to(DEV) if torch.is_tensor(_seq_all) else torch.as_tensor(_seq_all, device=DEV)
    if MAIN:
        print("codigos prontos (cache)", tuple(seq_all.shape), flush=True)
elif not os.environ.get("HIRES_EVAL") == "1":
    # So o rank0 gera os codigos; os demais recebem por broadcast. Isso elimina
    # qualquer divergencia de RNG/path entre ranks e economiza o encode em cada rank.
    if MAIN:
        with torch.no_grad():
            chunks = []
            _SB = int(os.environ.get("HIRES_SEQ_BS", "64"))
            for s in range(0, NV, _SB):
                e = min(s + _SB, NV)
                chunks.append(vq.encode(gen_images(e - s))[0].reshape(e - s, G * G))
            idx_all = torch.cat(chunks)
            seq_all = torch.cat([F.adaptive_avg_pool2d(idx_all.reshape(-1, G, G).float()[:, None], sc)
                                 .reshape(idx_all.shape[0], -1).round().long() for sc in SCALES], 1).to(DEV)
        del idx_all
        print("codigos prontos", tuple(seq_all.shape), flush=True)
        try:
            torch.save({"seq": seq_all.cpu()}, OUT + "/seq512.pt")
            hf_up(OUT + "/seq512.pt", "seq512.pt")
            print("seq cache salvo (proximos pods pulam dataset/VQ)", flush=True)
        except Exception as _e:
            print("seq save err", str(_e)[:60], flush=True)
    else:
        seq_all = torch.zeros(NV, LSUM, dtype=torch.long, device=DEV)
    if WORLD > 1:
        dist.broadcast(seq_all, 0)

base = TX(d=DW, nl=NL, nh=NH).to(DEV)
inner = FastTX(base, build_attn_mask(MASK, LSUM - 1, DEV)).to(DEV)
# dropout das PROBS de atencao (caro no ROCm) -> HIRES_ATTN_DROPOUT (padrao 0)
for _l in base.blocks.layers:
    _l.self_attn.dropout = ATTN_DO
ts = 0
if MAIN:
    p = os.environ.get("HIRES_RESUME") or hf_dl("hirestx_%d.pt" % SZ)
    if p and os.path.exists(p):
        sd = torch.load(p, map_location="cpu", weights_only=False)
        base.load_state_dict(sd["tx"])
        ts = int(sd.get("step", 0))
        print("RESUME tx %d" % ts, flush=True)
if WORLD > 1:
    _tt = torch.tensor([ts], device=DEV, dtype=torch.long)
    dist.broadcast(_tt, 0)
    ts = int(_tt.item())   # todos os ranks com o MESMO step inicial (senao desincroniza e trava no fim)
    print("rank %d ts=%d" % (RANK, ts), flush=True)
if WORLD > 1:
    for q in inner.parameters():
        dist.broadcast(q.data, 0)
    net = nn.parallel.DistributedDataParallel(
        inner, device_ids=[LOCAL],
        find_unused_parameters=(os.environ.get("HIRES_FIND_UNUSED", "0") == "1"))
else:
    net = inner
if MAIN:
    print("TX params %.2fM LSUM=%d" % (sum(q.numel() for q in base.parameters()) / 1e6, LSUM), flush=True)

try:
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01, fused=(DEV == "cuda"))
except Exception as _e:
    print("fused AdamW indisponivel (%s) -> fallback" % str(_e)[:50], flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
# DDP: o forward de TREINO tem de passar pelo wrapper (senao nao ha allreduce).
fwd = net
if COMPILE:
    try:
        fwd = torch.compile(fwd, mode=MODE)
    except Exception as e:
        print("compile falhou: %s" % str(e)[:80], flush=True)
        COMPILE = False
        fwd = net


def sample(temp=1.0):
    out = torch.zeros(1, LSUM, dtype=torch.long, device=DEV)
    m = inner
    m.eval()
    for j in range(LSUM):
        with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DT, enabled=USE_AMP):
            lg = m(out[:, :j])[:, -1] / temp
        out[:, j] = torch.multinomial(torch.softmax(lg.float(), -1), 1)
    m.train()
    return out


net.train()
LOG_EVERY = int(os.environ.get("HIRES_LOG_EVERY", "50"))
print("TX start rank=%d/%d local=%d bs=%d accum=%d compile=%s mask=%s"
      % (RANK, WORLD, LOCAL, BS, ACCUM, COMPILE, MASK), flush=True)
if COMPILE and MAIN:
    print("compile mode=%s: o 1o passo compila e pode demorar (max-autotune = varios min)" % MODE, flush=True)
RUN = torch.amp.GradScaler("cuda", enabled=(AMP == "fp16" and DEV == "cuda"))
if COMPILE:
    try:
        _b = torch.randint(0, NV, (BS,), device=DEV)
        _t = seq_all[_b].long()
        with torch.autocast("cuda", dtype=AMP_DT, enabled=USE_AMP):
            _l = F.cross_entropy(fwd(_t[:, :-1]).reshape(-1, K), _t.reshape(-1))
        RUN.scale(_l).backward()
        opt.zero_grad(set_to_none=True)
        if DEV == "cuda":
            torch.cuda.synchronize()
        print("compile warmup OK rank=%d (fwd+bwd compilados)" % RANK, flush=True)
    except Exception as e:
        print("compile warmup FALHOU rank=%d (%s) -> fallback eager" % (RANK, str(e)[:160]), flush=True)
        COMPILE = False
        fwd = net
if DEV == "cuda":
    torch.cuda.synchronize()
t0 = time.time()
MAXMIN = float(os.environ.get("HIRES_MAX_MIN", "0"))  # teto de tempo do TX (min); 0 = sem teto
last_tx = ts
for step in range(ts + 1, STX + 1):
    if MAXMIN > 0 and (time.time() - t0) / 60.0 >= MAXMIN:
        if MAIN:
            print("time limit %.0f min atingido no step %d -> salvando amostras" % (MAXMIN, step), flush=True)
        break
    opt.zero_grad(set_to_none=True)
    for _ in range(ACCUM):
        b = torch.randint(0, NV, (BS,), device=DEV)
        tgt = seq_all[b].long()
        with torch.autocast("cuda", dtype=AMP_DT, enabled=USE_AMP):
            logits = fwd(tgt[:, :-1])
            if SR:
                # coarse->fine: prever so o nivel fino (o CLS preposto alinha logits[:,i] -> tgt[:,i])
                loss = F.cross_entropy(logits[:, COARSE:].reshape(-1, K), tgt[:, COARSE:].reshape(-1)) / ACCUM
            else:
                loss = F.cross_entropy(logits.reshape(-1, K), tgt.reshape(-1)) / ACCUM
        RUN.scale(loss).backward()
    if AMP == "fp16":
        RUN.unscale_(opt)
    if os.environ.get("HIRES_CLIP", "1") == "1":
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    RUN.step(opt)
    RUN.update()
    if step == ts + 1:
        print("primeiro passo OK rank=%d (%.1fs)" % (RANK, time.time() - t0), flush=True)
    if step % LOG_EVERY == 0 or step == STX:
        eff = BS * ACCUM * WORLD
        dt = max(time.time() - t0, 1e-9)
        nd = step - ts
        print("TX step %d ce %.4f  %.1f step/s (%.0f tok/s, bs=%d)"
              % (step, loss.item() * ACCUM, nd / dt, nd * eff * LSUM / dt, eff), flush=True)
    if step % SAVE_EVERY == 0 and MAIN:
        _ck = OUT + "/hirestx_fast_%d%s.pt" % (SZ, TAG)
        torch.save({"tx": base.state_dict(), "step": step}, _ck)
        hf_up(_ck, "hirestx_%d%s.pt" % (SZ, TAG))
        open(OUT + "/hirestx_%d%s.step" % (SZ, TAG), "w").write(str(step))
        hf_up(OUT + "/hirestx_%d%s.step" % (SZ, TAG), "hirestx_%d%s.step" % (SZ, TAG))
    last_tx = step
net.eval()
if MAIN:
    try:
        _ck = OUT + "/hirestx_fast_%d%s.pt" % (SZ, TAG)
        torch.save({"tx": base.state_dict(), "step": last_tx}, _ck)
        hf_up(_ck, "hirestx_%d%s.pt" % (SZ, TAG))
        open(OUT + "/hirestx_%d%s.step" % (SZ, TAG), "w").write(str(last_tx))
        hf_up(OUT + "/hirestx_%d%s.step" % (SZ, TAG), "hirestx_%d%s.step" % (SZ, TAG))
        print("ckpt final salvo step %d" % last_tx, flush=True)
    except Exception as _e:
        print("ckpt final err", str(_e)[:60], flush=True)

if MAIN and not os.environ.get("HIRES_EVAL") == "1":
    NS = int(os.environ.get("HIRES_NSAMP", "1"))
    with torch.no_grad():
        if DEV == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        imgs = []
        for _i in range(NS):
            codes = sample()
            imgs.append(vq.decode(codes[:, -G * G:].reshape(-1, G, G)).clamp(0, 1)[0])
        if DEV == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t
        stack = torch.stack(imgs)
        print("=== gerado %d x %dx%d em %.2f s (%d codigos) ===" % (NS, SZ, SZ, dt, LSUM), flush=True)
        print("variancia (nitidez): %.4f" % stack.reshape(NS, -1).std(1).mean().item(), flush=True)
        arr = (stack.permute(0, 2, 3, 1).cpu().numpy() * 255).astype("uint8")  # NS,H,W,3
        np.save(OUT + "/hires_fast_%d%s.npy" % (SZ, TAG), arr)
        try:
            from PIL import Image
            n, H, W = arr.shape[0], arr.shape[1], arr.shape[2]
            c = 3
            r = (n + c - 1) // c
            g = Image.new("RGB", (W * c, H * r), (255, 255, 255))
            for i in range(n):
                g.paste(Image.fromarray(arr[i]), ((i % c) * W, (i // c) * H))
            g.save(OUT + "/hires_fast_%d%s.png" % (SZ, TAG))
            print("salvo %s/hires_fast_%d%s.png" % (OUT, SZ, TAG), flush=True)
        except Exception as e:
            print("png err", str(e)[:50], flush=True)
if WORLD > 1:
    dist.barrier()
    dist.destroy_process_group()
if MAIN:
    print("HIRES_FAST_DONE", flush=True)

