"""DiLoCo: 2 replicas treinam localmente e MEDIAM os pesos a cada `local_steps`, via HF.

Uso:
  python train/diloco.py <config> <tokenizer> <data> <out> <rank 0|1> <rounds> <local_steps> <batch> <lr> [--query-l0]

Cada replica: treina `local_steps`, sobe os pesos pro repo HF, espera a outra, baixa as duas e
media (average simples). Optimizer reconstruido a cada rodada (momenots do Adam zerados).
Tolera a sessao morrer: cada replica e' autossuficiente e os rounds ficam no HF.
"""
import sys, os, math, time, torch
sys.path.insert(0, "/marimo/ncm")
for m in [k for k in list(sys.modules) if k.split(".")[0] in ("models", "tokenization", "train", "opt", "utils")]:
    del sys.modules[m]
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tokenization.vqvae_tokenizer import VQVAETokenizer
from models.next_concept import NextConceptTransformer
from models.fast_block import fast_logits, fast_logits_q0, fast_logits_ar, fast_logits_q0_ar
from train.dataset import NCMPairs, collate
from train.train_generator import level_weights

CFGP, TKP, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
RANK = int(sys.argv[5]); ROUNDS = int(sys.argv[6]); LS = int(sys.argv[7]); BS = int(sys.argv[8]); LR = float(sys.argv[9])
QL0 = "--query-l0" in sys.argv
NRANKS = int(sys.argv[10]) if len(sys.argv) > 10 else 2
T = os.environ.get("HF_TOKEN", "")
if not T:
    raise SystemExit("sete HF_TOKEN no ambiente")
REPO = os.environ.get("NCM_REPO", "migueldbsfnz/ncm-diloco")
from huggingface_hub import HfApi, hf_hub_download
os.makedirs(OUT, exist_ok=True)

CFG = OmegaConf.load(CFGP)
CFG.tokenizer.vqvae.checkpoint_path = TKP
tk = VQVAETokenizer.from_config(CFG.tokenizer)
tk.vqvae.load_state_dict(torch.load(TKP, map_location="cpu", weights_only=False)["model"])
tk.vqvae = tk.vqvae.cuda().eval().requires_grad_(False)
vq = tk.vqvae.vq
if QL0:
    CFG.model.query_level0 = True
    CFG.model.predict_level0 = False
    CFG.model.vocab_size = [int(vq.vqvae_vocab_sizes[0])] * len(vq.levels)

torch.manual_seed(0)                      # MESMO init nas duas replicas
net = NextConceptTransformer(vqvae_local=tk.vqvae, config=CFG.model).cuda()
print("rank %d params %.1fM | levels %s" % (RANK, sum(p.numel() for p in net.parameters()) / 1e6, list(net.levels)), flush=True)

ds = NCMPairs(DATA, prefix_len=CFG.train.prefix_len, seq_len=CFG.train.seq_len,
              prefix_pad_id=CFG.train.prefix_pad_id, target_pad_id=CFG.train.target_pad_id)
gen = torch.Generator(); gen.manual_seed(1000 + RANK)     # shards diferentes por rank
dl = DataLoader(ds, batch_size=BS, shuffle=True, collate_fn=collate, num_workers=2,
                pin_memory=True, drop_last=True, generator=gen)
w = level_weights(list(net.levels), CFG.train.level_alpha)
CORRUPT = float(CFG.train.corruption)
TOTAL = ROUNDS * LS

# Caminho rapido opcional (NCM_FAST=1): fast_pack (7 niveis numa passada) +
# torch.compile + fp16. Validado no MI300X (~98-114k tok/s, 2,6-3,0x a RTX).
AR_MAX = int(os.environ.get("NCM_AR", "0"))   # >0: AR nos niveis com L<=AR_MAX (predict_l0_ar no nivel 0)
L0AR = os.environ.get("NCM_L0AR", "0") == "1"  # nivel 0 AR causal (query_level0 + l0_autoregressive)
FAST = os.environ.get("NCM_FAST", "0") == "1"
_fast_fwd = None
if FAST:
    import models.fast_pack as fast_pack

    def _fast_loss(p_, nc_, idx_):
        # bf16 (nao fp16!): fp16 diverge com o modelo ja treinado (overflow de range);
        # bf16 mantem a loss estavel (validado 300 steps: 3.30 -> 3.28).
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fast_pack.fast_logits_q0_split(net, p_, nc_)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                             idx_.reshape(-1), reduction="none")
        return (ce.view_as(idx_) * w).sum(1).mean()

    _fast_fwd = torch.compile(_fast_loss, mode="default", dynamic=False)
    print("NCM_FAST: fast_pack + compile + bf16", flush=True)


def lr_at(s):
    wf = max(1, int(0.1 * TOTAL)); d0 = max(wf + 1, TOTAL - int(0.2 * TOTAL))
    if s < wf: return LR * (s + 1) / wf
    if s < d0: return LR
    return LR * max(0.1, (TOTAL - s) / max(1, TOTAL - d0))


def new_opt():
    return torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)


opt = new_opt()
step = 0
it = iter(dl)


def train_local(n):
    global step, it
    net.train(); loss = None
    for _ in range(n):
        try:
            prompt, target = next(it)
        except StopIteration:
            it = iter(dl); prompt, target = next(it)
        prompt, target = prompt.cuda(), target.cuda()
        with torch.no_grad():
            idx = tk.vqvae.encode(target)
            idc = idx.clone()
            if CORRUPT > 0:
                m = torch.rand_like(idc, dtype=torch.float) < CORRUPT
                idc[m] = torch.randint(0, int(vq.vqvae_vocab_sizes[0]), (int(m.sum()),), device=idc.device)
            nc = vq.idx_to_ncm_input(idc)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if L0AR:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fast_logits_q0_ar(net, prompt, nc, idc)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), idx.reshape(-1), reduction="none")
            loss = (ce.view_as(idx) * w).sum(1).mean()
        elif AR_MAX > 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fast_logits_ar(net, prompt, nc, idc, AR_MAX)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), idx.reshape(-1), reduction="none")
            loss = (ce.view_as(idx) * w).sum(1).mean()
        elif FAST:
            loss = _fast_fwd(prompt, nc, idx)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fast_logits_q0(net, prompt, nc) if QL0 else fast_logits(net, prompt, nc, idc)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), idx.reshape(-1), reduction="none")
            loss = (ce.view_as(idx) * w).sum(1).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        if step % 100 == 0:
            print("rank %d step %d loss %.4f lr %.2e" % (RANK, step, loss.item(), lr_at(step)), flush=True)
    return loss.item()


api = HfApi(token=T)
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)

# resume: se existir um checkpoint desta replica no HF, continua de onde parou
step = 0
r0 = 0
try:
    pp = hf_hub_download(REPO, "resume_k%d.pt" % RANK, repo_type="dataset", token=T, force_download=True)
    d = torch.load(pp, map_location="cpu")
    net.load_state_dict(d["model"])
    step = int(d.get("step", 0)); r0 = int(d.get("round", 0))
    print("RESUME rank %d: round %d step %d" % (RANK, r0, step), flush=True)
except Exception as e:
    print("sem resume (%s) -> do zero" % str(e)[:50], flush=True)

for r in range(r0, ROUNDS):
    l = train_local(LS)
    print("rank %d ROUND %d done, global %d, loss %.4f" % (RANK, r, step, l), flush=True)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    p = os.path.join(OUT, "generator.pt")
    torch.save({"model": sd, "step": step}, p)
    tmp = "/tmp/dl_r%d_k%d.pt" % (r, RANK)
    torch.save({"model": sd, "step": step}, tmp)
    api.upload_file(path_or_fileobj=tmp, path_in_repo="r%d_k%d.pt" % (r, RANK), repo_id=REPO, repo_type="dataset")
    fnames = ["r%d_k%d.pt" % (r, i) for i in range(NRANKS)]
    while True:
        try:
            fs = set(api.list_repo_files(REPO, repo_type="dataset"))
            if all(f in fs for f in fnames):
                break
        except Exception as e:
            print("wait peers:", str(e)[:60], flush=True)
        time.sleep(15)
    sds = [torch.load(hf_hub_download(REPO, f, repo_type="dataset", token=T, force_download=True),
                      map_location="cpu")["model"] for f in fnames]
    avg = {k: sum(sds[i][k].float() for i in range(NRANKS)) / NRANKS for k in sds[0]}
    net.load_state_dict(avg)
    opt = new_opt()
    torch.save({"model": net.state_dict(), "step": step}, p)
    torch.save({"model": net.state_dict(), "step": step, "round": r + 1}, "/tmp/resume_k%d.pt" % RANK)
    api.upload_file(path_or_fileobj="/tmp/resume_k%d.pt" % RANK, path_in_repo="resume_k%d.pt" % RANK,
                    repo_id=REPO, repo_type="dataset")
    print("rank %d ROUND %d AVERAGED" % (RANK, r), flush=True)

OmegaConf.save(CFG, os.path.join(OUT, "config.yaml"))
api.upload_file(path_or_fileobj=p, path_in_repo="final_generator.pt", repo_id=REPO, repo_type="dataset")
api.upload_file(path_or_fileobj=os.path.join(OUT, "config.yaml"), path_in_repo="final_config.yaml", repo_id=REPO, repo_type="dataset")
print("DILOCO_DONE rank %d" % RANK, flush=True)