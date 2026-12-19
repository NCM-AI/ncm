"""exp26 — DiLoCo do NCM xattn com fastpath2 + sync barato (mesma loss/arquitetura).

Base: `exp/exp25_diloco_fast.py` (plumbing HF identico via exp22_diloco).
Novidades vs exp25 (todas flags; defaults = caminho seguro validado):
  --fast2 1            loss_fn_fast2 (opt/ncm_fastpath2): prefixo 1x, so' queries
  --data fast2         FastData2: text-drop sem sync GPU->CPU por step
  --bg-save 1          resume salvo 1x por rodada, DEPOIS da media, em thread
                       (snapshot CPU -> torch.save em background; fora do caminho
                       critico). O exp22/25 salvava 5-6GB 2x/rodada antes do sync.
  --sync-dtype bf16    upload em bf16 (metade dos bytes; media fp32 apos cast)
  --stream-avg         rank0 acumula/downloads conforme arquivos aparecem
  --poll 3             barreira HF mais responsiva
  --speculative 1      EXPERIMENTAL: apos subir meus pesos, ja' treino a proxima
                       rodada dos pesos LOCAIS; quando a media aparece, aplico
                       o delta (media - snapshot) nos pesos correntes:
                           w <- w_atual + (avg - w_snapshot_uploadado)
                       (requer --outer-lr 1.0; falha em qualquer check volta
                       ao modo sincrono no fim da rodada — nunca quebra o run)
  Fases logadas por rodada (train/save/upload/wait/avg) + fracao de sync.

Uso tipico (Zo, via cloud/zo170_launch.py): ver o comando final no relatorio.
Smoke single-GPU: --mode single --steps 30 --limit 8 ...
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_TOKEN", "")

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "_opt"), os.path.join(ROOT, "opt"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp22_diloco as D
import exp6_text_xattn as E6
import exp25_diloco_fast as E25
from exp22_train_xattn_aligned_400m import (K, LSUM, PURE, SCALES, load_data,
                                            partial_warm, log)
from infer_opt import TX
import ncm_fastpath as NF
import ncm_fastpath2 as NF2

DEV = "cuda"
MK = D.MK


def _sdpa_ctx(name):
    import contextlib
    if name in (None, "", "auto"):
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception:
        return contextlib.nullcontext()
    m = {"flash": SDPBackend.FLASH_ATTENTION, "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}
    return sdpa_kernel([m[name]]) if name in m else contextlib.nullcontext()
DTMAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def save_sync_typed2(path, net, tc, dtype_name):
    """Sync payload; E25.save_sync_typed usa getattr(torch,'bf16') -> AttributeError."""
    dt = DTMAP[dtype_name]

    def cast_sd(mod):
        return {k: (v.detach().to("cpu", dt) if v.is_floating_point() else v.detach().cpu())
                for k, v in mod.state_dict().items()}
    torch.save({"tx": cast_sd(net), "textcond": cast_sd(tc)}, path)


def gpu_snapshot(net, tc):
    return {"tx": {k: v.detach().clone() for k, v in net.state_dict().items()},
            "textcond": {k: v.detach().clone() for k, v in tc.state_dict().items()}}


@torch.no_grad()
def apply_delta(net, tc, avg_sd, snap):
    """w <- w + (avg - snapshot) tensor a tensor (speculative)."""
    for part, mod in (("tx", net), ("textcond", tc)):
        params = dict(mod.named_parameters())
        buffers = dict(mod.named_buffers())
        for name, t in avg_sd[part].items():
            tgt = params.get(name, buffers.get(name))
            if tgt is None:
                continue
            d = t.to(DEV, dtype=torch.float32) - snap[part][name].float()
            tgt.add_(d.to(tgt.dtype))


def avg_tensors_from_acc(acc, n):
    return {part: {name: acc[(part, name)] / n for name in
                   [k[1] for k in acc if k[0] == part]} for part in MK}


class BgSaver:
    def __init__(self):
        self.th = None
        self.path = None

    def save_async(self, path, net, tc, opt, step, outer, meta):
        self.join()
        snap = {"tx": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                "textcond": {k: v.detach().cpu().clone() for k, v in tc.state_dict().items()},
                "step": step, "outer": outer, **meta}
        osd = opt.state_dict()
        snap_opt = {}
        for pid, st in osd["state"].items():
            snap_opt[pid] = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                             for k, v in st.items()}
        snap["opt"] = {"state": snap_opt, "param_groups": osd["param_groups"]}
        tmp = path + ".tmp%d" % os.getpid()
        self.path = path

        def _run():
            torch.save(snap, tmp)
            os.replace(tmp, path)
        self.th = threading.Thread(target=_run, daemon=True)
        self.th.start()

    def join(self):
        if self.th is not None:
            self.th.join()
            self.th = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="diloco", choices=["diloco", "single"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--nranks", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--local-steps", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scale-weight", default="sqrt", choices=["token", "sqrt", "equal"])
    ap.add_argument("--text-drop", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--nl", type=int, default=20)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=20)
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--warm-mode", default="slice", choices=["slice", "exact", "skip"])
    ap.add_argument("--repo", default=PURE)
    ap.add_argument("--run", default="zo400m_fast2")
    ap.add_argument("--resume", default="")
    ap.add_argument("--resume-hf", default="")
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--out", default="hirespar_512_xattn_zo400m_fast2.pt")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--outer-lr", type=float, default=1.0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--poll", type=int, default=3)
    ap.add_argument("--compile", default="default",
                    choices=["off", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--fast2", type=int, default=1)
    ap.add_argument("--data", default="fast2", choices=["mem", "fast", "fast2"])
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--ce-chunk", type=int, default=0)
    ap.add_argument("--sdpa-backend", default="auto",
                    choices=["auto", "flash", "mem_eff", "math", "cudnn"])
    ap.add_argument("--sync-dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--stream-avg", action="store_true")
    ap.add_argument("--async-hf", type=int, default=1)
    ap.add_argument("--bg-save", type=int, default=1)
    ap.add_argument("--speculative", type=int, default=0)
    ap.add_argument("--spec-check", type=int, default=20)
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-tag", default="2m")
    ap.add_argument("--data-prefixes", default="aligned,aligned2m")
    ap.add_argument("--save-dir", default=os.path.join(ROOT, "exp"))
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hf", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    if a.speculative and a.outer_lr != 1.0:
        log("speculative exige --outer-lr 1.0; desligando speculative")
        a.speculative = 0
    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)
    plan = dict(mode=a.mode, rank=a.rank, nranks=a.nranks, rounds=a.rounds,
                local_steps=a.local_steps, bs=a.bs, lr=a.lr, compile=a.compile,
                fast2=a.fast2, data=a.data, prefetch=a.prefetch, ce_chunk=a.ce_chunk,
                sync_dtype=a.sync_dtype, stream_avg=a.stream_avg, bg_save=a.bg_save,
                speculative=a.speculative, poll=a.poll, repo=a.repo, run=a.run, **size)
    log("EXP26", json.dumps(plan))
    if a.dry_run:
        log("dry-run: nada treinado"); return
    if a.mode == "diloco":
        if not a.yes:
            raise SystemExit("recusado: DiLoCo exige --yes (4 contas/pods)")
        if a.nranks < 4:
            raise SystemExit("DiLoCo: --nranks>=4")
    if not torch.cuda.is_available():
        raise SystemExit("exp26 exige GPU")

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok) if not a.no_hf else None
    os.makedirs(a.save_dir, exist_ok=True)
    pre = "diloco/%s" % a.run
    if a.mode == "diloco" and a.rank == 0 and api is not None:
        try:
            D._upload(api, a.repo,
                      D._json(os.path.join(a.save_dir, "_diloco_plan.json"), plan),
                      pre + "/state.json")
        except Exception as e:
            log("state.json", str(e)[:80])

    torch.manual_seed(a.seed + a.rank)
    np.random.seed(a.seed + a.rank)
    torch.set_float32_matmul_precision("high")
    codes, toks = load_data(tok, a.cache_dir, a.limit,
                            tuple(x.strip() for x in a.data_prefixes.split(",") if x.strip()),
                            a.cache_tag)
    net = TX(K, SCALES, LSUM, d=a.d, nl=a.nl, nh=a.nh)
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    sd = torch.load(hf_hub_download(a.repo, a.warm, repo_type="dataset", token=tok),
                    map_location="cpu", weights_only=False)
    if a.warm_mode == "skip":
        pass
    elif sd["tx"]["tok.weight"].shape == net.state_dict()["tok.weight"].shape:
        net.load_state_dict(sd["tx"], strict=False)
        if "textcond" in sd:
            tc.load_state_dict(sd["textcond"], strict=False)
    else:
        c, t, s = partial_warm(net, tc, sd)
        log("warm slice %d/%d (%d pulados)" % (c, t, s))
    net.to(DEV).train(); tc.to(DEV).train()
    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=bool(a.fused))
    if a.fast2:
        raw = partial(NF2.loss_fn_fast2, scale_weight=a.scale_weight, ce_chunk=a.ce_chunk)
    else:
        raw = partial(NF.loss_fn_fast, scale_weight=a.scale_weight, ce_chunk=a.ce_chunk)

    fastdata = None
    if a.data in ("fast", "fast2"):
        cls = NF2.FastData2 if a.data == "fast2" else NF.FastData
        fastdata = cls(codes, toks, DEV, a.bs, seed=a.seed + 7 * a.rank,
                       text_drop=a.text_drop, prefetch=a.prefetch)
    g = torch.Generator().manual_seed(a.seed + 7 * a.rank)

    def next_batch():
        if fastdata is not None:
            return fastdata.get()
        idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
        x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
        tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
        if a.text_drop > 0:
            m = torch.rand(tk.shape[0], generator=g).to(tk.device) < a.text_drop
            tk = tk.clone(); tk[m] = 0
        return x, tk

    # cuDNN+compile exige q/k/v contiguos (meta-kernel quebra com strides):
    # setar ANTES do compile_loss (warmup), senao guard-miss recompila no 1o step.
    if a.sdpa_backend == "cudnn" and a.compile != "off":
        NF2.CONTIG_SDP = True
        log("cudnn+compile: CONTIG_SDP=True")
    x0 = torch.from_numpy(codes[:a.bs]).long().to(DEV)
    t0 = torch.from_numpy(toks[:a.bs]).bfloat16().to(DEV)
    with _sdpa_ctx(a.sdpa_backend):
        fn, how = NF.compile_loss(raw, a.compile, (net, tc, x0, t0), ps)
    del x0, t0
    log("compile=%s fast2=%s data=%s prefetch=%s sync=%s stream=%s bgsave=%s spec=%s"
        % (how, a.fast2, a.data, a.prefetch, a.sync_dtype, a.stream_avg, a.bg_save,
           a.speculative))
    # sdpa_kernel() devolve um _GeneratorContextManager de uso unico: criar um
    # ctx novo por step (reusar o mesmo objeto quebra no 2o enter).
    state_path = os.path.join(a.save_dir, "resume_k%d.pt" % a.rank)
    start_round, step0, outer = 0, 0, {}
    if a.mode == "diloco" and a.resume_hf:
        sdr = torch.load(hf_hub_download(a.repo, a.resume_hf, repo_type="dataset", token=tok),
                         map_location="cpu", weights_only=False)
        net.load_state_dict(sdr["tx"]); tc.load_state_dict(sdr["textcond"])
        outer = sdr.get("outer", {}) or {}
        start_round = int(sdr.get("round", a.start_round))
        step0 = int(sdr.get("step", 0))
        log("resume-hf round %d step %d (%s)" % (start_round, step0, a.resume_hf))
    if a.resume and os.path.exists(a.resume):
        sd2 = D.load_state(a.resume, net, tc, opt, size)
        start_round = int(sd2.get("round", 0)); step0 = int(sd2.get("step", 0))
        outer = sd2.get("outer", {})
        log("resume round %d step %d" % (start_round, step0))

    saver = BgSaver()
    pool = ThreadPoolExecutor(max_workers=1) if (a.async_hf and api is not None) else None
    pend_upload = []
    pending = [None]          # speculative: dict(rnd, snap, acc, got)
    sync_times = [0.0, 0.0]   # [sync_s acumulado, round_s acumulado]
    step_box = [step0]

    def maybe_resolve_speculative(force=False):
        """Speculative: se a media da rodada pendente ja' existe, aplica o delta.
        Retorna True se resolveu (ou nao ha pendente). Nunca levanta."""
        if pending[0] is None:
            return True
        p = pending[0]
        rnd = p["rnd"]
        try:
            have = D._files(api, a.repo, pre)
            if "r%03d_ABORT" % rnd in have:
                raise D.DiLoCoAbort("rank par abortou a rodada %d" % rnd)
            avg_name = "r%03d_avg.pt" % rnd
            if a.rank == 0:
                if p["acc"] is None:
                    p["acc"] = {}; p["got"] = set()
                    if a.stream_avg:
                        E25.acc_add(p["acc"], p["sync_local"]); p["got"].add(
                            "r%03d_k%d.pt" % (rnd, a.rank))
                if a.stream_avg:
                    for k in range(a.nranks):
                        nm = "r%03d_k%d.pt" % (rnd, k)
                        if nm in have and nm not in p["got"]:
                            pp = os.path.join(a.save_dir, nm)
                            D._download(a.repo, "%s/%s" % (pre, nm), pp, tok)
                            E25.acc_add(p["acc"], pp); p["got"].add(nm)
                want = {"r%03d_k%d.pt" % (rnd, k) for k in range(a.nranks)}
                if not want <= have or (a.stream_avg and len(p["got"]) < a.nranks):
                    return False
                if a.stream_avg:
                    avg_sd = avg_tensors_from_acc(p["acc"], a.nranks)
                else:
                    paths = []
                    for k in range(a.nranks):
                        pp = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, k))
                        if k != a.rank:
                            D._download(a.repo, "%s/r%03d_k%d.pt" % (pre, rnd, k), pp, tok)
                        paths.append(pp)
                    tmpd = {}
                    acc = {}
                    for pp in paths:
                        E25.acc_add(acc, pp)
                    avg_sd = avg_tensors_from_acc(acc, len(paths))
                apply_delta(net, tc, avg_sd, p["snap"])
                # publica a media (arquivo bf16-target = dtype dos params) em bg
                tmp = os.path.join(a.save_dir, "r%03d_avg.pt" % rnd)
                _odt = DTMAP[a.sync_dtype]
                torch.save({"tx": {k: v.detach().to(_odt).cpu() for k, v in avg_sd["tx"].items()},
                            "textcond": {k: v.detach().to(_odt).cpu() for k, v in avg_sd["textcond"].items()},
                            "round": rnd, "step": step_box[0], "outer": outer, **size}, tmp)
                if pool is not None:
                    fut = pool.submit(D._upload, api, a.repo, tmp, "%s/%s" % (pre, avg_name))
                    pend_upload.append((fut, tmp))
                else:
                    D._upload(api, a.repo, tmp, "%s/%s" % (pre, avg_name))
                log("SPEC: media r%d computada (rank0) e delta aplicado" % rnd)
            else:
                if avg_name not in have:
                    return False
                pp = os.path.join(a.save_dir, avg_name)
                D._download(a.repo, "%s/%s" % (pre, avg_name), pp, tok)
                sd3 = torch.load(pp, map_location="cpu", weights_only=False)
                apply_delta(net, tc, {"tx": sd3["tx"], "textcond": sd3["textcond"]}, p["snap"])
                log("SPEC: media r%d baixada e delta aplicado (rank %d)" % (rnd, a.rank))
            pending[0] = None
            return True
        except D.DiLoCoAbort:
            raise
        except Exception as e:
            log("SPEC check falhou r%d (%s) — sigo especulando" % (rnd, str(e)[:120]))
            return False

    def train_steps(n, rnd_label):
        tw = time.time()
        for i in range(n):
            if (pending[0] is not None and a.speculative and a.spec_check > 0
                    and (i + 1) % a.spec_check == 0):
                maybe_resolve_speculative()
            opt.zero_grad(set_to_none=True)
            for _ in range(max(1, a.accum)):
                x, tk = next_batch()
                with _sdpa_ctx(a.sdpa_backend), torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = fn(net, tc, x, tk) / max(1, a.accum)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            step_box[0] += 1
            if (i + 1) % a.log_every == 0:
                torch.cuda.synchronize()
                now = time.time()
                sps = a.log_every / (now - tw); tw = now
                log("%s step %d ce %.4f %.2f step/s %.1f samp/s vram %.1fGB spec=%s"
                    % (rnd_label, step_box[0], float(loss.detach()) * a.accum, sps,
                       sps * a.bs * a.accum, torch.cuda.max_memory_reserved() / 1e9,
                       pending[0] is not None))
        return step_box[0]

    def save_resume(rnd):
        if a.bg_save:
            saver.save_async(state_path, net, tc, opt, step_box[0], outer,
                             {"round": rnd, "rank": a.rank, **size})
        else:
            saver.join()
            D.save_state(state_path, net, tc, opt, step_box[0], outer,
                         {"round": rnd, "rank": a.rank, **size})

    def publish_ckpt(rnd):
        out = os.path.join(a.save_dir, a.out)
        torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                    "step": step_box[0], "round": rnd, "xattn": True, "aligned": True,
                    "diloco": a.nranks, **size}, out)
        if a.rank == 0 and api is not None:
            if pool is not None:
                ver = out + ".r%03d" % rnd
                import shutil
                shutil.copyfile(out, ver)
                fut = pool.submit(D._upload, api, a.repo, ver, "ckpt/" + a.out)
                pend_upload.append((fut, ver))
                log("ckpt r%d subindo em background" % rnd)
            else:
                try:
                    D._upload(api, a.repo, out, "ckpt/" + a.out)
                except Exception as e:
                    log("hf", str(e)[:80])
        log("SAVED", a.out, "round", rnd)

    # ================= single =================
    if a.mode == "single":
        train_steps(a.steps, "single")
        p = os.path.join(a.save_dir, a.out)
        torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(), "step": step_box[0],
                    "xattn": True, "aligned": True, **size}, p)
        log("EXP26_SINGLE_DONE step %d" % step_box[0])
        saver.join()
        return

    # ================= DiLoCo =================
    for rnd in range(start_round + 1, a.rounds + 1):
        t_round = time.time()
        t_sync0 = time.time()
        step_box[0] = step0 if rnd == start_round + 1 else step_box[0]
        # --- treino local (especulando a rodada anterior, se houver) ---
        t0tr = time.time()
        train_steps(a.local_steps, "r%d" % rnd)
        train_s = time.time() - t0tr
        if pending[0] is not None:
            log("SPEC: rodada %d terminou ainda especulando r%d; resolvendo sync"
                % (rnd, pending[0]["rnd"]))
            t0w = time.time()
            while not maybe_resolve_speculative(force=True):
                # espera ativa com poll (resolucao sincrona)
                have = D._files(api, a.repo, pre)
                if time.time() - t0w > a.timeout:
                    raise D.DiLoCoAbort("timeout resolvendo SPEC r%d" % pending[0]["rnd"])
                time.sleep(a.poll)
            sync_times[0] += time.time() - t_sync0 - train_s
        # --- snapshot + upload dos meus pesos DESTA rodada ---
        snap = gpu_snapshot(net, tc) if a.speculative else None
        mine = "%s/r%03d_k%d.pt" % (pre, rnd, a.rank)
        sync_local = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, a.rank))
        t0up = time.time()
        save_sync_typed2(sync_local, net, tc, a.sync_dtype)
        D._upload(api, a.repo, sync_local, mine)
        up_s = time.time() - t0up
        log("r%d upload %.0fs (%s, %.2f GB)" % (rnd, up_s, a.sync_dtype,
            os.path.getsize(sync_local) / 1e9))
        if a.speculative and rnd < a.rounds:
            pending[0] = dict(rnd=rnd, snap=snap, sync_local=sync_local,
                              acc=None, got=set())
            # save do resume: pesos atuais (speculativos) — crash recovery aprox.
            save_resume(rnd)
            tt = time.time() - t_round
            sync_times[1] += tt
            log("rodada %d ok em %.0fs (train %.0fs upload %.0fs, SPEC p/ r%d) | sync_frac_cum=%.3f"
                % (rnd, tt, train_s, up_s, rnd, sync_times[0] / max(1.0, sync_times[1])))
            continue
        # --- caminho sincrono: barreira + media (stream opcional) ---
        t0w = time.time()
        acc, got = {}, set()
        if a.stream_avg and a.rank == 0:
            got.add("r%03d_k%d.pt" % (rnd, a.rank))
            E25.acc_add(acc, sync_local)
        want = {"r%03d_k%d.pt" % (rnd, k) for k in range(a.nranks)}
        while True:
            have = D._files(api, a.repo, pre)
            if "r%03d_ABORT" % rnd in have:
                raise D.DiLoCoAbort("rank par abortou a rodada %d" % rnd)
            if a.stream_avg and a.rank == 0:
                for k in range(a.nranks):
                    nm = "r%03d_k%d.pt" % (rnd, k)
                    if nm in have and nm not in got:
                        pp = os.path.join(a.save_dir, nm)
                        D._download(a.repo, "%s/%s" % (pre, nm), pp, tok)
                        E25.acc_add(acc, pp); got.add(nm)
            if not (want - have):
                break
            if time.time() - t0w > a.timeout:
                log("TIMEOUT esperando %s" % sorted(want - have))
                raise D.DiLoCoAbort("timeout rodada %d" % rnd)
            time.sleep(a.poll)
        wait_s = time.time() - t0w
        t0a = time.time()
        avg_name = "r%03d_avg.pt" % rnd
        if a.rank == 0:
            if a.stream_avg:
                E25.average_from_acc(net, tc, acc, len(got), outer, None,
                                     a.outer_momentum, a.outer_lr)
            else:
                paths = []
                for k in range(a.nranks):
                    pp = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, k))
                    if k != a.rank:
                        D._download(a.repo, "%s/r%03d_k%d.pt" % (pre, rnd, k), pp, tok)
                    paths.append(pp)
                outer = D.average_into(net, tc, paths, outer, None,
                                       a.outer_lr, a.outer_momentum)
            tmp = os.path.join(a.save_dir, avg_name)
            if a.sync_dtype in ("bf16", "fp16"):
                _dt = DTMAP[a.sync_dtype]
                with torch.no_grad():   # rank0 fica identico aos demais (avg bf16)
                    for _p in ps:
                        _p.copy_(_p.to(_dt).float())
                torch.save({"tx": {k: v.detach().to(_dt).cpu() for k, v in net.state_dict().items()},
                            "textcond": {k: v.detach().to(_dt).cpu() for k, v in tc.state_dict().items()},
                            "round": rnd, "step": step_box[0], "outer": outer, **size}, tmp)
            else:
                torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                            "round": rnd, "step": step_box[0], "outer": outer, **size}, tmp)
            D._upload(api, a.repo, tmp, "%s/%s" % (pre, avg_name))
            log("AVG rodada %d publicada" % rnd)
        else:
            t0d = time.time()
            while avg_name not in D._files(api, a.repo, pre):
                if time.time() - t0d > a.timeout:
                    raise D.DiLoCoAbort("sem media na rodada %d" % rnd)
                time.sleep(a.poll)
            pp = os.path.join(a.save_dir, avg_name)
            D._download(a.repo, "%s/%s" % (pre, avg_name), pp, tok)
            sd3 = torch.load(pp, map_location="cpu", weights_only=False)
            net.load_state_dict(sd3["tx"]); tc.load_state_dict(sd3["textcond"])
            outer = sd3.get("outer", {}) or {}
            log("AVG rodada %d carregada" % rnd)
        avg_s = time.time() - t0a
        save_resume(rnd)
        if rnd % a.save_every == 0 or rnd == a.rounds:
            publish_ckpt(rnd)
        for fut, ver in list(pend_upload):
            if fut.done():
                pend_upload.remove((fut, ver))
                try:
                    os.remove(ver)
                except Exception:
                    pass
        tt = time.time() - t_round
        sync_times[0] += up_s + wait_s + avg_s
        sync_times[1] += tt
        log("rodada %d ok em %.0fs (train %.0fs upload %.0fs wait %.0fs avg %.0fs) | sync_frac_cum=%.3f"
            % (rnd, tt, train_s, up_s, wait_s, avg_s, sync_times[0] / max(1.0, sync_times[1])))
    saver.join()
    if pool is not None:
        pool.shutdown(wait=True)
    log("EXP26_DILOCO_DONE rank %d step %d sync_frac=%.3f"
        % (a.rank, step_box[0], sync_times[0] / max(1.0, sync_times[1])))


if __name__ == "__main__":
    try:
        main()
    except D.DiLoCoAbort as e:
        log("DILOCO_ABORT", str(e))
        sys.exit(3)
