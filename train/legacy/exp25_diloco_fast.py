"""exp25 — DiLoCo/single do NCM xattn com o fastpath de implementacao (opt/ncm_fastpath).

Mesma arquitetura, mesma loss (incl. --scale-weight), mesmos dados, mesmo
plumbing DiLoCo do `exp22_diloco.py` (reusa _upload/_download/_files/save_state/
average_into por import — o protocolo HF e' identico). So' muda a EXECUCAO:

  --fast-loss 1     loss_fn_fast (xattn-SDPA KV 1x, upsample inteiro, PL fundida)
  --compile MODE    torch.compile com warmup protegido (falha -> eager, sem cair)
  --data fast       uint8 pinado + cast na GPU (--prefetch: stream lateral)
  --ce-chunk N      CE fatiada (workspace menor)
  --sdpa-backend    flash|mem_eff|math|auto
  --grad-ckpt       checkpoint da loss inteira (recompute; so' se o bs travar)
  --no-clip         pula clip_grad_norm_ (muda trajetoria se o clip atuar!)
  --sync-dtype bf16 DiLoCo: sobe pesos em bf16 (metade do trafego; media com
                    erro de quantizacao ~0,2% — NAO e' paridade; medir no bench)
  --stream-avg      rank0 baixa/acumula cada rank assim que o arquivo aparece
                    (sobrepoe download+media com os uploads dos pares)
  --async-hf 1      upload do ckpt publico em thread (arquivo versionado por rodada)
  --mode single     sem DiLoCo: loop simples de --steps (smoke numa B200 so')

Defaults conservadores: compile=default (com fallback), demais levers desligados
salvo --fast-loss 1/--data fast --prefetch pedidos pelo launcher. Uso tipico (Zo,
via cloud/zo_opt_launch.py):
  python -u exp/exp25_diloco_fast.py --yes --rank 0 --nranks 4 --rounds 12 \
      --local-steps 1000 --bs 12 --lr 1e-4 --d 1280 --nl 20 --nh 16 --tc_nl 20 \
      --scale-weight sqrt --text-drop 0.1 --compile default --fast-loss 1 \
      --data fast --prefetch --stream-avg --async-hf 1 --poll 5 \
      --run zo400m_fast --save-dir /opt/ncm --cache-dir /opt/ncm/cache --limit 300
"""
import argparse
import contextlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_TOKEN", "")

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
from huggingface_hub import HfApi, hf_hub_download   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "_opt"), os.path.join(ROOT, "opt"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp22_diloco as D                             # noqa: E402  (plumbing HF/DiLoCo)
import exp6_text_xattn as E6                         # noqa: E402
from exp22_train_xattn_aligned_400m import (         # noqa: E402
    K, LSUM, PURE, SCALES, load_data, partial_warm, log)
from infer_opt import TX                             # noqa: E402
import ncm_fastpath as NF                            # noqa: E402

DEV = "cuda"
MK = D.MK


def save_sync_typed(path, net, tc, dtype_name):
    """Payload de sync; dtype_name='bf16' sobe metade dos bytes (erro ~2^-9 rel)."""
    if dtype_name in ("fp32", "float32", None):
        D.save_sync(path, net, tc)
        return
    dt = getattr(torch, dtype_name)

    def cast_sd(mod):
        return {k: (v.detach().to("cpu", dt) if v.is_floating_point() else v.detach().cpu())
                for k, v in mod.state_dict().items()}
    torch.save({"tx": cast_sd(net), "textcond": cast_sd(tc)}, path)


@torch.no_grad()
def average_from_acc(net, tc, acc, n, outer, start_weights, outer_lr, outer_momentum):
    """Igual a `D.average_into`, mas a partir do acumulador ja' baixado (streaming)."""
    for part, mod in zip(MK, (net, tc)):
        new, tgt = {}, mod.state_dict()
        for name in tgt:
            if (part, name) not in acc:
                continue
            mean = acc[(part, name)] / n
            if start_weights is not None and outer_lr != 1.0:
                w0 = start_weights[(part, name)].float()
                pg = mean - w0
                u = outer.get((part, name))
                u = pg if u is None else outer_momentum * u.to(pg.dtype) + pg
                outer[(part, name)] = u
                new[name] = (w0 + outer_lr * u).to(tgt[name].dtype)
            else:
                new[name] = mean.to(tgt[name].dtype)
        mod.load_state_dict(new, strict=False)
    return outer


def acc_add(acc, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for part in MK:
        for name, t in sd[part].items():
            t = t.float()
            key = (part, name)
            acc[key] = t.clone() if key not in acc else acc[key] + t
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="diloco", choices=["diloco", "single"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--nranks", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-steps", type=int, default=500)
    ap.add_argument("--steps", type=int, default=2000, help="mode single")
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
    ap.add_argument("--run", default="zo400m_fast")
    ap.add_argument("--resume", default="")
    ap.add_argument("--resume-hf", default="")
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--out", default="hirespar_512_xattn_zo400m_fast.pt")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--outer-lr", type=float, default=1.0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--poll", type=int, default=5)
    ap.add_argument("--on-timeout", default="abort", choices=["abort", "keep"])
    # ---- levers de implementacao ----
    ap.add_argument("--compile", default="default",
                    choices=["off", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--fast-loss", type=int, default=1)
    ap.add_argument("--data", default="mem", choices=["mem", "fast"])
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--ce-chunk", type=int, default=0)
    ap.add_argument("--sdpa-backend", default="auto", choices=["auto", "flash", "mem_eff", "math"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--sync-dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--stream-avg", action="store_true")
    ap.add_argument("--async-hf", type=int, default=0)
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

    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)
    plan = dict(mode=a.mode, rank=a.rank, nranks=a.nranks, rounds=a.rounds,
                local_steps=a.local_steps, bs=a.bs, accum=a.accum, lr=a.lr,
                compile=a.compile, fast_loss=a.fast_loss, data=a.data,
                prefetch=a.prefetch, ce_chunk=a.ce_chunk, sdpa=a.sdpa_backend,
                grad_ckpt=a.grad_ckpt, no_clip=a.no_clip, sync_dtype=a.sync_dtype,
                stream_avg=a.stream_avg, async_hf=a.async_hf, repo=a.repo,
                run=a.run, **size)
    log("EXP25", json.dumps(plan))
    if a.dry_run:
        log("dry-run: nada treinado"); return
    if a.mode == "diloco":
        if not a.yes:
            raise SystemExit("recusado: DiLoCo exige --yes (4 contas/pods)")
        if a.nranks < 4:
            raise SystemExit("DiLoCo: --nranks>=4")
    if not torch.cuda.is_available():
        raise SystemExit("exp25 exige GPU (use exp/bench_ncm_b200.py --parity-only no CPU)")

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok) if not a.no_hf else None
    os.makedirs(a.save_dir, exist_ok=True)
    pre = "diloco/%s" % a.run

    if a.mode == "diloco" and a.rank == 0 and api is not None:
        try:
            D._upload(api, a.repo, D._json(os.path.join(a.save_dir, "_diloco_plan.json"), plan),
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
    npar = sum(p.numel() for p in net.parameters()) + sum(p.numel() for p in tc.parameters())
    log("params %.1fM fast_loss=%s" % (npar / 1e6, bool(a.fast_loss)))

    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=bool(a.fused))
    from functools import partial
    if a.fast_loss:
        raw = partial(NF.loss_fn_fast, scale_weight=a.scale_weight, ce_chunk=a.ce_chunk)
    else:
        raw = partial(E6.loss_fn, scale_weight=a.scale_weight)

    # ---- dados ----
    fastdata = None
    if a.data == "fast":
        fastdata = NF.FastData(codes, toks, DEV, a.bs, seed=a.seed + 7 * a.rank,
                               text_drop=a.text_drop, prefetch=a.prefetch)
    g = torch.Generator().manual_seed(a.seed + 7 * a.rank)

    def next_batch():
        if fastdata is not None:
            return fastdata.get()           # (x, tk) — text_drop ja' aplicado
        idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
        x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
        tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
        if a.text_drop > 0:
            m = torch.rand(tk.shape[0], generator=g).to(tk.device) < a.text_drop
            if bool(m.any()):
                tk = tk.clone(); tk[m] = 0
        return x, tk

    # ---- compile (warmup protegido) ----
    x0 = torch.from_numpy(codes[:a.bs]).long().to(DEV)
    t0 = torch.from_numpy(toks[:a.bs]).bfloat16().to(DEV)
    fn, how = NF.compile_loss(raw, a.compile, (net, tc, x0, t0), ps)
    del x0, t0
    log("compile=%s sdpa=%s data=%s prefetch=%s ce_chunk=%d clip=%s"
        % (how, a.sdpa_backend, a.data, a.prefetch, a.ce_chunk, not a.no_clip))
    kctx = NF.sdpa_ctx(a.sdpa_backend)

    def loss_call(x, tk):
        if a.grad_ckpt:
            return torch.utils.checkpoint.checkpoint(
                lambda a_, b_: fn(net, tc, a_, b_), x, tk, use_reentrant=False)
        return fn(net, tc, x, tk)

    state_path = os.path.join(a.save_dir, "resume_k%d.pt" % a.rank)
    start_round, step0, outer = 0, 0, {}
    if a.mode == "diloco" and a.resume_hf:
        sdr = torch.load(hf_hub_download(a.repo, a.resume_hf, repo_type="dataset", token=tok),
                         map_location="cpu", weights_only=False)
        net.load_state_dict(sdr["tx"]); tc.load_state_dict(sdr["textcond"])
        outer = sdr.get("outer", {}) or {}
        start_round = int(sdr.get("round", a.start_round)); step0 = int(sdr.get("step", 0))
        log("resume-hf round %d step %d" % (start_round, step0))
    if a.resume and os.path.exists(a.resume):
        sd2 = D.load_state(a.resume, net, tc, opt, size)
        start_round = int(sd2.get("round", 0)); step0 = int(sd2.get("step", 0))
        outer = sd2.get("outer", {})
        log("resume round %d step %d" % (start_round, step0))

    pool = ThreadPoolExecutor(max_workers=1) if (a.async_hf and api is not None) else None
    pend_upload = []                        # (future, path_versionado)

    def train_steps(n, rnd_label):
        step = step0
        tw = time.time()
        for i in range(n):
            opt.zero_grad(set_to_none=True)
            for _ in range(max(1, a.accum)):
                x, tk = next_batch()
                with kctx, torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_call(x, tk) / max(1, a.accum)
                loss.backward()
            if not a.no_clip:
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            step += 1
            if (i + 1) % a.log_every == 0:
                torch.cuda.synchronize()
                now = time.time()
                sps = a.log_every / (now - tw); tw = now
                log("%s step %d ce %.4f %.2f step/s %.1f samp/s vram %.1fGB"
                    % (rnd_label, step, float(loss.detach()) * a.accum, sps,
                       sps * a.bs * a.accum, torch.cuda.max_memory_reserved() / 1e9))
        return step

    # ================= single =================
    if a.mode == "single":
        step = step0
        tw = time.time()
        for i in range(a.steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(max(1, a.accum)):
                x, tk = next_batch()
                with kctx, torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_call(x, tk) / max(1, a.accum)
                loss.backward()
            if not a.no_clip:
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step(); step += 1
            if (i + 1) % a.log_every == 0:
                torch.cuda.synchronize(); now = time.time()
                sps = a.log_every / (now - tw); tw = now
                log("step %d ce %.4f %.2f step/s %.1f samp/s vram %.1fGB"
                    % (step, float(loss.detach()) * a.accum, sps, sps * a.bs * a.accum,
                       torch.cuda.max_memory_reserved() / 1e9))
            if (i + 1) % a.save_every == 0 or i + 1 == a.steps:
                p = os.path.join(a.save_dir, a.out)
                torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(), "step": step,
                            "xattn": True, "aligned": True, **size}, p)
                log("SAVED", a.out, step)
        log("EXP25_SINGLE_DONE step %d" % step)
        return

    # ================= DiLoCo =================
    step = step0
    for rnd in range(start_round + 1, a.rounds + 1):
        t_round = time.time()
        step0 = step
        w0 = None
        if a.outer_lr != 1.0:
            w0 = {("tx", n): t.detach().float().cpu().clone() for n, t in net.state_dict().items()}
            w0.update({("textcond", n): t.detach().float().cpu().clone()
                       for n, t in tc.state_dict().items()})
        step = train_steps(a.local_steps, "r%d" % rnd)
        # corrige o contador interno do train_steps (ele parte de step0 da closure)
        D.save_state(state_path, net, tc, opt, step, outer, {"round": rnd, "rank": a.rank, **size})
        log("local salvo", state_path)
        if a.no_hf:
            log("no-hf: sem media (rank %d)" % a.rank); break

        mine = "%s/r%03d_k%d.pt" % (pre, rnd, a.rank)
        sync_local = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, a.rank))
        save_sync_typed(sync_local, net, tc, a.sync_dtype)
        try:
            D._upload(api, a.repo, sync_local, mine)
        except Exception as e:
            log("upload falhou", str(e)[:120])
            raise D.DiLoCoAbort("upload rank %d" % a.rank)
        want = {"r%03d_k%d.pt" % (rnd, k) for k in range(a.nranks)}
        avg_name = "r%03d_avg.pt" % rnd
        # ---- barreira (rank0 pode baixar/acumular em streaming) ----
        acc, got = {}, ({("r%03d_k%d.pt" % (rnd, a.rank))} if a.stream_avg and a.rank == 0 else set())
        if a.stream_avg and a.rank == 0:
            acc_add(acc, sync_local)
        t0 = time.time()
        while True:
            have = D._files(api, a.repo, pre)
            if "r%03d_ABORT" % rnd in have:
                raise D.DiLoCoAbort("rank par abortou a rodada %d" % rnd)
            if a.stream_avg and a.rank == 0:
                for k in range(a.nranks):
                    nm = "r%03d_k%d.pt" % (rnd, k)
                    if nm in have and nm not in got:
                        p = os.path.join(a.save_dir, nm)
                        D._download(a.repo, "%s/%s" % (pre, nm), p, tok)
                        acc_add(acc, p); got.add(nm)
                        log("stream-avg: acumulado %s (%d/%d)" % (nm, len(got), a.nranks))
            miss = want - have
            if not miss:
                break
            if time.time() - t0 > a.timeout:
                log("TIMEOUT esperando %s" % sorted(miss))
                if a.rank == 0:
                    ab = os.path.join(a.save_dir, "_diloco_abort")
                    open(ab, "w").write(str(miss))
                    try:
                        D._upload(api, a.repo, ab, "%s/r%03d_ABORT" % (pre, rnd))
                    except Exception:
                        pass
                if a.on_timeout == "abort":
                    raise D.DiLoCoAbort("timeout rodada %d (%s)" % (rnd, sorted(miss)))
                log("on-timeout=keep: sigo com os pesos locais"); break
            time.sleep(a.poll)
        have = D._files(api, a.repo, pre)
        if want - have:
            continue
        # ---- media ----
        if a.rank == 0:
            if a.stream_avg:
                outer = average_from_acc(net, tc, acc, len(got), outer, w0,
                                         a.outer_lr, a.outer_momentum)
            else:
                paths = []
                for k in range(a.nranks):
                    p = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, k))
                    if k != a.rank:
                        D._download(a.repo, "%s/r%03d_k%d.pt" % (pre, rnd, k), p, tok)
                    paths.append(p)
                outer = D.average_into(net, tc, paths, outer, w0, a.outer_lr, a.outer_momentum)
            tmp = os.path.join(a.save_dir, avg_name)
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "round": rnd, "step": step, "outer": outer, **size}, tmp)
            D._upload(api, a.repo, tmp, "%s/%s" % (pre, avg_name))
            log("AVG rodada %d publicada" % rnd)
        else:
            t0 = time.time()
            while avg_name not in D._files(api, a.repo, pre):
                if time.time() - t0 > a.timeout:
                    raise D.DiLoCoAbort("sem media na rodada %d" % rnd)
                time.sleep(a.poll)
            p = os.path.join(a.save_dir, avg_name)
            D._download(a.repo, "%s/%s" % (pre, avg_name), p, tok)
            sd3 = torch.load(p, map_location="cpu", weights_only=False)
            net.load_state_dict(sd3["tx"]); tc.load_state_dict(sd3["textcond"])
            outer = sd3.get("outer", {}) or {}
            log("AVG rodada %d carregada" % rnd)
        # ---- ckpt publico ----
        if rnd % a.save_every == 0 or rnd == a.rounds:
            out = os.path.join(a.save_dir, a.out)
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "step": step, "round": rnd, "xattn": True, "aligned": True,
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
            D.save_state(state_path, net, tc, opt, step, outer,
                         {"round": rnd, "rank": a.rank, **size})
            log("SAVED", a.out, "round", rnd)
        # drena uploads pendentes sem apagar arquivo ainda em voo
        for fut, ver in list(pend_upload):
            if fut.done():
                pend_upload.remove((fut, ver))
                try:
                    os.remove(ver)
                except Exception:
                    pass
        log("rodada %d ok em %.0fs" % (rnd, time.time() - t_round))
    if pool is not None:
        pool.shutdown(wait=True)
    log("EXP25_DILOCO_DONE rank %d step %d" % (a.rank, step))


if __name__ == "__main__":
    try:
        main()
    except D.DiLoCoAbort as e:
        log("DILOCO_ABORT", str(e))
        sys.exit(3)
