"""Fast Zillion GPU driver: lazy cache streaming + overlapped deps/ckpt download.

Implements the <=2min first-training-step path without touching the old
cloud/zillion_train.py (kept intact for backwards compatibility):
  1. create/attach GPU sandbox;
  2. upload bundle (includes cloud/quad_cache_fast.py + patched exp22);
  3. START lazy cache builder in background (pure requests, no pip needed);
  4. IN PARALLEL: pip install only huggingface_hub+hf_xet+bitsandbytes, and
     download resume/warm ckpt with pure requests (cloud/quad_fetch.py);
  5. wait for meta_<tag>.live.json ready_rows >= 2048 (~7 s after step 3),
     then launch exp22 (patched exp22 reads only ready rows while the cache
     finishes streaming; it switches to the full dataset automatically);
  6. monitor, upload final ckpt to HF, delete sandbox unless --keep.

Usage:
  python cloud/zillion_train_fast.py run --recipe general --steps 9825 --max-minutes 330
  python cloud/zillion_train_fast.py run --recipe old --steps 300 --max-minutes 30 --keep
  python cloud/zillion_train_fast.py run --recipe general --sid sb-...   # attach existing
  # --compile off (default) => first step <2min; use --compile default for long runs
  # (compile warmup was ~188 s on 4090; persist inductor_cache in volume/image to reuse).
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from zillion_run import Z  # noqa: E402

LOGS = os.path.join(ROOT, "logs")
PURE = "jyrrj/ncm-codes-land-pure"


def hf_token():
    p = os.path.join(HERE, "_hf_token.txt")
    if os.path.exists(p):
        return open(p).read().strip()
    return os.environ.get("HF_TOKEN", "")


def wlog(msg):
    line = "%s %s" % (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"), msg)
    print(line, flush=True)
    try:
        os.makedirs(LOGS, exist_ok=True)
        with open(os.path.join(LOGS, "zillion_train_fast.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def make_bundle_bytes_fast():
    buf = io.BytesIO()
    files = []
    for sub in ("_opt", "exp", "opt"):
        d = os.path.join(ROOT, sub)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".py") and not fn.startswith("_test"):
                    files.append((sub + "/" + fn, os.path.join(d, fn)))
    for fn in ("quad_bootstrap_cache.py", "quad_cache_fast.py", "quad_fetch.py"):
        p = os.path.join(ROOT, "cloud", fn)
        if os.path.exists(p):
            files.append(("cloud/" + fn, p))
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for arc, path in files:
            tf.add(path, arcname=arc)
    return buf.getvalue()


def parse_dt(s):
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def _file_text(z, sid, path):
    r = z.get_file(sid, path, timeout=30)
    if r.status_code != 200:
        return None
    return r.content.decode("utf-8", errors="replace")


def _read_json(z, sid, path):
    t = _file_text(z, sid, path)
    if not t:
        return None
    try:
        return json.loads(t)
    except Exception:
        return None


def run(a):
    z = Z()
    hf = hf_token()
    recipe = a.recipe
    tag = "general" if recipe == "general" else "old"
    sid = a.sid
    created = False
    timings = {}
    t_start = time.time()
    try:
        if not sid:
            t_c = time.time()
            j = z.create(flavor=a.flavor, gpu="rtx-4090", ttl=a.ttl, idle=0,
                         idle_action="kill", node=a.node, image=a.image)
            sid = j.get("session_id") or j.get("id")
            created = True
            timings["create_s"] = round(time.time() - t_c, 2)
            wlog("[fast] sandbox %s created in %.1fs node=%s" % (
                sid, timings["create_s"], j.get("node")))
            time.sleep(0.5)
        else:
            wlog("[fast] attach sandbox %s" % sid)

        # 1) bundle
        t_c = time.time()
        r = z.put_file(sid, "/tmp/bundle.tar.gz", make_bundle_bytes_fast())
        if r.status_code != 200:
            raise RuntimeError("put bundle %s %s" % (r.status_code, r.text[:200]))
        o = z.exec_run(
            sid,
            "rm -rf /tmp/work && mkdir -p /tmp/work && tar -xzf /tmp/bundle.tar.gz -C /tmp/work && "
            "echo BUNDLE_OK", timeout=90, echo=False)
        if "BUNDLE_OK" not in (o.get("stdout") or ""):
            raise RuntimeError("bundle extract failed: %s" % str(o)[:300])
        timings["bundle_s"] = round(time.time() - t_c, 2)
        wlog("[fast] bundle uploaded+extracted %.1fs" % timings["bundle_s"])

        # 2) start cache builder in background NOW (pure requests; no pip)
        t_c = time.time()
        has_cache = z.exec_run(
            sid, "test -f /tmp/work/cache/meta_%s.json && echo FINAL_OK || echo NO_FINAL" % tag,
            timeout=30, echo=False).get("stdout", "")
        cache_eid = None
        if "FINAL_OK" not in has_cache:
            cache_cmd = (
                "cd /tmp/work && export HF_TOKEN=%s && "
                "python -u cloud/quad_cache_fast.py --which %s --out cache "
                "--connections %d --window %d --force > cache.log 2>&1"
            ) % (hf, tag, a.cache_connections, a.cache_window)
            if recipe == "old":
                cache_cmd = cache_cmd.replace(" --which old", " --which old --old-prefixes aligned")
            cache_eid = z.exec(sid, cache_cmd, background=True)["exec_id"]
            wlog("[fast] lazy cache builder started exec=%s" % cache_eid)
        else:
            wlog("[fast] final cache already present in sandbox; skipping builder")

        # 3) start checkpoint download in background (pure requests)
        fetch_eid = None
        if recipe == "general":
            fetch_cmd = (
                "cd /tmp/work && export HF_TOKEN=%s && "
                "if python cloud/quad_fetch.py jyrrj/ncm-codes-land-pure "
                "ckpt/xattn_1b_general.pt xattn_1b_general.pt > fetch.log 2>&1; then "
                "echo RESUME > resume_mode.txt; else "
                "python cloud/quad_fetch.py jyrrj/ncm-codes-land-pure "
                "diloco/zo400m_s2/r005_avg.pt r005_avg.pt >> fetch.log 2>&1 && echo R005 > resume_mode.txt; fi"
            ) % hf
        else:
            fetch_cmd = (
                "cd /tmp/work && export HF_TOKEN=%s && "
                "python cloud/quad_fetch.py jyrrj/ncm-codes-land-pure "
                "diloco/zo400m_s2/r005_avg.pt r005_avg.pt > fetch.log 2>&1 && echo R005 > resume_mode.txt"
            ) % hf
        fetch_eid = z.exec(sid, fetch_cmd, background=True)["exec_id"]
        wlog("[fast] ckpt fetch started exec=%s" % fetch_eid)

        # 4) deps (overlaps cache + fetch)
        t_deps = time.time()
        dep_cmd = (
            "python -c \"import huggingface_hub, bitsandbytes\" 2>/dev/null || "
            "python -m pip install --break-system-packages -q huggingface_hub hf_xet bitsandbytes 2>&1 | tail -2; "
            "python -c \"import huggingface_hub, bitsandbytes; print('DEPS_OK', huggingface_hub.__version__)\""
        )
        o = z.exec_run(sid, dep_cmd, timeout=420, echo=False)
        if "DEPS_OK" not in (o.get("stdout") or ""):
            raise RuntimeError("deps failed: %s" % str(o)[:400])
        timings["deps_s"] = round(time.time() - t_deps, 2)
        wlog("[fast] deps OK %.1fs (t=%.1fs)" % (timings["deps_s"], time.time() - t_start))

        # 5) wait first cache slice + fetch mode
        need = max(a.bs, min(2048, 2048 if recipe == "general" else 2048))
        t_wait = time.time()
        live = None
        while time.time() - t_wait < a.cache_wait_timeout:
            live = _read_json(z, sid, "/tmp/work/cache/meta_%s.live.json" % tag)
            if live and live.get("status") == "error":
                raise RuntimeError("cache builder error: %s" % live.get("error"))
            if live is None:
                final = _read_json(z, sid, "/tmp/work/cache/meta_%s.json" % tag)
                if final is not None:
                    live = final
            if live is not None:
                rr = int(live.get("ready_rows", 0))
                if rr >= live.get("rows", 0) or rr >= need:
                    break
            time.sleep(0.5)
        else:
            raise RuntimeError("timeout waiting first cache slice")
        timings["first_slice_s"] = round(time.time() - t_start, 2)
        wlog("[fast] cache ready rows %s/%s at t=%.1fs (builder %.1fs)" % (
            live.get("ready_rows"), live.get("rows"), time.time() - t_start,
            live.get("first_slice_seconds", -1)))

        # wait fetch mode file
        mode = None
        while time.time() - t_wait < max(120, a.cache_wait_timeout):
            mt = _file_text(z, sid, "/tmp/work/resume_mode.txt")
            if mt and mt.strip():
                mode = mt.strip()
                break
            time.sleep(0.5)
        timings["ckpt_ready_s"] = round(time.time() - t_start, 2)
        if mode is None:
            log_txt = _file_text(z, sid, "/tmp/work/fetch.log") or ""
            raise RuntimeError("checkpoint fetch failed/no mode: %s" % log_txt[:300])
        wlog("[fast] ckpt %s ready at t=%.1fs" % (mode, time.time() - t_start))

        # 6) build trainer command
        if recipe == "general":
            load_flag = ("--resume-local xattn_1b_general.pt --warm '' --warm-mode skip"
                         if mode == "RESUME" else
                         "--warm-local r005_avg.pt --warm-mode slice")
            model_args = ("--d 1536 --nl 27 --nh 16 --tc_nl 27 "
                          "--data-prefixes general --data-repo jyrrj/ncm-codes-all-text "
                          "--cache-dir cache --cache-tag general "
                          "--scale-weight equal --text-drop 0.1 --short-frac 0.5 --amp bf16 --optim adamw8bit")
            out_name = "xattn_1b_general.pt"
        else:
            load_flag = "--resume-local r005_avg.pt --warm '' --warm-mode skip"
            model_args = ("--d 1280 --nl 20 --nh 16 --tc_nl 20 "
                          "--data-prefixes aligned --data-repo jyrrj/ncm-codes-land-text "
                          "--cache-dir cache --cache-tag old "
                          "--scale-weight equal --text-drop 0.1 --amp bf16 --optim adamw8bit")
            out_name = "xattn_533m_old_r006.pt"
        slog = "/tmp/work/train_fast.log"
        train_cmd = (
            "cd /tmp/work && export HF_TOKEN=%s PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && "
            "python -u exp/exp22_train_xattn_aligned_400m.py "
            "%s --bs %d --accum %d --lr 1e-4 --steps %d %s "
            "--save-every %d --log-every 20 --no-hf 0 --max-minutes %.1f "
            "--save-dir ckpt --out %s --min-free-gb 0 --fused 1 "
            "--prefetch 1 --cache-mmap 1 --data-blocks 2048 "
            "--fastpath 1 --fast3 1 --compile %s --sdpa flash --bf16-res 1 --contig 1 --grad-ckpt 1 "
            "> %s 2>&1"
        ) % (hf, model_args, a.bs, a.accum, a.steps, load_flag,
             a.save_every, a.max_minutes, out_name, a.compile, slog)
        t_train = time.time()
        eid = z.exec(sid, train_cmd, background=True)["exec_id"]
        timings["trainer_launch_s"] = round(time.time() - t_start, 2)
        wlog("[fast] TRAIN launched at t=%.1fs exec=%s compile=%s" % (
            time.time() - t_start, eid, a.compile))
        t_start = time.time()

        # 7) monitor + first-step timing
        first_warm = False
        first_step = False
        while True:
            time.sleep(10 if not first_step else 60)
            sb = z.get("/sandboxes/" + sid)
            if sb.status_code != 200:
                wlog("[fast] sandbox get %s" % sb.status_code)
                break
            sj = sb.json()
            status = str(sj.get("status", "")).lower()
            dl = parse_dt(sj.get("deadline"))
            if dl and dl - time.time() < 3600:
                r = z.post("/sandboxes/%s/extend" % sid, {"additional_seconds": 7200})
                wlog("[fast] extend +2h -> %s" % r.status_code)
            if status not in ("running", "ready", "active"):
                wlog("[fast] sandbox status=%s" % status)
                break
            r = z.get("/sandboxes/%s/exec/%s" % (sid, eid))
            est = r.json() if r.status_code == 200 else {}
            txt = _file_text(z, sid, slog) or ""
            tail = "\n".join([l for l in txt.splitlines() if l.strip()][-6:])
            if not first_warm and "warmup ce" in txt:
                first_warm = True
                timings["warmup_after_launch_s"] = round(time.time() - t_start, 2)
                for l in txt.splitlines():
                    if "warmup ce" in l:
                        wlog("[fast] WARMUP_DONE at t=%.1fs: %s" % (time.time() - t_start, l))
            if not first_step and ("step " in txt and "ce " in txt):
                first_step = True
                timings["first_step_log_after_launch_s"] = round(time.time() - t_start, 2)
                for l in txt.splitlines():
                    if l.startswith("step "):
                        wlog("[fast] FIRST_STEP_LOG at t=%.1fs: %s" % (time.time() - t_start, l))
                        break
            wlog("[fast] elapsed %.1f min exec=%s | %s" % (
                (time.time() - t_start) / 60.0, est.get("status"),
                " / ".join(tail.splitlines()[-2:])[:300]))
            if "OutOfMemoryError" in txt or "out of memory" in txt.lower():
                wlog("[fast] OOM")
                break
            if ("XATTN_ALIGNED_400M_DONE" in txt or "TIME_LIMIT_DONE" in txt or
                    str(est.get("status")) in ("completed", "errored")):
                wlog("[fast] training finished exec=%s" % est.get("status"))
                time.sleep(5)
                break
            if time.time() - t_start > (a.max_minutes + 25) * 60:
                wlog("[fast] monitor deadline")
                break

        # 8) upload final/last checkpoint to HF
        up = (
            "cd /tmp/work && python -c \"from huggingface_hub import HfApi; import os,glob; "
            "n='%s'; p='ckpt/'+n if os.path.exists('ckpt/'+n) else "
            "(sorted(glob.glob('ckpt/'+n+'.step*'), key=os.path.getmtime)[-1] if glob.glob('ckpt/'+n+'.step*') else None); "
            "print('UPLOAD_FROM',p); "
            "(HfApi(token='%s').upload_file(path_or_fileobj=p, path_in_repo='ckpt/'+n, repo_id='%s', repo_type='dataset') if p else None); "
            "print('UPLOADED_FINAL')\""
        ) % (out_name, hf, PURE)
        o = z.exec_run(sid, up, timeout=900, echo=False)
        wlog("[fast] upload: %s" % " | ".join((o.get("stdout") or "").splitlines()[-3:])[:400])
        wlog("[fast] TIMINGS " + json.dumps(timings))
    except Exception as e:
        wlog("[fast] ERROR: " + str(e)[:500])
    finally:
        if sid and not a.keep:
            try:
                r = z.delete("/sandboxes/" + sid)
                wlog("[fast] DELETE sandbox %s -> %s" % (sid, r.status_code))
            except Exception as e:
                wlog("[fast] delete err " + str(e)[:120])
        elif sid:
            wlog("[fast] KEEP sandbox %s" % sid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--recipe", default="general", choices=["general", "old"])
    ap.add_argument("--sid", default=None, help="attach existing sandbox instead of creating")
    ap.add_argument("--image", default="pytorch")
    ap.add_argument("--flavor", default="custom-8c-32g")
    ap.add_argument("--ttl", type=int, default=21600)
    ap.add_argument("--node", default=None)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=9825)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--max-minutes", type=float, default=330.0)
    ap.add_argument("--compile", default="off",
                    choices=["off", "default", "reduce-overhead", "max-autotune",
                             "max-autotune-no-cudagraphs"])
    ap.add_argument("--cache-connections", type=int, default=32)
    ap.add_argument("--cache-window", type=int, default=12)
    ap.add_argument("--cache-wait-timeout", type=int, default=300)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)


if __name__ == "__main__":
    main()
