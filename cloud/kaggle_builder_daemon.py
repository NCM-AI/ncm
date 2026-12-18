"""Daemon LEVE que religa infinitamente os builders do dataset no Kaggle.

- RAM: ~15-25 MB (so stdlib: urllib/json/time; sem requests/huggingface_hub/kaggle
  importados no processo). Idle ~0% CPU (sleep entre ciclos; subprocess kaggle CLI so
  quando precisa dar push em algum kernel).
- Inicia com o Windows (pasta Startup: ncm_builder_daemon.vbs -> pythonw.exe).
- Infinito: para cada kernel/rank (3 ranks, todas as 8 fontes gigantes permissivas do
  exp21i, --target 1_000_000_000 = SEM LIMITE), verifica status via API; quando termina
  (complete/error) re-dispara via `kaggle kernels push` com o exp21i atual embutido.
  Detecta fonte esgotada por ausencia de crescimento no manifest do HF (3 ciclos) e
  fica em espera longa (6 h) sem gastar push.
- Estado/log: logs/kaggle_builder_daemon_state.json e logs/kaggle_builder_daemon.log
- Config: cloud/kaggle_builder_daemon.json (local, gitignored: tokens Kaggle/HF).
"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
CFG_PATH = os.path.join(HERE, "kaggle_builder_daemon.json")
LOGS = os.path.join(BASE, "logs")
LOG_PATH = os.path.join(LOGS, "kaggle_builder_daemon.log")
STATE_PATH = os.path.join(LOGS, "kaggle_builder_daemon_state.json")
LOCK_PATH = os.path.join(LOGS, ".kaggle_builder_daemon.lock")
PUSH_ROOT = os.path.join(LOGS, "daemon_push")

ACTIVE_STATUSES = {"running", "queued", "starting", "pending", "new_script"}
DRAIN_CYCLES = 3
DRAIN_SLEEP_SEC = 6 * 3600
ERROR_BACKOFF_MAX = 1800


def now_ts():
    return time.time()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def log(msg):
    line = "%s %s" % (utc(), msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > 2 * 1024 * 1024:
            try:
                os.replace(LOG_PATH, LOG_PATH + ".1")
            except Exception:
                pass
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, obj):
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)
        os.replace(tmp, path)
    except Exception as e:
        log("save_json erro: " + str(e)[:120])


def http_json(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {})
    req.add_header("User-Agent", "ncm-builder-daemon/1.0")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def acquire_lock():
    os.makedirs(LOGS, exist_ok=True)
    f = open(LOCK_PATH, "a+")
    try:
        f.seek(0)
        if f.read(1) == "":
            f.write("x")
            f.flush()
        f.seek(0)
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except Exception:
        try:
            f.close()
        except Exception:
            pass
        return None
    return f


def kaggle_status(job):
    """Retorna (status_str, failureMessage) ou (None, erro)."""
    url = "https://www.kaggle.com/api/v1/kernels/status?" + urllib.parse.urlencode(
        {"userName": job["account"], "kernelSlug": job["slug"]})
    try:
        j = http_json(url, headers={"Authorization": "Bearer " + job["token"]}, timeout=30)
        st = str(j.get("status", "")).lower()
        return st, j.get("failureMessage") or ""
    except Exception as e:
        return None, str(e)[:160]


def hf_tag(cfg):
    """Tag de crescimento do dataset no HF (sha/lastModified do repo = muda a cada commit)."""
    try:
        url = "https://huggingface.co/api/datasets/%s" % cfg["hf_repo"]
        j = http_json(url, headers={"Authorization": "Bearer " + cfg["hf_token"]}, timeout=40)
        return "%s|%s" % (str(j.get("lastModified", ""))[:19], str(j.get("sha", ""))[:12])
    except Exception:
        return None


def build_push_folder(cfg, job):
    """Gera pasta de push com wrapper que embute _opt/*.py + exp21i atual (base64)."""
    exp_src = os.path.join(BASE, cfg["builder_py"])
    opt_dir = os.path.join(BASE, cfg["opt_dir"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(opt_dir)):
            if fn.endswith(".py"):
                z.write(os.path.join(opt_dir, fn), fn)
    opt_b64 = base64.b64encode(buf.getvalue()).decode()
    code_b64 = base64.b64encode(open(exp_src, "rb").read()).decode()
    ba = cfg.get("build_args", {})
    rank = int(job["rank"])
    nranks = int(ba.get("nranks", 3))
    target = int(ba.get("target", 1_000_000_000))
    args = (
        '    "--rank", "%d", "--nranks", "%d", "--target", "%d",\n'
        '    "--thr", "%s", "--batch-img", "%s", "--batch-tars", "%s",\n'
        '    "--min-commit-sec", "%s", "--session-min", "%s",\n'
    ) % (rank, nranks, target, ba.get("thr", 0.28), ba.get("batch-img", 8192),
         ba.get("batch-tars", 2), ba.get("min-commit-sec", 90), ba.get("session-min", 330))
    build_py = '''import base64, io, os, shutil, subprocess, sys, zipfile

WORK = "/kaggle/working/ncm"
if os.path.isdir(WORK):
    shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(os.path.join(WORK, "exp"), exist_ok=True)
os.makedirs(os.path.join(WORK, "_opt"), exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("%s"))) as z:
    z.extractall(os.path.join(WORK, "_opt"))
with open(os.path.join(WORK, "exp", "exp21i_build_aligned_general.py"), "wb") as f:
    f.write(base64.b64decode("%s"))
print("_opt files:", len(os.listdir(os.path.join(WORK, "_opt"))), flush=True)

env = dict(os.environ)
env["HF_TOKEN"] = "%s"
env["ALIGNED_REPO"] = "%s"
env["ALIGNED_PREFIX"] = "general"
env["ALIGN_DEV"] = "cuda"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable, "-u", os.path.join(WORK, "exp", "exp21i_build_aligned_general.py"),
%s]
print("RUN:", " ".join(cmd), flush=True)
rc = subprocess.run(cmd, env=env).returncode
print("EXIT", rc, flush=True)
print("BUILDSCALE_DONE", flush=True)
''' % (opt_b64, code_b64, cfg["hf_token"], cfg["hf_repo"], args)
    folder = os.path.join(PUSH_ROOT, job["account"] + "__" + job["slug"])
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "build.py"), "w", encoding="utf-8") as f:
        f.write(build_py)
    meta = {
        "id": job["account"] + "/" + job["slug"],
        "title": job.get("title") or ("ncm buildgen " + job["slug"]),
        "code_file": "build.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return folder


def push_kernel(cfg, job):
    folder = build_push_folder(cfg, job)
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = job["token"]
    exe = cfg.get("kaggle_exe") or shutil.which("kaggle") or "kaggle"
    try:
        r = subprocess.run([exe, "kernels", "push", "-p", folder], capture_output=True,
                           text=True, env=env, timeout=300)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        low = out.lower()
        ok = (r.returncode == 0) and ("successfully pushed" in low) and ("error" not in low)
        quota = ("quota" in low) or ("maximum weekly" in low)
        last = " | ".join([l.strip() for l in out.splitlines() if l.strip()][-2:])[:240]
        return ok, last, quota
    except Exception as e:
        return False, "ERRO push: " + str(e)[:160], False


def run_cycle(cfg, jobs, state, once=False):
    cfg_hash = cfg.get("_hash")
    n_hf = hf_tag(cfg)
    now = now_ts()
    loop_s = float(cfg.get("loop_seconds", 120))
    cooldown = float(cfg.get("cooldown_seconds", 120))
    for job in jobs:
        key = job["account"] + "/" + job["slug"]
        st = state.setdefault(key, {})
        if job.get("disabled"):
            continue
        if now < float(st.get("next_push_after", 0)) and st.get("state") in ("complete_wait", "drained", "push_failed", "quota_wait"):
            continue
        status, fail = kaggle_status(job)
        st["last_checked"] = now
        st["last_status"] = status
        if status is None:
            st["net_err"] = st.get("net_err", 0) + 1
            if st["net_err"] in (1, 10, 50):
                log("%s status ERR (%s) [%d]" % (key, fail, st["net_err"]))
            continue
        st["net_err"] = 0
        if status in ACTIVE_STATUSES:
            was = st.get("state")
            st["state"] = "running"
            st["err_count"] = 0
            if was != "running":
                st["active_since"] = now
                if st.get("base_hf_n") is None:
                    st["base_hf_n"] = n_hf
                log("%s RUNNING (desde %s, hf=%s)" % (key, utc(), str(n_hf)[-36:]))
            continue
        # terminal (complete/error/...)
        st["active_since"] = None
        if status == "error":
            st["err_count"] = st.get("err_count", 0) + 1
            backoff = min(ERROR_BACKOFF_MAX, 120 * (2 ** min(st["err_count"] - 1, 4)))
            st["state"] = "error_backoff"
            if now - float(st.get("last_error_log", 0)) > 300:
                log("%s ERROR (fail=%s) backoff=%ds errs=%d" % (key, str(fail)[:100], backoff, st["err_count"]))
                st["last_error_log"] = now
            if now - float(st.get("last_push", 0)) >= backoff:
                ok, msg, quota = push_kernel(cfg, job)
                st["last_push"] = now
                st["base_hf_n"] = n_hf
                st["state"] = "pushed" if ok else "push_failed"
                if quota:
                    st["next_push_after"] = now + 1800
                    st["state"] = "quota_wait"
                elif not ok:
                    st["err_count"] = st.get("err_count", 0) + 1
                log("%s RE-PUSH(pos-error) ok=%s%s: %s" % (key, ok, " QUOTA" if quota else "", msg))
            continue
        # complete / canceled / etc
        if st.get("state") == "pushed" or st.get("state") == "running":
            # terminou uma sessao: mede crescimento vs base do push (sha do HF)
            base_n = st.get("base_hf_n")
            if base_n is not None and n_hf is not None:
                if n_hf != base_n:
                    st["no_growth"] = 0
                    st["next_push_after"] = 0
                else:
                    st["no_growth"] = st.get("no_growth", 0) + 1
                    st["next_push_after"] = now + cooldown * (2 ** min(st["no_growth"], 4))
            st["last_hf_n"] = n_hf
            st["err_count"] = 0
            if st.get("no_growth", 0) >= DRAIN_CYCLES:
                log("%s DRENADO: sem crescimento ha %d ciclos (hf=%s); espera %dh"
                    % (key, st["no_growth"], str(n_hf)[-30:], DRAIN_SLEEP_SEC // 3600))
                st["state"] = "drained"
                st["drained_at"] = now
                continue
            st["state"] = "complete_wait"
        # drained: checa a cada 6h se algo mudou
        if st.get("state") == "drained":
            if now - float(st.get("drained_at", 0)) < DRAIN_SLEEP_SEC:
                continue
            st["drained_at"] = now
            st["no_growth"] = 0
            st["next_push_after"] = 0
            st["base_hf_n"] = n_hf
        # cooldown pos-ultimo push / backoff de sessao sem crescimento
        if now < float(st.get("next_push_after", 0)):
            continue
        if now - float(st.get("last_push", 0)) < cooldown:
            continue
        ok, msg, quota = push_kernel(cfg, job)
        st["last_push"] = now
        st["base_hf_n"] = n_hf
        st["push_count"] = st.get("push_count", 0) + 1
        if quota:
            st["state"] = "quota_wait"
            st["next_push_after"] = now + 1800
            if now - float(st.get("last_quota_log", 0)) > 3600:
                log("%s PUSH QUOTA (%s) -> tenta de novo em 30min" % (key, msg))
                st["last_quota_log"] = now
            continue
        st["state"] = "pushed" if ok else "push_failed"
        if not ok:
            st["err_count"] = st.get("err_count", 0) + 1
            st["last_error_log"] = now
            backoff = min(ERROR_BACKOFF_MAX, 120 * (2 ** min(st["err_count"] - 1, 4)))
            st["next_push_after"] = now + backoff
            log("%s PUSH FALHOU (#%d): %s" % (key, st["err_count"], msg))
        else:
            st["err_count"] = 0
            st["next_push_after"] = 0
            log("%s PUSH OK (rank %s, hf=%s): %s" % (key, job.get("rank"), str(n_hf)[-36:], msg))
    save_json(STATE_PATH, {"updated": utc(), "hf_n": n_hf, "jobs": state})


def main():
    cfg = load_json(CFG_PATH, None)
    if not cfg:
        print("config ausente:", CFG_PATH)
        return 1
    jobs = cfg.get("jobs", [])
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        lock = acquire_lock()
        if not lock:
            print("ja existe instancia rodando")
            return 0
        state = load_json(STATE_PATH, {}).get("jobs", {})
        run_cycle(cfg, jobs, state, once=True)
        return 0
    lock = acquire_lock()
    if not lock:
        return 0
    state = load_json(STATE_PATH, {}).get("jobs", {})
    log("DAEMON start pid=%d jobs=%d loop=%ss" % (os.getpid(), len(jobs), cfg.get("loop_seconds", 120)))
    while True:
        try:
            run_cycle(cfg, jobs, state)
        except Exception as e:
            log("ciclo erro: " + str(e)[:200])
        try:
            time.sleep(float(cfg.get("loop_seconds", 120)))
        except Exception:
            time.sleep(120)


if __name__ == "__main__":
    sys.exit(main() or 0)
