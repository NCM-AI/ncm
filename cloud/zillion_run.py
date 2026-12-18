"""Cliente/runner Zillion Sandbox API (RTX 4090 24GB) — usa stdlib requests.

Uso:
  python cloud/zillion_run.py info
  python cloud/zillion_run.py ls
  python cloud/zillion_run.py probe [--flavor custom-8c-32g] [--ttl 900] [--keep]
  python cloud/zillion_run.py exec <sid> "comando" [--timeout 60]
  python cloud/zillion_run.py rm <sid>
  python cloud/zillion_run.py put <sid> <local_file> <remote_path>
  python cloud/zillion_run.py get <sid> <remote_path> <local_file>
Token: env ZIL_TOKEN ou cloud/_zillion_token.txt (gitignored).
"""
import argparse
import base64
import json
import os
import sys
import time
import uuid

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = "https://sandbox.zillion.network/api/v1"
TOK_FILE = os.path.join(HERE, "_zillion_token.txt")


def token():
    t = os.environ.get("ZIL_TOKEN", "").strip()
    if t:
        return t
    if os.path.exists(TOK_FILE):
        return open(TOK_FILE).read().strip()
    raise SystemExit("sem token: defina ZIL_TOKEN ou crie cloud/_zillion_token.txt")


ACC_FILE = os.path.join(HERE, "ZILLION_ACCOUNTS.txt")


def load_accounts():
    recs = {}
    if os.path.exists(ACC_FILE):
        for line in open(ACC_FILE, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2 and parts[0] and parts[1] and parts[1].upper() != "INVALIDO":
                recs[parts[0]] = {"token": parts[1], "notes": parts[3] if len(parts) > 3 else ""}
    return recs


def get_token(account=None):
    if account:
        recs = load_accounts()
        if account in recs:
            return recs[account]["token"]
        raise SystemExit("conta %s nao encontrada/valida em %s" % (account, ACC_FILE))
    t = os.environ.get("ZIL_TOKEN", "").strip()
    if t:
        return t
    if os.path.exists(TOK_FILE):
        return open(TOK_FILE).read().strip()
    recs = load_accounts()
    if "main" in recs:
        return recs["main"]["token"]
    raise SystemExit("sem token: defina ZIL_TOKEN, --account ou cloud/_zillion_token.txt")


class Z:
    def __init__(self, account=None, token=None):
        self.t = token or get_token(account)
        self.account = account
        self.s = requests.Session()
        self.s.headers.update({"Authorization": "Bearer " + self.t,
                               "User-Agent": "ncm-zillion/1.0"})

    def _url(self, p):
        return BASE + p

    def get(self, p, params=None, timeout=40):
        r = self.s.get(self._url(p), params=params, timeout=timeout)
        return r

    def post(self, p, body=None, idem=True, timeout=90):
        h = {"Content-Type": "application/json"}
        if idem:
            h["Idempotency-Key"] = str(uuid.uuid4())
        r = self.s.post(self._url(p), headers=h, json=(body or {}), timeout=timeout)
        return r

    def delete(self, p, timeout=60):
        return self.s.delete(self._url(p), timeout=timeout)

    def put_file(self, sid, remote_path, data, timeout=120):
        h = {"Content-Type": "application/octet-stream"}
        r = self.s.put(self._url("/sandboxes/%s/files/content" % sid), params={"path": remote_path},
                       headers=h, data=data, timeout=timeout)
        return r

    def get_file(self, sid, remote_path, timeout=120):
        return self.s.get(self._url("/sandboxes/%s/files/content" % sid),
                          params={"path": remote_path}, timeout=timeout)

    def create(self, flavor="custom-8c-32g", gpu="rtx-4090", ttl=1800, idle=0,
               idle_action="kill", image="pytorch", node=None):
        body = {"image_id": image, "gpu": gpu, "flavor": flavor,
                "max_session_seconds": int(ttl), "idle_timeout_seconds": int(idle),
                "idle_action": idle_action}
        if node:
            body["node"] = node
        r = self.post("/sandboxes", body)
        if r.status_code not in (200, 201):
            raise RuntimeError("create %d: %s" % (r.status_code, r.text[:400]))
        return r.json()

    def wait_running(self, sid, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = self.get("/sandboxes/" + sid)
            if r.status_code == 200:
                j = r.json()
                st = str(j.get("status", "")).lower()
                if st in ("running", "ready", "active"):
                    return j
                if st in ("ended", "failed", "error", "deleted"):
                    raise RuntimeError("sandbox %s estado %s: %s" % (sid, st, str(j)[:200]))
            time.sleep(2)
        raise TimeoutError("sandbox %s nao ficou running" % sid)

    def exec(self, sid, command, cwd=None, background=False, env=None, timeout=120):
        body = {"command": command}
        if cwd:
            body["cwd"] = cwd
        if env:
            body["env"] = env
        if background:
            body["background"] = True
        r = self.post("/sandboxes/%s/exec" % sid, body, timeout=timeout)
        if r.status_code not in (200, 201, 202):
            raise RuntimeError("exec %d: %s" % (r.status_code, r.text[:400]))
        return r.json()

    def exec_run(self, sid, command, cwd=None, timeout=300, poll=2, echo=True):
        """Roda comando foreground (via background+output poll p/ nao estourar timeout HTTP)."""
        j = self.exec(sid, command, cwd=cwd, background=True)
        eid = j["exec_id"]
        t0 = time.time()
        last_len = 0
        while time.time() - t0 < timeout:
            r = self.get("/sandboxes/%s/exec/%s/output" % (sid, eid), timeout=30)
            if r.status_code != 200:
                time.sleep(poll)
                continue
            o = r.json()
            if echo and o.get("stdout"):
                out = o["stdout"]
                if len(out) > last_len:
                    sys.stdout.write(out[last_len:])
                    sys.stdout.flush()
                    last_len = len(out)
            st = o.get("status")
            if st != "running":
                if echo and o.get("stderr"):
                    sys.stdout.write("\n[stderr]\n" + o["stderr"])
                    sys.stdout.flush()
                return o
            time.sleep(poll)
        return {"status": "timeout", "exec_id": eid, "stdout": "", "stderr": ""}


def cmd_info(z):
    r = z.get("/flavors")
    j = r.json() if r.status_code == 200 else {}
    print("GPU flavors:", json.dumps(j.get("gpus"), indent=0)[:600])
    r = z.get("/nodes")
    nodes = r.json().get("nodes", []) if r.status_code == 200 else []
    tot = 0
    for n in nodes:
        for g in n.get("gpus", []):
            tot += g.get("count", 0)
        if n.get("gpus"):
            print(" node", n.get("node"), n.get("gpus"), "ready", n.get("ready"))
    print("total GPUs na lista:", tot)
    r = z.get("/sandboxes")
    print("sandboxes:", r.status_code, r.text[:600])
    r = z.get("/usage")
    print("usage:", r.status_code, r.text[:900])


def cmd_probe(z, a):
    t_http = time.time()
    j = z.create(flavor=a.flavor, ttl=a.ttl, idle=0, idle_action="kill", node=a.node)
    sid = j.get("session_id") or j.get("id")
    print("CREATE", round(time.time() - t_http, 2), "s ->", sid, "keys", list(j.keys()))
    print("  resp:", json.dumps(j)[:500])
    try:
        info = z.wait_running(sid, timeout=180)
        print("RUNNING in %.1fs | node=%s flavor=%s deadline=%s" % (
            time.time() - t_http, info.get("node"), info.get("flavor"), info.get("deadline")))
        cmds = [
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
            "nproc; free -g | head -2; df -h / | tail -1",
            "python -c \"import torch,sys;print('py',sys.version.split()[0],'torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',torch.cuda.get_device_capability(0) if torch.cuda.is_available() else '')\"",
            "python -c \"import importlib.util as u;print({m:bool(u.find_spec(m)) for m in ['transformers','huggingface_hub','bitsandbytes','numpy']})\"",
            "curl -s -o /dev/null -w 'hf=%{http_code} t=%{time_total}\\n' https://huggingface.co",
        ]
        for c in cmds:
            print("\n$", c)
            o = z.exec_run(sid, c, timeout=120)
            if o.get("stderr"):
                print("  stderr:", o.get("stderr")[:300])
    finally:
        if not a.keep:
            r = z.delete("/sandboxes/" + sid)
            print("\nDELETE", r.status_code, r.text[:200])
        else:
            print("KEEP sandbox", sid)


def make_bundle_bytes():
    import io
    import tarfile
    buf = io.BytesIO()
    files = []
    for sub in ("_opt", "exp", "opt"):
        d = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py") and not fn.startswith("_test"):
                files.append((sub + "/" + fn, os.path.join(d, fn)))
    files += [("cloud/quad_bootstrap_cache.py", os.path.join(ROOT, "cloud", "quad_bootstrap_cache.py"))]
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for arc, path in files:
            if os.path.exists(path):
                tf.add(path, arcname=arc)
    return buf.getvalue()


def cmd_bench(z, a):
    """Cria sandbox 4090, instala deps, envia bundle + bench_4090.py e roda args extras."""
    t0 = time.time()
    sid = None
    try:
        j = z.create(flavor=a.flavor, ttl=a.ttl, idle=0, idle_action="kill", node=a.node)
        sid = j.get("session_id") or j.get("id")
        print("CREATE %.1fs -> %s node=%s" % (time.time() - t0, sid, j.get("node")), flush=True)
        time.sleep(1)
        print("\n[install deps]", flush=True)
        o = z.exec_run(sid, "python -m pip install --break-system-packages -q transformers huggingface_hub bitsandbytes hf_xet 2>&1 | tail -3; python -c \"import transformers,huggingface_hub,bitsandbytes;print('deps ok',transformers.__version__,huggingface_hub.__version__,bitsandbytes.__version__)\"", timeout=420)
        print("install exit", o.get("exit_code"), flush=True)
        bundle = make_bundle_bytes()
        r = z.put_file(sid, "/tmp/bundle.tar.gz", bundle)
        print("[put bundle]", r.status_code, len(bundle), r.text[:100], flush=True)
        o = z.exec_run(sid, "rm -rf /tmp/work && mkdir -p /tmp/work && tar -xzf /tmp/bundle.tar.gz -C /tmp/work && ls /tmp/work/exp | head -5", timeout=60)
        extra = a.bench_args or ""
        cmd = "cd /tmp/work && python -u exp/bench_4090.py " + extra
        print("\n[run]", cmd, flush=True)
        o = z.exec_run(sid, cmd, timeout=a.timeout)
        print("\n[bench exit]", o.get("exit_code"), o.get("status"), flush=True)
    finally:
        if sid and not a.keep:
            r = z.delete("/sandboxes/" + sid)
            print("DELETE", r.status_code, flush=True)
        elif sid:
            print("KEEP", sid, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--flavor", default="custom-8c-32g")
    ap.add_argument("--ttl", type=int, default=900)
    ap.add_argument("--node", default=None)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--bench-args", default="")
    a = ap.parse_args()
    z = Z()
    if a.cmd == "info":
        cmd_info(z)
    elif a.cmd == "ls":
        r = z.get("/sandboxes", params={"status": "all"} if "--all" in a.args else None)
        print(r.status_code, r.text[:3000])
    elif a.cmd == "probe":
        cmd_probe(z, a)
    elif a.cmd == "bench":
        cmd_bench(z, a)
    elif a.cmd == "exec":
        sid, cmd = a.args[0], " ".join(a.args[1:])
        o = z.exec_run(sid, cmd, timeout=a.timeout)
        print("\nEXIT", o.get("exit_code"), o.get("status"))
    elif a.cmd == "rm":
        r = z.delete("/sandboxes/" + a.args[0])
        print(r.status_code, r.text[:200])
    elif a.cmd == "put":
        sid, lf, rf = a.args[0], a.args[1], a.args[2]
        data = open(lf, "rb").read()
        r = z.put_file(sid, rf, data)
        print(r.status_code, r.text[:200])
    elif a.cmd == "get":
        sid, rf, lf = a.args[0], a.args[1], a.args[2]
        r = z.get_file(sid, rf)
        if r.status_code == 200:
            open(lf, "wb").write(r.content)
            print("saved", lf, len(r.content))
        else:
            print(r.status_code, r.text[:200])
    else:
        print("cmd desconhecido")


if __name__ == "__main__":
    main()
