"""Keepalive dos 4 builders: pod morre -> relanÃ§a a conta, push, retoma do manifest."""
import base64
import json
import os
import subprocess
import sys
import time

import requests

ROOT = r"C:\Users\Administrator\Downloads\openclaude\ncm"
HERE = os.path.join(ROOT, "cloud")
sys.path.insert(0, HERE)
import jupyter_exec  # noqa: E402

HF = os.environ.get("HF_TOKEN","")
FILES = ["exp/exp21b_build_aligned_full.py", "exp/exp21g_build_aligned_parquet.py",
         "_opt/infer_opt.py"]
STATE = os.path.join(HERE, "build2m_state.json")
JOBS = {
    "0": dict(kind="tar", src="pixparse/cc3m-wds", subdir="", start=0, end=296,
              prefix="aligned2m/cc3m_a", target=400000),
    "1": dict(kind="tar", src="pixparse/cc3m-wds", subdir="", start=296, end=592,
              prefix="aligned2m/cc3m_b", target=400000),
    "2": dict(kind="parquet", src="LucasFang/FLUX-Reason-6M", subdir="Aesthetics-Part01",
              start=0, end=207, prefix="aligned2m/flux_a", target=300000),
    "3": dict(kind="parquet", src="LucasFang/FLUX-Reason-6M", subdir="Aesthetics-Part01",
              start=207, end=415, prefix="aligned2m/flux_b", target=300000),
}


def push(jx, kid):
    code = "import base64,os\n"
    for f in FILES:
        b = base64.b64encode(open(os.path.join(ROOT, f), "rb").read()).decode()
        code += "os.makedirs('/workspace/ncm/%s',exist_ok=True)\n" % os.path.dirname(f)
        code += "open('/workspace/ncm/%s','wb').write(base64.b64decode('%s'))\n" % (f, b)
    jx.run(kid, code, timeout=300)


def relaunch(k):
    j = JOBS[k]
    r = subprocess.run([sys.executable, os.path.join(HERE, "amd_launch.py"),
                        "--cookies", os.path.join(HERE, "_amd_cookies_%d.txt" % (int(k) + 1)),
                        "--json"], capture_output=True, text=True, timeout=700)
    d = json.loads(r.stdout.strip().splitlines()[-1])
    base, tok = d["BASE"], d["TOKEN"]
    kid = None
    for _ in range(60):
        try:
            if requests.get(base + "/api/status", params={"token": tok},
                            timeout=15).status_code == 200:
                ks = requests.get(base + "/api/kernels", params={"token": tok},
                                  timeout=20).json()
                kid = ks[0]["id"] if ks else requests.post(
                    base + "/api/kernels", params={"token": tok},
                    json={"name": "python3"}, timeout=60).json()["id"]
                break
        except Exception:
            pass
        time.sleep(8)
    jupyter_exec.BASE, jupyter_exec.TOKEN = base, tok
    push(jupyter_exec, kid)
    jupyter_exec.run(kid, "import subprocess as s;s.run(['bash','-lc','pip install -q hf_transfer "
                          "2>/dev/null || true'],timeout=300)", timeout=320)
    if j.get("kind") == "parquet":
        cmd = ("cd /workspace/ncm && HF_HUB_ENABLE_HF_TRANSFER=1 HF_TOKEN=%s setsid nohup python -u "
               "exp/exp21g_build_aligned_parquet.py --src %s --subdir %s --start %d --end %d "
               "--prefix %s --thr 0.65 --minres 512 --target %d > build_%s.log 2>&1 &"
               % (HF, j["src"], j["subdir"], j["start"], j["end"], j["prefix"], j["target"],
                  j["prefix"].replace("/", "_")))
    else:
        cmd = ("cd /workspace/ncm && HF_HUB_ENABLE_HF_TRANSFER=1 HF_TOKEN=%s setsid nohup python -u "
               "exp/exp21b_build_aligned_full.py --src %s --subdir %s --start %d --end %d "
               "--prefix %s --target %d --thr 0.60 > build_%s.log 2>&1 &"
               % (HF, j["src"], j["subdir"], j["start"], j["end"], j["prefix"], j["target"],
                  j["prefix"].replace("/", "_")))
    jupyter_exec.run(kid, "import subprocess;subprocess.Popen(['bash','-lc',%r])" % cmd,
                     timeout=60)
    st = json.load(open(STATE))
    st["pods"][k] = {"BASE": base, "TOKEN": tok, "KERNEL": kid}
    json.dump(st, open(STATE, "w"), indent=1)
    print("relaunched", k, j["prefix"], flush=True)


while True:
    try:
        st = json.load(open(STATE))
        for k in JOBS:
            r = st["pods"].get(k)
            if not r:
                continue
            alive = False
            try:
                alive = requests.get(r["BASE"] + "/api/status",
                                     params={"token": r["TOKEN"]}, timeout=12).status_code == 200
            except Exception:
                alive = False
            if not alive:
                print("[%s] pod %s morto -> relanÃ§ar" % (time.strftime("%H:%M"), k), flush=True)
                try:
                    relaunch(k)
                except Exception as e:
                    print("relaunch err", k, str(e)[:120], flush=True)
        time.sleep(240)
    except Exception as e:
        print("keepalive err", str(e)[:120], flush=True)
        time.sleep(120)

