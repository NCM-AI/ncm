"""Bootstrap completo de um pod AMD novo (MI300X): kernel + codigo + cache + treino.

Uso:
  python cloud/_bootstrap_amd.py                       # pod atual, 207M (default)
  python cloud/_bootstrap_amd.py --no-launch            # nao lanca pod novo
  python cloud/_bootstrap_amd.py --script exp22_400m    # lanca o 400M
  python cloud/_bootstrap_amd.py --script exp22_400m --bs 16 --no-train

Faz: amd_launch (se preciso) -> espera /api/status -> cria kernel -> grava
cloud/amd_state.json -> upload dos scripts -> /marimo + cache HF -> lanca o trainer.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

HF = os.environ.get("HF_TOKEN", "")
FILES = [
    "exp/exp22_train_xattn_aligned_fast.py", "exp/exp22_train_xattn_aligned_400m.py",
    "exp/exp6_text_xattn.py", "exp/exp6_sample.py", "exp/exp7_sample.py",
    "exp/exp23_eval_xattn.py", "exp/bench_xattn_fast.py", "cloud/_mk_cache.py",
    "_opt/infer_opt.py", "_opt/par_train_fast.py", "_opt/scale_par.py", "_opt/opt_utils.py",
]
ENV = ("PYTORCH_HIP_ALLOC_CONF=expandable_segments:True MIOPEN_FIND_MODE=FAST "
       "TORCH_BLAS_PREFER_HIPBLASLT=1 HIP_FORCE_DEV_KERNARG=1")

# script -> (arquivo, extra args, log, out). O resto dos args vem de --bs/--lr/etc.
SCRIPTS = {
    "exp22": ("exp/exp22_train_xattn_aligned_fast.py",
              "--steps 40000 --lr 5e-5 --resume-hf ckpt/hirespar_512_xattn_aligned_40k.pt "
              "--out hirespar_512_xattn_aligned_40k.pt",
              "xattn_amd40_fast.log"),
    "exp22_400m": ("exp/exp22_train_xattn_aligned_400m.py",
                   "--steps 15000 --lr 1e-4 --d 1280 --nl 20 --nh 16 --tc_nl 20 "
                   "--warm ckpt/hirespar_512_landpure.pt --warm-mode slice --save-every 500 "
                   "--out hirespar_512_xattn_aligned_400m.pt",
                   "xattn_400m.log"),
    # retomada do 400M (sem warm: o ckpt ja e 400M; economiza ~1 min de download)
    "exp22_400m_resume": ("exp/exp22_train_xattn_aligned_400m.py",
                          "--steps 15000 --lr 1e-4 --d 1280 --nl 20 --nh 16 --tc_nl 20 "
                          "--warm-mode skip --save-every 500 "
                          "--resume-hf ckpt/hirespar_512_xattn_aligned_400m.pt "
                          "--out hirespar_512_xattn_aligned_400m.pt",
                          "xattn_400m.log"),
}


def launch(cookies):
    r = subprocess.run([sys.executable, os.path.join(HERE, "amd_launch.py"),
                        "--cookies", cookies, "--json", "--timeout", "900"],
                       capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookies", default=os.path.join(HERE, "_amd_cookies.txt"))
    ap.add_argument("--no-launch", action="store_true")
    ap.add_argument("--script", default="exp22", choices=sorted(SCRIPTS))
    ap.add_argument("--bs", default="32")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--extra", default="", help="args extras para o trainer")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    st = json.load(open(os.path.join(HERE, "amd_state.json"))) if os.path.exists(
        os.path.join(HERE, "amd_state.json")) else {}
    up = False
    if st.get("BASE"):
        try:
            up = requests.get(st["BASE"] + "/api/status", params={"token": st["TOKEN"]},
                              timeout=15).status_code == 200
        except Exception:
            up = False
    if not up and not a.no_launch:
        d = launch(a.cookies)
        st = {"BASE": d["BASE"], "TOKEN": d["TOKEN"]}
        print("launched", st["BASE"])
    BASE, TOK = st["BASE"], st["TOKEN"]
    for _ in range(120):
        try:
            if requests.get(BASE + "/api/status", params={"token": TOK}, timeout=20).status_code == 200:
                break
        except Exception:
            pass
        time.sleep(10)
    ks = requests.get(BASE + "/api/kernels", params={"token": TOK}, timeout=30).json()
    kid = ks[0]["id"] if ks else requests.post(
        BASE + "/api/kernels", params={"token": TOK}, json={"name": "python3"},
        timeout=60).json()["id"]
    st["KERNEL"] = kid
    json.dump(st, open(os.path.join(HERE, "amd_state.json"), "w"))
    print("KERNEL", kid)

    os.environ["JUPYTER_BASE"], os.environ["JUPYTER_TOKEN"] = BASE, TOK
    import jupyter_exec
    code = "import base64,os\n"
    for f in FILES:
        b = open(os.path.join(ROOT, f), "rb").read()
        code += "os.makedirs('/workspace/ncm/%s',exist_ok=True)\n" % os.path.dirname(f)
        code += "open('/workspace/ncm/%s','wb').write(base64.b64decode('%s'))\n" % (
            f, __import__("base64").b64encode(b).decode())
    code += "print('uploaded')\n"
    print(jupyter_exec.run(kid, code, timeout=300)[-200:])

    cache = jupyter_exec.run(kid, "import os;print(os.path.exists('/workspace/ncm/cache/codes.npy')"
                             " and os.path.exists('/workspace/ncm/cache/toks.npy'))", timeout=60)
    if not a.no_cache and "True" not in cache:
        boot = ("import subprocess,os;os.makedirs('/marimo',exist_ok=True);"
                "print(subprocess.run(['bash','-lc','cd /workspace/ncm && HF_TOKEN=%s "
                "python -u cloud/_mk_cache.py > mk_cache.log 2>&1'],capture_output=True,"
                "text=True).stdout[-200:])" % HF)
        print(jupyter_exec.run(kid, boot, timeout=1800)[-300:])
    else:
        print("cache ja existe" if not a.no_cache else "cache: pulado (--no-cache)")

    if a.no_train:
        print("sem treino (--no-train)")
        return
    script, extra, logf = SCRIPTS[a.script]
    run = ("import subprocess;os.makedirs('/marimo',exist_ok=True);subprocess.Popen(['bash','-lc',"
           "'cd /workspace/ncm && HF_TOKEN=%s %s setsid nohup python -u "
           "%s --bs %s --compile %s --fused --matmul-high %s > %s 2>&1 &']);"
           "print('launched')" % (HF, ENV, script, a.bs, a.compile, extra + " " + a.extra, logf))
    print(jupyter_exec.run(kid, run, timeout=120)[-200:])


if __name__ == "__main__":
    main()
