"""Lanca o DiLoCo do exp22 em N contas AMD (1 conta = 1 pod = 1 rank).

REGRA DURA: nao roda sem 4 contas/cookies validos. O script:
  1. exige `--yes-4-accounts`;
  2. procura cloud/_amd_cookies_1.txt ... _4.txt (ou --glob) e valida cada um
     (`/get_url` com o cookie `amd_session`) -> tem que dar 4 distintos e vivos;
  3. sobe 1 pod por conta (amd_launch), cria kernel, faz push do codigo, build do
     cache de dados e lanca `exp/exp22_diloco.py --rank i --nranks 4`;
  4. salva cloud/diloco_state.json com BASE/TOKEN/KERNEL por rank.

Uso:
  python cloud/_diloco_launch.py --dry-run          # valida contas, nao lanca nada
  python cloud/_diloco_launch.py --yes-4-accounts --rounds 30 --local-steps 500
  python cloud/_diloco_launch.py --status           # progresso das rodadas no HF
  python cloud/_diloco_launch.py --yes-4-accounts --only-rank 2   # relaia 1 rank

Se um pod morre (502), o rank dele para com codigo 3 (DiLoCoAbort) e os outros
abortam a rodada pelo marcador `r<round>_ABORT`; relaie o rank e ele retoma de
`/marimo/resume_k<i>.pt` (`--resume`).
"""
import argparse
import glob as globmod
import json
import os
import subprocess
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from amd_launch import load_cookies, split_base, parse_token   # noqa: E402

HF = os.environ.get("HF_TOKEN", "")
DILOCO_FILES = [
    "exp/exp22_diloco.py", "exp/exp22_train_xattn_aligned_400m.py",
    "exp/exp6_text_xattn.py", "exp/exp6_sample.py", "exp/exp23_eval_xattn.py",
    "cloud/_mk_cache.py", "_opt/infer_opt.py", "_opt/par_train_fast.py",
    "_opt/scale_par.py", "_opt/opt_utils.py",
]
ENV = ("PYTORCH_HIP_ALLOC_CONF=expandable_segments:True MIOPEN_FIND_MODE=FAST "
       "TORCH_BLAS_PREFER_HIPBLASLT=1 HIP_FORCE_DEV_KERNARG=1")
STATE = os.path.join(HERE, "diloco_state.json")


def probe(cookies):
    """Devolve (base, token) do pod atual da conta, ou (None, motivo)."""
    try:
        cj = load_cookies(cookies)
        r = requests.get("https://notebooks.amd.com/get_url", cookies=cj, timeout=30)
        if r.status_code != 200:
            return None, "get_url %d" % r.status_code
        url = (r.json() or {}).get("url") or ""
        base = split_base(url)
        if not base:
            return None, "sem pod (get_url vazio)"
        return (base, parse_token(url)), "ok"
    except Exception as e:
        return None, str(e)[:80]


def launch_pod(cookies):
    r = subprocess.run([sys.executable, os.path.join(HERE, "amd_launch.py"),
                        "--cookies", cookies, "--json", "--timeout", "900"],
                       capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def wait_ready(base, tok, tries=120):
    import jupyter_exec
    jupyter_exec.BASE = base
    jupyter_exec.TOKEN = tok
    for _ in range(tries):
        try:
            if requests.get(base + "/api/status", params={"token": tok},
                            timeout=20).status_code == 200:
                ks = requests.get(base + "/api/kernels", params={"token": tok},
                                  timeout=30).json()
                kid = ks[0]["id"] if ks else requests.post(
                    base + "/api/kernels", params={"token": tok},
                    json={"name": "python3"}, timeout=60).json()["id"]
                return jupyter_exec, kid
        except Exception:
            pass
        time.sleep(10)
    raise RuntimeError("pod nao ficou ready")


def push(jx, kid):
    import base64
    code = "import base64,os\n"
    for f in DILOCO_FILES:
        b = base64.b64encode(open(os.path.join(ROOT, f), "rb").read()).decode()
        code += "os.makedirs('/workspace/ncm/%s',exist_ok=True)\n" % (os.path.dirname(f) or ".")
        code += "open('/workspace/ncm/%s','wb').write(base64.b64decode('%s'))\n" % (f, b)
    code += "print('uploaded')\n"
    print("  push:", jx.run(kid, code, timeout=300)[-60:].strip())


def start_rank(jx, kid, rank, nranks, args, resume=""):
    cmd = ("cd /workspace/ncm && HF_TOKEN=%s %s setsid nohup python -u exp/exp22_diloco.py "
           "--yes --rank %d --nranks %d --rounds %d --local-steps %d --bs %d --lr %g "
           "--d %d --nl %d --nh %d --tc_nl %d --run %s --timeout %d --compile %s "
           "%s > diloco_k%d.log 2>&1 &"
           ) % (HF, ENV, rank, nranks, args.rounds, args.local_steps, args.bs, args.lr,
                args.d, args.nl, args.nh, args.tc_nl, args.run, args.timeout,
                args.compile, ("--resume " + resume) if resume else "", rank)
    jx.run(kid, "import subprocess;subprocess.Popen(['bash','-lc',%r])" % cmd, timeout=60)


def status(args):
    from huggingface_hub import HfApi
    api = HfApi(token=HF)
    pre = "diloco/%s" % args.run
    try:
        names = sorted((getattr(f, "path", None) or getattr(f, "rfilename", ""))
                       .split("/")[-1] for f in api.list_repo_tree(
                           args.repo, path_in_repo=pre, repo_type="dataset", recursive=False))
    except Exception as e:
        print("sem arquivos em", pre, str(e)[:100])
        return
    rounds = {}
    for n in names:
        if n.startswith("r") and "_" in n:
            r = n.split("_")[0]
            rounds.setdefault(r, []).append(n.split("_")[1])
    for r in sorted(rounds):
        print(r, sorted(rounds[r]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=os.path.join(HERE, "_amd_cookies_*.txt"))
    ap.add_argument("--yes-4-accounts", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only-rank", type=int, default=-1)
    ap.add_argument("--resume", default="")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-steps", type=int, default=500)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--nl", type=int, default=20)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=20)
    ap.add_argument("--run", default="400m")
    ap.add_argument("--repo", default="jyrrj/ncm-codes-land-pure")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    if a.status:
        status(a)
        return

    files = sorted(globmod.glob(a.glob))
    print("cookies encontrados:", [os.path.basename(f) for f in files])
    good = []
    for f in files:
        info, why = probe(f)
        print("  %-28s %s" % (os.path.basename(f), info or why))
        if info:
            good.append((f, info))
    if len(good) < 4:
        print("\nBLOQUEADO: DiLoCo exige 4 contas/pods. Tenho %d conta(s) com pod/login."
              % len(good))
        print("Crie cloud/_amd_cookies_1..4.txt (uma por conta) e rode de novo.")
        print("Sem 4 contas NAO rode: a media ficaria com menos ranks (reportado como "
              "parcial) e o ganho do DiLoCo some.")
        return
    if not a.yes_4_accounts and not a.dry_run:
        print("\nBLOQUEADO: passe --yes-4-accounts para lancar (4 pods gastam 4 contas).")
        return
    if a.dry_run:
        print("\ndry-run OK: 4 contas vivas, nada lancado.")
        return

    st = json.load(open(STATE)) if os.path.exists(STATE) else {"ranks": {}}
    n = 4
    for rank, (f, (base, tok)) in enumerate(good[:n]):
        if a.only_rank >= 0 and rank != a.only_rank:
            continue
        print("rank", rank, "conta", os.path.basename(f), base)
        d = launch_pod(f)
        base, tok = d["BASE"], d["TOKEN"]
        jx, kid = wait_ready(base, tok)
        print("  kernel", kid)
        push(jx, kid)
        if not a.no_cache:
            boot = ("import subprocess,os;os.makedirs('/marimo',exist_ok=True);"
                    "print(subprocess.run(['bash','-lc','cd /workspace/ncm && HF_TOKEN=%s "
                    "python -u cloud/_mk_cache.py > mk_cache.log 2>&1'],capture_output=True,"
                    "text=True).stdout[-120:])" % HF)
            print("  cache:", jx.run(kid, boot, timeout=1800)[-120:].strip())
        start_rank(jx, kid, rank, n, a, a.resume if rank == a.only_rank else "")
        st["ranks"][str(rank)] = {"BASE": base, "TOKEN": tok, "KERNEL": kid,
                                  "cookies": os.path.basename(f)}
        json.dump(st, open(STATE, "w"), indent=1)
        print("  rank %d lancado" % rank)
    print("\nfeito. progresso: python cloud/_diloco_launch.py --status")


if __name__ == "__main__":
    main()
