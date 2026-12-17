"""Orquestrador multi-conta Quadrillion: setup (CPU gratis) + treino (GPU) sem desperdicar credito.

Uso:
  python cloud/quad_train.py setup <conta> [--which both|general|old] [--wait]
  python cloud/quad_train.py status <conta>
  python cloud/quad_train.py run <conta> <533m_old|1b_general> [opcoes]

Fluxo zero-desperdicio:
  1) setup roda no compute CPU (gratis): baixa bundle + dados do HF e cria cache memmap
     (codes_<tag>.npy, toks_<tag>.npy, toks_s_<tag>.npy) no workspace.
  2) run: verifica cache no CPU (se faltar, roda bootstrap antes, ainda gratis);
     calcula minutos seguros ate o credito acabar; inicia A100; lanca treino com
     --max-minutes (salva ckpt limpo e sai antes de zerar), save-every=N, upload async p/ HF.
     Com --wait: monitora, para a GPU ao terminar e mostra o log final.
"""
import argparse
import json
import os
import sys
import time

from huggingface_hub import HfApi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from quad_api import QuadAccount, list_accounts  # noqa: E402

PURE = "jyrrj/ncm-codes-land-pure"
BUNDLE_URL = "https://huggingface.co/datasets/jyrrj/ncm-codes-land-pure/resolve/main/code/a100_bundle.tar.gz"


def hf_token():
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = os.path.join(HERE, "_hf_token.txt")
    if os.path.exists(p):
        return open(p).read().strip()
    raise SystemExit("defina HF_TOKEN ou crie cloud/_hf_token.txt")


PRESETS = {
    "533m_old": {
        "model": ["--d", "1280", "--nl", "20", "--nh", "16", "--tc_nl", "20"],
        "data": ["--data-prefixes", "aligned", "--data-repo", "jyrrj/ncm-codes-land-text",
                 "--cache-tag", "old"],
        "extra": ["--scale-weight", "equal", "--text-drop", "0.1", "--amp", "bf16"],
        "cache_which": "old",
        "out": "xattn_533m_old_r006.pt",
        "log": "train_533m.log",
        "bs": 8, "accum": 1, "save_every": 100,
        "default_epochs": 0.5, "base_steps": 2000, "N": 125198,
        "initial_resume": "diloco/zo400m_s2/r005_avg.pt",
        "warm": None, "warm_mode": "skip",
        "ckpt_mb": 2133, "overhead_min": 4.0,
    },
    "1b_general": {
        "model": ["--d", "1536", "--nl", "28", "--nh", "16", "--tc_nl", "24"],
        "data": ["--data-prefixes", "general", "--data-repo", "jyrrj/ncm-codes-all-text",
                 "--cache-tag", "general"],
        "extra": ["--scale-weight", "equal", "--text-drop", "0.1", "--short-frac", "0.5",
                  "--amp", "bf16"],
        "cache_which": "general",
        "out": "xattn_1b_general.pt",
        "log": "train_1b.log",
        "bs": 4, "accum": 1, "save_every": 100,
        "default_epochs": None, "default_steps": 2000, "N": 1500000,
        "initial_resume": None,
        "warm": "diloco/zo400m_s2/r005_avg.pt", "warm_mode": "slice",
        "ckpt_mb": 4300, "overhead_min": 6.0,
    },
}


def cpu_id(acc):
    c = acc.cpu_compute()
    if not c:
        raise SystemExit("conta %s sem compute CPU running; abra o workspace no site uma vez" % acc.name)
    return c["compute_id"]


def setup(acc, which="both", wait=False, tok=None, force=False):
    cid = cpu_id(acc)
    t = tok or hf_token()
    tgs = []
    if which in ("general", "both"):
        tgs.append("general")
    if which in ("old", "both"):
        tgs.append("old")
    rm_metas = ("rm -f " + " ".join("cache/meta_%s.json" % g for g in tgs) + "; ") if force else ""
    force_flag = " --force" if force else ""
    cmd = (
        "mkdir -p ~/work; cd ~/work; "
        "printf 'export HF_TOKEN=%s\\nexport PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\\n' '%s' > env.sh; chmod 600 env.sh; "
        "( curl -sL -H 'Authorization: Bearer %s' -o a100_bundle.tar.gz %s && tar -xzf a100_bundle.tar.gz ); "
        "( python -c 'import huggingface_hub, numpy' 2>/dev/null || python -m pip install -q huggingface_hub numpy hf_xet ); "
        "mkdir -p ckpt cache; . ./env.sh; %s"
        "setsid nohup python -c \"from huggingface_hub import hf_hub_download; hf_hub_download('jyrrj/ncm-codes-land-pure','diloco/zo400m_s2/r005_avg.pt',repo_type='dataset')\" > prefetch_r005.log 2>&1 < /dev/null & "
        "setsid nohup python -u cloud/quad_bootstrap_cache.py --which %s --out cache%s > cache.log 2>&1 < /dev/null & "
        "echo BOOTSTRAP_STARTED; sleep 2; tail -3 cache.log"
    ) % (t, t, t, BUNDLE_URL, rm_metas, which, force_flag)
    out, done = acc.exec_on(cid, cmd, timeout=60)
    print(out)
    if wait:
        return wait_cache(acc, which)
    return True


def wait_cache(acc, which, max_min=60):
    cid = cpu_id(acc)
    tags = []
    if which in ("general", "both"):
        tags.append("general")
    if which in ("old", "both"):
        tags.append("old")
    t0 = time.time()
    last = 0
    while time.time() - t0 < max_min * 60:
        chk = " && ".join("test -f ~/work/cache/meta_%s.json" % g for g in tags)
        cmd = ("cd ~/work && if (%s); then echo ALL_CACHE_READY; else echo NOT_READY; "
               "tail -2 cache.log; fi") % chk
        out, _ = acc.exec_on(cid, cmd, timeout=25)
        if "ALL_CACHE_READY" in out:
            print("CACHE READY", tags, "%.0fs" % (time.time() - t0))
            print(acc.exec_on(cid, "cd ~/work && cat cache/meta_*.json && ls -la cache", 25)[0])
            return True
        if "Traceback" in out or "ModuleNotFoundError" in out:
            print(acc.exec_on(cid, "cd ~/work && tail -25 cache.log", 25)[0])
            raise RuntimeError("bootstrap falhou (ve cache.log acima)")
        if time.time() - last > 60:
            print("[%s cache %.0fs] %s" % (which, time.time() - t0, out.replace("\n", " | ")[-220:]), flush=True)
            last = time.time()
        time.sleep(15)
    raise TimeoutError("cache nao ficou pronto em %d min" % max_min)


def status(acc):
    cid = cpu_id(acc)
    cmd = ("cd ~/work && echo '-- cache.log --' && tail -4 cache.log 2>/dev/null; "
           "echo '-- cache --' && ls -la cache 2>/dev/null | head -12; "
           "echo '-- ckpt --' && ls -la ckpt 2>/dev/null | tail -5; "
           "echo '-- gpu log --' && tail -4 train_533m.log train_1b.log 2>/dev/null")
    print(acc.exec_on(cid, cmd, timeout=30)[0])


def start_train(acc, preset_name, args):
    P = PRESETS[preset_name]
    tok = hf_token()
    bs = args.bs or P["bs"]
    accum = args.accum or P["accum"]
    save_every = args.save_every or P["save_every"]
    cid_cpu = cpu_id(acc)

    # 1) cache pronto? (no CPU, gratis) — --refresh forca re-bootstrap (dataset cresceu)
    out, _ = acc.exec_on(cid_cpu, "test -f ~/work/cache/meta_%s.json && echo READY || echo MISSING" % P["cache_which"], 25)
    if args.refresh:
        print("refresh do cache %s no CPU (gratis)..." % P["cache_which"], flush=True)
        setup(acc, which=P["cache_which"], wait=False, tok=tok, force=True)
        wait_cache(acc, P["cache_which"])
    elif "READY" not in out:
        print("cache %s faltando -> rodando bootstrap no CPU (gratis)..." % P["cache_which"], flush=True)
        setup(acc, which=P["cache_which"], wait=False, tok=tok)
        wait_cache(acc, P["cache_which"])
    else:
        print("cache", P["cache_which"], "OK (CPU)", flush=True)

    # 2) budget / minutos seguros
    b = acc.budget()
    rem = float(b.get("total_remaining", 0))
    if rem <= 0.30:
        raise SystemExit("sem credito na conta %s (rem=$%.3f) — use outra conta ou espere reset" % (acc.name, rem))
    offer = acc.offer(args.offer)
    rate = acc.rate_per_hour(offer)
    budget_min = rem / rate * 60.0
    overhead_min = float(P.get("overhead_min", 4.0))  # start GPU + terminal + load cache + r005/warm + warmup
    upload_min = max(2.0, P["ckpt_mb"] / 30.0 / 60.0)  # upload final ~30MB/s
    train_min = budget_min - overhead_min - upload_min - 1.0
    if args.max_minutes:
        train_min = min(train_min, args.max_minutes)
    if train_min < 4:
        raise SystemExit("pouco credito: rem=$%.3f (%.1f min a $%s/h) -> treino so %.1f min; abortado para nao desperdicar"
                         % (rem, budget_min, rate, train_min))

    # 3) steps alvo
    if args.steps:
        target = args.steps
    elif args.epochs or P.get("default_epochs"):
        ep = args.epochs if args.epochs else P["default_epochs"]
        target = P["base_steps"] + int(round(ep * P["N"] / (bs * accum)))
    else:
        target = P.get("default_steps", 2000)
    print("preset %s: bs=%d accum=%d eff=%d save_every=%d target_step=%d train_min=%.1f (budget %.1f min, $%.3f a $%.2f/h)"
          % (preset_name, bs, accum, bs * accum, save_every, target, train_min, budget_min, rem, rate), flush=True)

    # 4) resume: se ja existe ckpt no HF, retoma dele
    hf = HfApi(token=tok)
    dest = "ckpt/" + P["out"]
    resume_hf, warm, warm_mode = "", "", P["warm_mode"]
    try:
        has = hf.file_exists(PURE, dest, repo_type="dataset")
    except Exception:
        has = False
    if has and not args.restart:
        resume_hf = dest
        print("resume-hf:", resume_hf, flush=True)
    elif P["initial_resume"]:
        resume_hf = P["initial_resume"]
        print("resume inicial:", resume_hf, flush=True)
    else:
        warm = P["warm"] or ""
        warm_mode = P["warm_mode"]
        print("warm start:", warm, warm_mode, flush=True)

    # 5) GPU running? (se nao, inicia)
    g = acc.gpu_running()
    started_here = False
    if g:
        if not args.use_running:
            raise SystemExit("ja tem GPU running (%s %s) nessa conta; use stop-gpu ou --use-running"
                             % (g.get("compute_id"), g.get("gpu_name")))
        gpu = g
    else:
        r = acc.start_gpu(args.offer, args.pricing)
        started_here = True
        print("start_gpu", r.get("compute_id"), r.get("state"), r.get("gpu_name"), r.get("usd_per_hour"), flush=True)
        gpu = acc.wait_gpu(timeout=420)
        print("GPU running", gpu.get("compute_id"), gpu.get("gpu_name"), flush=True)
    gid = gpu["compute_id"]

    # 6) lançar treino
    launch_cmd_trainer(acc, gid, P, args, preset_name, bs, accum, save_every, target, train_min,
                       resume_hf, warm, warm_mode, tok)
    if args.wait:
        monitor(acc, gid, P, args, preset_name, bs, accum, save_every, target, train_min,
                resume_hf, warm, warm_mode, tok, started_here)


def launch_cmd_trainer(acc, gid, P, args, preset_name, bs, accum, save_every, target, train_min,
                       resume_hf, warm, warm_mode, tok):
    parts = [
        "python -u exp/exp22_train_xattn_aligned_400m.py",
        " ".join(P["model"]),
        " ".join(P["data"]),
        " ".join(P["extra"]),
        "--bs %d --accum %d --lr %s --steps %d" % (bs, accum, args.lr, target),
        "--save-every %d --log-every 10 --no-hf 0" % save_every,
        "--max-minutes %.1f" % train_min,
        "--save-dir ckpt --out %s" % P["out"],
        "--min-free-gb 0 --fused 1",
    ]
    if resume_hf:
        parts.append("--resume-hf %s --warm '' --warm-mode skip" % resume_hf)
    else:
        parts.append("--warm %s --warm-mode %s" % (warm, warm_mode))
    trainer = " ".join(parts)
    cmd = (
        "cd ~/work && . ./env.sh && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && "
        "setsid nohup %s > %s 2>&1 < /dev/null & echo TRAIN_PID $!; sleep 12; tail -15 %s"
    ) % (trainer, P["log"], P["log"])
    out, _ = acc.exec_on(gid, cmd, timeout=45)
    print(out)


def log_tail(acc, gid, log, n=30):
    out, _ = acc.exec_on(gid, "cd ~/work && tail -n %d %s 2>/dev/null; echo ---; pgrep -af exp22_train | head -2" % (n, log), 25)
    return out


def monitor(acc, gid, P, args, preset_name, bs, accum, save_every, target, train_min,
            resume_hf, warm, warm_mode, tok, started_here):
    t0 = time.time()
    deadline = t0 + (train_min + 12) * 60
    oom_retry = False
    while time.time() < deadline:
        time.sleep(30)
        out = log_tail(acc, gid, P["log"], 12)
        logtxt = out.split("\n---")[0]
        el = (time.time() - t0) / 60.0
        print("[%s %.1f/%.1f min] %s" % (preset_name, el, train_min,
              " | ".join([l for l in logtxt.strip().split("\n")[-3:]])[:260]), flush=True)
        if "OutOfMemoryError" in logtxt or "out of memory" in logtxt.lower():
            if bs > 2 and not oom_retry:
                oom_retry = True
                nb = max(2, bs // 2)
                print("OOM com bs=%d -> relancando com bs=%d" % (bs, nb), flush=True)
                acc.exec_on(gid, "pkill -f exp22_train_xattn_aligned_400m.py; sleep 1", 20)
                b = acc.budget()
                rem = float(b.get("total_remaining", 0))
                rate = acc.rate_per_hour(acc.offer(args.offer))
                tmin = rem / rate * 60.0 - 4.0 - max(2.0, P["ckpt_mb"] / 30.0 / 60.0) - 1.0
                if tmin < 3:
                    print("sem credito p/ retry"); break
                launch_cmd_trainer(acc, gid, P, args, preset_name, nb, accum, save_every, target, tmin,
                                   resume_hf, warm, warm_mode, tok)
                t0 = time.time(); deadline = t0 + (tmin + 12) * 60
                continue
            else:
                print("OOM sem retry -> parando GPU", flush=True)
                break
        if "XATTN_ALIGNED_400M_DONE" in out or "TIME_LIMIT_DONE" in out:
            print("TREINO TERMINOU/LIMITE", flush=True)
            break
        if "Traceback" in logtxt and "out of memory" not in logtxt.lower():
            print("ERRO no log -> parando GPU", flush=True)
            break
    acc.exec_on(gid, "cd ~/work && tail -n 25 %s; ls -la ckpt 2>/dev/null" % P["log"], 25)
    print(acc.exec_on(gid, "cd ~/work && tail -n 25 %s" % P["log"], 25)[0])
    if started_here:
        try:
            print("stop_gpu:", acc.stop_compute(gid))
        except Exception as e:
            print("stop_gpu err", str(e)[:100])
    else:
        print("GPU nao foi iniciada por este script; nao parada (use stop-gpu se quiser)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["setup", "status", "run", "accounts"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--which", default="both", choices=["general", "old", "both"])
    ap.add_argument("--refresh", action="store_true", help="forca re-bootstrap do cache (dados cresceram)")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--offer", default="a100x1-4c32g")
    ap.add_argument("--pricing", default="on_demand")
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--accum", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", default="1e-4")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--use-running", action="store_true")
    ap.add_argument("--restart", action="store_true")
    a = ap.parse_args()
    if a.action == "accounts":
        for n in list_accounts():
            try:
                acc = QuadAccount.load(n)
                b = acc.budget(); g = acc.gpu_running()
                print("%-12s rem=$%.3f used=$%.3f gpu=%s" % (n, float(b.get("total_remaining", 0)),
                      float(b.get("used_this_week", 0)), g.get("gpu_name") if g else "-"))
            except Exception as e:
                print("%-12s ERRO %s" % (n, str(e)[:120]))
        return
    if not a.args:
        raise SystemExit("uso: quad_train.py setup|status|run <conta> ...")
    acc = QuadAccount.load(a.args[0])
    if a.action == "setup":
        setup(acc, which=a.which, wait=a.wait, force=a.refresh)
    elif a.action == "status":
        status(acc)
    elif a.action == "run":
        preset = a.args[1] if len(a.args) > 1 else "533m_old"
        start_train(acc, preset, a)


if __name__ == "__main__":
    main()
