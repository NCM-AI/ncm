"""Driver do pod GPU (molab): UPLOAD de arquivos + execução em BACKGROUND + poll.

Por que não rodar a célula direto: o sandbox **interrompe qualquer célula após ~100 s**
(SIGINT → `MarimoInterrupt`). Compilar com Inductor ou medir o decoder de 1024px passa
disso facilmente. Então:

  1. `--stage X` : manda os arquivos (base64) para `/marimo/_opt/` e dispara o probe
                   em background (`nohup python -u ... > /marimo/fast5_X.log`).
  2. `--poll`    : imprime o log (tail) e se já terminou.
  3. `--run`     : roda em foreground (só para probes curtos, < ~90 s).

Uso:
    python _opt/send_gpu.py --url U --token T --stage dec1 --sz 1024 --rounds 4
    python _opt/send_gpu.py --url U --token T --poll dec1
"""
import argparse
import base64
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MARIMO = os.path.join(ROOT, "cloud", "marimo_exec.py")


def post(url, token, code):
    fd, path = tempfile.mkstemp(suffix=".py", prefix="fast5cell_",
                                dir=os.environ.get("TEMP") or None)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(code)
    try:
        return subprocess.call([sys.executable, MARIMO, "--url", url,
                                "--token", token, path])
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def upload_cell(names):
    parts = ["import base64, os",
             "FILES = {"]
    for n in names:
        with open(os.path.join(HERE, n), "rb") as f:
            b = base64.b64encode(f.read()).decode()
        parts.append('  %r: %r,' % (n, b))
    parts += ["}",
              'os.makedirs("/marimo/_opt", exist_ok=True)',
              "for _n, _b in FILES.items():",
              '    p = os.path.join("/marimo/_opt", _n)',
              '    open(p, "wb").write(base64.b64decode(_b))',
              '    print("uploaded", p, os.path.getsize(p))',
              'print("UPLOAD_OK")']
    return "\n".join(parts)


def launch_cell(stage, env, wait_gb=0):
    ev = ", ".join("%r: %r" % (k, v) for k, v in env.items())
    if wait_gb:
        cmd = ("\"until [ \\\"$(nvidia-smi --query-gpu=memory.free --format=csv,"
               "noheader,nounits)\\\" -gt %d ]; do sleep 15; done; "
               "exec /usr/local/bin/python -u /marimo/_opt/gpu_fast5_probe.py\"" % wait_gb)
        popen = 'p = subprocess.Popen(["bash", "-lc", %s],' % cmd
    else:
        popen = ('p = subprocess.Popen(["/usr/local/bin/python", "-u",'
                 '                      "/marimo/_opt/gpu_fast5_probe.py"],')
    return "\n".join([
        "import os, subprocess",
        "env = dict(os.environ)",
        "for k in ('HIRES_DOWN','NCM_D','NCM_NL','NCM_NH'): env.pop(k, None)",
        "env.update({%s})" % ev,
        'log = "/marimo/fast5_%s.log"' % stage,
        'open(log, "w").close()',
        'lf = open(log, "ab")',
        popen,
        '                     cwd="/marimo", env=env, stdout=lf, stderr=subprocess.STDOUT,',
        '                     start_new_session=True)',
        'print("LAUNCHED pid", p.pid, "log", log)',
    ])


def poll_cell(stage, tail=400, grep=None):
    pat = grep or ("---|=>|min |GPU_PROBE|theory|ERROR|Error|Traceback|Warning|DONE|"
                   "decoder|gen |LAUNCH")
    return "\n".join([
        "import os, subprocess, re",
        'log = "/marimo/fast5_%s.log"' % stage,
        'txt = open(log, "rb").read().decode("utf-8", "replace") if os.path.exists(log) else ""',
        'lines = txt.splitlines()[-%d:]' % tail,
        'pat = re.compile(%r)' % pat,
        'for ln in lines:',
        '    if pat.search(ln) and "triton_conv" not in ln and "AUTOTUNE" not in ln \\',
        '       and "select_algorithm" not in ln and "No valid triton" not in ln:',
        '        print(ln[:300])',
        'print("DONE" if "GPU_PROBE_DONE" in txt else "RUNNING", len(txt))',
        'print(subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",',
        '                     "--format=csv,noheader"], capture_output=True, text=True).stdout)',
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--stage", default="dec1")
    ap.add_argument("--sz", default="1024")
    ap.add_argument("--rounds", default="4")
    ap.add_argument("--only", default="")
    ap.add_argument("--amp", default="1")
    ap.add_argument("--files", default="fast5.py,gpu_fast5_probe.py")
    ap.add_argument("--run", action="store_true", help="foreground (curto!)")
    ap.add_argument("--poll", nargs="?", const="__stage__", default=None,
                    help="imprime o log do stage (default: --stage)")
    ap.add_argument("--tail", type=int, default=200)
    ap.add_argument("--wait", type=int, default=0,
                    help="espera ate' haver N GB livres de VRAM antes de rodar")
    a = ap.parse_args()

    if a.poll is not None:
        st = a.stage if a.poll == "__stage__" else a.poll
        sys.exit(post(a.url, a.token, poll_cell(st, a.tail)))

    names = [x.strip() for x in a.files.split(",") if x.strip()]
    rc = post(a.url, a.token, upload_cell(names))
    if rc != 0:
        sys.exit("upload falhou rc=%d" % rc)
    env = {"FAST5_STAGE": a.stage, "FAST5_SZ": a.sz, "FAST5_ROUNDS": a.rounds,
           "AMP": a.amp}
    if a.only:
        env["FAST5_ONLY"] = a.only
    if a.run:
        # foreground: prefixa o probe pelo upload (o probe ja esta em /marimo/_opt)
        code = ("import subprocess\n"
                "print(subprocess.run(['/usr/local/bin/python','-u',"
                "'/marimo/_opt/gpu_fast5_probe.py'], capture_output=True, text=True,"
                " env={k:v for k,v in __import__('os').environ.items() if k not in "
                "('HIRES_DOWN','NCM_D','NCM_NL','NCM_NH')} | %r).stdout)\n" % env)
        sys.exit(post(a.url, a.token, code))
    sys.exit(post(a.url, a.token, launch_cell(a.stage, env, a.wait)))


if __name__ == "__main__":
    main()
