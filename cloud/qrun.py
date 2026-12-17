"""Roda um arquivo de comandos no compute da conta (GPU running, senao CPU).

Uso: python cloud/qrun.py <conta> <arquivo> [timeout_s] [--cpu]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from quad_api import QuadAccount  # noqa: E402

acc = QuadAccount.load(sys.argv[1])
cmd = open(sys.argv[2], encoding="utf-8").read() if os.path.exists(sys.argv[2]) else sys.argv[2]
timeout = 60.0
for a in sys.argv[3:]:
    if a.replace(".", "", 1).isdigit():
        timeout = float(a)
c = None if "--cpu" in sys.argv else acc.gpu_running()
if c is None:
    c = acc.cpu_compute()
if c is None:
    raise SystemExit("sem compute")
print("[exec on %s %s]" % (c.get("kind"), c["compute_id"]), flush=True)
out, done = acc.exec_on(c["compute_id"], cmd, timeout)
print(out)
print("[done=%s]" % done)
