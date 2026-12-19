"""Executa codigo num kernel Jupyter remoto (WS + mensagens JSON v5, sem HMAC).

Config por ambiente:
  JUPYTER_BASE  ex: https://notebooks.amd.com/jupyter-user-XXXX
  JUPYTER_TOKEN token do servidor
  JUPYTER_KERNEL id do kernel

Uso:  <codigo> (stdin) | python cloud/jupyter_exec.py [kernel_id]
"""
import sys, os, uuid, json, datetime, websocket

BASE = os.environ.get("JUPYTER_BASE", "")
TOKEN = os.environ.get("JUPYTER_TOKEN", "")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def run(kid, code, timeout=int(os.environ.get("JUPYTER_TIMEOUT", "300"))):
    url = (BASE.replace("https://", "wss://")
           + "/api/kernels/%s/channels?session_id=%s&token=%s" % (kid, uuid.uuid4(), TOKEN))
    ws = websocket.create_connection(url, timeout=timeout, header=["Authorization: token " + TOKEN])
    mid = uuid.uuid4().hex
    msg = {"header": {"msg_id": mid, "msg_type": "execute_request", "username": "username",
                      "session": uuid.uuid4().hex, "date": _now(), "version": "5.4"},
           "parent_header": {}, "metadata": {},
           "content": {"code": code, "silent": False, "store_history": False,
                       "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
           "buffers": [], "channel": "shell"}
    ws.send(json.dumps(msg))
    out = []
    try:
        while True:
            raw = ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode()
            try:
                m = json.loads(raw)
            except Exception:
                continue
            par = (m.get("parent_header") or {}).get("msg_id")
            if par != mid:
                continue
            t = m.get("msg_type")
            c = m.get("content") or {}
            if t == "stream":
                out.append(c.get("text", ""))
            elif t in ("execute_result", "display_data"):
                out.append(((c.get("data") or {}).get("text/plain", "")))
            elif t == "error":
                out.append("ERROR:\n" + "\n".join(c.get("traceback", [])[-8:]))
            elif t == "execute_reply":
                break
    finally:
        ws.close()
    return "".join(out)


if __name__ == "__main__":
    kid = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("JUPYTER_KERNEL", "")
    if not (BASE and TOKEN and kid):
        sys.exit("defina JUPYTER_BASE, JUPYTER_TOKEN e passe o kernel id")
    code = sys.stdin.read()
    print(run(kid, code))