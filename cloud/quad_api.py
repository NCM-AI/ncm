"""API multi-conta do app.quadrillion.ai (terminal WebSocket + compute GPU).

Contas ficam em cloud/_quad_accounts/<nome>.json (NAO publicar):
  {"session_token": "<cookie session_token>", "workspace_id": "opcional"}

Unico cookie necessario da conta nova: `session_token` (pego no browser depois do login;
ou extraido de HAR com "Export HAR (with sensitive data)" via:
  python cloud/quad_api.py add <nome> --har C:\\...\\app.quadrillion.ai.har
  python cloud/quad_api.py add <nome> "<session_token>"

CLI:
  python cloud/quad_api.py accounts
  python cloud/quad_api.py budget <conta>
  python cloud/quad_api.py offers <conta>
  python cloud/quad_api.py computes <conta>
  python cloud/quad_api.py start-gpu <conta> <offer_id> [pricing]
  python cloud/quad_api.py stop-gpu <conta> [compute_id]
  python cloud/quad_api.py exec <conta> "<cmd>" [timeout_s]   (GPU running senao CPU)
"""
import argparse
import json
import os
import re
import ssl
import sys
import time
import uuid

import requests
import websocket

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ACC_DIR = os.path.join(HERE, "_quad_accounts")
ACC_TXT = os.path.join(HERE, "QUAD_ACCOUNTS.txt")
BASE = "https://app.quadrillion.ai"

TXT_HEADER = """# QUADRILLION ACCOUNTS - NAO PUBLICAR / NAO COMMITAR (gitignored)
# Saldo free: US$ 4.00/semana POR CONTA; reseta semanalmente (coluna reset_em).
# formato: nome | session_token | workspace_id | criado_em | reset_em | notas
# Se o session_token expirar (401 no /api/session/csrf), pedir cookie novo no browser.
# comandos:
#   python cloud/quad_api.py add <nome> "<session_token>"   (ou --har arquivo.har)
#   python cloud/quad_api.py accounts
#   python cloud/quad_train.py setup <nome> --which both --wait
#   python cloud/quad_train.py run <nome> 533m_old --wait
"""


def acc_path(name):
    return os.path.join(ACC_DIR, name + ".json")


def parse_acc_txt():
    recs = {}
    if not os.path.exists(ACC_TXT):
        return recs
    for line in open(ACC_TXT, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        while len(parts) < 6:
            parts.append("")
        name = parts[0]
        if name:
            recs[name] = {"session_token": parts[1], "workspace_id": parts[2],
                          "created": parts[3], "reset": parts[4], "notes": parts[5]}
    return recs


def write_acc_txt(recs):
    lines = [TXT_HEADER.rstrip("\n")]
    for name in sorted(recs):
        r = recs[name]
        lines.append(" | ".join([name, r.get("session_token", ""), r.get("workspace_id", ""),
                                 r.get("created", ""), r.get("reset", ""), r.get("notes", "")]))
    open(ACC_TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    try:
        import stat
        os.chmod(ACC_TXT, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        pass


def save_account_record(name, **kw):
    recs = parse_acc_txt()
    r = recs.get(name, {"session_token": "", "workspace_id": "", "created": "", "reset": "", "notes": ""})
    for k, v in kw.items():
        if v is not None:
            r[k] = str(v).replace("|", "/").replace("\n", " ")
    recs[name] = r
    write_acc_txt(recs)


def list_accounts():
    names = set(parse_acc_txt().keys())
    if os.path.isdir(ACC_DIR):
        names |= set(f[:-5] for f in os.listdir(ACC_DIR) if f.endswith(".json"))
    return sorted(names)


def token_from_har(path):
    h = json.load(open(path, encoding="utf-8", errors="ignore"))
    for e in h.get("log", {}).get("entries", []):
        u = e.get("request", {}).get("url", "")
        if "app.quadrillion.ai" not in u:
            continue
        hs = {x.get("name", "").lower(): x.get("value", "") for x in e.get("request", {}).get("headers", [])}
        ck = hs.get("cookie", "")
        for part in ck.split(";"):
            if "=" in part:
                k, v = part.strip().split("=", 1)
                if k == "session_token" and v:
                    return v
        for c in (e.get("request", {}).get("cookies") or []):
            if c.get("name") == "session_token" and c.get("value"):
                return c.get("value")
    raise SystemExit("session_token nao encontrado no HAR (exporte com sensitive data)")


class QuadAccount:
    def __init__(self, name, session_token, workspace_id=None, record=None):
        self.name = name
        self.session_token = session_token.strip()
        self.workspace_id_pref = workspace_id
        self.record = record or {}
        self.created = self.record.get("created", "")
        self.reset = self.record.get("reset", "")
        self.notes = self.record.get("notes", "")
        self.cookies = {"session_token": self.session_token, "quadrillion_consent_required": "1"}
        self.xsrf = ""
        self.workspace_id = ""
        self.workspaces = []
        self.refresh()

    @classmethod
    def load(cls, name):
        recs = parse_acc_txt()
        if name in recs and recs[name].get("session_token"):
            r = recs[name]
            return cls(name, r["session_token"], r.get("workspace_id") or None, record=r)
        p = acc_path(name)
        if os.path.exists(p):
            d = json.load(open(p))
            st = d.get("session_token", "").strip()
            if st:
                return cls(name, st, d.get("workspace_id"), record={})
        raise SystemExit("conta %s nao existe em %s (use: quad_api.py add %s \"<session_token>\")" % (name, ACC_TXT, name))

    def save(self):
        if not self.created:
            self.created = time.strftime("%Y-%m-%d")
        save_account_record(self.name, session_token=self.session_token,
                            workspace_id=self.workspace_id, created=self.created,
                            reset=self.reset, notes=self.notes)

    def set_note(self, note):
        self.notes = note.replace("|", "/").replace("\n", " ")
        save_account_record(self.name, notes=self.notes)

    def refresh(self):
        r = requests.get(BASE + "/api/session/csrf", cookies={"session_token": self.session_token},
                         headers={"accept": "*/*", "origin": BASE, "referer": BASE + "/",
                                  "user-agent": "Mozilla/5.0 Chrome/159"}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError("csrf falhou %d: %s" % (r.status_code, r.text[:140]))
        j = r.json()
        for c in r.cookies:
            self.cookies[c.name] = c.value
        self.xsrf = j["csrf_token"]
        wsid = self.workspace_id_pref or j.get("workspace_id") or ""
        self.workspace_id = wsid
        # lista workspaces (para validar / deixar escolher)
        rr = self.get("/api/workspaces")
        if rr.status_code == 200:
            self.workspaces = rr.json()
            ids = [w.get("workspace_id") for w in self.workspaces]
            if self.workspace_id not in ids and ids:
                self.workspace_id = ids[0]
        return j

    def use_workspace(self, wsid):
        ids = [w.get("workspace_id") for w in self.workspaces]
        if wsid not in ids and wsid != self.workspace_id:
            raise SystemExit("workspace %s nao esta na conta (tem: %s)" % (wsid, ids))
        self.workspace_id = wsid
        self.workspace_id_pref = wsid
        self.save()

    def headers(self):
        return {"Cookie": "; ".join("%s=%s" % (k, v) for k, v in self.cookies.items()),
                "x-csrf-token": self.xsrf, "x-workspace-id": self.workspace_id,
                "accept": "*/*", "origin": BASE, "referer": BASE + "/w/" + self.workspace_id,
                "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/159 Safari/537.36"}

    def _req(self, method, path, json_body=None, timeout=60):
        h = self.headers()
        if json_body is not None:
            h["content-type"] = "application/json"
        r = requests.request(method, BASE + path, headers=h, json=json_body, timeout=timeout)
        if r.status_code == 401:
            # cookie de runtime expirou -> renova e repete 1x
            self.refresh()
            h = self.headers()
            if json_body is not None:
                h["content-type"] = "application/json"
            r = requests.request(method, BASE + path, headers=h, json=json_body, timeout=timeout)
        return r

    def get(self, path):
        return self._req("GET", path)

    def post(self, path, body=None):
        return self._req("POST", path, body if body is not None else {})

    def delete(self, path):
        return self._req("DELETE", path)

    # ---------------- budget / computes ----------------
    def compute_info(self):
        r = self.get("/api/account/subscription")
        r.raise_for_status()
        return r.json()

    def budget(self):
        return self.compute_info().get("compute", {})

    def computes(self):
        r = self.get("/v1/computes?view=full")
        r.raise_for_status()
        return r.json()

    def offers(self):
        r = self.get("/v1/computes/gpu-offers")
        r.raise_for_status()
        return r.json().get("offers", [])

    def offer(self, offer_id):
        for o in self.offers():
            if o.get("offer_id") == offer_id:
                return o
        raise SystemExit("offer_id %s nao existe" % offer_id)

    def rate_per_hour(self, offer):
        """Credito/hora conservador: max(tabela da assinatura, preco do offer)."""
        comp = self.budget()
        sub = {x.get("gpu_type"): float(x.get("credits_per_gpu_hour", 0)) for x in comp.get("rates", [])}
        prices = []
        for k in ("on_demand_usd_per_hour", "spot_usd_per_hour", "reserved_usd_per_hour"):
            if offer.get(k):
                prices.append(float(offer[k]))
        rate = max(sub.get(offer.get("gpu_type"), 0.0), max(prices) if prices else 0.0)
        return rate

    def gpu_running(self, kind="gpu"):
        for c in self.computes().get("computes", []):
            if c.get("kind") == kind and c.get("state") == "running":
                return c
        return None

    def cpu_compute(self):
        for c in self.computes().get("computes", []):
            if c.get("kind") == "cpu" and c.get("state") == "running":
                return c
        return None

    def start_gpu(self, offer_id, pricing="on_demand"):
        o = self.offer(offer_id)
        price_key = {"on_demand": "on_demand_usd_per_hour", "spot": "spot_usd_per_hour",
                     "reserved": "reserved_usd_per_hour"}.get(pricing)
        if price_key is None or not o.get(price_key):
            avail = [k.replace("_usd_per_hour", "") for k in ("on_demand_usd_per_hour", "spot_usd_per_hour", "reserved_usd_per_hour") if o.get(k)]
            raise SystemExit("pricing %s indisponivel para %s (disponiveis: %s)" % (pricing, offer_id, avail))
        body = {"offer_id": offer_id, "pricing": pricing, "usd_per_hour": str(o[price_key])}
        r = self.post("/v1/computes/gpu", body)
        if r.status_code not in (200, 201):
            raise RuntimeError("start_gpu %d: %s" % (r.status_code, r.text[:200]))
        return r.json()

    def stop_compute(self, compute_id):
        r = self.delete("/v1/computes/" + compute_id)
        return r.status_code

    def wait_gpu(self, timeout=420, poll=5, want="running"):
        t0 = time.time()
        cid = None
        while time.time() - t0 < timeout:
            cs = self.computes().get("computes", [])
            g = [c for c in cs if c.get("kind") == "gpu"]
            if g:
                c = g[-1]
                cid = c.get("compute_id")
                st = c.get("state")
                if st == want:
                    return c
                if st in ("stopped", "failed", "error") and want == "running" and time.time() - t0 > 10:
                    err = c.get("start_error_code") or c.get("start_error") or c.get("stop_reason")
                    if c.get("started_at") or time.time() - t0 > 60:
                        raise RuntimeError("gpu nao subiu: state=%s err=%s" % (st, err))
            time.sleep(poll)
        raise TimeoutError("gpu nao ficou %s em %ds (compute_id=%s)" % (want, timeout, cid))

    # ---------------- terminal ----------------
    def term_open(self, compute_id):
        body = {"terminal_id": str(uuid.uuid4()), "cols": 200, "rows": 50, "compute_id": compute_id}
        for attempt in range(3):
            t = self.post("/api/terminal/sessions", body)
            if t.status_code == 429:
                time.sleep(4)
                continue
            break
        if t.status_code != 200:
            raise RuntimeError("term_open %d: %s" % (t.status_code, t.text[:160]))
        tok = t.json()["terminal_id"]
        r2 = self._req("POST", "/api/terminal/sessions/" + requests.utils.quote(tok, safe="") + "/attachment",
                       json_body=None, timeout=60)
        if r2.status_code != 200:
            self.delete("/api/terminal/sessions/" + requests.utils.quote(tok, safe=""))
            raise RuntimeError("attachment %d: %s" % (r2.status_code, r2.text[:160]))
        info = r2.json()
        url = "wss://app.quadrillion.ai" + info.get("url", "/api/terminal/stream") + "?after_seq=0"
        ws = websocket.create_connection(
            url, subprotocols=info["protocols"], header=["Cookie: " + self.headers()["Cookie"]],
            origin=BASE, sslopt={"cert_reqs": ssl.CERT_NONE}, timeout=20)
        return {"ws": ws, "tok": tok}

    def term_close(self, t):
        try:
            t["ws"].close()
        except Exception:
            pass
        try:
            self.delete("/api/terminal/sessions/" + requests.utils.quote(t["tok"], safe=""))
        except Exception:
            pass

    @staticmethod
    def _pump(ws, buf, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            try:
                ws.settimeout(max(0.2, seconds - (time.time() - t0)))
                m = ws.recv()
            except Exception:
                break
            if not m:
                continue
            try:
                j = json.loads(m)
            except Exception:
                continue
            if j.get("type") == "output":
                buf.append(j.get("data", ""))

    def term_exec(self, t, cmd, timeout=60.0):
        ws, buf = t["ws"], []
        self._pump(ws, buf, 0.8)
        buf.clear()
        marker = "__DONE_%d__" % int(time.time() * 1000)
        ws.send(json.dumps({"type": "input", "data": "\n" + cmd.rstrip("\n") + "\necho " + marker + "\n"}))
        t0 = time.time()
        done = False
        while time.time() - t0 < timeout:
            self._pump(ws, buf, 0.5)
            if marker in "".join(buf):
                done = True
                break
        self._pump(ws, buf, 0.2)
        out = "".join(buf)
        out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", out)
        out = re.sub(r"\x1b\][^\x07]*\x07", "", out).replace("\r\n", "\n").replace("\r", "")
        idx = out.find(marker)
        lines = out[:idx if idx > 0 else len(out)].split("\n")
        lines = [ln for ln in lines if ln.strip() and not re.match(r"^\s*qualia \$", ln)]
        return "\n".join(lines).strip(), done

    def exec_on(self, compute_id, cmd, timeout=60.0):
        t = self.term_open(compute_id)
        try:
            return self.term_exec(t, cmd, timeout)
        finally:
            self.term_close(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--har", default="")
    ap.add_argument("--workspace", default="")
    a = ap.parse_args()
    act = a.action

    if act == "add":
        name = a.args[0]
        tok = token_from_har(a.har) if a.har else a.args[1]
        try:
            acc = QuadAccount(name, tok.strip(), record={"created": time.strftime("%Y-%m-%d")})
            comp = acc.compute_info().get("compute", {})
            acc.reset = comp.get("resets_at", "")
            acc.notes = "rem=$%.2f used=$%.2f %s" % (float(comp.get("total_remaining", 0)),
                                                      float(comp.get("used_this_week", 0)),
                                                      time.strftime("%Y-%m-%d"))
            acc.save()
            print("OK conta", name, "workspace", acc.workspace_id,
                  "workspaces", [w.get("workspace_id") for w in acc.workspaces],
                  "rem=$%.2f" % float(comp.get("total_remaining", 0)), "reset", acc.reset)
            print("salvo em", ACC_TXT)
        except Exception as e:
            # salva mesmo assim para tentar de novo depois
            save_account_record(name, session_token=tok.strip(), created=time.strftime("%Y-%m-%d"),
                                notes="refresh falhou: " + str(e)[:80])
            print("salvo em", ACC_TXT, "mas refresh falhou:", str(e)[:160])
        return

    if act == "accounts":
        for n in list_accounts():
            try:
                acc = QuadAccount.load(n)
                b = acc.budget()
                g = acc.gpu_running()
                print("%-12s ws=%s rem=$%.3f used_wk=$%.3f reset=%s gpu=%s ws_n=%d | %s" % (
                    n, acc.workspace_id, float(b.get("total_remaining", 0)), float(b.get("used_this_week", 0)),
                    acc.reset or "-", (g.get("gpu_name") + ":" + g.get("state", "")) if g else "-",
                    len(acc.workspaces), acc.notes[:60]))
            except Exception as e:
                print("%-12s ERRO %s" % (n, str(e)[:120]))
        return

    name = a.args[0]
    acc = QuadAccount.load(name)
    if a.workspace:
        acc.use_workspace(a.workspace)
        print("workspace ->", acc.workspace_id)

    if act == "budget":
        print(json.dumps(acc.budget(), indent=1))
    elif act == "offers":
        for o in acc.offers():
            print(o.get("offer_id"), "vram", o.get("vram_gb"), "vcpus", o.get("vcpus"), "mem", o.get("memory_gb"),
                  "od", o.get("on_demand_usd_per_hour"), "spot", o.get("spot_usd_per_hour"), "res", o.get("reserved_usd_per_hour"))
    elif act == "computes":
        for c in acc.computes().get("computes", []):
            print({k: c.get(k) for k in ("compute_id", "kind", "state", "gpu_name", "usd_per_hour", "started_at", "stop_reason", "start_error_code")})
    elif act == "start-gpu":
        offer_id = a.args[1]
        pricing = a.args[2] if len(a.args) > 2 else "on_demand"
        r = acc.start_gpu(offer_id, pricing)
        print("started", r.get("compute_id"), r.get("state"), r.get("gpu_name"), r.get("usd_per_hour"), r.get("pricing"))
    elif act == "stop-gpu":
        if len(a.args) > 1:
            print("delete", a.args[1], acc.stop_compute(a.args[1]))
        else:
            for c in acc.computes().get("computes", []):
                if c.get("kind") == "gpu":
                    print("delete", c["compute_id"], c.get("state"), acc.stop_compute(c["compute_id"]))
    elif act == "exec":
        cmd = a.args[1]
        timeout = float(a.args[2]) if len(a.args) > 2 else 60.0
        g = acc.gpu_running()
        c = g or acc.cpu_compute()
        if not c:
            raise SystemExit("sem compute running nessa conta")
        print("[exec on %s %s]" % (c.get("kind"), c["compute_id"]))
        out, done = acc.exec_on(c["compute_id"], cmd, timeout)
        print(out)
        print("[done=%s]" % done)
    else:
        raise SystemExit("acao desconhecida: " + act)


if __name__ == "__main__":
    main()
