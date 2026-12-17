"""Executa codigo no scratchpad de uma sessao marimo (API HTTP/SSE), sem jq/bash.
Uso: python marimo_exec.py --url URL --token TOK [-c CODE | - | arquivo] [--file PATH] [--session ID]"""
import argparse
import json
import sys

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--session", default="")
    ap.add_argument("-c", "--code", default=None)
    ap.add_argument("codefile", nargs="?", default=None)
    a = ap.parse_args()
    base = a.url.rstrip("/")
    H = {}
    if a.token:
        H["Authorization"] = "Bearer " + a.token

    sid = a.session
    if not sid:
        r = requests.get(base + "/api/sessions", headers=H, timeout=15)
        if r.status_code != 200:
            print("sessions HTTP", r.status_code, r.text[:300], file=sys.stderr)
            sys.exit(1)
        sessions = r.json()
        if not sessions:
            print("No active sessions (open the notebook in the browser).", file=sys.stderr)
            sys.exit(1)
        if a.file:
            ids = [k for k, v in sessions.items() if v.get("path") == a.file or v.get("filename") == a.file]
            if len(ids) != 1:
                print("--file match count", len(ids), "sessions:", list(sessions.items()), file=sys.stderr)
                sys.exit(1)
            sid = ids[0]
        else:
            if len(sessions) > 1:
                print("Multiple sessions:", list(sessions.items()), file=sys.stderr)
                sys.exit(1)
            sid = next(iter(sessions.keys()))

    if a.code is not None:
        code = a.code
    elif a.codefile == "-" or a.codefile is None:
        code = sys.stdin.read()
    else:
        code = open(a.codefile, encoding="utf-8").read()

    H2 = dict(H)
    H2["Content-Type"] = "application/json"
    H2["Marimo-Session-Id"] = sid
    with requests.post(base + "/api/kernel/execute", headers=H2, json={"code": code}, stream=True, timeout=600) as r:
        if r.status_code != 200:
            print("execute HTTP", r.status_code, r.text[:400], file=sys.stderr)
            sys.exit(1)
        event = ""
        for raw in r.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            line = raw.rstrip("\r")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                payload = line[5:].strip()
                try:
                    d = json.loads(payload)
                except Exception:
                    continue
                if event == "stdout":
                    print(d.get("data", ""), end="")
                elif event == "stderr":
                    print(d.get("data", ""), end="", file=sys.stderr)
                elif event == "done":
                    if d.get("success") is False:
                        sys.exit(1)
                    out = (d.get("output") or {}).get("data")
                    if out:
                        print(out)
                    sys.exit(0)
    print("Execution did not complete.", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()