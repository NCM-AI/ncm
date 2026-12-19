"""Lanca/recupera uma sessao de notebook na AMD (notebooks.amd.com) usando cookies.

Descobre base+token sozinho, sem browser e sem login manual repetido.

Fluxo (extraido do HAR):
  POST https://notebooks.amd.com/launch  {"workshop_type":..., "entry_point":..., "passcode":""}
  GET  https://notebooks.amd.com/get_url   -> {"url": ".../jupyter-user-XXXX/lab/...?token=YYYY", ...}

Uso:
  python cloud/amd_launch.py --cookies <arquivo.txt> [--workshop chatbot_vllm]
      [--entry ai_academy] [--get-only] [--json]

Saida: imprime BASE, TOKEN e exporta as env vars (linha pronta para PowerShell).
Com --json, imprime um JSON para consumo por scripts.

Observacao: --get-only so consulta (nao cria pod). Sem ela, se /get_url vier vazio,
ele faz POST /launch e fica em poll ate receber a URL.
"""
import argparse
import http.cookiejar
import json
import re
import sys
import time

PORTAL = "https://notebooks.amd.com"


def load_cookies(path):
    cj = http.cookiejar.MozillaCookieJar(path)
    cj.load(ignore_discard=True, ignore_expires=True)
    return cj


def parse_token(url):
    m = re.search(r"[?&]token=([0-9a-z]+)", url or "")
    return m.group(1) if m else None


def split_base(url):
    m = re.search(r"(https://notebooks\.amd\.com/jupyter-user-[0-9a-z\-]+)", url or "")
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookies", required=True, help="arquivo Netscape de cookies")
    ap.add_argument("--workshop", default="chatbot_vllm")
    ap.add_argument("--entry", default="ai_academy")
    ap.add_argument("--get-only", action="store_true", help="nao cria pod; so consulta /get_url")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--poll", type=int, default=10)
    a = ap.parse_args()

    try:
        import requests
    except ImportError:
        sys.exit("instale requests: pip install requests")

    cj = load_cookies(a.cookies)
    names = sorted({c.name for c in cj})
    s = requests.Session()
    s.cookies = cj
    s.headers.update({
        "accept": "*/*",
        "content-type": "application/json",
        "origin": PORTAL,
        "referer": PORTAL + "/ai-academy",
        "user-agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"),
    })

    def info(extra=None):
        d = {"cookies": names}
        if extra:
            d.update(extra)
        return d

    # 1) tenta obter a URL atual (pod ja existente)
    def get_url():
        try:
            r = s.get(PORTAL + "/get_url", timeout=30)
            return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)
        except Exception as e:
            return None, str(e)[:200]

    sc, body = get_url()
    url = body.get("url") if isinstance(body, dict) else None

    if not url and not a.get_only:
        payload = {"workshop_type": a.workshop, "entry_point": a.entry, "passcode": ""}
        try:
            r = s.post(PORTAL + "/launch", data=json.dumps(payload), timeout=60)
            launch = {"status": r.status_code, "body": (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)}
        except Exception as e:
            launch = {"status": None, "body": str(e)[:200]}
        t0 = time.time()
        while time.time() - t0 < a.timeout:
            sc, body = get_url()
            url = body.get("url") if isinstance(body, dict) else None
            if url:
                break
            time.sleep(a.poll)
    else:
        launch = None

    base = split_base(url)
    tok = parse_token(url)

    out = info({
        "get_url_status": sc,
        "launch": launch,
        "raw_get_url": (body if not isinstance(body, dict) else {k: v for k, v in body.items() if k != "url"}),
        "BASE": base,
        "TOKEN": tok,
    })

    if a.json:
        print(json.dumps(out, ensure_ascii=False))
        return

    print("cookies:", ", ".join(names))
    print("get_url status:", sc)
    if launch is not None:
        print("launch:", launch)
    if base and tok:
        print("SID :", base.rsplit("/", 1)[-1])
        print("BASE:", base)
        print("TOK :", tok)
        print('ENV : $env:JUPYTER_BASE="%s"; $env:JUPYTER_TOKEN="%s"' % (base, tok))
    else:
        print("sem URL. body:", body)
        print("(se pediu login/401/403: cookies expirados ou faltando amd_session)")


if __name__ == "__main__":
    main()
