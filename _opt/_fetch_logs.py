"""Extrai os logs .b64 (marcados por @@@nome ... @@@END) que o probe imprime no stdout.

Uso: python _opt/_fetch_logs.py _opt/logs/fetch.txt
"""
import base64
import pathlib
import re
import sys

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "_opt/logs/fetch.txt")
raw = src.read_bytes()
if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[1:2] == b"\x00":
    txt = raw.decode("utf-16", errors="replace")
else:
    txt = raw.decode("utf-8", errors="replace")
out = pathlib.Path("_opt/logs")
out.mkdir(parents=True, exist_ok=True)
for m in re.finditer(r"@@@(\w+)\r?\n([A-Za-z0-9+/=\s]+?)@@@END", txt):
    name = m.group(1)
    b = base64.b64decode(re.sub(r"\s+", "", m.group(2)))
    p = out / ("fast5_%s.log" % name)
    p.write_bytes(b)
    print("saved", p, len(b))
