"""Extrai o JSON final de um log do probe (separado do texto humano).

Uso: python _opt/_parse_log.py _opt/logs/fast5_all.log
"""
import json
import pathlib
import sys

t = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
i = t.find('{\n  "stage"')
if i < 0:
    i = t.find('"stage"')
    i = t.rfind("{", 0, i)
d = json.loads(t[i:t.rfind("}") + 1])
keep = sys.argv[2].split(",") if len(sys.argv) > 2 else None
out = {k: d[k] for k in d if (keep is None or k in keep)}
print(json.dumps(out, indent=1)[:8000])
p = pathlib.Path(sys.argv[1]).with_suffix(".json")
p.write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
print("-> %s" % p)
