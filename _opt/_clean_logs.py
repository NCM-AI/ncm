"""Limpa os logs do pod: remove o ruído de AUTOTUNE do Inductor (centenas de KB).

Mantém: cabeçalho, tabelas, perfil por operação e o JSON final.
Uso: python _opt/_clean_logs.py
"""
import pathlib
import re

DROP = re.compile(r"AUTOTUNE|Autotune|select_algorithm|triton_convolution2d_|triton_mm_|"
                  r"^\s+strides:|^\s+dtypes:|Runtime error during autotuning|"
                  r"No valid triton configs|^\s+\[?\d+/\d+\]|SingleProcess AUTOTUNE|"
                  r"Ignoring this choice")

d = pathlib.Path("_opt/logs")
for p in sorted(d.glob("fast5_*.log")):
    out = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if DROP.search(ln):
            continue
        if len(ln) > 400:               # nomes de kernel gigantes
            ln = ln[:400] + " …"
        out.append(ln)
    txt = "\n".join(out) + "\n"
    dst = p.with_name(p.stem + ".clean.log")
    dst.write_text(txt, encoding="utf-8")
    print("%-28s %7d -> %7d bytes" % (dst.name, p.stat().st_size, len(txt)))

for junk in list(d.glob("fetch*.txt")):
    junk.unlink()
    print("removido", junk)
