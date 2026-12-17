"""Resumo tabular de um log de decoder do probe (fast5_*.log)."""
import json
import pathlib
import sys

t = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
i = t.find('"stage"')
i = t.rfind("{", 0, i)
d = json.loads(t[i:t.rfind("}") + 1])
print("gpu:", d.get("gpu_before"))
for key in [k for k in d if k.startswith("dec") and isinstance(d[k], dict)]:
    print("==", key)
    for k, v in d[key].items():
        if isinstance(v, dict) and "min_ms" in v:
            print("  %-34s min %8.2f  med %8.2f  %.2fx  psnr %8s  bit=%s"
                  % (k, v["min_ms"], v["median_ms"],
                     v.get("ratio_vs_baseline_min", 0),
                     round(v.get("psnr", 0), 1) if v.get("psnr") else "-",
                     v.get("bit")))
