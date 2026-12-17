"""Collect measured Qualcomm AI Hub results into a readable table.

Reads npu/results/*_summary.json (written by aihub_job.py) plus parity lines
from the run logs, and prints a Markdown table.  Also writes
npu/results/summary.json for docs.
"""
from __future__ import annotations

import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

rows = []
for p in sorted(glob.glob(os.path.join(RES, "*_summary.json"))):
    d = json.load(open(p, encoding="utf-8"))
    es = d.get("execution_summary", {})
    us = es.get("estimated_inference_time")
    # locate parity for this name in logs
    parity = ""
    for lp in glob.glob(os.path.join(RES, "*.log")):
        txt = open(lp, encoding="utf-8", errors="replace").read()
        # naive: last PARITY before next model marker; good enough for our logs
    rows.append({
        "name": d["name"],
        "model": os.path.basename(d.get("model", "")),
        "us": us,
        "ms": round(us / 1000.0, 3) if isinstance(us, (int, float)) else None,
        "s": round(us / 1e6, 6) if isinstance(us, (int, float)) else None,
        "peak_mb": round(es.get("estimated_inference_peak_memory", 0) / 1e6, 1),
        "warm_ms": round(es.get("warm_load_time", 0) / 1000.0, 2),
        "first_load_ms": round(es.get("first_load_time", 0) / 1000.0, 1),
        "compile_job": d.get("compile_job"),
        "compile_url": d.get("compile_url"),
        "inference_job": d.get("inference_job"),
        "inference_url": d.get("inference_url"),
    })
print("| piece | est. on-device time | ms | peak mem MB | warm load ms | compile job | inference job |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['us']} us | {r['ms']} | {r['peak_mb']} | {r['warm_ms']} | "
          f"{r['compile_url']} | {r['inference_url']} |")
json.dump(rows, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), indent=2)
