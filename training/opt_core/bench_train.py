"""A/B benchmark: original training step ("before") vs optimised step ("after").

Runs on the POD (CUDA) or a laptop (CPU).  It measures *median wall-time per
optimizer step* for every component, plus a pure data-pipeline microbench and a
cumulative ablation that attributes the gain to each individual switch.

    python _opt/bench_train.py --device cuda --profile gpu --iters 30
    python _opt/bench_train.py --device cpu  --profile cpu --iters 20

Outputs:
    _opt/bench_report.json  (machine readable, all raw numbers)
    _opt/BENCH.md           (pretty table to paste in the report)

Nothing is uploaded; nothing outside ``_opt/`` is written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _opt import opt_utils as ou                       # noqa: E402
from _opt import train_opt as T                        # noqa: E402
from _opt.data_opt import VideoSource                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# unit label per component (what one element of the step's batch is)
UNIT = {"vq": "img", "vqv": "frame", "tx": "codes-seq", "mdlmv": "video", "mdlmc": "seq"}

# cumulative ablation order: each row adds the next switch on top of the previous row
ABLATIONS = {
    "vq": ["fast_ema", "channels_last", "amp", "fused_optim", "compile"],
    "vqv": ["vectorize_data", "precompute_data", "fast_ema", "channels_last",
            "amp", "fused_optim", "compile"],
    "tx": ["precompute_mask", "sdpa", "amp", "fused_optim", "compile"],
    "mdlmv": ["fast_mask", "sdpa", "amp", "fused_optim", "compile"],
    "mdlmc": ["precompute_codes", "amp", "fused_optim", "compile"],
}


def apply_key(flags: T.OptFlags, key: str) -> T.OptFlags:
    f = dataclasses.replace(flags)
    if key == "amp":
        f.amp = "bf16"
    elif key == "compile":
        f.compile = True
    else:
        setattr(f, key, True)
    return f


def _make(component, device, flags, profile, batch):
    t = T.build(component, device, flags, profile)
    if batch:
        t.batch = int(batch)
    return t


def time_trainer(t, device, iters, warmup):
    # warmup absorbs JIT/compile/cuDNN-autotune/allocator warm-up
    for _ in range(max(2, warmup)):
        t.step()
    return ou.timed(lambda: t.step(), iters=max(3, iters), warmup=0, device=device)


def bench_component(component, device, profile, iters, warmup, batch, allow_compile=True):
    out = {}
    for label, flags in (("before", T.OptFlags.baseline()),
                         ("after", T.OptFlags.optimized(compile=allow_compile))):
        # TF32 / cudnn.benchmark belong to the "after" recipe, so the baseline keeps
        # torch's defaults and the attribution stays honest.
        ou.setup_backend(device, threads=None, allow_tf32=(label == "after"),
                         cudnn_benchmark=(label == "after"))
        t = _make(component, device, flags, profile, batch)
        dt = time_trainer(t, device, iters, warmup)
        out[label] = {"step_ms": dt * 1e3, "step_per_s": 1.0 / dt,
                      "batch": t.batch,
                      "unit": UNIT[component],
                      "unit_per_s": t.batch / dt}
    out["speedup_step_per_s"] = out["after"]["step_per_s"] / out["before"]["step_per_s"]
    out["speedup_unit_per_s"] = out["after"]["unit_per_s"] / out["before"]["unit_per_s"]
    return out


def bench_ablation(component, device, profile, iters, warmup, batch, allow_compile=True):
    rows = []
    flags = T.OptFlags.baseline()
    ou.setup_backend(device, threads=None, allow_tf32=False, cudnn_benchmark=False)
    t = _make(component, device, flags, profile, batch)
    rows.append(("baseline", time_trainer(t, device, iters, warmup)))
    keys = (["tf32"] if ou.is_cuda(device) else []) + ABLATIONS[component]
    for key in keys:
        if key == "compile" and not allow_compile:
            continue
        if key == "tf32":                       # global knob, no flags change
            ou.setup_backend(device, threads=None, allow_tf32=True, cudnn_benchmark=True)
            dt = time_trainer(_make(component, device, flags, profile, batch),
                              device, iters, warmup)
            rows.append(("tf32+cudnn", dt))
            continue
        flags = apply_key(flags, key)
        ou.setup_backend(device, threads=None, allow_tf32=True, cudnn_benchmark=True)
        t = _make(component, device, flags, profile, batch)
        rows.append((key, time_trainer(t, device, iters, warmup)))
    return rows


def bench_data(device, n=2048, iters=20, batch=128):
    vs = VideoSource(n=n, T=T.VIDEO_T, SZ=32, device=device)
    idx = torch.randint(0, n, (batch,), device=device)
    ts = torch.randint(0, vs.T, (batch,), device=device)
    pre = vs.prebuild(dtype=torch.uint8)
    r = {}
    r["frames_loop"] = ou.timed(lambda: vs.frames_ref(idx, ts), iters, 3, device) * 1e3
    r["frames_vec"] = ou.timed(lambda: vs.frames_vec(idx, ts), iters, 3, device) * 1e3
    r["frames_prebuilt_gather"] = ou.timed(
        lambda: pre[idx, ts].float().div_(255.0), iters, 3, device) * 1e3
    r["video_loop"] = ou.timed(lambda: vs.video_ref(idx), max(3, iters // 2), 1, device) * 1e3
    r["video_vec"] = ou.timed(lambda: vs.video_vec(idx), max(3, iters // 2), 1, device) * 1e3
    r["_batch"] = batch
    r["_prebuild_MB"] = pre.numel() / 1e6
    r["speedup_vec_over_loop"] = r["frames_loop"] / r["frames_vec"]
    r["speedup_prebuilt_over_loop"] = r["frames_loop"] / r["frames_prebuilt_gather"]
    return r


def gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return platform.processor() or platform.machine()


def fmt_table(comp, res):
    b, a = res["before"], res["after"]
    return ("| %-6s | %8.2f | %8.2f | %7.2f%s | %.1f -> %.1f %s/s |"
            % (comp, b["step_per_s"], a["step_per_s"], res["speedup_step_per_s"], "x",
               b["unit_per_s"], a["unit_per_s"], UNIT[comp]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--profile", default="gpu" if torch.cuda.is_available() else "cpu",
                    choices=sorted(T.PROFILES))
    ap.add_argument("--components", default="all")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=0, help="override batch (all components)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--no-data", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    allow_compile = not a.no_compile
    if a.threads:
        torch.set_num_threads(a.threads)
    comps = sorted(T.COMPONENTS) if a.components == "all" else a.components.split(",")
    meta = {
        "device": a.device, "gpu": gpu_name(), "profile": a.profile,
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "iters": a.iters, "batch_override": a.batch or None,
        "compile": allow_compile, "tag": a.tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    report = {"meta": meta, "components": {}, "ablation": {}, "data": None}

    print("=" * 78)
    print("opt bench | device=%s gpu=%s torch=%s threads=%d profile=%s compile=%s"
          % (a.device, meta["gpu"], meta["torch"], meta["threads"], a.profile, allow_compile))
    print("=" * 78, flush=True)

    if not a.no_data:
        report["data"] = bench_data(a.device)
        d = report["data"]
        print("\n-- data pipeline (batch=%d frames) --" % d["_batch"])
        print("  frames_batch  loop %.2f ms -> vec %.2f ms (%.0fx) -> prebuilt-gather %.2f ms (%.0fx)"
              % (d["frames_loop"], d["frames_vec"], d["speedup_vec_over_loop"],
                 d["frames_prebuilt_gather"], d["speedup_prebuilt_over_loop"]))
        print("  video_batch   loop %.2f ms -> vec %.2f ms (%.0fx)"
              % (d["video_loop"], d["video_vec"], d["video_loop"] / d["video_vec"]), flush=True)

    print("\n-- step/s before vs after --")
    print("| comp  |  before |   after | speedup | throughput          |")
    print("|-------|---------|---------|---------|---------------------|")
    for c in comps:
        res = bench_component(c, a.device, a.profile, a.iters, a.warmup, a.batch, allow_compile)
        report["components"][c] = res
        print(fmt_table(c, res), flush=True)

    if not a.no_ablation:
        print("\n-- cumulative ablation (step/s as each switch is added) --", flush=True)
        for c in comps:
            rows = bench_ablation(c, a.device, a.profile, a.iters, a.warmup, a.batch, allow_compile)
            report["ablation"][c] = [{"switch": k, "step_per_s": 1.0 / dt} for k, dt in rows]
            base = rows[0][1]
            txt = "  %-6s baseline %.2f" % (c, 1.0 / base)
            prev = base
            for k, dt in rows[1:]:
                txt += " | +%s %.2f (+%.0f%%)" % (k, 1.0 / dt, 100 * (prev / dt - 1))
                prev = dt
            print(txt, flush=True)

    tot_b = sum(r["before"]["step_per_s"] for r in report["components"].values())
    tot_a = sum(r["after"]["step_per_s"] for r in report["components"].values())
    print("\nSUM over components: %.2f -> %.2f step/s  (%.2fx)"
          % (tot_b, tot_a, tot_a / tot_b), flush=True)

    with open(os.path.join(HERE, "bench_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    _write_md(report)
    print("\nwrote %s and %s" % (os.path.join(HERE, "bench_report.json"),
                                 os.path.join(HERE, "BENCH.md")), flush=True)
    return 0


def _write_md(report):
    m, comps = report["meta"], report["components"]
    tb = sum(r["before"]["step_per_s"] for r in comps.values())
    ta = sum(r["after"]["step_per_s"] for r in comps.values())
    L = []
    L.append("# Optimization benchmark (%s)" % (m["tag"] or "local"))
    L.append("")
    L.append("- device: `%s` (%s)" % (m["device"], m["gpu"]))
    L.append("- torch `%s` | threads %d | profile `%s` | compile `%s` | "
             "batch-override `%s` | %s" % (m["torch"], m["threads"], m["profile"],
                                           m["compile"], m["batch_override"], m["time"]))
    L.append("")
    L.append("## step/s before vs after (same batch, same hardware)")
    L.append("")
    L.append("| component | before step/s | after step/s | speedup | throughput before -> after |")
    L.append("|---|---:|---:|---:|---|")
    for c, r in comps.items():
        L.append("| %s | %.2f | %.2f | **%.2fx** | %.1f -> %.1f %s/s |"
                 % (c, r["before"]["step_per_s"], r["after"]["step_per_s"],
                    r["speedup_step_per_s"], r["before"]["unit_per_s"],
                    r["after"]["unit_per_s"], r["before"]["unit"]))
    L.append("| **SUM** | %.2f | %.2f | **%.2fx** | |" % (tb, ta, ta / tb))
    L.append("")
    if report.get("data"):
        d = report["data"]
        L.append("## data pipeline (batch %d frames)" % d["_batch"])
        L.append("")
        L.append("| builder | ms | speedup vs loop |")
        L.append("|---|---:|---:|")
        L.append("| frames_batch loop | %.2f | 1.00x |" % d["frames_loop"])
        L.append("| frames_batch vectorised | %.2f | **%.1fx** |"
                 % (d["frames_vec"], d["speedup_vec_over_loop"]))
        L.append("| prebuilt uint8 gather | %.2f | **%.1fx** |"
                 % (d["frames_prebuilt_gather"], d["speedup_prebuilt_over_loop"]))
        L.append("| video_batch loop | %.2f | 1.00x |" % d["video_loop"])
        L.append("| video_batch vectorised | %.2f | **%.1fx** |"
                 % (d["video_vec"], d["video_loop"] / d["video_vec"]))
        L.append("")
    if report.get("ablation"):
        L.append("## cumulative ablation (step/s)")
        L.append("")
        for c, rows in report["ablation"].items():
            L.append("**%s**" % c)
            L.append("")
            L.append("| switch | step/s | gain |")
            L.append("|---|---:|---:|")
            prev = None
            for r in rows:
                g = "" if prev is None else "%.0f%%" % (100 * (r["step_per_s"] / prev - 1))
                L.append("| %s | %.2f | %s |" % (r["switch"], r["step_per_s"], g))
                prev = r["step_per_s"]
            L.append("")
    with open(os.path.join(HERE, "BENCH.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
