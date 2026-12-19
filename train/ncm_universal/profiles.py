"""GPU detection, peak-TF table, auto presets and hardware/telemetry helpers."""
import json
import platform
import re
import subprocess
import sys

PEAK_TF_TABLE = [
    # specific names first; values are dense BF16 (or FP16 for T4) TFLOPS
    ("RTX PRO 6000", 503.8),
    ("RTX PRO 5000", 282.0),       # estimated cut-down Blackwell; confirm/override if exact SKU differs
    ("RTX A6000", 309.7),
    ("RTX 6000 Ada", 181.8),
    ("RTX 6000", 181.8),
    ("L40S", 181.05),
    ("L40", 90.8),
    ("H100", 989.4),               # SXM5 HBM3; PCIe matched below -> 756
    ("A100", 312.0),
    ("RTX 5090", 209.5),
    ("RTX 5080", 112.0),
    ("RTX 5070 Ti", 95.0),
    ("RTX 5070", 70.0),
    ("RTX 4090", 165.2),
    ("RTX 4080", 97.0),
    ("RTX 4070 Ti SUPER", 88.2),
    ("RTX 4070 Ti", 74.4),
    ("RTX 4070", 57.6),
    ("RTX 4060 Ti", 42.8),
    ("RTX 4060", 30.2),
    ("L4", 121.25),
    ("A10G", 125.0),
    ("A10", 125.0),
    ("T4", 65.0),
    ("RTX 3060", 24.1),
]

MODEL_PRESETS = {
    "1b": dict(d=1536, nl=27, nh=16, tc_nl=27),
    "533m": dict(d=1280, nl=20, nh=16, tc_nl=20),
    "400m": dict(d=1280, nl=20, nh=16, tc_nl=20),
}


def _run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "").strip()
    except Exception:
        return ""


def gpu_name_from_peak_table(name, vram_gb=None):
    for pat, tf in PEAK_TF_TABLE:
        if pat.lower() in (name or "").lower():
            tfv = tf
            if pat == "H100" and "pcie" in (name or "").lower():
                tfv = 756.0
            return tfv
    return None


def detect_gpu(peak_override=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available (use --synthetic 1 on CPU for tiny parity tests only)")
    dev = torch.cuda.current_device()
    name = torch.cuda.get_device_name(dev)
    props = torch.cuda.get_device_properties(dev)
    cap = torch.cuda.get_device_capability(dev)
    vram_gb = props.total_memory / 1e9
    peak = float(peak_override) if peak_override else gpu_name_from_peak_table(name, vram_gb)
    if peak is None:
        raise RuntimeError("GPU '%s' not in peak-TF table; pass --peak-tf explicitly" % name)
    smi = ""
    if platform.system() == "Linux":
        smi = _run(["nvidia-smi", "--query-gpu=name,pci.bus_id,clocks.sm,clocks.max.sm,power.draw,power.limit,"
                    "temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader"])
    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: cap[0] >= 8)()) and cap[0] >= 8
    flash_ok = cap[0] >= 8
    return dict(name=name, vram_gb=round(vram_gb, 1), capability=list(cap), sm=cap[0],
                peak_tf=peak, bf16_tensor=bf16_ok, flash_sdpa=flash_ok,
                nvidia_smi=smi, torch=torch.__version__, cuda=torch.version.cuda, device=dev)


def torch_peak_bf16(d):
    """Compute-bound peak TFLOPS matching repo convention (bf16/fp16 dense tensor)."""
    return float(d.get("peak_tf") or 0.0)


def auto_preset(info, model="1b"):
    """Return safe high-MFU training preset for detected GPU."""
    vram = info["vram_gb"]
    pres = MODEL_PRESETS[model]
    p = dict(d=pres["d"], nl=pres["nl"], nh=pres["nh"], tc_nl=pres["tc_nl"])
    if model != "1b":
        if vram >= 40:
            p.update(bs=4, accum=2, grad_ckpt=0, optim="adamw_fused")
        elif vram >= 22:
            p.update(bs=2, accum=2, grad_ckpt=0, optim="adamw_fused")
        else:
            p.update(bs=2, accum=2, grad_ckpt=1, optim="adamw8bit")
        return p
    # 1B presets (measured 18-19 Dec 2026)
    if vram >= 70:
        # A100 80GB bs5 fits (~76GB) and measured 59.7% legacy / 56.7% fast3 on 400W SXM
        bs = 5 if ("A100" in (info.get("name") or "") and vram >= 79) else 4
        p.update(bs=bs, accum=1, grad_ckpt=0, optim="adamw_fused")
    elif vram >= 44:
        p.update(bs=2, accum=2, grad_ckpt=0, optim="adamw_fused")
    elif vram >= 28:
        p.update(bs=4, accum=1, grad_ckpt=1, optim="adamw8bit")
    elif vram >= 21:
        p.update(bs=2, accum=2, grad_ckpt=1, optim="adamw8bit")
    elif vram >= 13:
        p.update(bs=1, accum=4, grad_ckpt=1, optim="adamw8bit")
    else:
        raise RuntimeError("1B model does not fit %.1f GB VRAM safely; refusal" % vram)
    return p
