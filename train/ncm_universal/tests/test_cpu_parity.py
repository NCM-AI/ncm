"""CPU parity/unit tests for train.ncm_universal (no GPU required).

Run: python train/ncm_universal/tests/test_cpu_parity.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ["HF_TOKEN"] = "x"
os.environ.setdefault("HIRES_DOWN", "8")
sys.path.insert(0, ROOT)

import torch

from train.ncm_universal.fastpath import loss_fn_fast, logits_fast, flops_fast, flops_legacy
from train.ncm_universal.infer_opt import K_HIRES, TX
from train.ncm_universal.model import TextCond
from train.ncm_universal import profiles


def main():
    torch.set_num_threads(4)
    # 1) FLOPs accounting checks
    fl = flops_legacy(1536, 27, 27, 16)
    ff = flops_fast(1536, 27, 27, 16)
    print("FLOPs legacy=%.4f fast=%.4f ratio=%.4f" % (fl, ff, ff / fl))
    assert abs(fl - 51.452058728448) < 1e-6, fl
    assert 47.0 < ff < 50.0, ff
    # 2) GPU peak table sanity
    assert profiles.gpu_name_from_peak_table("NVIDIA A100 80GB PCIe") == 312.0
    assert profiles.gpu_name_from_peak_table("NVIDIA H100 80GB HBM3") == 989.4
    assert profiles.gpu_name_from_peak_table("NVIDIA H100 PCIe") == 756.0
    assert profiles.gpu_name_from_peak_table("NVIDIA RTX 6000 Ada Generation") == 181.8
    assert profiles.gpu_name_from_peak_table("NVIDIA GeForce RTX 4090") == 165.2
    print("PROFILES_OK")

    # 3) tiny model parity vs production exp6_text_xattn (if available in repo)
    try:
        sys.path.insert(0, os.path.join(ROOT, "_opt"))
        sys.path.insert(0, os.path.join(ROOT, "exp"))
        sys.path.insert(0, os.path.join(ROOT, "opt"))
        import exp6_text_xattn as E6
        import ncm_fastpath3 as NF3
    except Exception as e:
        print("reference modules not present; skipping E6 parity:", str(e)[:100])
        return 0
    torch.manual_seed(0)
    d, nl, nh, tc_nl = 32, 1, 2, 1
    net = TX(K_HIRES, E6.SCALES, E6.LSUM, d=d, nl=nl, nh=nh).eval()
    tc = TextCond(d=d, nh=nh, nl=tc_nl).eval()
    x = torch.randint(0, K_HIRES, (1, 5461))
    tk = torch.randn(1, 16, 512)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ce_e6 = float(E6.loss_fn(net, tc, x, tk, scale_weight="equal"))
        ce_f3 = float(NF3.loss_fn_fast3(net, tc, x, tk, scale_weight="equal"))
        ce_f4 = float(loss_fn_fast(net, tc, x, tk, scale_weight="equal", bf16_res=False))
        ce_f4bc = float(loss_fn_fast(net, tc, x, tk, scale_weight="equal", bf16_res=True, contig=True))
        ce_f4m0 = float(loss_fn_fast(net, tc, x, tk, scale_weight="equal", bf16_res=False, merge_head=False))
        print("CE E6=%.6f fast3=%.6f fast4=%.6f fast4_bc=%.6f merge0=%.6f" % (
            ce_e6, ce_f3, ce_f4, ce_f4bc, ce_f4m0))
        assert abs(ce_f4 - ce_e6) < 1e-4
        assert abs(ce_f4 - ce_f3) < 1e-4
        assert abs(ce_f4m0 - ce_e6) < 1e-4
        assert abs(ce_f4bc - ce_e6) < 3e-3
        for sw in ("token", "sqrt"):
            ce_ref = float(E6.loss_fn(net, tc, x, tk, scale_weight=sw))
            ce_new = float(loss_fn_fast(net, tc, x, tk, scale_weight=sw, bf16_res=False))
            print("weight=%s E6=%.6f fast4=%.6f" % (sw, ce_ref, ce_new))
            assert abs(ce_new - ce_ref) < 1e-4
    print("CPU_PARITY_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
