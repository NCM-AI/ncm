"""MFU accounting (legacy production FLOPs + actual fast3/fast4 FLOPs) and JSONL metrics."""
import json
import os
import time

from .fastpath import flops_fast, flops_legacy


def mfu_pair(d, nl, nh, tc_nl, samp_per_s, peak_tf):
    fl = flops_legacy(d, nl, tc_nl, nh)
    ff = flops_fast(d, nl, tc_nl, nh)
    legacy = fl * samp_per_s / peak_tf * 100.0
    fast = ff * samp_per_s / peak_tf * 100.0
    return dict(mfu_legacy=legacy, mfu_fast=fast, flops_legacy_tflop=fl, flops_fast_tflop=ff)


class JsonlLogger:
    def __init__(self, path=None):
        self.path = path
        self.f = open(path, "a", encoding="utf-8") if path else None

    def write(self, obj):
        if self.f:
            self.f.write(json.dumps(obj, default=str) + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()
            self.f = None
