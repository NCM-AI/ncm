"""NCM UNIFIED parallel trainer (self-contained package).

Parallel prefix-LM NCM (7 scales), bf16 training, fast3/fast4 all-token packing,
auto GPU presets/profiles, MFU (legacy production-FLOPs + actual fast3-FLOPs),
SDPA backend probe, cache/synthetic data, checkpoints, optional HF DiLoCo sync.

Entry points:
  python -m train.ncm_universal.train --help
  python -m train.ncm_universal.train train --synthetic 1 --steps 50
"""
__version__ = "1.0"
