"""Wire the optimized pieces into a loaded model, in place.

These are instance-level patches so the released model code stays untouched; the only
change we make to `models/` is the KV-cache correctness fix (padding bias) and the
preallocated K/V buffers, both documented in `docs/PROGRESSO.md`.
"""

from __future__ import annotations

import torch

from .sampling import sample_codes


def enable_fast_sampling(net) -> None:
    """Replace ``net._sample_level_raw`` with the sort-free sampler.

    ``_sample_level`` (which handles CFG) calls ``self._sample_level_raw(...)``, so this
    is enough to route all sampling through ``sample_codes`` without touching the model.
    """
    net._sample_level_raw = lambda logits, temperature, top_k, top_p: sample_codes(
        logits, temperature=temperature, top_k=top_k, top_p=top_p
    )


def compile_generate(net, dynamic: bool = True, mode: str = "reduce-overhead"):
    """Compile ``net.generate`` (kernel fusion + CUDA graphs).

    Returns the compiled callable. The first call triggers compilation, which took
    ~209 s on a T4; afterwards calls are ~1.5x faster (see docs/PROGRESSO.md).
    ``mode="reduce-overhead"`` enables Inductor's CUDA graphs.
    """
    return torch.compile(net.generate, dynamic=dynamic, mode=mode)