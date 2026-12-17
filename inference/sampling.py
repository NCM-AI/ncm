"""Fast, drop-in replacement for ``NextConceptTransformer._sample_level_raw``.

The released sampler always runs a full ``torch.sort`` over the vocabulary, even when
no filtering is requested. This version keeps the exact same algorithm (and therefore
the same samples for the same RNG state) but:

- skips the sort entirely when ``top_k <= 0 and top_p >= 1``;
- guards the top-k cutoff with ``min(top_k, vocab)`` so a too-large ``top_k`` cannot
  raise before the mask is even needed.

The authors state their internal code "removes wasted time that goes to sorting for
top-k/top-p"; this is the minimal version of that idea that provably cannot change the
output. See ``tests/test_sampling_equivalence.py``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def sample_codes(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0,
                 top_p: float = 1.0, generator: torch.Generator | None = None
                 ) -> torch.Tensor:
    """Sample one code per position. ``logits`` is (..., vocab)."""
    if temperature == 0:
        return logits.argmax(dim=-1)

    out_shape = logits.shape[:-1]
    vocab = logits.shape[-1]
    flat = logits.reshape(-1, vocab) / temperature

    # Fast path: nothing to filter, so sample straight from the full softmax.
    if top_k <= 0 and top_p >= 1.0:
        return torch.multinomial(F.softmax(flat, dim=-1), 1, generator=generator).view(out_shape)

    if top_k > 0:
        kth = torch.topk(flat, min(top_k, vocab), dim=-1).values[:, -1, None]
        flat = flat.masked_fill(flat < kth, -torch.inf)

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(flat, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = (torch.cumsum(probs, dim=-1) - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        flat = torch.zeros_like(flat).scatter_(-1, sorted_idx, sorted_logits)

    return torch.multinomial(F.softmax(flat, dim=-1), 1, generator=generator).view(out_shape)
