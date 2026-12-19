"""Model loading for the NCM inference stack.

The released repository ships no loader (only `evaluate.py`); this mirrors what the
community checkpoints do: config -> tokenizer -> generator. It expects the repo root
(the directory holding `models/` and `tokenization/`) to be importable, which it adds
to `sys.path` automatically.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import torch
from omegaconf import OmegaConf

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def load_model(ckpt_dir: str, device: str = "cuda", sd_path: Optional[str] = None
               ) -> Tuple[object, object, torch.nn.Module, dict]:
    """Load (config, tokenizer, generator, state_dict) from a checkpoint directory.

    ``ckpt_dir`` must hold ``config.yaml`` plus the tokenizer/generator checkpoints
    named by ``config.checkpoints`` (as shipped in ``hazyresearch/ncm-checkpoints``).
    """
    from models.next_concept import NextConceptTransformer
    from tokenization.vqvae_tokenizer import VQVAETokenizer

    cfg = OmegaConf.load(os.path.join(ckpt_dir, "config.yaml"))
    cfg.tokenizer.vqvae.checkpoint_path = os.path.join(ckpt_dir, cfg.checkpoints.tokenizer)
    for key, name in (("vocab_file_path", "bpe_vocab"), ("merges_file_path", "bpe_merges")):
        if cfg.checkpoints.get(name):
            cfg.tokenizer.pre_tokenizer[key] = os.path.join(ckpt_dir, cfg.checkpoints[name])

    tok = VQVAETokenizer.from_config(cfg.tokenizer)
    tok.vqvae = tok.vqvae.to(device).eval().requires_grad_(False)
    net = NextConceptTransformer(vqvae_local=tok.vqvae, config=cfg.model).to(device)

    path = sd_path or os.path.join(ckpt_dir, cfg.checkpoints.generator)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return cfg, tok, net, sd
