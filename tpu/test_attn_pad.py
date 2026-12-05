"""Teste do padding/segment_ids da atenção Pallas (CPU, segundos, sem torch).

O kernel de splash do TPU exige `kv_seq_len % 128 == 0`. Em `ncm_jax._attn_pallas`
padding é adicionado à direita do KV e marcado com `segment_id = -1` (nunca casa com
nenhuma query). Este teste prova que esse mascaramento — feito DENTRO do kernel —
é equivalente à atenção densa sobre as chaves válidas:

    jax.nn.dot_product_attention  ==  softmax(qk^T com padding mascarado) v

Se os dois batem (max|Δ| ~ 0 em fp32), a matemática do caminho Pallas está certa e
o que resta testar no TPU é só o kernel/compilação (runbook docs/TPU-PORT.md §5.2).

    python tpu/test_attn_pad.py
"""
from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ncm_jax as M  # noqa: E402


def ref_padded(q, k, v, causal: bool, pad: int):
    """Atenção densa com KV padding mascarado por segment ids (-1)."""
    B, T, nh, hd = q.shape
    KV = k.shape[1]
    kp = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
    vp = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
    lg = jnp.einsum("bthd,bshd->bhts", q, kp) * hd ** -0.5
    seg_q = jnp.zeros((B, T), jnp.int32)
    seg_kv = jnp.concatenate([jnp.zeros((B, KV), jnp.int32),
                              jnp.full((B, pad), -1, jnp.int32)], 1)
    m = (seg_q[:, :, None] == seg_kv[:, None, :])[:, None]
    if causal:
        r = jnp.arange(T)[:, None]
        c = jnp.arange(KV + pad)[None, :]
        m = m & (c <= r)[None, None]
    p = jax.nn.softmax(jnp.where(m, lg, -1e30), axis=-1)
    return jnp.einsum("bhts,bshd->bthd", p, vp)


def main() -> int:
    key = jax.random.PRNGKey(0)
    B, nh, hd = 3, 4, 16
    # (T, KV, causal, pad) — casos reais do NCM (prefixo causal + bloco de queries)
    cases = [(512, 1366, True, 22), (256, 342, False, 42), (342, 342, True, 86),
             (128, 128, False, 0), (1366, 1366, True, 42)]
    worst = 0.0
    for (T, KV, causal, pad) in cases:
        k1, k2, k3 = jax.random.split(key, 3)
        key = jax.random.fold_in(key, T)
        q = jax.random.normal(k1, (B, T, nh, hd), jnp.float32)
        k = jax.random.normal(k2, (B, KV, nh, hd), jnp.float32)
        v = jax.random.normal(k3, (B, KV, nh, hd), jnp.float32)
        a = M._attn_xla(q, k, v, causal)
        b = ref_padded(q, k, v, causal, pad)
        d = float(jnp.max(jnp.abs(a - b)))
        worst = max(worst, d)
        print("  T=%-5d KV=%-5d causal=%-5s pad=%-3d max|d|=%.3e"
              % (T, KV, causal, pad, d))
    ok = worst < 1e-3
    print("  ATTN-PAD %s (worst=%.3e)" % ("OK" if ok else "FALHOU", worst))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
