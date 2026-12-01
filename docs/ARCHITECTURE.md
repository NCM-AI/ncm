# Architecture

## 1. Multiscale VQ tokenizer

An image is encoded to a `G×G` grid of discrete codes (`G = size / down`, `K = 256` codes,
`D = 64`). A hierarchy of scales is derived by average-pooling the grid:

```
scales = [1, 2, 4, 8, 16, 32, 64]          # 7 levels
LSUM   = Σ s²  = 1 + 4 + 16 + 64 + 256 + 1024 + 4096 = 5461   (down=8, 512px)
```

* **Encoder**: strided convs (down to `G×G`), frozen after tokenizer training.
* **Decoder**: two options — a light decoder, and a **strong residual decoder**
  (`ch=160`, nearest-upsample + ResBlocks, trained with `L1 + high-frequency loss`), which is
  what gives sharp reconstructions.

Codes for a dataset are stored as `uint8` (`LSUM` bytes/image) — e.g. 100k images ≈ **546 MB**,
vs. ~78 GB for the raw 512 px images.

## 2. Parallel prefix-LM (the NCM generator)

A transformer over the concatenated multiscale codes. The **mask** is the key:

* **prefix** (all coarser levels) — **causal**;
* **queries** (current level, spatially upsampled from the previous level) — attend to the
  **whole prefix and all queries** (no causal mask inside the query block).

At inference, one forward pass predicts **every code of the current level** simultaneously.
Pseudocode:

```python
codes = [None] * len(scales)
codes[0] = sample(head(enc(cls)))                      # level 0 (1 code)
for k in range(1, len(scales)):
    prefix = cat(codes[:k])                            # coarser levels (given)
    up     = nearest_upsample(codes[k-1], scale=scales[k])
    logits = head(enc(cat(cls, prefix, up), prefix_len))# one pass, queries = all of level k
    codes[k] = sample(logits)                          # ALL codes of level k at once
```

Train with cross-entropy over the query block (teacher forcing). Optionally predict only the
finest level (`SR` mode) to specialize for upscaling.

## 3. Why it is fast

| | sequential AR | NCM (parallel) |
|---|---|---|
| forward passes | `LSUM` (e.g. 5461) | `#scales` (7) |
| bottleneck | launch / memory (tiny work per step) | compute (full GPU per pass) |
| cost scaling with resolution | ~linear in `LSUM` | ~#levels |

## 4. Training cost

Per token, cost is `6·N` — **the same as AR**. The architecture changes **inference** cost, not
training FLOPs per token. A coarser latent (e.g. down=16 → `LSUM=1365`) reduces training tokens
~4×; it requires a strong decoder to stay sharp.