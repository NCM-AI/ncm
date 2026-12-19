# CODE-INDEX — what works, what it does, how to run

> Curated for reuse. "Working" = used in the current pipeline. Deprecated = kept for history.
> All paths relative to the repo root. Secrets are never stored here.
>
> **Current layout (Dec 2026):**
> - **Optimized training:** `train/ncm_universal/` (canonical — use this;
>   `.py` entrypoint `python -m train.ncm_universal.train`). The old `training/`
>   directory was moved to `train/legacy/` (kept for history only).
> - **Optimized inference:** `inference/infer533.py` + `inference/fast_xattn.py` +
>   `inference/infer_opt.py` (400M/533M/1B cross-attention fast path);
>   `inference/infer_small.py` + `inference/kg_cpu_run.py` (small512 CPU path).
>   Old inference experiments/prototypes are in `inference/legacy/`.
> - The tables below use original archive names: `exp/foo.py` now lives in
>   `train/legacy/foo.py` (old training experiments) or `inference/legacy/exp*_sample.py`
>   (old samplers); `_opt/` maps to `train/legacy/opt_core/` (training) or
>   `inference/legacy/opt_fast/` (inference).

## Data pipeline (aligned text→image dataset)
| file | status | what it does | run |
|---|---|---|---|
| `exp/exp21b_build_aligned_full.py` | **working** | WebDataset/tar builder. Streams tars, filters (`ok_caption` scene regex + BAD + aspect), CLIP zero-shot, then in the **same pass** writes VQ codes (5461) + 7-class label + pooled caption + 16 CLIP tokens. Resumable (`<prefix>/manifest.json`), batched HF commits. | `python exp/exp21b_build_aligned_full.py --src pixparse/cc3m-wds --subdir "" --start 0 --end 296 --prefix aligned2m/cc3m_a --target 400000 --thr 0.60` |
| `exp/exp21g_build_aligned_parquet.py` | **working** | Parquet builder (FLUX-Reason). Reads `image`+`caption_composition`+`score_composition`; **max-quality** filter (score, res≥512, CLIP≥thr, regex, md5 dedup); resizes to 512; same aligned output. | `python exp/exp21g_build_aligned_parquet.py --src LucasFang/FLUX-Reason-6M --subdir Aesthetics-Part01 --start 0 --end 207 --prefix aligned2m/flux_a --thr 0.65 --minres 512` |
| `exp/exp21_build_aligned_full.py` | deprecated | v1 (1 commit/tar → HF rate limit, 134 retries). Use `21b`. | — |
| `exp/build_class_labels.py` | working | 7 scene labels from caption embeddings (argmax over 7 prompts). | `python exp/build_class_labels.py` |
| `exp/build_text_emb.py`, `exp/build_text_tokens.py` | deprecated | early caption builders (misaligned; superseded by 21b/21g). | — |

Output layout (HF `jyrrj/ncm-codes-land-text/<prefix>/`): `part_XXXXX_{codes,labels,text,tokens}.npy` + `manifest.json`.

## Training (text→image)
| file | status | what it does | run |
|---|---|---|---|
| `exp/exp22_train_xattn_aligned.py` | **working** | 207M cross-attention text→image trainer on aligned shards; warm from `landpure`; saves+uploads every N. | `... --steps 20000 --bs 8 --lr 1e-4 --warm ckpt/hirespar_512_landpure.pt` |
| `exp/exp22_train_xattn_aligned_400m.py` | **working** | Same with `--d/--nl/--nh/--tc_nl` (400M: 1280/20/16/20) + `--warm-mode {slice,exact,skip}`; ckpt stores dims. | `... --d 1280 --nl 20 --nh 16 --tc_nl 20 --bs 16` |
| `exp/exp22_diloco.py` | **working** | DiLoCo wrapper: rounds of `--local-steps`, HF averaging, `resume_k`, timeout→ABORT; `--selftest` (4 ranks, err<1e-6). | `... --yes --rank 0 --nranks 4 --rounds 8 --local-steps 2000 --bs 16 --d 1280 --nl 20 --tc_nl 20` |
| `train/diloco.py` | working (text) | Text-model DiLoCo (HF rendezvous, `r<round>_k<rank>.pt`). | see header |
| `train/train_dlm_v3.py` | working (text) | Masked discrete-diffusion text LM (GPT-2-size). | see header |

## Evaluation / benchmarks
| file | status | what it does |
|---|---|---|
| `exp/exp23_eval_xattn.py` | **working** | End-to-end top-1 over 7 scenes (40/class): generate → decode → CLIP; reads model size from the ckpt; uploads panel `samples/<ckpt>.png`. |
| `exp/bench_xattn_size.py` | working | CE / step/s / samples/s / peak VRAM for any size. |
| `exp/bench_xattn_fast.py`, `exp/bench_xattn_fp8.py` | working | bf16/FP8 throughput benches (FP8: GEMMs 1.4–1.8×, no FP8 attention on gfx942). |
| `exp/exp9_zshot.py`, `exp12_decoder_compare.py`, `exp13_code_probe.py`, `exp17_align_test.py` | working | diagnostics: top-1, decoder compare, code probe, **text↔code alignment test**. |

## Core model
| file | what it does |
|---|---|
| `_opt/infer_opt.py` | `TX` (prefix-LM transformer), `VQ`, `cfg_for(512)`. |
| `_opt/par_train_fast.py` | fast prefix-LM (`encode_prefix_lm`, `_sdpa`, `_ln`), `ParFast`. |
| `_opt/scale_par.py` | parallel per-scale generation (`ParGen`), fine-tune for next-scale. |
| `_opt/opt_utils.py` | fused AdamW/AMP utils. |

## AMD pod ops (ephemeral ~1 h)
| file | what it does |
|---|---|
| `cloud/amd_launch.py` | Create/retrieve an AMD pod from Netscape cookies (`amd_session`; leading dot required). Returns BASE/TOKEN. |
| `cloud/jupyter_exec.py` | Run Python on the pod over the Jupyter WebSocket (`JUPYTER_BASE`/`JUPYTER_TOKEN` or set `jupyter_exec.BASE/TOKEN`). |
| `cloud/_bootstrap_amd.py` | Restore `/workspace/ncm` + data cache + trainer on a fresh pod (~5 min). |
| `cloud/_diloco_launch.py` | 4-account DiLoCo launcher (refuses without 4 live cookies + `--yes-4-accounts`). |
| `cloud/_build2m_launch.py`, `cloud/_flux_launch.py` | Launch the aligned builders on the pods. |
| `cloud/_keepalive_build2m.py` | 4-pod keepalive: relaunch on 502, resume from the manifest, `HF_HUB_ENABLE_HF_TRANSFER=1`. |
| `cloud/_keepalive_diloco.py` | DiLoCo 4-rank keepalive. |
| `cloud/_mk_cache.py` | Warm the aligned-shard cache on a pod. |

## Ops rules (learned)
1. Pod dies ~1 h (502) → **everything resumable** (manifest + HF ckpt) + keepalive.
2. HF `create_commit` **per tar = rate limit** (134 retries). Commit in batches.
3. Never split code/text into separate passes → the 2026-12-07 **alignment bug**.
4. `net.ln` before the head for base/CLS; **not** for cross-attention.
5. Load models on CPU outside `@spaces.GPU` (ZeroGPU); FP8 has no attention kernel on gfx942.
6. Filter is mandatory (regex leaks → cats/ships); CLIP zero-shot ≥0.60 (≥0.65 for max quality).
