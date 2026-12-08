# NCM — Parallel Coarse-to-Fine Generative Modeling

**Image, video and text generation with a few parallel passes instead of thousands of
sequential autoregressive/diffusion steps.** Open research; measured results; honest limits.

> Based on the NCM idea (Next-Concept Modeling, arXiv 2610.14162, HazyResearch/Stanford).
> This repository is the independent implementation and the image/video/text experiments.

## TL;DR

- **Image:** 1024px generation **217×** faster than the *same model* decoded token-by-token
  (2.487 s → 0.0115 s); **~78×** end-to-end with VQ decode; quality **CE 1.24 vs 1.96** (AR),
  fine-scale accuracy **85.4% vs 75.7%**.
- **512px scene conditioning:** **0.464 top-1** vs a **0.496** real-image ceiling
  (chance 0.143) after a dataset text↔code misalignment was found and fixed.
- **Video:** 3D-latent variant, ~1.7M frames/s (mechanism).
- **Text:** masked discrete-diffusion LM (124.8M, GPT-2-size), 2.26B FineWeb-Edu tokens;
  JSON 23% / tool-calling 2% after SFT; **1.62×** vs GPT-2 at batch 16, **20×** at batch 1.
- **AMD MI300X:** **1.85× vs RTX PRO 6000** (bf16); FP8 audited (GEMMs 1.47–1.78×, no FP8
  attention on gfx942, full-model FP8 slower); roofline **MFU 13.6%**, 750 W cap.

## Honest limits (published, not hidden)

- The **217×** is a *mechanism* comparison (parallel vs full AR), not production end-to-end.
- **4.49×/5.22×** are implementation gains (CUDA graphs + bf16, launch-bound), not architecture.
- **NCM chat is a toy** at this scale; a 4B Qwen beats it on quality/streaming/latency on a T4.
- **Free generation is soft**; VQ upscale is **worse than bicubic** (measured negative).
- **Text is not fluent** at ~12.5 tokens/param; scale is the open question.
- **5× training on MI300X is not reachable** without architecture change (D16); the measured
  implementation ceiling is 1.38× (1.85× vs RTX). See `docs/AMD-BENCH.md`.

## What is in this repo

```
exp/        image/text experiments (parallel prefix-LM, aligned dataset, xattn, eval)
_opt/       core model (TX), VQ, fast prefix-LM paths, optimizer utils
train/      text DLM trainer, DiLoCo (HF rendezvous), image trainer
docs/       measured reports: AMD bench, economics, datasets, DLM, TPU port, plan
knowledge/  dated knowledge docs (numbers, errors, commands)
```

## Quickstart

```bash
# 512px scene-conditioned training (cross-attention, aligned data from HF)
HF_TOKEN=... python -u exp/exp22_train_xattn_aligned.py \
  --steps 20000 --bs 8 --lr 1e-4 --warm ckpt/hirespar_512_landpure.pt

# end-to-end evaluation (top-1 over 7 scenes, 40 samples/class)
HF_TOKEN=... python -u exp/exp23_eval_xattn.py --ckpt <local.pt> --ngen 40

# text DLM
python train/train_dlm_v3.py ...

# DiLoCo (multi-worker, HF rendezvous, resumable)
python train/diloco.py <config> <tokenizer> <data> <out> <rank> <rounds> <local_steps> ...
```

Data/checkpoints: **https://huggingface.co/jyrrj** (`ncm-codes-land-pure`, `ncm-codes-land-text`).
AMD pod reproduction: `docs/AMD-USAGE.md` (cookies/`amd_session`, `amd_launch.py`, resume).

## Style

See **`docs/CODE-INDEX.md`** for a description of every working script (what it does, how to run,
status) — refreshed so the next session doesn't re-derive it.

Parallel prefix-LM over a VQ code hierarchy: each scale is generated in one forward
(1×1 → 2×2 → … → G×G), no causal mask over fine tokens, no second model. Conditioning is
cross-attention over 16 CLIP text tokens. Everything is checkpoint/resume friendly.

## License

Research code: MIT (see `LICENSE`); demo assets CC BY-NC 4.0. Data from permissive sources
(CC-BY/CC0/MIT/PD/CDLA). NCM concept credit: Kumbong et al., *Next-Concept Modeling*,
arXiv 2610.14162.

## Contact

Miguel Solano — independent researcher, Brazil.
GitHub: https://github.com/NCM-AI/ncm · Hugging Face: https://huggingface.co/jyrrj
