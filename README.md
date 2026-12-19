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
- **Qualcomm Snapdragon NPU (measured on Galaxy S24 via AI Hub):** CLIP text 1.262 ms,
  scales 1–32 0.86–67.1 ms, VQ decoder 115.5 ms (0.115477 s), PSNR 64.33 dB, all ops on NPU.
  Scale 64 does not fit S24 HTP memory (reported, not hidden); see `docs/NPU-PORT.md`.

## Honest limits (published, not hidden)

- The **217×** is a *mechanism* comparison (parallel vs full AR), not production end-to-end.
- **4.49×/5.22×** are implementation gains (CUDA graphs + bf16, launch-bound), not architecture.
- **NCM chat is a toy** at this scale; a 4B Qwen beats it on quality/streaming/latency on a T4.
- **Free generation is soft**; VQ upscale is **worse than bicubic** (measured negative).
- **Text is not fluent** at ~12.5 tokens/param; scale is the open question.
- **5× training on MI300X is not reachable** without architecture change (D16); the measured
  implementation ceiling is 1.38× (1.85× vs RTX). See `docs/AMD-BENCH.md`.
- **NPU port is partial:** scale 32 works only with chunked attention and scale 64 fails
  on S24 memory limits, so full 7-scale prompt→image generation was not completed on the
  NPU (decoder demo uses real dataset codes). The 400M model was not attempted. See
  `docs/NPU-PORT.md`.

## What is in this repo

```
train/      optimized universal trainer (ncm_universal/) + legacy archive (legacy/)
inference/  optimized inference: infer533.py + fast_xattn.py + infer_opt.py (400M/533M/1B);
            infer_small.py + kg_cpu_run.py (small512 CPU); legacy/ = old experiments
tpu/        TPU/JAX port (ncm_jax, parity, par_train_tpu, exp22_train_xattn_aligned_400m_xla)
dataset/    aligned dataset builders (exp21i/c/b/g, build_text_tokens/emb, code builders)
npu/        Qualcomm Snapdragon Hexagon port (ONNX export, AI Hub compile/profile, results)
docs/       reports (NPU port, TPU port, AMD bench, datasets, DLM, optimization), assets, knowledge
```

## Quickstart

```bash
# optimized universal trainer (see train/ncm_universal/README.md)
HF_TOKEN=... python -m train.ncm_universal.train train --model 1b \
  --data-dir cache --cache-tag general --short-frac 0.5 --text-drop 0.1 \
  --steps 384691 --resume-local ckpt.pt --save-dir ckpt --out xattn_1b_general.pt

# optimized 400M/533M/1B inference (see inference/README.md)
python inference/infer533.py verify

# old research/experiment scripts are archived in train/legacy/ and inference/legacy/
# (formerly top-level training/ and inference/opt_fast/; see docs/CODE-INDEX.md)

# text DLM / old eval / DiLoCo experiments
python train/legacy/train_dlm_v3.py ...
python train/legacy/diloco.py <config> <tokenizer> <data> <out> <rank> <rounds> <local_steps> ...

# Qualcomm Snapdragon NPU (AI Hub: compile + profile on real Galaxy S24)
pip install qai-hub && qai-hub configure --api_token "$QAI_HUB_API_TOKEN"
python npu/download_weights.py
python npu/export_models.py --pieces dec,tc,scale1,scale2,scale4,scale8,scale16,clip
python npu/export_models.py --pieces scale32 --chunk-tags scale32 --q-block 512
python npu/run_batch.py scale2,scale4,scale8,scale16,scale32,textcond,clip
```

Measurements, job URLs, parity numbers and failures: `docs/NPU-PORT.md` and `npu/README.md`.

Data/checkpoints: **https://huggingface.co/jyrrj** (`ncm-codes-land-pure`, `ncm-codes-land-text`).
AMD pod reproduction: `docs/AMD-USAGE.md` (cookies/`amd_session`, `train/legacy/cloud/amd_launch.py`, resume).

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
