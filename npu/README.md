# NCM NPU port (Qualcomm Snapdragon Hexagon via AI Hub)

Measured inference-only port of the 28M NCM image model (`small512.pt`) + VQ
decoder to a **Samsung Galaxy S24** (Snapdragon 8 Gen 3, Hexagon NPU v75) using
Qualcomm AI Hub Workbench (`qnn_dlc`, `compute_unit=npu`, HTP fp16).

## Measured on-device times (real AI Hub profile jobs)

| piece | time (s) | time (ms) | parity vs fp32 reference |
|---|---:|---:|---|
| CLIP text (16 tokens) | 0.001262 | 1.262 | max\|Δ\| 0.085, cos 0.999991 |
| TextCond.kv | 0.000069 | 0.069 | max\|Δ\| 1.2e-3, cos 1.000000 |
| TX scale 1 (L=2) | 0.000856 | 0.856 | max\|Δ\| 0.063, cos 0.999979 |
| TX scale 2 (L=6) | 0.000866 | 0.866 | max\|Δ\| 0.086, cos 0.999952 |
| TX scale 4 (L=22) | 0.001100 | 1.100 | max\|Δ\| 0.087, cos 0.999982 |
| TX scale 8 (L=86) | 0.001008 | 1.008 | max\|Δ\| 0.117, cos 0.999921 |
| TX scale 16 (L=342) | 0.004887 | 4.887 | max\|Δ\| 0.133, cos 0.999867 |
| TX scale 32 (L=1366, chunked q=512) | 0.067068 | 67.068 | max\|Δ\| 0.161, cos 0.999894 |
| VQ decoder 512x512 | 0.115477 | 115.477 | PSNR 64.33 dB, cos 0.999994 |

Sum of ported pieces (excluding failed scale 64): **0.192593 s**. This is a sum of
separate graph calls, not a single end-to-end sample.

**Does not run on S24 NPU: scale 64** (L=5462, 4096 query tokens). Full-mask and
chunked variants compiled but inference failed with device memory limits /
post-compile runtime failure. Full end-to-end 512 generation is therefore not
claimed; the decoder demo image (`demo_npu_decoder_512.png`) is the NPU decoder run
on a real dataset code row (`demo_codes_sample.npy`). The 400M model was not
attempted (memory). See `docs/NPU-PORT.md` for full error text, job URLs, commands,
and limits.

## Quickstart

```bash
pip install qai-hub
qai-hub configure --api_token "$QAI_HUB_API_TOKEN"
python npu/download_weights.py
python npu/export_models.py --pieces dec,tc,scale1,scale2,scale4,scale8,scale16,clip
python npu/export_models.py --pieces scale32 --chunk-tags scale32 --q-block 512
python npu/run_batch.py scale2,scale4,scale8,scale16,scale32,textcond,clip
python npu/collect_results.py
```

Large artifacts (`weights/`, `models/`, compiled DLCs, logs, npz) are gitignored;
`results/` keeps the small AI Hub job JSONs and summaries from the real runs.
