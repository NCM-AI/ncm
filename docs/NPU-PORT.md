# NCM on Qualcomm Snapdragon Hexagon NPU (`npu/`)

This is the real, measured port of the inference side of NCM's **28M / `small512`**
image model (`jyrrj/ncm-codes-land-pure: ckpt/small512.pt`, d=512, 6 layers, 8 heads,
6 cross-attn layers, 21.98M transformer + 6.58M text-conditioner parameters) plus the
3.10M-parameter perceptual VQ decoder (`vq/hiresvq_512_perc.pt`, ch=160, nres=2) to a
Qualcomm Snapdragon NPU through **Qualcomm AI Hub Workbench** (`qai-hub` 0.61.0).

Nothing below is estimated by us or copied from another platform: every time is read
from the `execution_summary.estimated_inference_time` field of an AI Hub profile job
running on a real **Samsung Galaxy S24** (Snapdragon 8 Gen 3, Hexagon NPU v75,
QAIRT 2.51.0.260929181845, `--target_runtime qnn_dlc --compute_unit npu
--qnn_options default_graph_htp_precision=FLOAT16`). All profiled operators report
`compute_unit = NPU`. Parity is against the PyTorch fp32 reference on the same input
(the HTP runs fp16, so small differences are expected).

## Measured on the Snapdragon NPU (real jobs)

| piece (exported ONNX) | input -> output | AI Hub est. on-device time | peak mem | parity vs fp32 reference |
|---|---|---:|---:|---|
| `clip_text` (CLIP ViT-B/32 text encoder, 16 tokens) | `input_ids[1,16]`, `attention_mask[1,16]` -> `[1,16,512]` | **1.262 ms = 0.001262 s** | 199.9 MB | max|Δ| 0.0852, cos 0.999991 |
| `textcond_kv` (`TextCond.kv`) | `tok[1,16,512]` -> `kv[1,16,512]` | **0.069 ms = 0.000069 s** | 132.9 MB | max|Δ| 1.21e-3, cos 1.000000 |
| `ncm_scale1` (scale 1, L=2, P=1) | `tok[1,16,512]`, `x[1,2,512]` -> logits `[1,2,256]` | **0.856 ms = 0.000856 s** | 162.9 MB | max|Δ| 0.0628, cos 0.999979 |
| `ncm_scale2` (scale 2, L=6, P=2) | `tok`, `x[1,6,512]` -> `[1,6,256]` | **0.866 ms = 0.000866 s** | 123.7 MB | max|Δ| 0.0861, cos 0.999952 |
| `ncm_scale4` (scale 4, L=22, P=6) | `tok`, `x[1,22,512]` -> `[1,22,256]` | **1.100 ms = 0.001100 s** | 189.6 MB | max|Δ| 0.0868, cos 0.999982 |
| `ncm_scale8` (scale 8, L=86, P=22) | `tok`, `x[1,86,512]` -> `[1,86,256]` | **1.008 ms = 0.001008 s** | 174.9 MB | max|Δ| 0.1171, cos 0.999921 |
| `ncm_scale16` (scale 16, L=342, P=86) | `tok`, `x[1,342,512]` -> `[1,342,256]` | **4.887 ms = 0.004887 s** | 158.8 MB | max|Δ| 0.1332, cos 0.999867 |
| `ncm_scale32_chunked` (scale 32, L=1366, P=342; query attention in 512-token blocks) | `tok`, `x[1,1366,512]` -> `[1,1366,256]` | **67.068 ms = 0.067068 s** | 172.1 MB | max|Δ| 0.1610, cos 0.999894 |
| `dec512` (VQ decoder Dec(160,2)) | `z[1,64,64,64]` -> image `[1,3,512,512]` | **115.477 ms = 0.115477 s** | 325.9 MB | max|Δ| 5.50e-3, cos 0.999994, **PSNR 64.33 dB** |
| `dec512` demo on real dataset code row 0 (last 4096 codes -> codebook -> z) | same | **115.551 ms = 0.115551 s** | 324.2 MB | same graph; output saved as `npu/demo_npu_decoder_512.png` |

Sum of the individually measured ported pieces (CLIP + TextCond + scales 1–32 +
decoder, excluding model load and excluding the failed scale 64):
**0.192593 s**. This is a sum of measured per-graph calls, not a single end-to-end
generation run (see limits below). Warm load per compiled graph on S24 was
~0.14–0.24 s (first load ~1–9 s).

Job pages (all real AI Hub runs):

| piece | compile job | inference/profile job |
|---|---|---|
| CLIP text | https://workbench.aihub.qualcomm.com/jobs/jgz14dozp/ | https://workbench.aihub.qualcomm.com/jobs/jp1rvzwk5/ |
| textcond_kv | https://workbench.aihub.qualcomm.com/jobs/jgkjom1np/ | https://workbench.aihub.qualcomm.com/jobs/jgkjomnvp/ |
| scale1 | https://workbench.aihub.qualcomm.com/jobs/jgz186xkp/ | https://workbench.aihub.qualcomm.com/jobs/j57qkm99p/ |
| scale2 | https://workbench.aihub.qualcomm.com/jobs/jpvjej3zp/ | https://workbench.aihub.qualcomm.com/jobs/jp1r704k5/ |
| scale4 | https://workbench.aihub.qualcomm.com/jobs/jgdj8w7eg/ | https://workbench.aihub.qualcomm.com/jobs/jgz18e4op/ |
| scale8 | https://workbench.aihub.qualcomm.com/jobs/jp8l6978g/ | https://workbench.aihub.qualcomm.com/jobs/jgjjom1xg/ |
| scale16 | https://workbench.aihub.qualcomm.com/jobs/jprzoqrk5/ | https://workbench.aihub.qualcomm.com/jobs/jp1r7lxk5/ |
| scale32 (chunked q=512) | https://workbench.aihub.qualcomm.com/jobs/jg96xn4vg/ | https://workbench.aihub.qualcomm.com/jobs/jp8l4y38g/ |
| dec512 | https://workbench.aihub.qualcomm.com/jobs/j5wj870jg/ | https://workbench.aihub.qualcomm.com/jobs/jpvjeyvjp/ |
| dec512 demo (dataset codes) | https://workbench.aihub.qualcomm.com/jobs/j5wj870jg/ | https://workbench.aihub.qualcomm.com/jobs/jp22vy44p/ |

Raw summaries, compile/inference IDs and profile JSONs are in `npu/results/`.

## What was ported and how

The production `TX` / `TextCond` / `Dec` definitions were copied into
`npu/ncm_models.py` (same weights/param names as `small512.pt` and
`hiresvq_512_perc.pt`). `npu/export_models.py` exports fixed-shape ONNX opset-17
graphs:

- **CLIP text encoder**: HF `openai/clip-vit-base-patch32` text transformer with
  fixed 16 tokens and `attention_mask` input. Tokenisation stays on the host.
- **TextCond.kv**: one linear projection + learned positional embedding.
- **One static graph per NCM scale** (`ScaleLinear` in `npu/export_models.py`):
  token+level+position embeddings are supplied by the host as `x`; the graph runs
  the 6-layer prefix-LM transformer with explicit fp32 matmul+softmax+matmul
  attention (SDPA is decomposed so QNN accepts it), `TextCond` cross-attention
  computed inside the graph, final LayerNorm and 256-way head. Prefix tokens
  (`t < P`) attend causally; query tokens (`t >= P`) attend to all `L` tokens,
  matching the training/reference block-causal mask. `scale32` needed the optional
  chunked export (`--chunk-tags scale32 --q-block 512`) because the full-mask
  version failed on-device memory (see below); chunked math is identical (verified
  max|Δ| 2.9e-6 against the full-mask fp32 scale on CPU).
- **VQ decoder**: `Dec(160, 2)` with GroupNorm8/GELU/Conv3x3/nearest-upsample, fixed
  `[1,64,64,64] -> [1,3,512,512]`.

The two ops that are **not** in the compiled graphs are the stochastic sampling
(`top-k` over 256 logits, `torch.multinomial`) and the nearest-neighbour token
upsampling/prefix stitching between scales — both are host-side integer/random
work; the heavy matrix/conv arithmetic runs on the NPU graphs. The host loop also
performs the codebook lookup (`nn.Embedding(256,64)`) that turns final 4096 codes
into the decoder input `z`; that lookup is a 1M-float gather, not a compute graph.

## What does NOT run on the NPU (honest limits)

1. **Scale 64 (`L = 5462`, `P = 1366`, 4096 query tokens) does not run on the S24 NPU.**
   - Full-mask `ncm_scale64.onnx` (818,565,136 bytes, 6 copies of the 5462×5462
     mask): QNN **compiled successfully** (job
     https://workbench.aihub.qualcomm.com/jobs/j5wj8jx3g/, ~101 s) but inference
     **failed**: `Failed to profile the model because memory usage exceeded device limits.`
     (job https://workbench.aihub.qualcomm.com/jobs/jgdj8jlkg/).
   - Chunked query attention `q_block=512` (147 MB ONNX): compiled
     (https://workbench.aihub.qualcomm.com/jobs/jpvjexrmp/) but inference failed:
     `Failed to fully run the model, failed after compiling.`
     (https://workbench.aihub.qualcomm.com/jobs/jprzoj995/).
   - Chunked `q_block=1024`: compiled
     (https://workbench.aihub.qualcomm.com/jobs/jp8l4y1xg/) but inference failed:
     `Failed to profile the model because memory usage exceeded device limits.`
     (https://workbench.aihub.qualcomm.com/jobs/j56kd4w0g/).
   - Reason: scale 64 has full bidirectional attention over 4096 fine tokens plus
     1366 prefix tokens; the attention score/activation workspace on S24's HTP
     exceeds the AI Hub device memory limit (and the chunked graph with 8 unrolled
     attention blocks also failed runtime execution). Other devices / lower-level
     KV-cached split execution were not tested. `failures.json` records these runs.
2. **Full 512×512 image generation was not completed end-to-end on the NPU.**
   Because scale 64 is the final 4096-code scale that feeds the decoder, its failure
   blocks a real 7-scale prompt→image sample on S24. The NPU decoder is demonstrated
   on a real dataset code row (`npu/demo_codes_sample.npy` -> `z` ->
   `npu/demo_npu_decoder_512.png`), and all smaller pieces are measured separately.
   We did not fabricate an end-to-end NPU-generated NCM image.
3. **The 400M/533M model (`hirespar_512_xattn_aligned_400m.pt` /
   `diloco/zo400m_s2/r005_avg.pt`, 2.13 GB, d=1280, nl=20, nh=16, 533M params) was
   not ported or run on the NPU.** The 28M model already hits S24 HTP memory limits
   at scale 32 (full mask) and scale 64; the 400M transformer would be ~24× larger,
   well beyond what these jobs demonstrate. No 400M NPU timing is claimed.
4. **Training is not possible on AI Hub**: only compile and inference jobs exist;
   this port is inference-only, as requested.
5. **CFG** was exported as batch=1. The reference default `scale=1.0` merge
   `u + 1.0*(c-u)` equals conditional logits `c`, so the conditional graphs are
   sufficient for that setting; CFG `scale != 1` would need a batch=2 re-export and
   was not measured.

## Reproducing the commands

```bash
pip install qai-hub
qai-hub configure --api_token "$QAI_HUB_API_TOKEN"   # never hardcode tokens

# 1) fetch small512 checkpoint + VQ decoder + codebook (uses HF_TOKEN env if set)
python npu/download_weights.py

# 2) export fixed-shape ONNX graphs (needs torch/onnx/huggingface_hub/transformers)
python npu/export_models.py --pieces dec,tc,scale1,scale2,scale4,scale8,scale16,clip
python npu/export_models.py --pieces scale32 --chunk-tags scale32 --q-block 512
python npu/export_models.py --pieces scale64 --chunk-tags scale64 --q-block 1024  # compiles, S24 run fails

# 3) compile + profile on a real Snapdragon device (Samsung Galaxy S24, QNN/HTP fp16)
python npu/aihub_job.py --model npu/models/dec512.onnx --name ncm_dec512_s24 \
  --device "Samsung Galaxy S24" --input z=npu/models/dec512_in.npy \
  --ref npu/models/dec512_out.npy --max-iters 20
python npu/run_batch.py scale2,scale4,scale8,scale16,scale32,textcond,clip

# 4) real dataset code -> decoder input -> NPU decode demo
python npu/build_demo_latent.py
python npu/aihub_job.py --model npu/models/dec512.onnx --name ncm_demo_dec_s24 \
  --device "Samsung Galaxy S24" --input z=npu/models/demo_dec_z.npy \
  --existing-compile-id <compile_job_id> --max-iters 10
python npu/save_demo_png.py

# 5) collect measured table
python npu/collect_results.py
```

`aihub_job.py` submits `submit_compile_job` with
`--target_runtime qnn_dlc --compute_unit npu --qnn_options
default_graph_htp_precision=FLOAT16`, downloads logs on failure, then submits a
profiled `submit_inference_job`, downloads the profile JSON and output tensors, and
checks parity against the saved fp32 reference `.npy`.

## Files

- `npu/ncm_models.py` — `TX`, `TextCond`, `Dec`, `load_small` (verbatim model math).
- `npu/reference.py` — fp32 PyTorch prefix-LM reference used for parity.
- `npu/export_models.py` — ONNX export of decoder, TextCond, CLIP text, per-scale
  transformers (with optional chunked query attention for large scales).
- `npu/aihub_job.py` — compile + profile + parity on AI Hub.
- `npu/run_batch.py`, `npu/collect_results.py`, `npu/download_weights.py`,
  `npu/build_demo_latent.py`, `npu/save_demo_png.py` — helpers.
- `npu/results/` — real AI Hub compile/inference JSONs, summaries, `failures.json`.
- `npu/demo_npu_decoder_512.png` — decoder output computed on the S24 NPU from
  real dataset codes (`npu/demo_codes_sample.npy`).
- Large generated files (`npu/weights/`, `npu/models/`, compiled DLCs, logs, npz)
  are gitignored and regenerated by the scripts above.

Published at **https://github.com/NCM-AI/ncm** (implementation commit:
[`4b47d2d`](https://github.com/NCM-AI/ncm/commit/4b47d2d2335061276a75dc2cb9a61b35bfa0cc8b)).
