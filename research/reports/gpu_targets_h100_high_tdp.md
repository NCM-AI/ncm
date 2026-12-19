# NCM 1B MFU target report (read-only investigation, 2026-12-19 ~07:47Z)

No paid GPU was launched and no existing repo file was modified. Evidence paths:
`logs/h100_bench_default.out`, `logs/h100_fast5.out`, `logs/acc7_profile_ma.txt`,
`logs/aisandbox_auto_diloco.out`, `logs/aisandbox_auto_diloco3.out`,
`docs/MFU-65-RESULTS-2026-12-19.md`, `train/ncm_universal/{README.md,RESULTS.md,profiles.py,fastpath.py,configs/*}`,
HF commits `jyrrj/ncm-codes-land-pure` (read via API).

## 1. Providers / availability (ai-sandbox live `/v1/pricing`, 07:46Z)

| provider | A100 | H100 | H200 | B200 | RTX6000 | other |
|---|---:|---:|---:|---:|---:|---|
| runpod | $2.09 | $2.89 | $3.79 | $8.99 | $0.50 | MI300 $2.39 |
| vast_ai | $0.548* | $2.281* | $3.632* | - | $0.570* | - |
| shadeform | $1.40 | $2.70 | - | - | $0.50 | null-gpu $0.12 |
| lambda_cloud | $1.99 | $4.89 | - | $7.99 | $0.69 | - |
| aws/gcp/azure | $3.67-32.77 | $88-98 | $80-151 | - | $0.70-3.20 | not useful |

*Vast prices fluctuate (A100 was $0.423 at 07:35Z, $0.548 at 07:46Z; likely interruptible/spot or small-SKU mix). ai-sandbox templates only default to A100 (`pytorch`), H100 (`deepseek-r1`), RTX6000 (`jupyter`); `custom-docker` allows explicit `--gpu` from the pricing catalog. **No L40S or RTX5090 or RTX4090 in ai-sandbox pricing/templates**; L40S only on Quadrillion ($3.59/h, $0 credit until 24/12 09:03Z), 4090/5090 on GridShare/Zillion (blocked below). H200 has the same 989.4 TF bf16 SXM compute as H100 (only 141GB HBM3e/4.8TB/s + bigger batch headroom), so it is not a higher-MFU chip. B200 is 2250 TF but $8-9/h and compatibility/compile risk eats the budget.
**H100 probe was SXM5-class** (`NVIDIA H100 80GB HBM3 ... 1980 MHz, 700.00 W`, `logs/ais_h100a.log`) — avoid a PCIe SKU (756 TF peak, driver name contains "PCIe").

## 2. A100 high-TDP scaling — most likely to hit 60% legacy / 56% fast3

Measured 300W PCIe (`logs/acc7_profile_ma.txt`, `docs/MFU-65-RESULTS-2026-12-19.md`):
- 1.202 s/step, 0.8317 step/s, 3.327 samp/s = **54.87% legacy / 52.13% fast3**.
- Breakdown/step: GEMM 599 ms + attention 436 ms + other/LN 147 ms + optim 18 ms. Raw GEMM 240.7 TF/s at 1155 MHz / 302.9 W (max 1410 MHz, 94% of clock-scaled peak).
- A100 targets: 60% legacy = 3.638 samp/s = 0.9095 step/s = **1.0995 s/step**; 56% fast3 = 3.574 samp/s = 0.8935 step/s = **1.1192 s/step**. Need only −7.2% to −8.5% step time.

Clock/TDP lift (86% of step is clock-scaling GEMM+attention):
- 400W (clock ~1280-1320 MHz, +11-14%): mix model **1.071-1.099 s/step = 60.0-61.6% legacy / 57.0-58.5% fast3**. Live production ratio agrees: acc3 0.81 step/s vs main 0.73 = 1.109x; applying to universal max-auto 0.832 gives ~0.923 step/s = **61.0% legacy / 57.9% fast3**.
- 500W (acc6 live 1380-1395 MHz, acc6 log 0.85 step/s = 3.4 samp/s = 55.8% legacy / 53.0% fast3 with old exp22 config): clock +16.4% vs main; applying to universal max-auto gives ~0.968 step/s = 3.87 samp/s = **63.9% legacy / 60.7% fast3**; full-scaling model 0.999-1.025 s/step = **64.4-66.0% legacy / 61.2-62.8% fast3**.
- Note: old exp22 production config is ~15% slower than universal max-auto at the same 300W clock (0.72-0.73 vs 0.832 step/s), so direct production MFU 55.8% understates universal potential at 500W. 65% legacy only barely possible at 500W if 1410 MHz is sustained; 65% fast3 (~0.915 s/step) is not reachable on A100.

**Preset/TDP detection:** not required for the MFU formula (A100 nominal 312 TF is same for 300/400/500W), but the universal trainer should record sustained clock/power/limit/throttle in the RESULT JSON (`profiles.detect_gpu` already queries nvidia-smi string but doesn't expose it in bench output), add H200/B200 to `PEAK_TF_TABLE` (currently missing; H200 would crash without `--peak-tf`), and default `compile=max-autotune-no-cudagraphs` on A100/H100 only (never Ada/RTX6000: measured 4.24s vs 1.99s). Warn when A100 power.limit <=300W (target impossible).

## 3. H100 bottleneck — 1455 MHz + attention device; FA3/clock path

Measured torch 2.8.0+cu128, bs4, compile default (`logs/h100_bench_default.out`, `logs/h100_fast5.out`):
- flash 0.543 s/step = 7.37 samp/s = 38.3% legacy / 36.4% fast3.
- `--sdpa-dispatch cudnn_large` (Q>=512) 0.480 s/step = 8.333 samp/s = **43.3% legacy / 41.2% fast3** (legacy effective 428.8 TF/s).
- Target: 60% legacy = 11.533 samp/s = **0.3468 s/step**; 56% fast3 = 11.332 samp/s = **0.3530 s/step**; need −26.5% to −27.7%.
- Exact per-step fast3 FLOPs bs4 (d1536/nl27/tc27): GEMM 146.20 TF (74.76%), attention 49.36 TF (25.24%), legacy 205.81 TF. Raw GEMM 714.4 TF/s (8192³ 1.54ms) → GEMM floor **0.2047 s**, already 59% of the 0.347 s target. Current decomposition at 0.480 s: GEMM ~0.225 s (~650 TF/s), attention ~0.185 s (~267 TF/s, only 37% of raw GEMM), overhead ~0.070 s.
- **Anomaly/headroom:** probe reports H100 SXM5 max 1980 MHz / 700W limit, yet raw GEMM ran at 1455 MHz / 337W = 98% of clock-scaled peak (714.4 = 0.98×989.4×1455/1980). This is either a provider ~350W cap/clock lock or transient telemetry. At 1455 MHz, to hit 0.353 s with realistic 50-60 ms overhead, attention must run 0.083-0.093 s = **530-595 TF/s (77-87% of raw GEMM)** — not achievable with current cuDNN (~267 TF/s) and unlikely for bf16 FA3 hd=96 (~350-450 TF/s). Best 1455 MHz estimate with FA3 (~400-450 TF attention) + ~50 ms overhead: **0.36-0.38 s = 55-57% legacy / 52-54% fast3** (borderline fast3, short of 60 legacy).
- If the 700W/1980MHz headroom is real and unlockable: at 1700 MHz (+17%) GEMM 0.193 s; cuDNN attention 0.158 s + 50ms = 0.40 s (~52% legacy) — needs FA3; with FA3 0.094 s → **0.337 s = 61.6% legacy / 58.5% fast3**. At 1980 MHz (+36%): GEMM 0.150 s + cuDNN 0.136 s + 50 ms = **0.336 s (~61% legacy / 58% fast3) even without FA3**; with FA3 ~0.28 s (~74% legacy / 70% fast3). Therefore **H100 SXM at sustained ~1800-1980MHz/700W + FA3/cuDNN9 is the only H100 path to comfortably beat 60/56**; at the observed 1455 MHz it is physically borderline-to-impossible.

**FA3 compatibility (verified from official Dao-AILab/flash-attention `main` README/hopper sources):**
- FA3 is a Hopper beta (`hopper/`), supports FP16/BF16 forward+backward (FP8 forward only, not needed), H100/H800, CUDA>=12.3, **CUDA 12.8 explicitly recommended**, install `cd hopper && python setup.py install` (also auto-downloads a matching prebuilt wheel from GitHub releases `BASE_WHEEL_URL`, else source-build with ninja/nvcc; PyTorch>=2.2; works with torch 2.8+cu128 and Python 3.11 or 3.12; build against the same torch/CXX11 ABI).
- **hd=96 is explicitly supported/compiled**: `hopper/flash_attn_interface.py::round_up_headdim` and `test_flash_attn.py::COMPILED_HDIMS` include 64/96/128/192/256 (env `FLASH_ATTENTION_DISABLE_HDIM96`; disable other hdims to shorten build). Upstream `flash-attn-3` PyPI package is an empty yanked 0.0.0 placeholder — install from git `hopper/` (or now also `flash-attn-4` CuTeDSL Lopper/Blackwell option in README).
- Integration caveat: fastpath q/k/v are BSHD-views from packed `(B,L,3d).chunk(3).view(B,L,H,D).transpose(1,2)`, often non-contiguous slices; FA3 wants contiguous BSHD (`.contiguous()` copies cost to include in bench). Add a per-shape dispatch for s64 (Q=4096,KV=5462 contiguous), s32 (1024x1366), prefix causal (1366x1366), xattn (6826x16) and keep cuDNN/flash fallback.
- Also cheap to test: newer torch 2.14.1+cu130/cuDNN on H100 with `--sdpa-dispatch cudnn_large` (H100 test used torch 2.8/cuDNN from 2.8; newer cuDNN FMHA may already gain 5-15%).

## 4. Production state (checked at 07:37-07:46Z via ai-sandbox API + HF)

- **All 6 production sandboxes (main + acc2-6) and acc7 bench boxes are now `terminated`** (SSH connection refused on all; API list_instances shows terminated). HF commits show R6 progressed to r007 partial uploads at 07:33:55-07:36:37Z; latest complete average is `diloco/1b_r6_0407/r006_avg.pt` (07:13:16Z) and `ckpt/xattn_1b_general.pt` updated 07:14:44Z (end round 6, ~step 61000). r007 has k1,k4,k5 only (no k0,k2,k3, no r007_avg); no step-85000 checkpoint. Logs froze at 06:00:43Z step49000 because the local writer stopped, not training.
- **Stale monitor risk:** `cloud/aisandbox_auto_diloco3.py` was started 07:36:43Z (pythonw PID 12672) and is spinning waiting for `SAVED xattn_1b_general.pt 85000` on terminated sandboxes (now a 6h timeout). Stop it or repoint it; `logs/aisandbox_diloco_phase.json` still says phase 1.
- Remaining free quota (25 − `total_free_quota_consumed_usd`; note API `quota.remaining_standard_usd` misleadingly still reports $25/consumed $0):
  - acc2 spent $10.33 → **$14.67** (≈7.0h A100@2.09 / 5.1h H100@2.89 / 6.4h vast H100@2.28)
  - acc3 spent $10.82 → **$14.18**
  - acc4 spent $11.77 → **$13.23**
  - acc5 query timed out; launched 03:43, terminated ~07:36 (~3.9h) → est spent ~$8.1-8.5 → **~$16.5-16.9**
  - acc6 spent $8.50 → **$16.50**
  - acc7 spent $6.45 → **$18.55** (confirmed)
  - main: token expired (`ai-sandbox login` needed); was $10.84 spent at 03:01Z + ~4.6h more ≈ **~$4.6 left** if re-login works.
- Quotas are not consumed per phase and can be reused for new sandboxes, but each launch reserves projected cost (hours × worst rate must fit remaining balance, e.g. acc7 $18.55 allows hours ~3 at H100 $4.39 worst or 2h safe). Original 11h TTLs would have expired 13:40-14:43Z; actual termination was ~07:36Z (cause not in local logs — all 6 stopped at once). No credit was lost; balances preserved. There is no evidence accounts/quota disappear, but main's OAuth token has expired; keep tokens refreshed/backed up.

## 5. Cost-bounded test plan (acc7 <= $18.55; expected total <= $10)

Priority 1 — **A100 SXM 400/500W via vast_ai** (highest probability, cheapest; ~$0.55/h, 1 attempt ~$0.3-0.8):
```powershell
$env:AI_SANDBOX_CONFIG_DIR="C:\Users\Administrator\Downloads\openclaude\ncm\cloud\_aisandbox_accounts\acc7"
ai-sandbox launch --template pytorch --provider vast_ai --gpu A100 --disk-gb 60 --hours 2
# then SSH in; gate SKU before spending time:
# nvidia-smi --query-gpu=name,memory.total,power.limit,power.max_limit,clocks.max.sm --format=csv,noheader
```
Require `A100-SXM4-80GB`/80GB and power.limit or max_power_limit >=400W; if 300W PCIe or 40GB terminate immediately and retry once (or shadeform A100 $1.40/h / runpod $2.09/h). Setup+bench:
```bash
mkdir -p /workspace/work && tar -xzf /workspace/bundle.tar.gz -C /workspace/work && cd /workspace/work
python3 -m venv /workspace/venv && /workspace/venv/bin/pip install -q torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130 numpy huggingface_hub==0.26.5 requests
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR=/workspace/work/inductor_cache
(while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,power.limit --format=csv,noheader >> gpu.csv; sleep 1; done) &
/workspace/venv/bin/python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 30 \
  --compile max-autotune-no-cudagraphs --optim adamw_fused --bs 4 --accum 1 --grad-ckpt 0 \
  --contig 0 --sdpa flash --peak-tf 312
```
Expected: 400W 1.07-1.10s/step (60-62% legacy / 57-59% fast3), 500W 1.00-1.03s/step (64-66% / 61-63%). Success gate: <=1.0995s legacy 60%, <=1.119s fast3 56%. Budget $3-5 for 2-3 SKU attempts; terminate with `ai-sandbox terminate <sid>`. `logs/universal_pkg.tar.gz` is the bundle.

Priority 2 — **H100 SXM power/clock diagnostic + FA3** (runpod $2.89/h or vast $2.28/h; 1-1.5h ≈ $3-4.5):
```powershell
$env:AI_SANDBOX_CONFIG_DIR=...\acc7
ai-sandbox launch --template deepseek-r1 --provider runpod --gpu H100 --disk-gb 60 --hours 2
```
Kill vLLM server, then diagnose clock/power (5 min) with sustained 20-30s 8192³ GEMM and `nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active --format=csv -l 1`; try `nvidia-smi -q -d POWER,CLOCK,PERFORMANCE`, `nvidia-smi -pl 700`, `nvidia-smi -lgc 1980,1980`. Then run baseline:
```bash
python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 20 --compile default \
  --optim adamw_fused --bs 4 --accum 1 --grad-ckpt 0 --contig 0 --sdpa flash --sdpa-dispatch cudnn_large --peak-tf 989.4
```
Then build/test FA3 (CUDA 12.8 nvcc; python 3.11/3.12 both supported) with HDIM96 only:
```bash
git clone --depth 1 https://github.com/Dao-AILab/flash-attention /workspace/fa && cd /workspace/fa/hopper
FLASH_ATTENTION_DISABLE_HDIM64=TRUE FLASH_ATTENTION_DISABLE_HDIM128=TRUE \
FLASH_ATTENTION_DISABLE_HDIM192=TRUE FLASH_ATTENTION_DISABLE_HDIM256=TRUE \
MAX_JOBS=8 python setup.py install   # prebuilt wheel auto-downloaded if torch2.8/cu128/ABI matches; else source build
# benchmark exact hd=96 shapes (s64 4x16x4096x5462, s32 1024x1366, prefix causal 1366, xattn 6826x16) vs cudnn/flash; existing new script cloud/_bench_attn_next.py can be used read-only
```
If clock unlock works (>=1700 MHz) and FA3 helps attention, target 0.33-0.35s is reachable (62% legacy / 59% fast3 at 1700MHz; comfortably at 1980MHz). At fixed 1455MHz expect only ~0.36-0.40s (52-57% legacy / 49-54% fast3) — do not burn >2h if clock is locked. Also test torch 2.14.1+cu130 with cudnn_large (cheap 10min). Budget $3-5.

Priority 3 — **RTX4090** (blocked access): old Zillion 4090 24GB bench bs2x2 gc1 adamw8bit fast3 bf16_res contig1 compile default was **1.874 samp/s = 58.4% legacy / 55.5% fast3** (24GB; `docs/PLAN-ZILLION.md`), only 2.6% legacy / 0.9% fast3 short. Universal fast4 + fused/max-auto/partial checkpoint could cross 60/56 likely; 30-60min at $0.50/h = $0.25-0.50. Need new Zillion portal token (current 401; avoid retry loops/IP lock) or GridShare top-up >= ₹48 (balance ₹24.99). Command when access exists: `python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 20 --bs 2 --accum 2 --grad-ckpt 1 --optim adamw8bit --compile default --sdpa flash --peak-tf 165.2` (then try `--grad-ckpt 18` partial + fused if memory allows; never max-auto blind on Ada).

Reject/deprioritize: L40S (48GB doesn't fit 1B bs4; 864GB/s, not in ai-sandbox), T4 (no bf16 tensor cores), H200 (same compute as H100, only worth if bs8 gives >5% and H100 power is capped), B200 (1h costs $8-9, compatibility risk, wait unless other options fail), H100 PCIe (756 TF peak), 300W A100 PCIe (already measured 54.9/52.1, cannot reach 60/56).
