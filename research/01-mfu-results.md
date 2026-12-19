# 01 — MFU real por GPU: medições e otimizações

## Tabela consolidada (synthetic benchmark salvo indicado)

| GPU | Pico nominal bf16 | Config | step/s | samp/s | Legacy MFU | Fast3 MFU | Evidência |
|---|---:|---|---:|---:|---:|---:|---|
| **RTX 6000 Ada 48GB 300W** | 181,8 TF | `bs2 accum2 gc0 fused-clip split triton-gemm` (30 steps cache) | **0,6216** | **2,4863** | **70,37%** | **66,86%** | `logs/rtxopt_modetest.out` |
| RTX 6000 Ada | 181,8 | `triton-gemm` env (30 steps) | 0,6209 | 2,4836 | 70,29% | 66,79% | `logs/rtxopt_gemm_triton_r2.out` |
| RTX 6000 Ada | 181,8 | `triton-gemm` env (20 steps) | 0,6189 | 2,4757 | 70,07% | 66,58% | `logs/rtxopt_gemm_triton.out` |
| RTX 6000 Ada | 181,8 | default compile + fused clip/split | 0,5016 | 2,0065 | 56,79% | 53,96% | `logs/rtxrp_bench.out` |
| RTX 6000 Ada | 181,8 | default compile sem fused clip | 0,4891 | 1,9566 | 55,37% | 52,62% | `logs/rtxrp_bench.out` |
| **A100 SXM4 80GB 400W** | 312 TF | `bs5 accum1 gc0 fused-clip max-autotune-no-cudagraphs` (30 steps) | 0,7350 | 3,6752 | **60,61%** | **57,59%** | `logs/acc4_bs5_clipfused.out` |
| A100 SXM4 400W | 312 TF | bs5 max-auto baseline cached rerun 1 | 0,7345 | 3,6724 | 60,56% | 57,55% | `logs/acc4_bs5_rerun.out` |
| A100 SXM4 400W | 312 TF | bs5 max-auto baseline cached rerun 2 | 0,7328 | 3,6642 | 60,43% | 57,42% | `logs/acc4_bs5_rerun.out` |
| A100 SXM4 400W | 312 TF | bs4 max-auto (profile cache) | 0,8998 | 3,5921 | 59,24–59,36% | 56,29–56,40% | `logs/acc4_400w_ma.out`, `logs/acc4_400w_ma_profile.out` |
| A100 SXM4 400W | 312 TF | bs4 default compile | 0,8806 | 3,5225 | 58,09% | 55,20% | `logs/acc4_400w_bench.out` |
| A100 PCIe 80GB 300W | 312 TF | bs4 accum1 gc0 fused default compile | 0,813 | 3,25 | 53,6% | 50,9% | `logs/universal_a100_bench2.out` |
| A100 PCIe 80GB 300W | 312 TF | bs4 max-autotune-no-cudagraphs | 0,831–0,833 | 3,33 | 54,9–55,1% | 52,1–52,4% | `logs/universal_a100_bench*.out`, `logs/acc4_400w_ma.out` (proxy) |
| A100 PCIe 300W | 312 TF | `--compile triton-gemm` (teste controle) | 0,8103 | 3,2413 | 53,45% | 50,79% | `logs/a100tg_bench.out` |
| H100 80GB HBM3 (torch2.8) | 989,4 TF | bs4 accum1 gc0 fused flash | 1,843 | 7,37 | 38,3% | 36,4% | `logs/h100_bench_default.out` |
| H100 80GB HBM3 | 989,4 | + `--sdpa-dispatch cudnn_large` | 2,083 | 8,33 | 43,3% | 41,2% | `logs/h100_fast5.out` |
| RTX A6000 48GB (Ampere, 200W cap) | 309,7 TF (spec nominal; ver nota) | bs2 accum2 gc0 fused-clip split default | 0,3491 | 1,3966 | 23,2% | 22,05% | `logs/a6000_bench.out` |
| RTX 6000 Ada 300W (referência antiga) | 181,8 | bs2 accum2 gc0 fused default (pré split/clip) | 0,503–0,505 | 2,01–2,02 | 56,9–57,2% | 54,1–54,3% | `logs/rtx6000_bench_default.out`, `logs/rtx_sdpa_profile.out` |

Todas as medições usam `peak_tf` nominal (denso) do repo; `flops_legacy=51.4521`, `flops_fast=48.8914`.
Observação: o pico do RTX A6000 (309,7 TF) é nominal de spec; o raw GEMM medido nele foi só 68 TF/s a 200W, muito limitado — de qualquer forma fica longe de 60/56.

## O que funcionou (em ordem de impacto)

1. **`--compile triton-gemm` — salto de 56,8% → 70,4% na RTX 6000 Ada**
   - Config: `torch._inductor.config.max_autotune_gemm=True`, `max_autotune_gemm_backends="TRITON"`, **`max_autotune=False`**, `torch.compile(fn, mode="default", dynamic=False)`.
   - Ativa templates Triton com epílogo fundido:
     - `triton_tem_fused__to_copy_addmm_gelu_t_view_*` (linear1+GELU fwd)
     - `triton_tem_fused_gelu_gelu_backward_mm_view_*` (GELU bw + FFN dgrad)
     - LN/addmm, QKV/slice/cat/transpose fundidos nos GEMMs.
   - **Por que não usar `max-autotune-no-cudagraphs`**: ele ativa `max_autotune=True` + `coordinate_descent_tuning=True`; na Ada isso regrediu para 4,24 s/step. `max_autotune_gemm` isolado é o caminho correto.
   - Impacto: RTX 6000 Ada default 1,9936s → **1,6088s**; A100 300W o `triton-gemm` foi pior que max-autotune (A100 fica com max-autotune-no-cudagraphs).
   - Profiles: `logs/rtxopt_gemm_triton_r2.out`.

2. **Fast4 exact fastpath** (`train/ncm_universal/fastpath.py`; original `opt/ncm_fastpath4.py`)
   - Prefixo (CLS + escalas 1..32 = 1366 tokens) causal processado **1×**; queries escalas 2..64 empacotadas juntas.
   - Ordem **descendente**: scale64 logo após o prefixo → K/V de s64 é slice contíguo, sem `torch.cat` de 5462 linhas.
   - `xa.norm` em bf16 nativo (`F.layer_norm` sob autocast disabled), evita promoção fp32 e ~4,5 GB de ativações.
   - Sem `.contiguous()` redundantes (`contig=0`) — `contig=1` era mais lento; views estridas do QKV (`last dim stride 1`, row stride 4608 elementos = 16B alinhado) são aceitas por flash.
   - `bf16_res=1`; `--grad-ckpt K` parcial opcional (K=1 = todas as camadas).
   - Paridade CPU vs `exp6_text_xattn.loss_fn`: ΔCE ~5e-7 fp32; bf16 residual Δ~1,2e-3; equal/token/sqrt ok (`tests/test_cpu_parity.py`).

3. **Fused clip + AdamW Triton** (`train/ncm_universal/fused_clip_adamw.py`)
   - Computa `total_norm` idêntico via `_foreach_norm` + `vector_norm(stack)`, `clip_coef = clamp(max_norm/(norm+1e-6), max=1.0)` em tensor fp32 CUDA; aplica `g*clip_coef` nos registradores do kernel AdamW (sem `_foreach_mul_`, economiza 8,24 GB/step de tráfego).
   - Mesma matemática AdamW fused (wd 0,01 decoupled, betas 0,9/0,95, eps 1e-8, bias correction, states fp32, `tl.fma`).
   - Paridade GPU (4 steps): `max|dp|=7,45e-9`, `max|dm|=0`, `max|dv|=0`, `max|dnorm|=0` (`PARITY_OK`).
   - Microbench 1,03B/496 tensores: baseline clip+AdamW 24,81 ms (clip 7,64 = norm 2,48 + mul 5,08; AdamW 17,36) → fused 19,62 ms (save 5,20 ms; block1024/warps4).
   - Full step A100 400W bs5: 1,36455 → **1,36047 s** (loss0 idêntico `5.731551647`).
   - Na RTX 6000 Ada default compile, fused clip vs sem fused clip: 1,99356 vs 2,04438 s (~50 ms, `loss0` idêntico `5.6171665`).

4. **Split/cat autograd no fastpath**
   - Substitui ~31 `slice_backward` full-size/layer (zeros+slice_scatter de q/k/v com prefixos sobrepostos) por `torch.split` + `torch.cat` backends (SplitWithSizes/CatBackward).
   - Paridade CPU exata: loss delta 0,0; max grad diff 1,86e-9; GPU eager bs5 validado (1,4817 s/step).
   - Integrado no fastpath default.

5. **Fused AdamW vs bitsandbytes AdamW8bit** em ≥44 GB: fused ~44 ms/step mais rápido na A100; AdamW8bit fica para 22–24 GB.

6. **Max-autotune-no-cudagraphs na A100**: +~2% (1,230→1,198–1,202 s na 300W; 1,1356→1,1113–1,1136 s na 400W bs4). `reduce-overhead`/CUDA graphs foi mais lento (1,325 s vs 1,249 s).

7. **A100 400W bs5**: 5 amostras/step em 76,06 GB alloc / 76,16 reserved de 85,1 GB; +0,8% sobre bs4; com fused clip 3,675 samp/s = 60,61% legacy/57,59% fast3. Primeira medição pós-compile pode dar ~1,3807 s por variação térmica/clock; cached reruns estáveis 1,3615–1,3645 s.

8. **H100 cuDNN per-shape**: `--sdpa-dispatch cudnn_large` (Q≥512) 0,543→0,480 s (38,3→43,3% legacy). FlashAttention-4 em H100: ver `05-access-and-hardware.md`.

## O que foi testado e descartado

- `max-autotune-no-cudagraphs` na RTX 6000 Ada: **4,24 s/step** (por `max_autotune=True` + coordinate descent).
- `TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1` na A100 300W: 1,2239 s / 53,90% legacy (pior que 1,202 s / 54,9%).
- Backend CUTLASS (`ATEN,TRITON,CUTLASS`) na A100 300W: 1,2338 s / 53,46% legacy (pior).
- `xattn_impl=manual` e `xattn_impl=eff` no grafo compilado da RTX: 1,9917 / 1,9959 s vs flash ~1,980–1,987 s (mais lentos; mantido SDPA flash).
- SDPA `math`/`mem_eff`/`cudnn` para self-attn: mais lentos em A100/Ada (no H100 cuDNN ganha para Q≥512); `flex_attention` muito lento (s64 26 ms vs flash ~10 ms).
- Flash-attn externo v2: compilação falhou (host CUDA 12.4 vs torch cu130); ganho esperado só 3–9% na s64.
- `contig=1`: cópias extras de q/k/v mais caras que ganho; mantido contig=0.
- `bs4` com partial checkpoint na RTX 48 GB: bs4 gc0 precisa 63,6 GB; gc8 cabe mas eager 2,394 s vs bs2x2 eager 2,13 s (recompute caro); bs5 não cabe 48 GB.
- Shadow weights bf16: após `triton-gemm`, casts já estão em prólogos/epílogos dos templates; ganho líquido ≤~8 ms com risco de exatidão/memória → não recomendado.
- `CUDA_DEVICE_MAX_CONNECTIONS=1`: neutro/ruído.
- Reduzir `merge_head` (head/CE merged) foi neutro (~0,3 ms); mantido `merge_head=1` por padrão.
- `tc.kv` cast cleanup e `_xattn_kv` combinado (k+v num único linear) exatos, neutros.
- 65% em A100/H100 com caps atuais: bloqueado por potência/atenção (A100 300W ~55%; H100 ~43–47% mesmo com FA4).

## Fórmula de pico/controvérsias

- Tabela atual no `profiles.py`: `A100 312`, `H100 989.4` (PCIe 756), `RTX 6000 Ada 181.8`, `RTX 4090 165.2`, `RTX A6000 309.7`, `L40S 181.05`, etc. Valores densos nominais usados históricos do repo.
- O probe raw 8192³ GEMM deu 112,3 TF/s na RTX 6000 Ada, mas `triton-gemm` entrega 2,4863×51,452=127,9 TF/s legacy — i.e., o probe raw subestimou o throughput alcançável com templates fundidos. A afirmação antiga de que 65% seria "fisicamente impossível" na RTX 6000 Ada foi **retratada**.
