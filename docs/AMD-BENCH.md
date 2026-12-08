# AMD MI300X — benchmark de throughput de treino (xattn alinhado)

Pod: AMD MI300X (gfx942, 205.8 GB VRAM, **power cap 750 W**), `torch 2.11.0+gitd0c8b1f`,
ROCm 7.2.53211, 160 vCPU, 1.9 TB RAM.

Modelo/dados idênticos ao `exp/exp22_train_xattn_aligned.py`: TX (d=1024, 16 camadas,
16 heads, ~207 M) + TextCond (16 cross-attn) + mesma loss por escala
(CE soma / (B·5461)), 246 shards alinhados (125.198 imagens, codes uint8 5461 +
tokens CLIP fp16 16×512). **Nenhuma mudança de arquitetura/objetivo/dados.**

## Metodologia

`exp/bench_xattn_fast.py`: mesmo checkpoint (`step 23000`), mesmo batch fixo
(seed 1234), `torch.autocast(bfloat16)`, warmup 2 + 5 steps medidos com CUDA events
(mediana), CE no batch fixo para paridade. `samples/s = bs / step_s`.
O "step/s" do trainer antigo é cumulativo e engana no resume (mostrava 11–16 no log);
o número real medido do log em bs8 é **1.54 step/s**.

## Tabela

| # | config | step/s (no bs) | samples/s | × baseline | ms/step | CE (batch fixo) | pico VRAM |
|---|---|---|---|---|---|---|---|
| 0 | **baseline**: bs8, AdamW unfused, eager, sem env | **1.537** | **12.30** | **1.00×** | 650 | 2.48359 | 53.9 GB |
| 1 | bs16 | 0.862 | 13.80 | 1.12× | 1159 | 2.20072* | 100.8 GB |
| 2 | bs32 | 0.459 | 14.69 | 1.19× | 2178 | 2.14479* | 194.6 GB |
| 3 | bs32 + AdamW `fused=True` | 0.461 | 14.76 | 1.20× | 2168 | 2.14479* | 194.6 GB |
| 4 | bs32 + fused + `torch.compile(default)` | 0.527 | 16.85 | 1.37× | 1899 | 2.14482 | 194.6 GB |
| 5 | bs32 + fused + `torch.compile(reduce-overhead)` (cudagraphs) | **0.531** | **17.00** | **1.38×** | 1882 | 2.14480 | 194.6 GB |
| 6 | bs8 + fused + cudagraphs + env ROCm + matmul high | 1.927 | 15.42 | 1.25× | 519 | 2.48360 | 51.5 GB |
| 7 | **combinado no trainer** (bs32, compile default, fused, env, matmul high) | 0.52 | 16.8 | 1.37× | ~1900 | 2.14 | 194 GB |

\* CE de bs16/bs32 é a média de um batch **diferente** (16/32 amostras vs 8), então não é
comparável em valor absoluto. A paridade é verificada no **mesmo** batch:
`0` vs `6` → 2.48359 vs 2.48360 (Δ = 1e-5, só ordem de kernel/dropout). Mesma loss,
mesmos pesos, mesma CE ⇒ nenhuma mudança de objetivo.

## Combinado (o que ficou rodando)

```
HF_TOKEN=... python -u exp/exp22_train_xattn_aligned_fast.py \
  --steps 40000 --bs 32 --lr 5e-5 --compile default --fused --matmul-high \
  --resume-hf ckpt/hirespar_512_xattn_aligned_40k.pt \
  --out hirespar_512_xattn_aligned_40k.pt > xattn_amd40_fast.log 2>&1 &
```

Log real do pod: `step 23050 ce 2.0977 0.52 step/s 16.8 samp/s`,
`step 23100 ce 2.0399 0.52 step/s 16.8 samp/s` (resume do step 23000 do HF).

## Onde vai o tempo (torch.profiler, bs8, 620 ms/step)

| componente | ms/step | % |
|---|---|---|
| atenção (flash fwd + bwd dq/dk/dv) | 241 | 39% |
| GEMMs (`aten::mm/addmm`, ~1.8k chamadas) | 126 | 20% |
| cópias fp32→bf16 (`copy_`/`_to_copy`, ~4.3k chamadas) | 67 | 11% |
| LayerNorm fwd+bwd | ~50 | 8% |
| AdamW unfused | ~22 (GPU) + 170 (CPU) | 3% |
| resto (elementwise, cat, head, cross-attn) | ~115 | 19% |

- MFU efetiva ≈ **14%** (≈110 TFLOP úteis/step ÷ 620 ms ÷ 1307 TFLOP/s bf16 de pico).
- Atenção roda a ~15% do pico (aotriton, head_dim 64, seq 5461, prefix-LM em 2 pedaços);
  GEMMs a ~43%. Flash está ativo: micro-bench `q=4096,k=5461,bs8,hd=64`:
  flash 10.8 ms fwd+bwd por camada vs math 79.0 ms (efficient 11.5 ms).
- `torch.compile` só tira ~15% (overhead de Python/kernel launch não era o gargalo).

## Por que 5× não é atingível aqui (medido, não estimado)

1. **Potência**: em bs8 o pod rodava a ~430 W / 45% de uso / 774 MHz; no combinado
   (bs32) vai a **749–751 W = 100% do cap de 750 W, 100% de uso, ~1450 MHz**.
   Ou seja, o teto agora é **energia**, não latência: com o cap de 750 W não há
   como dobrar o trabalho por segundo neste workload bf16.
2. **Batch maior satura**: 8→32 dá só 1.19× em samples/s (o tempo por step cresce
   ~linear, 194.6 GB de ativações ≈ 6 GB/amostra — bs64 não cabe nos 205 GB).
3. **Compile/fused/cudagraphs**: +15%, +0.5%, +0.9% — todos medidos acima.
4. **Redundância estrutural dos 7 passes é só ~1.3–1.7×** (o último passe processa
   5461 dos 7279 tokens; atenção total 25.3 M pares vs 14.9 M de um passe causal
   completo). Mesmo eliminando 100% dela (o que exigiria mudar a forma de computar
   o prefixo por escala) o ganho seria ≤1.7×, e o resultado obtido é 1.38×.
5. `torch.compile(max-autotune)`, fp8 real (`torch._scaled_mm`) e atenção com
   head_dim maior **mudam o objetivo/precisão ou a arquitetura**, então ficaram fora.

**Conclusão honesta**: com mudanças só de implementação/sistema o teto medido é
**~1.38× (12.3 → 17.0 samples/s; 1.54 → 1.93 step/s no mesmo bs8; 0.52 step/s em bs32)**.
Chegar a 5× (≥61 samples/s) exigiria mudança de arquitetura/objetivo (fp8 real,
encurtar a sequência de 5461, ou um desenho que não recompute o prefixo por escala).
O MI300X aqui não é 5× melhor que a RTX PRO 6000 **neste modelo**: a atenção
(head_dim 64, seq longa) roda a ~15% do pico no ROCm e o pod está limitado a 750 W.

---

# Anexo — FP8 no gfx942 (2ª rodada): medido, e por que não vira 2.5×

O que a imagem ROCm 7.2 / torch 2.11 realmente suporta (verificado no pod):

| item | resultado |
|---|---|
| `torch._scaled_mm` com `float8_e4m3fn` / `e5m2` | **FAIL** `HIPBLAS_STATUS_NOT_SUPPORTED` |
| `torch._scaled_mm` com `float8_e4m3fnuz` / `e5m2fnuz` | **OK** (formato FP8 da AMD) |
| semântica das escalas | são **multiplicadores** (`scale_a=sx`, `scale_b=sw`), não `1/s`; com `1/s` o resultado estoura para `inf` |
| `vllm._custom_ops.cutlass_scaled_mm` (fnuz) | OK, mas ~2× mais lento que `torch._scaled_mm` |
| `torchao 0.18` `Float8Linear` | instala (com aviso de cpp ext) e roda; `convert_to_float8_training` **não** aceita `filter_fn` nessa versão → swap manual |
| `torchao` tensorwise (48 lineares) | **7.57 samples/s @bs16** vs **13.9** do bf16 → **0.54× (mais lento)**; CE 1.98441 vs 1.96253 no mesmo batch (Δ +1.1%) |
| FP8 attention | **não existe** para gfx942: SDPA/flash do torch é aotriton bf16; `flash_attn 2.8.3` ROCm só faz fp8 em gfx950 |
| `flash_attn` vs SDPA (mesmas shapes) | 2.25 ms vs 2.39 ms (6%, ruído) |
| bs48/bs64 com lineares FP8 | **OOM** — a memória é dominada pela atenção (bf16), não pelos GEMMs |

GEMM micro (M=175k; fwd K1024×N3072/4096 e dgrad K4096×N1024):

| GEMM | bf16 | FP8 (`_scaled_mm`, fnuz) | ganho |
|---|---|---|---|
| M175072 K1024 N3072 | 2.02 ms · 545 TF | 1.37 ms · 803 TF | 1.47× |
| M175072 K1024 N4096 | 2.73 ms · 538 TF | 1.75 ms · 837 TF | 1.56× |
| M174752 K4096 N1024 | 2.51 ms · 584 TF | 1.41 ms · 1043 TF | 1.78× |
| M175072 K256  N1024 | 0.26 ms · 353 TF | 0.22 ms · 419 TF | 1.19× |

Erro relativo do GEMM FP8 em dados aleatórios ≈ 4e-2 (quantização e4m3; menor em
ativações reais normalizadas). O problema não é o GEMM: ele **é só ~20% do step**.

## Roofline — por que FLOPs não traduzem em samples/s

Step em bs8 = 620 ms com ≈110 TFLOP úteis ⇒ **177 TF/s = 13.6% do pico bf16 (1307 TF/s)**.
Repartição: atenção **39%** (~15% do pico: aotriton, head_dim 64, seq 5461),
GEMMs **20%** (43% do pico), LayerNorm+cópias+elementwise **41%**.

Teto aritmético se **tudo** que é GEMM virasse FP8 (1.8×) e a atenção também (2×,
**indisponível** no gfx942): `0.39/2 + 0.20/1.8 + 0.41 = 0.72` ⇒ no máximo 1.39× sobre o
melhor bf16 — que já está no **power cap** (749–754 W de 750 W, 100% util). Medido: o
caminho FP8 de treino disponível ficou **0.54×** (mais lento).

## Comparações explícitas (qual baseline cada múltiplo usa)

| baseline | samples/s | melhor MI300X (17.0) | múltiplo |
|---|---|---|---|
| MI300X bf16 bs8 (este doc) | 12.30 | 17.00 | **1.38×** |
| RTX PRO 6000 bf16 bs4 (~2.3 step/s, repo) | 9.2 | 17.00 | **1.85×** |
| RTX PRO 6000 melhor (~3.0 step/s bs4, repo) | 12.0 | 17.00 | **1.42×** |

Alvo 2.5× = **30.8 samples/s** (vs MI300X bf16) ou **23–30** (vs RTX). Máximo medido:
**17.0**. Não atingido; bloqueios medidos: (1) power cap 750 W em bs32; (2) atenção bf16
a ~15% do pico sem kernel FP8 para gfx942; (3) VRAM limita bs32 porque a memória é da
atenção — FP8 nos GEMMs não reduz isso; (4) o FP8 de treino disponível (torchao) é mais
lento por amax por chamada + backward bf16.

Para 2.5× seria preciso **FP8 também na atenção** (kernels gfx942 inexistentes nesta
imagem) ou encurtar a sequência de 5461 tokens — ambos fora de "mesma arquitetura".
