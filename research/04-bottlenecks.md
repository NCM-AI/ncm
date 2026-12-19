# 04 — Gargalos e perfis (pós-`triton-gemm`)

## RTX 6000 Ada 48GB 300W — perfil novo (`logs/rtxopt_gemm_triton_r2.out`)

O profiler rodou **2 steps** (contagem: 108 chamadas de template por-layer/microstep = 2 steps × 2 accum × 27 layers; flash fwd op count 864 = 2×2×27×8). Total CUDA `3232,5 ms / 2 = 1,616 s/step`, wall 1,6205 s.

| Componente | ms/step | Share | Notas |
|---|---:|---:|---|
| **FlashAttention leaf fwd+bwd** | **420,4** | **26,0%** | bwd 307,6; fwd 112,8 |
| — s64 | ~260–275 | ~16–17% | ~62–65% do flash |
| — xattn (Q=6826, KV=16) | ~50–60 | ~3–4% | memory/latency-bound; protótipo Triton pronto |
| — prefix causal 1366 | ~32–36 | ~2,2% | ~55 TF/s classe |
| — s32 | ~18–22 | ~1,2% | |
| — s16..s2 + ops não-flash | ~10–20 | ~1% | s4/s2 não usam flash fwd kernel |
| **Templates Triton fundidos (GEMM+epílogos)** | **~0,9–1,0 s** | **~56–60%** | top-11 únicos =812,9 ms |
| — FFN/GELU fused | 250,3 | | `gelu_gelu_bwd_mm`85,1 + `mm_t`82,2 + `addmm_gelu`83,0 |
| — LN+addmm fused | 137,4 | | `to_copy_addmm_native_layer_norm` 78,3+59,1 |
| — QKV backward slice/scatter fused | 282,3 | | `add_mm_slice_slice_bwd`153,8 + `unsafe_view_cat_clone_mm`128,5 |
| — lineares 1536×1536 | ~143 | | `mm_t_transpose`79,3 + `addmm_clone`63,6 etc. |
| Fused clip+AdamW (est.) | ~25–30 | 1,5–2% | abaixo do cutoff top-25 |
| LN/CE/copias/outros | ~160–250 | ~10–15% | inferido após top-25 |

### Próximos ganhos RTX 6000 Ada (ordenados)
1. **Integrar xattn Triton dedicado** (protótipo `../prototypes/xattn_triton/`): esperado xattn 50–60 → ~12–20 ms, **−30–45 ms/step** → ~1,57s (~72% legacy/68,5% fast3). Requer validar `torch.compile` (talvez `torch.library.triton_op`/custom_op), paridade GPU e fallback.
2. **Backends mistos `ATEN,TRITON`**: `max_autotune_gemm=True`, `max_autotune_gemm_backends="ATEN,TRITON"`, `max_autotune=False`; permite cuBLAS/ATen para shapes pequenos/ruins sem perder epílogos fused nos grandes; estimate **10–40 ms**. Comparar com `TRITON` puro (atual 70,37%) e `TRITON,ATEN`; checar loss0/perfil.
3. **Packed small scales / prefix**: s16/s8/s4/s2 custam ~50 ms/step somados e grids de 32–64 CTAs em 142 SMs; kernel empacotado (program→scale) ou varlen pode reduzir 15–25 ms.
4. **Tunar fused clip+AdamW na Ada** (block1024/warps4 vs atual2048): 3–6 ms; baixo risco.
5. **Compile options**: CUDA≈wall (1,616 vs1,620s), launch overhead já desprezível; cudagraphs/reduce-overhead improvável; **não** re-testar full max-autotune/pointwise/CUTLASS na Ada.
6. **Memória/bs**: bs4 gc0=63,6GB não cabe; bs5 não cabe; bs2×accum2 é a config efetiva bs4. Shadow weights/manual attention descartados.

**Teto realista do stack**: xattn −35 + mixed backends −20 + small/prefix −10 + clip −5 ≈ **−70 ms → ~1,54s (~73% legacy/69% fast3)**; 75–80% exigiria s64/atenção muito mais rápida ou outro grande fusionamento; 80% improvável em Ada 300W.

## A100 300W/400W e H100

- **A100 300W**: `triton-gemm` foi **pior** (1,2341s =53,45%/50,79%) que `max-autotune-no-cudagraphs` (1,198–1,202s =54,9–55,1%/52,1–52,4%). Motivo: cuBLAS ATen já é forte; forçar Triton perde ~32 ms; full max-auto/ATen ganha só ~2–3%.
- **A100 400W**: perfil bs4 maxauto (`logs/acc4_400w_ma_profile.out`): flash ~399 ms, Triton templates ~369 ms, ATen mm ~188 ms, LN ~17,5 ms, total CUDA ~1,104s vs wall1,111s. bs5 maxauto+fused clip =60,61% legacy/57,59% fast3. Levers não testados: `triton-gemm` + bs5 em 400W vs max-auto; `ATEN,TRITON` misto; provavelmente ≤1–2%.
- **H100**: torch2.8 + `cudnn_large` =0,480s (43,3%/41,2%) vs default0,543s (38,3%/36,4%). Stack realista torch2.14+cu130: cuDNN/FA4 attention (s64 381→450–500 TF/s, −17–28ms; xattn −10–14ms; prefix/varlen −5–10ms) + triton-gemm/non-attn (10–25ms) → **~0,40–0,43s = ~50–55% legacy/~48–52% fast3**; 60/56 exige0,347–0,353s, fora de alcance sem kernel de atenção + não-atenção muito maiores. FA4 não compensa gastar muito crédito.

## Presets/peak table/docs — pontos de atenção
- RTX 6000 Ada: `train.py` resolve `compile=triton-gemm`; implementado `maybe_compile` seta `ic.max_autotune_gemm=True`, `backends="TRITON"`, `max_autotune=False`, `mode="default"`.
- A100: auto `max-autotune-no-cudagraphs`; bs5 só `A100` e `vram>=79`; A100 40GB cai em `vram>=28` (bs4 accum1 gc1 8bit) não validado 1B.
- H100: default + `cudnn_large` correto; peak_table H100 PCIe override 756.
- Falta opção CLI/env para `ATEN,TRITON` misto; adicionar quando testar.
- `run_bench` em falha de warmup retorna 1 em vez de fallback eager; `maybe_compile` só pega erro no `torch.compile`, não falha posterior do Inductor.
- `peak_tf` RTX A6000 309,7 pode ser spec com/sem sparsity — verificar antes de afirmar MFU; o resultado é baixo em qualquer convenção.
