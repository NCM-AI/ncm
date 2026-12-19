# NCM 1B — Research & Optimization Dossier

Data: **2026-12-19** — pesquisa de MFU real, custo, gargalos, arquitetura, acesso a GPUs e migração de produção do **NCM 1B parallel prefix-LM** (`d=1536, nl=27, nh=16, tc_nl=27`, 7 escalas `[1,2,4,8,16,32,64]`, `LSUM=5461`, bf16, **nunca AR**; inferência preservada).

> Este diretório guarda o que foi descoberto, o que foi descartado, comandos/evidências e próximos passos, para não se perder. O trainer universal publicado fica em [`train/ncm_universal/`](../train/ncm_universal/) no repo `NCM-AI/ncm`.

## Resumo executivo

| Item | Resultado |
|---|---|
| **Meta estrita 65% nominal** | **Atingida na RTX 6000 Ada 48GB 300W**: `1.6088 s/step`, `2.4863 samp/s` → **70,37% legacy / 66,86% fast3** (método `--compile triton-gemm` + fused clip+AdamW + split/cat) |
| **Meta aceitável 60/56** | Também atingida na **A100 SXM4 80GB 400W**: **60,61% legacy / 57,59% fast3** (`bs5`, max-autotune, fused clip+AdamW) |
| **Custo por amostra** | RTX 6000 Ada ~**$55,86/1M** amostras a $0,50/h (ou ~$77/1M a $0,69/h real RunPod); antigo A100 production **$190/1M** → **~2,5–3,4× mais barato** |
| **Placas abaixo** | A100 300W ~55%/52%; RTX A6000 ~23%/22% (309,7 TF nominal); H100 ~43%/41% (teto FA4 ~45–47%/43–45%); T4 excluída (sem bf16 tensor cores); 4090 sem acesso gratuito/válido |
| **Arquitetura** | Nenhuma mudança aplicada (para não quebrar ckpt/inferência). Candidato nº1: **GQA-8** (~−5% FLOPs treino, KV cache 2× menor na inferência, requer retreino + validação de qualidade) |
| **Produção** | Migrada para **4× RTX 6000 Ada** (`acc7/acc6/acc5/acc3`, RunPod, $0,69/h, TTL 3h), run **`1b_r9ada_1521`**, universal trainer, start ckpt **70000** → 2 rounds H=2500 → **90000**; em treino real ~58–67% legacy MFU por rank |

## Contas de FLOPs e MFU (honesto)

- **Legacy (fórmula histórica repo)**: `51.452058728448 TFLOP/sample` (7 passos/prefixo repetido).
- **Fast3/fast4 real (executado)**: `48.891430139904 TFLOP/sample` (prefixo processado 1×, K/V 1×; razão `0,9502`).
- `legacy MFU = 51.452 × samp/s / peak_TF × 100`; `fast3 MFU = 48.891 × samp/s / peak_TF × 100`.
- 1 **global step** DiLoCo = 4 amostras; 1 época = `1.538.762 / 4 = 384.691` global steps.

## Índice dos documentos

1. [`01-mfu-results.md`](01-mfu-results.md) — resultados medidos por GPU, otimizações que funcionaram, o que foi descartado, paridade.
2. [`02-cost-production.md`](02-cost-production.md) — economia de custo, saldos, migração RTX 6000 Ada, status da produção.
3. [`03-architecture.md`](03-architecture.md) — conta de FLOPs do modelo, mudanças estruturais exatas, GQA-8, cross-attention, riscos de inferência.
4. [`04-bottlenecks.md`](04-bottlenecks.md) — perfil novo RTX pós-`triton-gemm`, gargalos A100/H100, plano xattn Triton/mixed backends.
5. [`05-access-and-hardware.md`](05-access-and-hardware.md) — 4090/T4/GridShare/Zillion/Quadrillion, H100 FA4, GPUs testadas e bloqueios.
6. [`06-timeline-and-evidence.md`](06-timeline-and-evidence.md) — cronologia das rodadas, comandos, logs locais, decisões e commits.

## Relatórios de subagentes (arquivo bruto, sanitizado)

- [`reports/attention_kernels.md`](reports/attention_kernels.md) — deep dive SDPA/kernels/FA3/FA4/split-KV.
- [`reports/elementwise_compile_breakdown.md`](reports/elementwise_compile_breakdown.md) — contagem de ops/tráfego, GELU/LN/casts/clip, Inductor.
- [`reports/fused_clip_adamw.md`](reports/fused_clip_adamw.md) — desenho/paridade fused clip+AdamW Triton.
- [`reports/gpu_targets_h100_high_tdp.md`](reports/gpu_targets_h100_high_tdp.md) — TDP/FA4/H100/alvos.
- [`prototypes/xattn_triton/`](prototypes/xattn_triton/) — protótipo exact forward+backward xattn (não integrado; opcional ~30–45 ms RTX).

## Regras que permanecem

- bf16 (não fp16); arquitetura/loss/filtros de dados preservados; NCM continua parallel prefix-LM (não AR).
- Não sobrescrever trabalho existente; novos scripts/arquivos com sufixos próprios.
- Credenciais ficam apenas em arquivos gitignored; nada de segredo neste diretório.
- Números medidos são reportados explicitamente (nunca inflar denominador de MFU).
