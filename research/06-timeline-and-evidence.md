# 06 — Cronologia, decisões, comandos e evidências

## Linha do tempo (UTC, 18–19/12/2026)

- **18/12 21:50Z** — main A100 sobe; depois 6 ranks DiLoCo A100 (main+acc2..6) começam do ckpt17000→run R6.
- **19/12 04:08Z** — R6 6 ranks; step ~25k. ...
- **~07:35Z** — todos os 6 ranks são terminados externamente (motivo desconhecido; plataforma/rotação). Último ckpt público salvo: **61000** (07:14Z).
- **08:31–09:32Z** — tentativas de retomada; A100 r7 5 ranks sobe do ckpt61000, ronda round1 salva **66000** (10:02Z, ckpt público), round2 sync incompleto; instâncias acabam `grace_stopped`/terminadas.
- **09:33–12:55Z** — benchmarks principais:
  - A100 400W: default58,1/55,2; max-auto59,2/56,3; bs5 cached60,43–60,56/57,42–57,55; fused clip full60,61/57,59.
  - RTX6000 Ada: default ~56–57/54; descartados maxauto4,24s, CUTLASS, pointwise, xattn manual/eff.
  - H100: cuDNN43,3/41,2.
  - RTX A6000:23,2/22,0.
- **~08:50–10:00Z** — descoberta/implementação fastpath split/cat, fused clip+AdamW Triton, xattn prototype, H100 FA4 analysis, cost analysis.
- **11:55–12:56Z** — r8b 4 ranks A100 (acc2/4/5/6) sobe ckpt66000; round1 salva **70000** (12:32Z); round2 sync incompleto; instâncias `grace_stopped` `ssh_unreachable` ~12:56Z; daemon parado; old A100 terminados ~14:57Z.
- **~12:30Z** — **BREAKTHROUGH `--compile triton-gemm`**: RTX 6000 Ada 1,6088 s/step = 2,4863 samp/s = **70,37% legacy / 66,86% fast3**; profile flash420,4ms/step(26%), Triton fundidos ~50–60%.
- **12:47Z** — A100 300W `triton-gemm` pior (53,45/50,79) → mantém max-autotune.
- **14:42Z** — 3 subagentes (custo/migração, gargalos pós-triton-gemm, arquitetura) encomendados.
- **14:57–15:25Z** — migração de produção para 4× RTX 6000 Ada (RunPod; rate real $0,69/h; TTL3h; `acc7/acc6/acc5/acc3`); caches 1.540.000 linhas reconstruídos; ckpt HF step70000 baixado; run **`1b_r9ada_1521`** lançado às15:21Z com universal trainer, 2 rounds H=2500 → step90000.
- **15:30Z** — 4 ranks treinando; steps reais por rank ~70,3k–70,8k; MFU real ~57–67% legacy conforme rank; daemon `aisandbox_resume_rtx9.py` monitora.

## Decisões-chave
- **Não sobrescrever** arquivos/treinos existentes: criados novos sufixos (`r7`, `r8b`, `r9`, `a9`, `_bench_*`, `fastpath_split`, etc.).
- **Manter bf16 e arquitetura/loss**; NCM continua parallel prefix-LM; inferência intacta.
- **Reportar honestamente** legacy + fast3; não inflar denominador.
- **Sem arquitetura nova sem validação**: GQA-8 etc só em pesquisa; não aplicado para não quebrar ckpt/inferência.
- **Matar idle/wrong GPUs**: instâncias A6000/40GB rejeitadas e terminadas; old A100 grace_stopped terminados; sandboxes de bench todos terminados; acc7 restante ~$14,9 (antes da onda r9; contas r9 gastando ~$0,69/h cada).

## Comandos reproduzíveis principais

```bash
# Teste CPU parity (sem GPU)
python train/ncm_universal/tests/test_cpu_parity.py

# RTX 6000 Ada — modo 70% (pega triton-gemm automaticamente)
python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 30 \
  --compile triton-gemm --optim adamw_fused --fused-clip 1 \
  --bs 2 --accum 2 --grad-ckpt 0 --contig 0 --sdpa flash --peak-tf 181.8

# A100 400W — bs5 max-autotune + fused clip
python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 20 \
  --compile max-autotune-no-cudagraphs --optim adamw_fused --fused-clip 1 \
  --bs 5 --accum 1 --grad-ckpt 0 --contig 0 --sdpa flash --peak-tf 312

# A100 300W
python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 20 \
  --compile max-autotune-no-cudagraphs --optim adamw_fused --bs 4 --accum 1 \
  --grad-ckpt 0 --contig 0 --sdpa flash --peak-tf 312

# H100 (torch2.8) — cuDNN Q>=512
python -m train.ncm_universal.train bench --model 1b --synthetic 1 --steps 20 \
  --compile default --sdpa-dispatch cudnn_large --optim adamw_fused \
  --bs 4 --accum 1 --grad-ckpt 0 --contig 0 --sdpa flash --peak-tf 989.4

# Prod RTX 6000 Ada (por rank; ver cloud/aisandbox_resume_rtx9.py para comando completo)
python -u -m train.ncm_universal.train train --model 1b --data-dir cache --cache-tag general \
  --short-frac 0.5 --text-drop 0.1 --scale-weight equal --lr 1e-4 --steps 384691 \
  --resume-local ckpt_init.pt --save-dir ckpt --out xattn_1b_general.pt --no-hf 0 \
  --hf-repo jyrrj/ncm-codes-land-pure --diloco-repo jyrrj/ncm-codes-land-pure \
  --diloco-run 1b_r9ada_1521 --diloco-rank $RANK --diloco-nranks 4 \
  --diloco-local-steps 2500 --diloco-rounds 2 --diloco-sync-dtype fp16 \
  --bs 2 --accum 2 --grad-ckpt 0 --optim adamw_fused --fused-clip 1 \
  --compile triton-gemm --sdpa flash --bf16-res 1 --contig 0 --prefetch 1 \
  --data-blocks 2048 --save-every 1000 --log-every 20 --peak-tf 181.8
```

## Evidências locais (não versionadas no GitHub; logs grandes)
- Benchmarks: `logs/acc4_400w_bench.out`, `logs/acc4_400w_ma.out`, `logs/acc4_400w_ma_profile.out`, `logs/acc4_bs5_rerun.out`, `logs/acc4_bs5_clipfused.out`, `logs/acc4_clip_bench.out`, `logs/rtxopt_gemm_triton.out`, `logs/rtxopt_gemm_triton_r2.out`, `logs/rtxopt_modetest.out`, `logs/rtxrp_bench.out`, `logs/rtx_sdpa_profile.out`, `logs/a100tg_bench.out`, `logs/a6000_bench.out`, `logs/a6000_setup.out`, `logs/h100_bench_default.out`, `logs/h100_fast5.out`.
- Fused clip: `logs/research_clip/` (código, parity, bench), `logs/acc4_clip_bench.out`.
- Split/cat: `logs/research_6ms/fastpath_split.py`, `test_split_parity.py`, `logs/acc4_final_eager.out`.
- xattn Triton: `logs/research_xattn_triton/`.
- Perfis/reports: `logs/research_elem/`, `logs/research_attn/`, `logs/research_gpu/`, `logs/acc7_profile_ma.txt`.
- Produção/daemons: `logs/aisandbox_resume_r8b.out`, `logs/aisandbox_resume_rtx9.out`, `logs/prov_acc{7,6,5,3}a9.log`, `cloud/aisandbox_resume_rtx9.py`, `cloud/ais_provision_rtx.py`, `cloud/AISANDBOX_ACCOUNTS.txt` (gitignored, sem segredos no repo).
- Checkpoints HF: repo dataset `jyrrj/ncm-codes-land-pure` arquivo `ckpt/xattn_1b_general.pt`; último público confirmado **step 70000** (12:32Z); DiLoCo `diloco/1b_r9ada_1521/r00*_{k*,avg}.pt` serão salvos por round.

## Publicação GitHub
- Trainer universal: `NCM-AI/ncm` → `train/ncm_universal/` (commit mais recente antes desta pasta: `b0f11c8accdbe70b8e7447fb534e8627ccf73323`; ver `train/ncm_universal/RESULTS.md`).
- Esta pasta de pesquisa: `research/` (README, 6 documentos, reports e protótipo xattn_triton).
