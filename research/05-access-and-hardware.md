# 05 — Acesso a GPUs, hardware e H100/4090/T4

## Placas testadas (o que deu para medir)
- **A100 80GB PCIe 300W** (acc7 RunPod e produção): vários pontos.
- **A100 SXM4 80GB 400W** (acc4/acc6 RunPod): melhor A100.
- **A100 40GB PCIe 250W / SXM4 40GB 270W** (vast_ai, erroneamente anunciados como A100 80GB em alternativas): testados via nvidia-smi; memória/disk 30–50GB não servem para treino 1B bs4/cache 58GB; `nvidia-smi -pl 400` falhou (sem permissão).
- **RTX 6000 Ada 48GB 300W** (RunPod e vast_ai/192.234.50.251): melhor placa; 70,37%/66,86% com triton-gemm.
- **RTX A6000 48GB Ampere** (vast_ai host90.39.240.26; power limit 200/280W): testado, 2,864s/step=1,397 samp/s=23,2%/22,05% legacy/fast3 (nominal309,7TF; raw GEMM 68 TF/s).
- **H100 80GB HBM3** (RunPod torch2.8): 43,3%/41,2% com cuDNN Q≥512.
- **T4 16GB (Kaggle)**: excluída — sm_75 sem bf16 tensor cores e sem Flash/cuDNN SDPA; 1B bf16 não cabe 14,56GB; só serviria fp16 parity/mechanics.

## 4090 / provedores gratuitos — status verificado (12:12Z e 14:45Z)
- **Zillion**: beta público encerrado; sandbox connection refused; tokens antigos inválidos (401) — não há como renovar chave. Não insistir.
- **GridShare**: saldo **₹24,99** (bônus expira 2027-01-18); 0 instâncias; marketplace 43 nós/26 CUDA disponíveis; top cards 16GB (4070 Ti SUPER ₹40,7/h, 5070 Ti ₹37/h); **sem 4090/5090 disponíveis**; 4090 22.5GB ₹48/h com reserva mínima ₹48 > saldo; 5090 ₹60,5/h. Sem crédito diário/reset. Só com top-up pago (não autorizado).
- **Quadrillion**: saldo $0 até reset **2026-12-24T09:03:16Z**; token JWT expira 18:03:16Z; oferta L4 24GB 8c32g spot $0,70/h/on-demand$1,16; $4 livre ~5,7h spot; L4 é sm89 (Ada) — `triton-gemm` possivelmente ajudaria, mas 24GB exige bs2x2/gc/8bit e não é candidato 1B/65% garantido; só curiosidade pós-reset.
- **ai-sandbox**: GPU enum = A100, H100, H200, B200, RTX6000, MI300, OTHER; **não oferece 4090/5090/L40S**. Providers acc7: runpod, vast_ai, shadeform, lambda_cloud. Preços vistos: RunPod RTX6000 reserva pior caso $2,79/h (billing real $0,69/h), vast_ai RTX6000 $0,50–0,57 (mas atualmente “No RTX6000 capacity”; às vezes entrega A6000), H100 vast $1,79–2,01 (18 disponíveis), RunPod H100 $2,89, A100 $2,09, RTX A6000 via vast.
- **Outros**: Modal/Cerebrium/Baseten/Akash/Ultralytics/Radeon/Kaggle/Colab/Molab sem GPU/credencial utilizável (detalhes em `reports/gpu_targets_h100_high_tdp.md`).
- **Bloqueio 4090**: na melhor rota gratuita atual não há 4090 testável. Se o usuário fornecer top-up/autorização ou hardware, `triton-gemm` (Ada) provavelmente dá >65% na 4090 também (sm89), mas VRAM 24GB exige bs2x2 gc1/AdamW8bit — precisa medir.

## H100 + FlashAttention-4 — viabilidade
- **FA4** `flash-attn-4==4.0.0b44` (CuTeDSL JIT, sem nvcc) suporta Hopper hd=96 nativo; SM90 forward hd≤96 causal192×128 / non-causal192×144 noRS+OL ~600 TF/s fwd; backward64×128, dQ single WG, SdP swapAB. Strided packed QKV BSHD strides `(L*4608,4608,96,1)` bf16 são 16B alinhados → zero-copy `maybe_contiguous`; output BSHD.
- **Integração**: FA4 direto não funciona com torch.compile upstream; precisa PyTorch registry `torch.nn.attention.activate_flash_attention_impl("FA4")` (existe desde torch2.10; usar torch≥2.14 porque b44 retorna 5 vals e `_fa4.py` antigo espera2). Instalar `torch==2.14.1+cu130`, `flash-attn-4[cu13]==4.0.0b44`, `quack-kernels>=0.6.4` (0.6.0–0.6.3 + DSL4.6.x causou hang backward Hopper); venv fresco para evitar shadow de flash_attn FA2.
- **Ganho esperado**: cuDNN s64 atual 4,33ms/layer=116,9ms/step (381TF/s); FA4 a 430–490TF/s fwd+bwd →3,6–4,1ms/layer=91–104ms/step, salva **13–26ms** s64; s32 +2–4ms; manter flash/cuDNN para prefix/xattn (FA4 tile192×128 causal overhang 1366 ~1,45×; xattn K=16 padding ruim). Total realista **0,44–0,47s = ~45–47% legacy/43–45% fast3**; mesmo otimista attention100ms + non-attn200? total0,40–0,41s ~53–54%/50–52%. **Muito longe de 60/56** (precisa0,347–0,353s).
- **Custo/veredito**: teste FA4 limitado vale no máximo ~$2–3/1h; não gastar saldo acc7 perseguindo 60/56 em H100; documentar teto. H100 vast $1,788/h tem custo/amostra ~$60/M e throughput8,33 samp/s — útil se quiser velocidade curta com crédito.

## A100 400W / 500W
- A100 SXM4 400W existe (acc4/acc6 RunPod) e atingiu 60,61%/57,59% com bs5+max-auto+fused clip. A100 300W não chega a 60/56 (~55/52). A tensão/TDP varia por host RunPod (300/400W; 500W visto em acc6 antigo) e limites não podem ser alterados (root sem permissão).
- `nvidia-smi -pl 400` em vast_ai A100 SXM 40GB falhou `Insufficient Permissions`; limite atual era270W.
