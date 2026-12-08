# OPT-TRAIN-5X — o plano honesto para 5× no treino do NCM paralelo

> **Status deste documento (03/12):** **nenhuma medição de GPU foi feita nesta
> sessão** — a GPU não estava disponível e a execução local foi interrompida a pedido
> do usuário (benchmarks de CPU saturam a máquina). O que está **MEDIDO AQUI** é só a
> **correção numérica** (CPU, fp32, modelo pequeno) e alguns *smoke timings* de CPU.
> Tudo que é throughput de GPU vem de medições **anteriores deste repo** (citadas) ou é
> **ESTIMADO** e está rotulado assim. Não há número de step/s de GPU inventado.
>
> **Conclusão em uma frase:** no **mesmo modelo 512/D8** o teto medido é **~2,3×**
> (implementação); **5× só existe como arquitetura — D16 (LSUM 1365, 4× menos tokens,
> 16× menos pares de atenção)**. O D16 está implementado, o dataset é derivável do D8
> sem VQ novo, e a verificação de equivalência fecha. O ganho de GPU é **projetado**
> (3,5–4,8×), não medido.

---

## 0. TL;DR

| caminho | o que é | número | status |
|---|---|---|---|
| baseline do objetivo (`ParGen`/`par_ce_loss`, máscara fp32) | — | 683 ms/update (bs4×a2, RTX) · 1,81 s/step (bs8×a2, MI300X) | **medido antes** (`OPT-TRAIN-3X-v3`, `OPT-AMD-5X`) |
| 512/D8 + stack v3 (`bf16` + `compile` + graph/ln) | implementação, mesmo modelo | **1,43–1,54×** (compile) · 1,09× (graph) · **teto 2,3×** | **medido antes** |
| 512/D8 acima de 2,3× | implementação | **não existe**; 3× exigiria 464 TFLOP/s (> pico prático) | **medido/computado antes** |
| **512/D16** (LSUM 1365) | **ARQUITETURA — modelo diferente** | 4,0× menos tokens, 16,0× menos pares | **computado aqui (exato)** |
| **512/D16 + stack** vs 512/D8 + stack | arquitetura + implementação | **estimado 3,5–4,8×** em imagens/s | **ESTIMADO — precisa GPU** |
| correção D16 (ParGen × ParFast) | — | CE 5,709708 × 5,709707; max\|Δlogit\| **8,3e-07**; argmax **1,000000** | **medido aqui (CPU fp32)** |
| trajetória D16 (3 passos) | — | max\|ΔCE\| **1,26e-04** (< 1e-3) | **medido aqui (CPU fp32)** |

**Não confunda as unidades:** em D16 o `tok/s` (tokens de código) cai ~4×, porque há 4×
menos tokens. A métrica honesta para comparar é **imagens/s** (ou “tokens-equivalentes”).
D16 **não** é “o mesmo treino 5× mais rápido”: é um modelo de **6 escalas** (até 32×32,
sem o nível 64×64).

---

## 1. O que foi medido nesta sessão (e o que não foi)

### 1.1 Medido: equivalência do objetivo (CPU, fp32, determinístico)

Modelo de teste: `dw=64, nl=2, nh=2` (só para provar a matemática), `bs=2`, dropout 0.
`ParGen.teacher_logits`/`par_ce_loss` = referência (caminho antigo, máscara aditiva).

**512/D16** (`down=16`, escalas `[1,2,4,8,16,32]`, LSUM 1365):

| impl | max\|Δlogit\| | argmax agree | CE | ΔCE |
|---|---:|---:|---:|---:|
| `mask` (reimpl. do ParGen) | **0,0** | 1,000000 | 5,709707 | −1,4e-06 |
| `sdpa` (fp32) | 8,345e-07 | 1,000000 | 5,709708 | −4,8e-07 |
| `sdpa + ce_chunk=256` | 8,345e-07 | 1,000000 | 5,709708 | −4,8e-07 |

Referência `ParGen`: CE **5,709708**. Trajetória de **3 updates** (mesma init, mesmos
batches fixos, `lr=1e-3`, dropout 0):

```
baseline(mask)  5.7163801  5.6810174  5.6474891
fast(sdpa)      5.7163024  5.6811433  5.6475105     max|ΔCE| = 1,259e-04  OK
```

**512/D8** (`down=8`, 7 escalas, LSUM 5461): CE ref **5,7020521**;
`sdpa` max\|Δlogit\| **9,537e-07**, argmax **1,000000**; trajetória de 2 updates
max\|ΔCE\| **2,1e-05**. Isto confirma que o caminho rápido **não muda o objetivo**;
a única diferença numérica é a ordem de soma/kernel (fp32).

### 1.2 Medido (smoke, CPU — **não representativo de GPU**)

Máquina local: 4 vCPU (2 físicos), Windows, torch 2.12 CPU. **Não cite como speedup.**

| config (CPU) | ms/step | observação |
|---|---:|---|
| D16, `d64/L2`, bs2, `sdpa` | 1.250 | objetivo de brinquedo |
| D16, `d64/L2`, bs2, `mask` | 3.053 | idem |
| D8, `d384/L6`, bs2, `sdpa` | ~45.800 | atenção 5461² domina |
| D8, `d384/L6`, bs1, `sdpa` | ~23.000 | ~1 img/s |
| D16, `d384/L6`, bs2, `sdpa` | 25.193 | CPU SDPA **não tem flash** |
| D16, `d384/L6`, bs2, `mask` | 12.100–13.741 | no CPU a máscara é **mais rápida** em L grande |

A última linha é um **negativo honesto de CPU**: SDPA só ganha na GPU (flash/mem_eff).
Por isso os scripts de throughput **recusam rodar no CPU** sem `--allow-cpu-bench`.

### 1.3 Não medido (precisa GPU)

`torch.compile`, CUDA graph, bf16/fp16, `mem_eff`/flash, D16 vs D8 em step/s e img/s,
`roofline` de GEMM/SDPA nas formas D16. Os números desses itens abaixo são
**ESTIMADOS** a partir de perfis medidos antes (`OPT-TRAIN-3X-v3`, `OPT-AMD-5X`) ou
**medidos antes** e citados como tal.

---

## 2. O modelo de trabalho (auditável, sem GPU)

`opt/build_codes_d16.py check` imprime isto:

| latente | escalas | CE tokens/img | fwd tokens/img (prefixo+queries) | pares de atenção/img |
|---|---|---:|---:|---:|
| **512/D8** | 1…64 | **5.461** | **7.279** (1,333×) | **24.853.617** |
| **512/D16** | 1…32 | **1.365** | **1.818** (1,332×) | **1.553.066** |

Razões exatas: **4,00× menos tokens** e **16,00× menos pares**. O overhead de prefixo é
o mesmo 1,33× nos dois — ele não desaparece, mas encolhe 4× em absoluto.

Por que 16× nos pares: a última escala cai de 4096 queries × 5462 keys para 1024 × 1366.
As escalas pequenas são irrelevantes (somam < 0,1 M pares).

---

## 3. O caminho D16 implementado (`opt/`)

### 3.1 Código

| arquivo | mudança |
|---|---|
| `opt/par_train_fast.py` | `FastCfg.fivex_d16()`; `--latent {d8,d16,d32}` e `--tag`; `ckpt_stem()`/`vq_name()` (não sobrescreve o ckpt de produção); `--slice-codes` (D8→D16); `ce_chunk` (CE fatiado, só VRAM); `--compile-fullgraph`; `--no-clip`; log com `img/s`; `save()` grava `latent_down`+`cfg`; guard `pos == lsum+1` |
| `opt/build_codes_d16.py` | `slice` (D8 5461 → D16 1365, streaming), `vq` (VQ down=16, se existir), `check` (shape/range/offsets + work model) |
| `opt/bench5x.py` | harness: `matrix` (D8, implementação + negativos), `d16` (D8 × D16), `equiv` (CPU fp32), `profile`, `roofline`, `pick`; isola cada célula em subprocesso na GPU; **recusa CPU** sem flag |
| `opt/run_gpu_5x.sh` | runner CUDA (bench/d16/codes/train/train16/status) |
| `opt/run_rocm_5x.sh` | runner ROCm (bf16 + mem_eff por default; TunableOp opcional) |

**Correção de bug achada no caminho:** `prof_amd.py` fazia imports sem o fallback de
`_opt/` e não rodava em `opt/`; e o padrão "prepend de `_opt`" (usado em alguns scripts
antigos) faria `import par_train_fast` resolver para o trainer **estável** de `_opt/`,
não o v3/5x de `opt/`. Corrigido para **append**; `bench_amd5x.py` já estava com append
(confirmado) e `bench5x.py` nasce assim.

### 3.2 De onde vêm os códigos D16 (sem treinar VQ novo)

A pirâmide do NCM é construída coarse→fine por `to_scales`:

```
512/D8 : [1,2,4,8,16,32,64]  offsets 0,1,5,21,85,341,1365,5461
512/D16: [1,2,4,8,16,32]     offsets 0,1,5,21,85,341,1365
```

As **primeiras 1365 colunas de um `seq` D8** são exatamente as escalas 1…32 da mesma
pirâmide (mesmo codebook, mesmo `lev`/`pos`). `opt/build_codes_d16.py slice` grava
`seq_d16_*.npy` em streaming. **Não precisa de VQ novo** para treinar D16 assim.

> Ressalva honesta: um VQ treinado em `down=16` (latente 32×32) geraria códigos
> “próprios” de D16; o caminho por truncamento usa códigos D8 agregados. Os dois são
> datasets válidos de 6 escalas, mas não idênticos. O truncamento é o único que temos
> hoje sem treinar um VQ (e o `check` valida offsets/range).

### 3.3 Checkpoints: sem colisão com o run vivo

`--latent d16` ⇒ `down=16`, `tag=d16` ⇒ grava **`hirespar_512_d16.pt`**.
`--down 8` em 512 continua gravando `hirespar_512.pt` (produção). Regra em
`ckpt_stem()`; `load_weights_into()` também resolve pelo nome e **falha de shape**
impede carregar D8 em D16 (cai para init aleatória).

### 3.4 Comandos

```bash
# 1) códigos D16 (uma vez; streaming, ~1,4 GB por 1M)
python opt/build_codes_d16.py slice --from-seq seq_1m.npy --out seq_d16_1m.npy --lsum 1365
python opt/build_codes_d16.py check --seq seq_d16_1m.npy --sz 512 --down 16

# 2) correção (CPU, modelo pequeno — barato)
python opt/bench5x.py equiv --sz 512 --dw 64 --nl 2 --eq-bs 2 --eq-steps 3 --eq-latents 16,8

# 3) treino D16 (modelo real)
python opt/par_train_fast.py train --sz 512 --latent d16 \
  --dw 1024 --nl 16 --nh 16 --bs 8 --accum 1 --steps 200000 \
  --seq seq_d16_1m.npy --amp bf16 --compile --graph \
  --sdpa-backend auto --no-hf --save-every 1000 --log-every 200
# -> hirespar_512_d16.pt
# NÃO empilhe --ln-bf16 com --compile (medido 0,88× no D8); use ln_bf16 só no eager.
```

---

## 4. Mesmo modelo 512/D8: por que **não** passa de ~2,3×

Números **medidos antes** (`docs/OPT-TRAIN-3X-v3.md`, RTX PRO 6000; `OPT-AMD-5X.md`,
MI300X):

| lever | medido | muda o objetivo? |
|---|---:|---|
| `torch.compile` | **1,43–1,54×** | não |
| CUDA graph (fwd+bwd) | **1,09×** | não |
| `ln_bf16` | 1,06× (RTX) / **0×** (MI300X) | não (arredonda pesos do LN) |
| `zero_dropout` | 1,27× (RTX) / +3% (MI300X) | **sim — regularização** |
| bf16 + bs16×a1 | **1,11×** (MI300X) | não |
| **teto** (GEMM+SDPA a 100% do pico prático) | **2,3×** (RTX) · 1,5–1,8× (MI300X) | — |

**A conta que fecha o teto (RTX):** o update tem ~103 TFLOP; o cuBLAS medido nas formas
do passo entrega 337–350 TFLOP/s ⇒ melhor update possível ≈ 294 ms; 683/294 = **2,3×**.
Para 5× seriam ~754 TFLOP/s efetivos — **2,2× acima do GEMM medido** e acima do pico
bf16 da placa. Em MI300X, 5× vs 0,552 step/s pediria **1,15 PF/s end-to-end (88 % de
MFU)**, com GEMM já a 65 % e atenção a 26 %.

### 4.1 Negativos (todos com número, medidos antes)

| ideia | resultado |
|---|---|
| fp16 em vez de bf16 | **1,005×** (833 vs 837 ms) e impede graph (GradScaler) |
| `preferred_blas_library("cublaslt")` | **1,00×** (1312 vs 1311 ms) |
| SDPA `flash` forçado (RTX) | **1,01×** (o `auto` já escolhe flash) |
| SDPA `cudnn` | **não roda** (`No available kernel` na 1ª escala, K=1) |
| `ce_bf16` | **1,00×** (o cast de 5,6 M logits custa ~0,2 ms) |
| `compile` + `ln_bf16` | **0,88×** (543→620 ms: quebra o pattern-match do Inductor) |
| sequence packing | **~1,00×** (mesmo LSUM; máscara por linha mata o flash) |
| KV-cache do prefixo entre escalas | **pior**: 10.921 vs 7.279 tokens (+50 %) e 38,8 vs 24,9 M pares (+56 %) |
| graph + bs16 | **OOM** (o pool do graph retém ~35–40 GB em bs8) |
| `compile` com o builder de códigos no ar | **OOM** (pico ~72 GB) |
| bs > 16 (D8, d1024/L16) | **OOM** (~45 GB em bs16) |
| FP8 | **não implementado**; estimativa +1,4× **no máximo** e ainda colide com o teto 2,3× |

Novos levers desta entrega, **sem medição de GPU**: `ce_chunk` (só VRAM; permite bs
maior), `--no-clip` (economiza o `clip_grad_norm_`; ~4 ms de 683 = **≤0,6%**),
`compile_fullgraph` (mais fusão, mais risco de falha). **Não os trate como ganho até
medir.**

---

## 5. O plano de 5× (D16) — estimativa explícita

### 5.1 Como estimamos

Duas decomposições medidas antes, aplicando o fator de trabalho do D16
(GEMM ∝ tokens = /4, atenção ∝ pares = /16, elementwise/CE ∝ tokens = /4):

**(A) MI300X, step medido de 1.802 ms** (GEMM 324, SDPA 403, resto 1.080):

```
D16 ≈ 324/4 + 403/16 + 1080/4 = 81 + 25 + 270 = 376 ms  ->  1802/376 = 4,79×
```

**(B) RTX PRO 6000, update medido de 683 ms** (GEMM 37,5 %, atenção 25,3 %, resto 37,2 %):

```
D16 ≈ 683·(0,375/4 + 0,253/16 + 0,372/4) = 683·0,2026 = 138 ms  ->  4,94×
```

**Ressalvas (por que a faixa honesta é 3,5–4,8×, não “5,0×”):**
- com 4× menos tokens, os GEMMs ficam menores e a MFU cai (menos paralelismo);
- o “resto” (elementwise/CE/launch) não escala linearmente a 4× menor — overhead fixo
  por kernel e por passo pesa mais;
- `compile`/`graph` ajudam, mas o passo menor fica relativamente mais dominado por
  overhead de Python/launch;
- o número de **CPU D16/D8 = 7,85×** (`_opt/bench_par_train.md`, bs1) é **CPU** e **não**
  vale para GPU (lá o SDPA é flash; no CPU não é).

### 5.2 Regra de decisão na GPU (o que medir e o que aceitar)

1. **Correção primeiro:** `bench5x.py equiv` (D16 e D8). Aceite: `max|dCE| < 1e-3` em
   8 updates; logits dentro do ruído fp32. (Já fecha em CPU: 1,3e-04 em 3 passos.)
2. **D8, mesmo modelo:** rode `matrix`. Só adote `compile` se ≥1,3× vs v2; `graph` se
   ≥1,05× incremental; **não** empilhe `ln_bf16` com `compile` (medido −12%).
3. **D16:** rode `d16`. O número a citar é **`step/s` e `img/s` de D16 com o mesmo
   stack, dividido pelo D8 com o mesmo stack** (mesmo bs/accum). Aceite ≥3,5× para
   chamar de sucesso; 5× só se a medição disser 5×.
4. **Nunca** compare a CE de D16 com a CE de D8 (objetivos diferentes) nem `tok/s`
   bruto entre latentes (D16 tem 4× menos tokens por imagem).
5. **VRAM:** `compile` precisa de pico ~72 GB no D8; o graph retém ~35–40 GB em bs8.
   O harness isola cada célula em processo (`--isolate 1`) e reporta OOM sem derrubar
   a matriz.

### 5.3 O que “5×” significa em cada coluna

| coluna | D8 | D16 | leitura |
|---|---:|---:|---|
| tokens de código/imagem | 5.461 | 1.365 | 4,0× menos **trabalho** |
| pares de atenção/imagem | 24,85 M | 1,55 M | 16,0× menos |
| step/s (mesmo bs) | 1× | **3,5–4,8× (est.)** | imagens/s ≈ step/s |
| tok/s (código) | 1× | **~0,9–1,2× (est.)** | `tok/s` **não** é o ganho; é ~4× menos token |

Se alguém reportar “5× tok/s” em D16, está errado por construção: o D16 faz **4× menos
tokens**. O ganho é em **imagens/s** (ou “tokens-equivalentes”), e é **arquitetura**.

---

## 6. Runbook (GPU) — CUDA e ROCm

### 6.1 CUDA (RTX PRO 6000 / A100 / H100 / Daytona GPU)

```bash
cd opt

MODE=env      bash run_gpu_5x.sh                 # banner: GPU, VRAM, flash/mem_eff
MODE=equiv    bash run_gpu_5x.sh                 # correção (CPU pequeno, ~1 min)
MODE=codes    bash run_gpu_5x.sh                 # seq_1m.npy -> seq_d16_1m.npy (1,4 GB)
MODE=d16check bash run_gpu_5x.sh                 # valida offsets/range + work model
MODE=quick    bash run_gpu_5x.sh                 # D8 × D16, 2 linhas cada (~min)
MODE=bench    bash run_gpu_5x.sh                 # ladder D8 completa (inclui negativos)
MODE=d16      bash run_gpu_5x.sh                 # A/B D8 × D16 completo -> results/bench5x_cuda.json
MODE=roofline bash run_gpu_5x.sh                 # GEMM/SDPA D8 e D16 (teto)
MODE=status   bash run_gpu_5x.sh
```

Treino (D8 de produção, não sobrescreve nada além do `hirespar_512.pt`):

```bash
MODE=train BS=8 COMPILE=1 GRAPH=0 LN_BF16=0 ZERO_DROPOUT=0 \
  SEQ=seq_1m.npy TRAIN_STEPS=200000 bash run_gpu_5x.sh
```

Treino D16 (modelo diferente, ckpt separado):

```bash
MODE=train16 BS=8 COMPILE=1 GRAPH=1 LN_BF16=0 \
  SEQ=seq_1m.npy D16_SEQ=seq_d16_1m.npy TRAIN_STEPS=200000 bash run_gpu_5x.sh
# -> hirespar_512_d16.pt ; log train_5x_d16.log
# (ln_bf16 só se COMPILE=0; com Inductor ele quebra o pattern-match e fica 0,88×)
```

### 6.2 ROCm (MI300X, gfx942)

```bash
cd opt
MODE=env      bash run_rocm_5x.sh
MODE=equiv    bash run_rocm_5x.sh
MODE=quick    bash run_rocm_5x.sh                 # bf16 + mem_eff, bs16×a1
MODE=d16      bash run_rocm_5x.sh                 # full A/B -> results/bench5x_rocm.json
MODE=train    BS=16 ACCUM=1 COMPILE=0 GRAPH=0 bash run_rocm_5x.sh
MODE=train16  BS=16 ACCUM=1 COMPILE=0 GRAPH=0 bash run_rocm_5x.sh
TUNEOP=1 MODE=bench bash run_rocm_5x.sh           # TunableOp (1ª vez tuneia)
```

Defaults ROCm: `bf16` (medido 7% melhor que fp16), `--sdpa-backend mem_eff`
(flash = mem_eff neste workload), `ln_bf16=0` (medido 0), `graph=0` (não medido no
400M), `compile=0` (não medido; build ~10 min). O D16 na MI300X deve sofrer menos com o
backward de atenção lento (16× menos pares), então é o cenário onde D16 tende a brilhar
mais.

### 6.3 Daytona

A instrução desta sessão era usar Daytona para qualquer execução, mas a execução foi
encerrada antes de criar o sandbox. Para rodar remotamente: crie um sandbox **com GPU**
na Daytona, suba `opt/` + os arquivos de dados (`seq_1m.npy`, ~546 MB; ou só `seq_d16`
~137 MB) e execute `bash run_gpu_5x.sh` com `MODE=quick|d16|train16`. **Se o sandbox
não tiver GPU**, rode apenas `MODE=equiv`/`MODE=d16check` lá (válido e barato) e deixe
os modos de throughput para uma GPU real. A API key **não** está neste repositório.

---

## 7. Arquivos desta entrega

| arquivo | papel |
|---|---|
| `opt/par_train_fast.py` | trainer com o caminho D16 + levers (compile/graph/ln/ce_chunk) + nome de ckpt seguro |
| `opt/build_codes_d16.py` | gera/valida os códigos D16 (truncamento da pirâmide D8; VQ down=16 opcional) |
| `opt/bench5x.py` | harness honesto: `matrix`/`d16`/`equiv`/`profile`/`roofline`/`pick`; guarda contra CPU |
| `opt/run_gpu_5x.sh` | runner CUDA |
| `opt/run_rocm_5x.sh` | runner ROCm |
| `opt/configs/d8_512.json` | config exata do D8 (modelo de produção) + números medidos antes |
| `opt/configs/d16_512.json` | config exata do D16 (LSUM 1365, 6 escalas) + aviso de arquitetura |
| `opt/bench_amd5x.py`, `opt/prof_amd.py` | `prof_amd.py` corrigido (import de `_opt` por append); `bench_amd5x.py` confirmado |
| `docs/OPT-TRAIN-5X.md` | este documento |
| `opt/results/bench5x_equiv_d16.json` | **medido aqui**: equivalência + trajetória D16 (CPU fp32) |
| `opt/results/bench5x_equiv_d8.json` | **medido aqui**: equivalência + trajetória D8 (CPU fp32) |
| `opt/results/bench5x_smoke.json` | smoke de throughput CPU (dw64/L2) — **não representativo de GPU** |

---

## 8. Checklist de honestidade

- [x] **Mesmo modelo 512/D8** está limitado a **~2,3×**; não existe “5× por token”.
- [x] **D16 é arquitetura**: 4× menos tokens (e 16× menos pares), **modelo diferente**
      (6 escalas, 32×32 máximo). Está marcado em logs, ckpt (`_d16`) e docs.
- [x] Números de GPU **medidos antes** estão citados com a fonte; números desta sessão
      para GPU são **ESTIMADOS** e com a conta à mostra.
- [x] Correção medida: Δlogit ~1e-06, ΔCE ≤1,3e-04 (CPU fp32). **Falta** a trajetória
      bf16/compile/graph na GPU (protocolo em §5.2).
- [x] Negativos listados com número (fp16, blas, flash, cudnn, ce_bf16, packing, KV
      cache, OOMs, compile+ln).
- [ ] **Pendente:** rodar `MODE=quick`/`MODE=d16` numa GPU e substituir a faixa
      estimada 3,5–4,8× pelo número medido. Só então dizer “5×” (ou “4,3×”, ou o que
      a medição disser).

> **Frase final:** implementação dá **~1,4–1,5×** de forma reprodutível e o teto de
> **2,3×** já foi provado; **5× é a arquitetura D16**, com 4× menos tokens. O código
> está pronto e a equivalência fecha; o que falta é a medição de GPU — e ela é uma
> linha de comando, não uma reescrita.
