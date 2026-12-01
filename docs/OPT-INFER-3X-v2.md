# OPT-INFER-3X-v2 — inferência do NCM: até onde dá para acelerar (números honestos)

> **Missão:** acelerar a **inferência do NCM** (o caminho **paralelo prefix-LM** — `ParGen`,
> 1 escala por forward) em **≥3× sobre o melhor caminho atual**, **sem mudar a saída
> numérica** (paridade de códigos em greedy).
>
> **Entregável de código:** `_opt/fast4.py` (`ParGen4` + `GraphParGen4`) e
> `_opt/bench_fast4.py` (benchmark reproduzível, CPU **e** GPU) + `_opt/run_gpu_3x.sh`.
> Tudo **aditivo**: não alterei `_opt/scale_par.py`, `_opt/scale_par_fast.py`,
> `_opt/fast3.py`, `_opt/infer_opt.py` nem `train/*`.
>
> ## TL;DR (o que é verdade, sem inflar)
>
> | pergunta | resposta |
> |---|---|
> | **Deu 3× na CPU deste PC?** | **NÃO — e 3× é fisicamente impossível aqui.** Medido **1,36–1,58×** (geração, 1024px) e **1,07–1,10×** (fim-a-fim). |
> | **Por quê?** | A geração faz **53,4 GFLOP/imagem fixos** (matmul + atenção — o trabalho não depende da implementação). O pico **sustentado** de matmul deste laptop é **59–89 GFLOPS** ⇒ piso **0,60–0,90 s**. 3× vs `ParGen` (1,57 s) exigiria **0,52 s = 102 GFLOPS sustentados** — acima de tudo que o hardware entregou. Teto absoluto: **~2,1–2,6×**. |
> | **E no fim-a-fim (códigos + decoder VQ)?** | Teto **~1,2×**: o **decoder VQ** é **76–84%** do tempo a 1024px e já roda no pico de conv (Winograd). |
> | **O caminho novo é mais rápido que o `FastParGen` que já existia?** | **Empata** (ABBA: razão mediana **1,06**, min 1027 vs 1056 ms). Os dois ficam em **~1,2–1,7× vs `ParGen`**. |
> | **Existe 3× de verdade?** | **SIM, na GPU** — e já foi medido em A10G: **5,22× na geração** / **4,49× fim-a-fim** vs `ParGen` (`docs/RELATORIO-PROFILING.md`), com **100% dos códigos idênticos**. É **implementação** (CUDA graphs + bf16), não arquitetura (`AGENTS §0.0`). |
> | **O que este trabalho acrescenta?** | (1) `GraphParGen4` = CUDA graphs por escala **com batch** + passo opcional via Inductor; (2) benchmark único com **paridade + ms/img + codes/s + e2e + roofline normalizado**; (3) a **prova quantitativa do teto** da CPU. |
> | **Paridade numérica** | `code match = 1.000000`, `max|Δlogit| = 5,7e-06` (ordem de redução fp32), **PSNR = ∞ / MAE = 0**. |

---

## 1. O que a inferência do NCM realmente computa

O NCM correto é **prefix-LM paralelo** (`_opt/scale_par.py::ParGen`): o prefixo (escalas
grossas, causal) e as *queries* (escala atual, upsampled do nível anterior) veem todo o
prefixo, e **uma escala inteira sai num único forward**. Para 1024px
(`DOWN=32`, `G=32`) são **6 forwards**:

```
escalas = [1, 2, 4, 8, 16, 32]        LSUM = 1+4+16+64+256+1024 = 1365 códigos
```

Trabalho por imagem (medido com `torch.utils.flop_counter` + contagem analítica da
atenção, que o FlopCounter não decompõe):

| componente | GFLOP / imagem (1024px) |
|---|---:|
| matmuls contadas (qkv + out + MLP + head) | **39,07** |
| atenção (2 matmuls por par query-key, 6 camadas) | **14,33** |
| **total** | **53,40** |

Isso é **fixo**: qualquer caminho correto (mesmos pesos, mesmos códigos greedy) faz esse
trabalho. Acelerar = rodar mais perto do pico do hardware e/ou cortar overhead de
despacho/Python — **não** cortar FLOPs (só ~6% seria possível com cache de K/V do prefixo,
§7).

---

## 2. O que o caminho novo faz (`_opt/fast4.py`)

`ParGen4` herda `ParGen` e troca **como** as mesmas operações são executadas:

| # | otimização | efeito medido | exato? |
|---|---|---|---|
| 1 | **Embeddings fundidos**: `PL[escala] = lev + pos` pré-computado no `init` ⇒ `tok(x) + PL` (1 lookup + 1 soma) em vez de 3 lookups + 2 somas | **<2% na CPU** (não distinguível do ruído); no GPU corta ~6 despachos/escala (lá o gargalo é kernel) | sim |
| 2 | **SDPA prefix-LM** (`encoder_sdpa`): prefixo `is_causal=True`; queries = SDPA **sem máscara** sobre `[prefixo ∪ queries]` — é *exatamente* a máscara block-causal do `ParGen` | **1,2–1,6× vs `ParGen`** (é o grosso do ganho, e já existia no `scale_par_fast`) | sim (Δ ~1e-6) |
| 3 | **LN+head só nas queries** (LN e head são por-token) | ~1% na escala final | sim (bit-idêntico) |
| 4 | **`GraphParGen4`** (GPU): 1 `torch.cuda.CUDAGraph` **por escala**, `B` fixo, buffers de entrada estáticos ⇒ `replay()` puro | alvo: matar guardas/dynamo; o gargalo real é ~900 kernels de 5 µs/geração | sim |
| 5 | **`compile_=True`** (GPU, opcional): passo passa pelo **Inductor** (`max-autotune-no-cudagraphs`) **antes** da captura ⇒ funde LN/residual/GELU nos epílogos dos GEMMs | **experimental** (não medido: sem GPU aqui) | sim |
| 6 | **Batch `B`** (GPU): as ~900 kernels/geração são amortizadas em `B` imagens | ganho de **throughput** (ms/img), não de latência | sim |
| 7 | **Decoder VQ**: no GPU usa `FusedVQ` do `fast3` (Upsample+Conv → sub-pixel, fp16 + `channels_last`) | 48,4 → 11,4 ms em A10G (histórico) | 70 dB vs fp32 |

**O que o `fast4` NÃO é:** não é um algoritmo "3× mais barato". O salto grande
(O(L²) forwards → 6 forwards) já estava no `ParGen`; o SDPA já estava no
`scale_par_fast`; os CUDA graphs manuais já estavam no `fast3`. O valor novo:
**batching no caminho de GPU**, **Inductor dentro do grafo**, e **paridade + roofline
automatizados** num único comando.

---

## 3. Resultados REAIS na CPU (este PC)

**Hardware:** Intel **Core i5-7200U** (2 núcleos / 4 threads, 15 W), Windows 11,
`torch 2.12.0+cpu`, **sem CUDA**. `torch.compile`/Inductor **falha**
(`Compiler: cl is not found` — sem MSVC). Pesos: `migueldbsfnz/ncm-vision`
`hirespar_1024.pt` (**step 19000**) + `hiresvq_1024.pt` e `hirespar_256.pt` (step 6000)
+ `hiresvq_256.pt`; ~11–12M params, `d=384, L=6`.

### 3.1 Metodologia (importante — esta máquina varia 2,4×)

Neste laptop o **mesmo** `ParGen` foi medido entre **1,23 s e 4,38 s** conforme
turbo/térmica/contenção (havia outros processos Python na máquina durante parte dos
testes). Para não mentir:

* **Rodadas intercaladas** com **ordem rotacionada** a cada rodada (o 1º medido pega a CPU
  mais fria; ordem fixa viciaria o resultado). `rounds = 8–30`.
* Reporto **min** (melhor caso, menos contaminado) **e mediana**; e a **razão pareada**
  por rodada como contraprova.
* O `--roofline` mede o **pico de matmul na mesma rodada** e imprime o **% do pico**, que
  é a única comparação robusta a throttling.
* Um teste **ABBA** dedicado (8 quádruplas) compara `fast_par` vs `pargen4` com a deriva
  térmica cancelada.

### 3.2 1024px, batch 1 (12 rodadas) — `_opt/bench_fast4_1024_b1_cpu.json`

| caminho | min ms/img | mediana ms/img | códigos/s (min) | vs `scale_par` (min / pareado) |
|---|---:|---:|---:|---:|
| **`scale_par`** (`ParGen`, fp32) — *melhor caminho atual* | **1567** | 1988 | **871** | 1,00× |
| `fast_par` (`FastParGen`, SDPA) | 990 | 1235 | 1379 | **1,58× / 1,48×** |
| **`pargen4` (novo)** | **1153** | 1475 | **1184** | **1,36× / 1,44×** |
| decoder VQ fp32 (1024²) | 5022 | — | — | — |

**Fim-a-fim** (geração + VQ): `scale_par` **6589 ms/img** → `pargen4` **6174 ms** =
**1,07×**; `fast_par` 6011 ms = **1,10×**. O decoder é **76–84%** do total (depende do
caminho de geração: 5022 ms de VQ).

> O `pargen4` empata com o `fast_par` (ABBA: razão mediana **1,06** [0,85–2,15], min
> 1027 vs 1056 ms). **Não há ganho real de um sobre o outro** — ambos são o mesmo
> algoritmo com SDPA.

### 3.3 1024px, batch 8 (4 rodadas) — `_opt/bench_fast4_1024_b8_cpu.json`

| caminho | ms / imagem | códigos/s | vs `scale_par` (min / pareado) |
|---|---:|---:|---:|
| `scale_par` | 1269 | 1076 | 1,00× |
| `fast_par` | 735 | 1858 | **1,73× / 1,70×** |
| **`pargen4`** | **754** | **1811** | **1,68× / 1,73×** |

No CPU o batch **ajuda** (GEMMs maiores ⇒ melhor uso do MKL): `pargen4` 1153 → **754
ms/img** = **1,53× por imagem**. Mesmo assim, longe de 3×.

### 3.4 256px, batch 1 (12 rodadas) — `_opt/bench_fast4_256_b1_cpu.json`

| caminho | min ms/img | mediana | códigos/s | vs `scale_par` (min / pareado) |
|---|---:|---:|---:|---:|
| `scale_par` | 359 | 622 | 949 | 1,00× |
| `fast_par` | 285 | 555 | 1195 | **1,26× / 1,31×** |
| **`pargen4`** | **295** | 477 | **1154** | **1,22× / 1,14×** |
| decoder VQ fp32 | 328 | — | — | — |
| **fim-a-fim** | 688 → **614–624** | — | — | **1,10–1,12×** |

A 256px a atenção é só **8%** dos FLOPs (0,90 de 10,69 GFLOP) ⇒ o SDPA rende menos
(**1,2×**) do que a 1024px (onde é 27% do trabalho ⇒ **1,4–1,6×**).

**Não medi o baseline AR** (`sample_baseline`, sem KV cache): a 1024px seria **horas**
nesta CPU. O número histórico a 256px é **142,5 s/img** (`docs/RELATORIO-INFER-OPT.md`)
⇒ o `pargen4` é **~480×** mais rápido que o AR ingênuo. Isso **não** é o alvo do pedido
(o alvo é o melhor caminho, `ParGen`).

---

## 4. Prova de que a saída é a mesma

```
$ python _opt/bench_fast4.py equiv --sz 1024 --n 4
ParGen vs ParGen4 : code match=1.000000  max|dlogit|=5.722e-06
PSNR imagem ParGen4 vs ParGen: inf dB (mae 0.00e+00)
```

* **100% dos códigos greedy idênticos** (256 e 1024, n=4, `manual_seed(0)`).
* `max|Δlogit| = 5,7e-06` — **ordem de redução** fp32 (SDPA vs máscara densa); nenhum
  `argmax` muda.
* Imagem: **PSNR ∞ / MAE 0** (códigos idênticos ⇒ decode idêntico).
* Teacher-forced por escala: `ParGen` (máscara aditiva `-inf`) **vs** `ParGen4` (SDPA +
  embeddings fundidos) → `max|Δlogit| = 5,7e-06`, `argmax agreement = 1,000000`.
  São implementações **diferentes** da mesma semântica, então a checagem é real.

---

## 5. Por que 3× é **impossível** nesta CPU (a conta)

**Passo 1 — trabalho fixo:** **53,40 GFLOP** por imagem a 1024px (§1).

**Passo 2 — pico real do hardware (medido):**

| medida | GFLOPS |
|---|---:|
| matmul 1024³, **1ª** execução (turbo de burst) | **128–150** |
| matmul 1024³, **40 repetições** (regime sustentado) | **56–89** (mediana ~78) |
| matmul 1024³, mediana de 5 após 8 warmups (in-run) | **59–77** |
| shapes do modelo isoladas (1366×384×1152, etc.) | 87–137 (burst) |

**Passo 3 — piso e teto:**

```
piso = 53,40 GFLOP / 89 GFLOPS (melhor sustentado medido) = 0,60 s/imagem
piso = 53,40 GFLOP / 72 GFLOPS (típico nas rodadas)       = 0,74 s/imagem

ParGen (baseline) = 1,57 s/imagem
  3× exigiria 0,523 s  =>  102 GFLOPS SUSTENTADOS  >  89 medidos  =>  IMPOSSÍVEL
  teto absoluto (100% do pico sustentado, zero overhead) = 1,57 / 0,60 = 2,6×
  teto realista (~80% do pico típico)                   = 1,57 / 0,74 = 2,1×
```

**Passo 4 — onde estamos:** `pargen4` = **1,03–1,15 s** = **46–52 GFLOPS efetivos** =
**52–58% do melhor pico sustentado (89)** — ou, contra o pico medido **na mesma rodada**
(59–77), **79–91%**. O que sobra é *pointwise*/cópia. Perfil de uma geração (modo
amostragem; em greedy some o `multinomial`): `addmm` **55%**, atenção **27%**, `copy_`
4%, `gelu` 3%, `add` 2%, LayerNorm 2%, `cat` 1%. Zerar **tudo** isso daria no máximo
**1,35×** adicional ⇒ **~2,4×** vs `ParGen` (e é irreal: não dá para eliminar
GELU/LN/cópias mantendo a matemática).

**Passo 5 — fim-a-fim é pior:** o decoder VQ a 1024px faz **419,6 GFLOP** (contagem
ingênua; Winograd reduz) em **5,0 s** ⇒ **84 GFLOPS ingênuos**, **acima do pico de
matmul** (está no pico de conv). Ele é **76–84%** do e2e. Mesmo com a geração
**instantânea**, o e2e cairia só de 6,59 s para ~5,02 s (**1,3×**). Com a geração no
piso, o e2e fica em **~1,2×**.

**Conclusão dura:** neste PC, **1,36–1,58× (geração) e 1,07–1,10× (e2e) é ~o máximo
honesto**; 3× não existe sem trocar o hardware (GPU) — ou sem mudar a matemática
(quantizar o decoder, `gelu(approximate='tanh')` etc.), o que **quebraria a paridade**.

---

## 6. Onde o 3× **é real**: GPU

Tudo abaixo é **histórico medido em A10G** (`docs/RELATORIO-PROFILING.md` — mesmos pesos,
mesma máquina, CUDA events), **não** medido por mim (este PC não tem GPU):

| caminho (A10G, 1024px, B=1) | geração | codes/s | vs `ParGen` |
|---|---:|---:|---:|
| `ParGen` fp32 | 21,19 ms | 64 431 | 1,00× |
| `FastParGen` `compile(reduce-overhead)` bf16 | 6,76 ms | 202 083 | 3,14× |
| **`GraphParGen` bf16-weights** (CUDA graph manual) | **4,06 ms** | **336 492** | **5,22×** |

| decode VQ | ms | vs fp32 |
|---|---:|---:|
| fp32 | 48,38 | 1,00× |
| fp16 + `channels_last` + Inductor | 13,96 | 3,47× |
| **`FusedVQ`** (Upsample+Conv → sub-pixel) | **11,44** | **4,23×** |

| fim-a-fim | ms | vs baseline |
|---|---:|---:|
| `ParGen` + VQ fp32 | 69,57 | 1,00× |
| **`GraphParGen` bf16w + `FusedVQ`** | **15,50** | **4,49×** |

Paridade: **100% dos códigos idênticos** e **PSNR ∞** também com pesos bf16.

**Por que o `pargen4` deve ir além no GPU:** em B=1 o gargalo **não é FLOP** — são
**~900 kernels de ~5 µs** por geração (kernel médio 5,8 µs, MFU 8,5%, 56% do tempo em
*gaps*). Duas alavancas novas:

1. **Batch (`B=8`)**: a mesma contagem de kernels serve 8 imagens ⇒ o overhead
   *por-kernel* cai ~8×. Alvo: **≤1,4 ms/img** (≥3× **por imagem** vs os 4,06 ms de B=1).
   ⚠️ É ganho de **throughput**, não de latência.
2. **Inductor dentro do CUDA graph** (`--compile`): funde LN/residual/GELU nos epílogos
   ⇒ menos kernels por camada. **Experimental** — se a captura falhar, o bench marca a
   variante como FALHOU e continua (o `graph4` puro é o caminho já validado do `fast3`).

### Como rodar na RTX PRO 6000 (1 comando)

```bash
# no sandbox com GPU + internet (baixa os pesos do HF sozinho)
bash _opt/run_gpu_3x.sh

# ou apontando para pesos locais (hiresvq_1024.pt / hirestx_1024.pt / hirespar_1024.pt)
bash _opt/run_gpu_3x.sh /caminho/dos/pesos
```

Equivalente manual:

```bash
python _opt/bench_fast4.py equiv --sz 1024 --n 8
python _opt/bench_fast4.py bench --sz 1024 --batch 1 --rounds 5 --gpu --compile --bf16-weights --roofline
python _opt/bench_fast4.py bench --sz 1024 --batch 8 --rounds 5 --gpu --compile --bf16-weights --roofline
python _opt/bench_fast4.py bench --sz 256  --batch 1 --rounds 5 --gpu --compile --bf16-weights --roofline
```

O que olhar: em B=1, `graph4+inductor` vs `scale_par` (esperado **~4–5×**, cf. tabela
acima); em B=8, o **`ms/img`** de `graph4` — é aí que o **3× por imagem** deve aparecer.
O `--roofline` imprime o pico medido **na mesma rodada** e o `% do pico`.

---

## 7. Limites e o que **não** foi feito

1. **Cache de K/V do prefixo** (exato): o prefixo é recalculado em cada escala; somando os
   tokens, **1706 vs 1822** token-forwards ⇒ só **~6%** de FLOPs a menos. Não implementei:
   6% não paga a complexidade/risco (dois regimes de atenção + cache por camada) e não
   muda a conclusão.
2. **Contagem de kernels no GPU** é o gargalo real em B=1. O próximo passo é
   megakernel/fusão de camadas (fora do PyTorch eager) ou TensorRT.
3. **Decoder VQ (CPU)**: 76–84% do e2e e no pico de conv. Só cai com quantização
   (int8/fp16) — **quebra a paridade** — ou com um decoder mais raso (muda o modelo).
4. **AMP no CPU**: medido e **descartado** — bf16 no CPU é **5–30× mais lento** (sem
   AVX512-BF16); ex.: `FusedVQ` bf16 = 60,7 s vs 4,6 s fp32. Inductor **não compila** no
   Windows aqui (`cl` ausente), confirmado.
5. **`--compile` (Inductor) no GPU**: implementado, **não medido** (sem GPU).
6. **`fast4` vs `scale_par_fast`**: **empate** na CPU. Quem já usa `scale_par_fast` não
   ganha velocidade com o `fast4` — ganha o caminho de GPU com batch e o bench com
   paridade/roofline embutidos.

---

## 8. Arquivos

| arquivo | conteúdo |
|---|---|
| `_opt/fast4.py` | `ParGen4` (embeddings fundidos + SDPA + buffers), `GraphParGen4` (CUDA graphs por escala, batch, Inductor opcional), `verify()` |
| `_opt/bench_fast4.py` | bench CPU/GPU: `scale_par` / `fast_par` / `pargen4` / `graph4[+inductor]` / `ar_cache` / `baseline_ar`, VQ fp32 vs `FusedVQ`, e2e, paridade, roofline |
| `_opt/run_gpu_3x.sh` | roda tudo no GPU (equiv + B=1 + B=8 + 256) |
| `_opt/bench_fast4_1024_b1_cpu.json` | resultado bruto CPU 1024px B=1 (12 rodadas) |
| `_opt/bench_fast4_1024_b8_cpu.json` | resultado bruto CPU 1024px B=8 (4 rodadas) |
| `_opt/bench_fast4_256_b1_cpu.json` | resultado bruto CPU 256px B=1 (12 rodadas) |
| `_opt/bench_fast4_*_cpu.log` | log bruto das medições |
| `_opt/w/` | pesos baixados do HF (ignorado pelo git: `*.pt`) |

**Não alterados:** `_opt/scale_par.py`, `_opt/scale_par_fast.py`, `_opt/fast3.py`,
`_opt/infer_opt.py`, `train/*`, `cloud/*`.

---

## 9. Reproduzir (CPU, este PC)

```powershell
# pesos (uma vez): ~45 MB cada, do dataset público HF
python -c "from huggingface_hub import hf_hub_download as d; [d('migueldbsfnz/ncm-vision', n, repo_type='dataset', local_dir='_opt/w') for n in ('hiresvq_1024.pt','hirestx_1024.pt','hirespar_1024.pt','hiresvq_256.pt','hirestx_256.pt','hirespar_256.pt')]"

$env:NCM_LOCAL_DIR = "$PWD\_opt\w"
python _opt/bench_fast4.py equiv --sz 1024 --n 4
python _opt/bench_fast4.py bench --sz 1024 --batch 1  --rounds 12 --roofline
python _opt/bench_fast4.py bench --sz 1024 --batch 8  --rounds 4  --no-vq --roofline
python _opt/bench_fast4.py bench --sz 256  --batch 1  --rounds 12 --roofline
```