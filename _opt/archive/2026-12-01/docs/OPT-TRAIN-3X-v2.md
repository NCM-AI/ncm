# OPT-TRAIN-3X v2 — acelerar o TREINO do NCM **paralelo** (prefix-LM)

> **Alvo:** o caminho de treino que **é** o NCM — `_opt/scale_par.py::cmd_train` →
> `par_ce_loss` → `ParGen.teacher_logits` (1 forward por escala, prefix-LM, 6–7 forwards).
> **Nada do que existia foi alterado**: o caminho novo é `_opt/par_train_fast.py`
> (biblioteca + trainer) e o A/B é `_opt/bench_par_train.py`.
>
> **Máquina das medidas:** PC **sem GPU** — Intel i5-7200U (2 núcleos/4 threads, **AVX2,
> sem bf16/AMX**), **8 GB**, Windows, `torch 2.12.0+cpu`, **sem `cl.exe`** ⇒
> `torch.compile` indisponível. A máquina estava **compartilhada** (outro agente rodando
> benchmark) em parte das medidas ⇒ todos os números são **CPU-time do processo**
> (`time.process_time`, min de N iterações) e as comparações são **intercaladas**
> (`baseline` e variante na mesma janela de carga, ordem alternada). Wall-clock é reportado
> à parte e é pessimista.

---

## 0. TL;DR — o que foi MEDIDO e o que é projeção

| # | caminho | o que muda | medido nesta máquina | honestidade |
|---|---|---|---|---|
| A | **baseline** `scale_par.par_ce_loss` + AdamW fp32 | — | **5,0–5,7 s/step** (bs 4, 256/D16, LSUM 341, d384/L6) | — |
| B | **novo** `par_train_fast` (mesma matemática) | máscara→SDPA split, attn-dropout 0, AdamW fused, emb incremental, head nas queries | **3,8–4,1 s/step → 1,31× (mediana)**; faixa **1,13×–1,45×** | **NÃO chega a 3×** (§4) |
| C | B **+ latent D16 (1365) em vez de D8 (5461)**, 512 | 4× menos tokens e ~16× menos pares de atenção | **7,85×** (38,2 s → 4,86 s/step, bs 1) | **muda o MODELO** (§6) |
| D | B em **GPU** (RTX 6000) | + bf16 + flash/SDPA + `torch.compile` + fused + batch | **projeção 3–4×** | **NÃO medido aqui** — script pronto (§5) |

**A frase honesta:** em **CPU sem tensor cores e sem compilador**, o teto da otimização de
*implementação* (mesma função, mesma trajetória) é **~1,3×** — porque o que sobra depois de
tirar dropout/máscara/otimizador é **GEMM real** (`24·d²` por token·camada) rodando a
~50–100 GFLOPS em 2 núcleos AVX2. O **3×+** exige (a) **bf16/tensor cores + `torch.compile`**
(**só GPU**) e/ou (b) **reduzir FLOPs** (latent mais grosso). (b) **muda o modelo** — não
chamo isso de "mesma trajetória".

---

## 1. Onde o tempo do caminho atual está (perfil real, CPU)

`python _opt/_probe_prof.py` → `torch.profiler`, 1 step (bs 8, 256/D16, LSUM 341, d384/L6):

| op | % do step | por quê |
|---|---:|---|
| `aten::mm` + `aten::addmm` | **41 %** | camadas lineares do trunk (qkv/proj/MLP) — **trabalho real** |
| `aten::bernoulli_` | **28 %** | **dropout nas probs de atenção** (`dropout=0.1` do `nn.TransformerEncoderLayer`) aplicado à matriz `(B,nh,L,L)` em **6 escalas × 6 camadas** por step |
| AdamW default + `clip_grad_norm_` | ~11 % | AdamW **não-fused** (50 ms p/ 0,44M params vs **6,2 ms** fused = **8×**) + clip |
| `bmm` + `_softmax` + `where`/`isneginf`/`all` + `fill_` | ~12 % | caminho **máscara aditiva**: `torch.triu(torch.full((T,T),-inf))` por escala, `softmax` denso e o `isneginf/all` que o `multi_head_attention_forward` roda para detectar causalidade |
| resto (layernorm, gelu, cat, copy) | ~8 % | inerente |

**41 % é irredutível** sem mudar o modelo. Os outros ~40 % são *implementação* — é aí que o
caminho novo ataca, e é por isso que ele **não** pode dar 10×.

---

## 2. O que o caminho novo muda (mesmo objetivo, execução diferente)

O objetivo é idêntico: **CE média sobre todos os tokens de todas as escalas**, com o mesmo
teacher-forcing do `ParGen` (prefixo causal; queries vêem o prefixo inteiro + as queries).
Prova numérica na §3.

| lever | antes (`ParGen`) | depois (`par_train_fast`) | efeito |
|---|---|---|---|
| **atenção** | máscara aditiva `(P+Q)²` materializada **por escala** + `nn.MultiheadAttention` | **2 SDPA**: prefixo `is_causal=True` + queries sem máscara sobre `[prefixo‖queries]` | nenhum tensor de máscara; kernel flash/mem-eff elegível; o **triângulo superior do bloco de prefixo** (que a máscara calculava e descartava) deixa de ser computado |
| **dropout de atenção** | 0,1 nas probs (softmax+dropout separados) | **0** (e o SDPA, se ficasse 0,1, já teria o dropout fundido) | mata o `bernoulli_` de 28 % (mesma decisão do `AGENTS §7.1`) |
| **head / CE** | `head(ln(h))` na sequência inteira e depois corta | `head(ln(h[:, P:]))` — só nas queries | −15…25 % dos FLOPs da head (≈1 % do step: neutro na prática) |
| **embedding do prefixo** | re-embeda `seq[:, :off]` em cada escala | **incremental** (cada código 1×) | menos lookups e `cat` |
| **upsample das queries** | `F.interpolate(float)` → `.long()` | `repeat_interleave` (fator 2, **inteiro**) | exato, sem tensor float intermediário |
| **otimizador** | `AdamW` default | `AdamW(fused=True)` (fallback automático) | **8×** no otimizador em CPU; +4 % no step em GPU (medido antes neste repo) |
| **precisão** | fp32 | **bf16** (ou fp16 + `GradScaler`) | tensor cores na GPU (**2,4–2,7×** medido antes neste repo) |
| **grafo** | eager | `torch.compile` opcional | +18 % (medido antes neste repo, GPU) |
| **batch** | fixo | `--bs` / `--accum` | throughput (tok/s) |

Cada lever é ligável por flag (`FastCfg`); a §4.2 mede cada um.

---

## 3. Prova: é a MESMA função e a MESMA trajetória

### 3.1 Logits e CE (eval, fp32, pesos reais `hirespar_256`)

| impl | max abs(Δlogit) | argmax agree | CE | ΔCE |
|---|---:|---:|---:|---:|
| `mask reimpl` (reimplementação do bloco) | **0.000e+00** | 1.000000 | 5.683486 | **+0.00e+00** |
| `sdpa` (split sem máscara) | 1.073e-06 | 1.000000 | 5.683486 | +0.00e+00 |
| `sdpa` + todos os levers | 1.073e-06 | 1.000000 | 5.683486 | +0.00e+00 |

- `mask reimpl` reproduz o `nn.TransformerEncoder` **bit a bit** ⇒ a reimplementação do bloco
  (norm_first → attn → residual → MLP → residual) está fiel (e valida o "baseline do A/B").
- `sdpa` difere só pela **ordem de acumulação** do kernel: Δlogit ~1e-6, **argmax 100 %
  igual**, ΔCE = 0.

### 3.2 Trajetória de treino (mesmos batches, mesmos pesos iniciais, 10 passos, bs 4)

| cenário | max abs(ΔCE) | CE@1 → CE@10 |
|---|---:|---|
| **dropout todo zerado** (equivalência exata) | **5,6e-04** | 5,7193 → 5,6292 (baseline) |
| **default do repo** (baseline com attn-dropout 0,1; novo com 0) | 3,9e-03 | 5,7195 → 5,6325 |

Curvas (dropout zerado — devem coincidir passo a passo):

```
baseline 5.7193 5.6863 5.7072 5.6839 5.6593 5.6412 5.6207 5.5799 5.6315 5.6292
fast     5.7191 5.6863 5.7073 5.6843 5.6590 5.6412 5.6212 5.5797 5.6314 5.6292
```

Leitura: com dropout zerado a diferença é **ruído de acumulação fp32** (5,6e-4 em 10 passos,
ampliado pelo AdamW); com o default a diferença é **dropout** (que é uma mudança deliberada
de regularização, a mesma do `AGENTS §7.1`), não de matemática.

---

## 4. Resultados medidos (CPU) — e por que 3× NÃO sai aqui

### 4.1 O ganho real (config final, repetido em células independentes)

| bs | baseline ms/step | fast ms/step | × | tok/s baseline → fast |
|---:|---:|---:|---:|---|
| 1 | 1672 | 1484 | 1,13× | 204 → 230 |
| 4 | 5219 | 3813 | **1,37×** | 261 → 358 |
| 8 | 9625 | 7391 | **1,30×** | 283 → 369 |
| 8 | 10656 | 8109 | **1,31×** | 256 → 336 |
| 16 | 21766 | 15016 | **1,45×** | 251 → 363 |

**Mediana 1,31×** (faixa 1,13–1,45 por ruído de ±10 % da máquina). O ganho **não** cresce
com o batch de forma monotônica: em bs pequeno o **overhead fixo** (otimizador, máscara)
pesa mais; em bs grande o step vira **GEMM-bound** e sobra menos para otimizar.

### 4.2 Escada de ablação (bs 4, 5 rounds, pares intercalados, cumulativo)

| variante | ms/step | ×baseline | leitura |
|---|---:|---:|---|
| baseline (`ParGen`) | 5016–5719 | 1,00 | — |
| `mask reimpl` (sanidade) | 5094 | 0,98 | a reimplementação **não** é mais rápida: bom, isola o resto |
| + **SDPA sem máscara** | 4641 | **1,15** | tira a máscara + o triângulo desperdiçado da atenção |
| + **attn dropout 0** | 4672 | **1,22** | +6 % sobre o SDPA (no caminho com máscara o dropout sozinho valia ~1,22 — aqui ele já está fundido) |
| + micro (emb/head/upsample) | 4688 | 1,21 | **neutro** (é ~1 % dos FLOPs; fica porque ajuda a GPU) |
| + **AdamW fused** | 4141 | **1,24** | +2–3 % no bs 4 |

Um único lever dá no máximo **1,22×**. A soma dos ganhos reais é ~1,3× — e é isso que o
benchmark mede.

### 4.3 Os tetos desta máquina (e o que foi medido)

1. **Sem tensor cores** ⇒ 41 % do step é GEMM em AVX2 (~50–100 GFLOPS em 2 núcleos).
2. **bf16 em CPU é um desastre**: `--amp bf16` deu **46.188 ms/step** vs **1.484 ms** em fp32
   (bs 1, mesmo config) = **31× mais lento** (o autocast cai em kernels de referência).
   ⇒ em CPU, `--amp none`; bf16 só na GPU.
3. **Sem `torch.compile`** (Windows sem `cl.exe`) ⇒ perde-se o +18 % do inductor; a linha
   `+ torch.compile` **só existe no A/B de GPU**.
4. **Memória**: o **baseline em 512/D8 não roda em 8 GB** — o processo morre
   (`rc=3221225477`, access violation) porque a máscara/atenção do último bloco é
   `(1,6,5461,5461)` ≈ **716 MB por camada** em fp32, várias cópias. O **caminho novo roda o
   mesmo D8** em ~1,5 GB (SDPA tiled, sem máscara, sem a matriz materializada). Isso é um
   ganho *de capacidade*, não só de tempo.

### 4.4 O que **não** dá ganho — resultado negativo, com número

- **“teacher-forcing por escala sem recomputar o prefixo”** (ideia nº1 do briefing): **não
  compensa**. O caminho atual processa `Σ(P_i+Q_i)` tokens = **1,333× LSUM** e
  `Σ(P_i+Q_i)²` pares de atenção = **1,28×** o necessário (medido, `--only model`):

  | config | LSUM | tokens (×LSUM) | pares máscara | pares necessários | × |
  |---|---:|---:|---:|---:|---:|
  | 256/D16 | 341 | 453 (1,33×) | 123.973 | 96.995 | 1,28× |
  | 512/D16 | 1365 | 1.818 (1,33×) | 1.987.198 | 1.553.066 | 1,28× |
  | 512/D8 | 5461 | 7.279 (1,33×) | 31.809.719 | 24.853.617 | 1,28× |

  Ou seja: o desperdício é **no máximo 1,33× em tokens / 1,28× em atenção** — e **não é
  capturável** com KV-cache: 1 passada causal da sequência inteira (5.461 tokens em 512/D8)
  + 1 passe por escala = **10.921 tokens** contra **7.279** ⇒ **pior**. Pior ainda: no
  `ParGen` o prefixo da escala *i* **não** é reproduzível a partir do passo *i−1* (lá as
  queries eram bidirecionais; aqui o prefixo é causal) ⇒ **não existe cache válido**.
  Por isso o caminho novo **mantém os 6 forwards** (mesmo nº de tokens): ele só para de
  desperdiçar o **triângulo** da atenção.
- **“sequence packing”** (ideia nº5): todas as amostras têm o mesmo `LSUM` (nada a
  empacotar) e empacotar as 6–7 escalas num só passe exigiria máscara por linha, que
  **desabilita o flash** — medido neste repo (`docs/OTIM-TREINO-2X.md §0`): `pack 1 passada`
  = **+10 %** sobre compile+fp16 na GPU e **~1,00× em FLOP-bound**. Aqui é FLOP-bound.
- **máscara booleana em vez de aditiva**: é o que o split-SDPA faz de graça (sem máscara).

---

## 5. Rodar na GPU (RTX PRO 6000 96 GB / A10G / A100)

O caminho novo é **drop-in** no formato de checkpoint do `scale_par.py`
(`{"tx","step","cf","mode":"parallel"}` → `hirespar_<SZ>.pt`), então `cmd gen`, `par_eval` e
o `FastParGen` continuam funcionando com os pesos treinados aqui.

```bash
# 1) equivalência (segundos)
python _opt/par_train_fast.py equiv --sz 512 --down 16 --bs 8

# 2) A/B com TODOS os levers de GPU (bf16 + compile + fused + flash) — é isso que mede o 3×
python _opt/bench_par_train.py --sz 512 --down 16 --bs 16 --hbs 16 --steps 12 --codes real

# 3) treino de verdade (o comando que eu rodaria na 6000)
SZ=512 DOWN=16 DW=1024 NL=16 NH=16 BS=16 STEPS=20000 bash _opt/run_gpu_par_train.sh train

# 3b) o modelo 11M atual (d384/L6) — para comparar a trajetória com o baseline
SZ=256 DOWN=16 DW=384 NL=6 NH=6 BS=16 STEPS=4000 bash _opt/run_gpu_par_train.sh train
```

Treinar nos **códigos reais** (`seq_u8.npy`, 100k×5461 uint8 do HF/Snowflake):

```bash
python _opt/par_train_fast.py train --sz 512 --down 8 --seq /path/seq_u8.npy \
  --dw 1024 --nl 16 --nh 16 --bs 8 --amp bf16 --compile --steps 50000 --save-every 1000
```

(`--seq` lê `.npy`/`.pt`, mantém **uint8** na RAM e converte por batch: 546 MB em vez de
4,4 GB em int64.)

### Por que esperar 3–4× na GPU (decomposição de levers já medidos NESTE repo)

| lever | medido antes (GPU) | onde |
|---|---|---|
| fp32 → **bf16** | 2,45–2,75× | `docs/RELATORIO-TREINO-2X.md §2` (A10G, TX AR) |
| **attn dropout 0,1 → 0** | +67 % (1,67×) | `AGENTS.md §7.1` (MI300X, isolado) |
| **`torch.compile`** | +18 % | idem §2 |
| **AdamW fused** | +4 % | idem |
| **sem máscara materializada** (flash) | 1,15× (medido aqui, CPU, só a atenção); na GPU a máscara float **tira o kernel flash** e ainda escreve 60–170 MB/step de máscara | `_opt/_probe_attn.py` + §4.2 |
| **batch maior** | em modelo pequeno o step é *launch-bound*; o sweep da §4.1 mostra tok/s × bs | — |
| produto | **3–5×** | **projeção** (os levers se sobrepõem) ⇒ digo **3–4×** |

**O que eu NÃO posso afirmar:** que na 6000 sai ≥3×. **Não rodei** (não há GPU nesta
máquina). O que posso afirmar: (a) cada lever acima foi medido isoladamente neste repo,
(b) a matemática é idêntica (§3) e (c) o A/B acima devolve o número real em minutos.

### ETA de treino na RTX 6000 (estimativa ancorada, não medida)

Custo por amostra = `3 × (Σ tokens · nl · 24d² + pares · 4d · nl)` (teacher-forced):

| config | LSUM | tokens | atenção (% dos FLOPs fwd) | FLOPs/step @bs16 |
|---|---:|---:|---:|---:|
| 512/D16, d384 L6 | 1365 | 1.818 | 32 % | 2,7 TFLOP |
| 512/D8, d384 L6 | 5461 | 7.279 | 65 % | 21,5 TFLOP |
| 512/D16, **d1024 L16** | 1365 | 1.818 | 15 % | 41 TFLOP |
| 512/D8, d1024 L16 | 5461 | 7.279 | 42 % | 241 TFLOP |

Âncora medida: **140k tok/s** na RTX 6000 com 207M @512/D8 bs 32 (`AGENTS §14`). Com
`LSUM 1365` e `bs 16`: `140k/(1365·16) ≈ 6,4 step/s` se o custo/token for o mesmo; a atenção
bidirecional das queries deve derrubar para **3–5 step/s** ⇒ **20k steps ≈ 1–2 h**
(contra ~4–7 h em D8). Medir com `run_gpu_par_train.sh bench`.

---

## 6. O lever que dá ≥3× **medido** (mas muda o modelo): latent mais grosso (D16)

512, bs 1, mesmos pesos aleatórios, CPU-time:

| variante | LSUM | ms/step | step/s | tok/s |
|---|---:|---:|---:|---:|
| baseline D16 | 1365 | 8.922 | 0,112 | 153 |
| **fast D16** | 1365 | **4.859** | 0,206 | 281 |
| **fast D8** | 5461 | **38.172** | 0,026 | 143 |
| baseline D8 | 5461 | **não roda** (crash: 716 MB/camada de atenção em fp32) | — | — |

- **lever do latent** (fast D8 → fast D16): **7,85×**.
- **fast vs baseline no mesmo D16**: **1,84×** (em bs 1 o overhead fixo pesa mais que em bs 4).
- Por que **mais** que os 4× de tokens: a atenção cresce com `L²` **e** o número de tokens
  com `L`. Em 512/D8 (LSUM 5461) a atenção já é **65 %** dos FLOPs (d384) e **42 %** (d1024);
  trocar para D16 corta tokens 4× **e** pares de atenção 16×.

⚠️ **Não é "mesma trajetória"**: muda o latent (e a nitidez do decoder). É o lever (4) do
briefing, e o `AGENTS §0.0` avisa: **D16 só funciona com decoder forte** — a testar.

---

## 7. Como reproduzir (CPU, esta máquina)

```bash
# equivalência + trajetória (segundos)
python _opt/par_train_fast.py equiv --sz 256 --bs 8

# A/B completo (analítico, equivalência, trajetória e a escada de pares intercalados)
python _opt/bench_par_train.py --sz 256 --bs 4 --hbs 8 --steps 5 --threads 2

# treino curto de verdade (3 steps) + checkpoint no formato do scale_par.py
python _opt/par_train_fast.py train --sz 256 --bs 4 --steps 3 --nv 256 --save-every 3 --no-hf

# o lever do latent (D16 × D8 em 512) — 1 processo por variante (8 GB de RAM)
python _opt/_bench_latent.py
```

No Windows **não** passe `--compile` (sem `cl.exe`): o código cai para eager e imprime o motivo.
Saídas cruas: `_opt/bench_par_train.json` / `_opt/bench_par_train.md`.

---

## 8. Arquivos

| arquivo | o quê |
|---|---|
| `_opt/par_train_fast.py` | **novo**: `ParFast` (atenção prefix-LM em SDPA; `loss` idêntica ao `par_ce_loss`), `ParTrainer` (AMP/fused/accum/clip/compile), `build_net` (d/nl/nh explícitos → modelo grande), `load_codes_file` (`seq_u8.npy`), CLI `train/equiv/bench` |
| `_opt/bench_par_train.py` | **novo**: A/B em subprocessos, equivalência, trajetória, escada **intercalada**, varredura de batch, lever do latent; escreve `.json` + `.md` (incremental) |
| `_opt/run_gpu_par_train.sh` | **novo**: `equiv`/`bench`/`train` na GPU com os envs certos |
| `_opt/_probe_attn.py`, `_opt/_probe_prof.py` | sondas que acharam o gargalo (atenção/`bernoulli_`), reproduzíveis |
| `_opt/_bench_latent.py` | mede o lever do latent (D16 × D8) em processos separados (o D8 não cabe 2× na RAM) |
| `_opt/bench_par_train.json` / `.md` | saída crua de 21 células (analítico, equivalência, trajetória, 10 pares, latent) |
| `_opt/scale_par.py`, `_opt/train_opt.py`, `_opt/scale_par_fast.py` | **intocados** (baseline de treino e inferência) |

---

## 9. Recomendação (o que rodar, em que ordem, e o que conta como sucesso)

1. **5 min, decide tudo:** `bash _opt/run_gpu_par_train.sh bench` na 6000.
   **Sucesso** = `tok/s` do `fast` ≥ **3×** o do `baseline` no mesmo `bs`. Se der menos, o
   step está FLOP-bound naquele `bs` ⇒ suba o `bs` (o sweep do próprio bench mostra onde o
   tok/s satura).
2. **Se ≥3×:** treinar `SZ=512 DOWN=16 DW=1024 NL=16 NH=16 BS=16` (≈1–2 h p/ 20k steps) e
   comparar as primeiras 500 steps de CE com o baseline (a §3 mostra que a função é a mesma,
   então as curvas devem coincidir).
3. **Só depois** considerar `DOWN=8` (nítido): é ~7,85× mais caro por step e a atenção passa
   a dominar (65 % em d384) — aí o SDPA/flash vale mais.
4. **Não** gaste tempo com: recomputar-prefixo/KV-cache (§4.4), packing (§4.4) ou máscara
   booleana. Todos medidos como ~1,0–1,1× neste objetivo.