# RELATÓRIO v3 — DLM de TEXTO: fluência + JSON + tool calling + lost-in-the-middle

> Subagente "LM texto v3". Missão: deixar o DLM de difusão discreta (não-causal, tokens GPT-2,
> estilo MDLM/LLaDA) **fluente e esperto**, e **provar com números**: (1) fluência,
> (2) structured output (JSON), (3) tool calling simples, (4) lost-in-the-middle,
> (5) comparação de mesmo tamanho vs `gpt2`/`distilgpt2`/`TinyStories-33M` (bpt + tok/s de geração).
> Base: `docs/RELATORIO-DLM-TEXTO-v2.md`, `train/train_dlm_text.py`. Novo trainer: `train/train_dlm_v3.py`.
> Resultados brutos: `docs/results-v3/`.

---

## 0. TL;DR (honesto)

1. **Escala**: o limite da conta nova é **4×A10G (não há quota para A100)**. Treinei um
   **DLM de 124,8M params (~igual ao gpt2) em 2,26B tokens de FineWeb-Edu** (18,1 tokens/param
   disponíveis; **~12,5 efetivamente vistos**), contexto P=384+T=384, DDP em 4 GPUs,
   ~107k stream tok/s, 4,6 h. É **2× mais tokens vistos** que o v2 e com init/decode consertados,
   mas **ainda não é fluente em texto real**: continua "tópico certo, coerência fraca".
   **bpt 65,7% pior que o gpt2** no mesmo held-out.
2. **Fluência só aparece com dado fácil**: em **TinyStories** o mesmo método escreve frases
   coerentes; e continua **3,7 bpt vs 1,6 do TinyStories-33M** (+130%).
3. **Achado importante (bug de arquitetura)**: ao **atar embeddings** (para bater o param-count do
   gpt2) com a inicialização padrão do PyTorch, o head herda `std=1` do embedding de entrada →
   logits com `std≈11–28` → **CE inicial 46 nats** (vs 10,8 do uniforme) e o modelo **trava no
   ótimo unigram** (acc ~3,5% para todo `t`). Corrigido com init estilo GPT-2 (`std=0.02`,
   `wpe` 0.01, projeções de resíduo escaladas) — §7. Sem isso, 1h de GPU foi perdida.
4. **Structured output / tool calling: funcionam parcialmente** — e só depois de um **stage-2
   de "SFT" nas skills**. Modelo base: **0%**. Modelo com SFT (3k passos, ~30 min):
   **JSON válido 23,0%** (prefixo parseável 29,0%), **tool call com nome+args corretos 2,0%**
   (nome certo 5,5%). O gargalo é **gerar do zero** (difusão plena), não *denoisar*: no
   teacher-forcing o acerto é **94%**.
5. **Lost-in-the-middle: confirmado, mas só mede no modo natural do modelo (denoising)**.
   Mask da resposta + 1 forward: **início 75,8% / meio 67,5% / fim 74,2%** de acerto exato
   (queda de **8,3 p.p. no meio** — assinatura clássica). Em **geração plena** (do zero): 0%.
6. **Velocidade de geração (A10G, T=384, B=16)**: difusão plena **K=16 → 3 234 tok/s** vs
   gpt2 KV-cache **1 991 tok/s** (**1,62× mais rápido**); com K=32 → 1 617 tok/s (0,81×).
   Com B=1: DLM 2 500 vs gpt2 124 tok/s (**20×**; AR é latency-bound com B=1).

---

## 1. Compute: o que deu para usar

- `GPU_NV_L` (8×A100 40 GB) **não está habilitada**: `CREATE COMPUTE POOL ... INSTANCE_FAMILY=GPU_NV_L`
  → `395034 Requested number of nodes 1 exceeds the node limit for the account` (testado também
  `GPU_NV_M` com 8 nodes: cria, mas o serviço só agenda 1 node).
- DDP em 2 nodes (`MIN_INSTANCES=2`): a 2ª instância **não é provisionada**
  (`Unschedulable: insufficient GPU resources` / rendezvous timeout de 901 s). → **1 node**.
- Resultado: **1 serviço com `nvidia.com/gpu: 4`** no pool `NCM_GPU` (GPU_NV_M = 4×A10G 24 GB),
  `torch.distributed.run --standalone --nproc_per_node=4`, NCCL OK.
- Imagem `container_runtime/gpu_x86_64:2.10.0`: torch 2.13.0+cu129, transformers 5.17, SDPA OK.
- **Custo**: pool suspenso ao fim de cada fase; nada rodando no fim (`SHOW SERVICES` = 0,
  `NCM_GPU = SUSPENDED`).

## 2. Dataset e orçamento tokens/param

| item | valor |
|---|---|
| corpus base | **FineWeb-Edu** `sample-10BT` (1,60B) + `sample-100BT` (0,663B, com Dolly-15k no mix) |
| tokens únicos de texto | **2 263 135 965** (GPT-2 BPE, EOS=50256; 4,53 GB uint16) |
| skills sintéticas | **400 000** registros (~78M tokens) — JSON / tool calling / lost-in-the-middle |
| modelo | **124,84M** (D=768, NL=12, NH=12, **embeddings atados** ⇒ gpt2 124,4M) |
| contexto | **P=384** (prefixo limpo) + **T=384** (alvo difundido) = 768 posições |
| treino | 18 000 passos × (BS 32 × 4 GPUs × accum 2) = **1,77B tokens-alvo vistos** (~0,7 época) |
| **tokens/param** | **18,1** no corpus (2,26B) / **~12,5 efetivamente vistos** (1,56B tokens únicos) |
| throughput | **~107k stream tok/s** agregado (53,5k tok-alvo/s), 0,92 s/passo |
| stage-2 (skills) | 3 000 passos, 89% skills, LR 1,2e-4 cos, 46 min |
| TinyStories | 10 000 passos, D=512/NL=6/NH=8 untied (**70,8M**), P=64/T=192, 0,49B tokens, ~28 min |

**Bench embutido (A10G, D=768 NL=12 tie, P=T=384, 4 GPUs):**

| BS/GPU | stream tok/s | tok-alvo/s | s/passo | pico VRAM |
|---|---|---|---|---|
| 16 | 212 084 | 106 042 | 0,232 | 9,5 GB |
| **32 (usado)** | **250 149** | 125 075 | 0,393 | 13,9 GB |
| 48 | 262 728 | 131 364 | 0,561 | 19,6 GB |

## 3. Otimizações aplicadas

masked-CE (loss e head só nas posições mascaradas), bf16 autocast, AdamW **fused**,
`torch.compile` **só do backbone** (shapes fixas; head/CE eager — evita o `CantSplit` do inductor),
SDPA, DDP + `no_sync` no grad-accum, `pin_memory`/4 workers sobre memmap, grad-clip 1.0,
**loss por AMOSTRA** (não por token — senão as skills, de alvo curto, somem do gradiente),
checkpoint **atômico** (`.tmp` + `os.replace`), held-out de verdade, amostras decodificadas ao vivo
(`samples.txt`, canal confiável porque o `train.log` via `tee` só flusha no fim).

## 4. Curva de treino (held-out em-sample: últimas 64 janelas do stream)

| passo | t=.10 | t=.25 | t=.40 | t=.50 | t=.75 | t=.90 | bpt ELBO |
|---|---|---|---|---|---|---|---|
| 2 000 | 11,9% | 10,7% | 9,6% | 8,6% | 6,7% | 5,2% | 10,06 |
| 4 000 | 25,1% | 21,5% | 18,6% | 16,9% | 11,1% | 7,2% | 8,67 |
| 8 000 | 29,9% | 26,3% | 22,8% | 19,9% | 13,1% | 8,2% | 7,99 |
| 12 000 | 33,5% | 30,2% | 26,0% | 22,8% | 14,1% | 8,6% | 7,61 |
| 16 000 | 36,7% | 32,1% | 27,2% | 23,5% | 14,6% | 8,9% | 7,43 |
| **18 000 (final)** | **36,9%** | **32,3%** | **27,0%** | **24,0%** | **14,9%** | **8,9%** | **7,34** |

Leitura: aprende, mas o ritmo desacelera (4k→8k: +4,8 p.p. em t=.10; 12k→18k: +3,7 p.p.).
É o mesmo muro do v2 em OWT, agora com 2× os tokens e currículo implícito.

## 5. ENTREGA 1 — Fluência (amostras em texto real)

Prompt do held-out (FineWeb/CC-MAIN-2022-40), T=384, K=32, rep=1,1:

```
P[0] ...accounting fraud can be part of illegal currency transactions. Article 10 of Law
     7,492/1986 makes accounting fraud a crime against the national financial system, with
     an express provision related to falsified financial statements, which consists
DLM   of Amendment's large property centers on international community law permitted.. (3]75,
      has not passed out by regional criminal justice because also includes social and civil
      rights standards include US security laws from civil Rights and legal, criminal laws,
      etc.) [2007-19 Copyright Copyright states for U.S. Constitution shall address which
      federal governments can protect new people of new citizens on forei...
gpt2  in giving a false and false statement, and a false statement to an authorized financial
      information provider. The crime of a person who allows himself to be a tax auditor may
      also constitute accounting fraud. Any statute or regulations that regulate such a
      crime, or regulate the process of proving its existence, may be considered by persons
      of the authority with jurisdiction. • Corruption Corruption is specified in ...
```

```
P[2] ...Federal Supreme Court issued a decision prohibiting donations from companies to the
     electoral campaigns of candidates for positions in the executive and legislative
     branches. If the origin of amounts
DLM    for all Slis.171het 2. Census Bureau v. §6M wax following41 . . 14.): Senate laws across
       the United States each section under Section Section 8 Section books...
gpt2   owed depends on the organization of the party or candidates, a donation of $40 will result
       in a prison sentence of up to seven months. ...
```

Outro prompt (mitologia/História), mostrando que o **tópico** se mantém:

```
G[0] - East 6:5 BC BC(1) and perhaps also half longer age 1–4 AD II). German military lasted
     probably slightly more than 200 times higher since 13 parts of Latin was considered byria
     Catholic King and it had been known as a Roman church who ever lived in 1778 ... The Holy
     Sonian Church was built if it named before the German empire was not last single time ...
```

**Veredito**: gramática local OK, pontuação/registro OK, **coerência global não**. Não é fluente.

## 6. ENTREGA 5 — Comparação de mesmo tamanho (bpt e tok/s)

Held-outs (mesmas janelas GPT-2, 64 × 768 tokens; prompt=P=384):
- **FineWeb-Edu CC-MAIN-2022-40** (nunca treinado; in-domain web text) — `/tmp/hheld.bin`
- **WikiText-103 raw test** — `/tmp/wtheld.bin`

### 6.1 bpt / perplexidade (menor = melhor)

| modelo | params | tokens de treino | bpt FineWeb-Edu | ppl | bpt WikiText-103 | ppl |
|---|---|---|---|---|---|---|
| **DLM (nosso)** | 124,8M | **2,26B** | **7,361** | **164,4** | **8,870** | **467,8** |
| `gpt2` | 124,4M | ~40B (OpenWebText) | **4,443** | 21,75 | **5,429** | 43,08 |
| `distilgpt2` | 81,9M | ~40B (destilado) | **4,854** | 28,92 | **6,250** | 76,13 |

DLM também: CE plana (objetivo treinado) **8,136** (FineWeb) / **9,555** (WikiText).

**% de diferença (DLM vs baseline, em bpt):**

| baseline | FineWeb-Edu | WikiText-103 |
|---|---|---|
| gpt2 (124M) | **+65,7%** (7,56× em ppl) | **+63,4%** (10,86× em ppl) |
| distilgpt2 (82M) | **+51,7%** (5,68× em ppl) | **+41,9%** (6,15× em ppl) |

### 6.2 TinyStories (mesmo corpus, mesmo held-out)

| modelo | params | tokens | bpt | ppl |
|---|---|---|---|---|
| **DLM TS (nosso)** | 70,8M | 0,49B (~4 épocas) | **3,725** | 13,22 |
| `roneneldan/TinyStories-33M` | 68,5M | ~2B+ (muitas épocas) | **1,616** | 3,06 |

→ **+130,5% em bpt** (4,31× em ppl). Ressalva: TS-33M viu ~4-5× mais tokens nesse corpus.

### 6.3 Velocidade de geração (A10G, mesma GPU; DLM bf16, HF fp16)

Difusão plena (K passos paralelos, **sem semi-AR**) vs AR com KV-cache:

| modelo | B=1 | B=16 | s/seq (B=16) |
|---|---|---|---|
| **DLM K=16 (T=384)** | **2 500 tok/s** | **3 234 tok/s** | 0,119 |
| DLM K=32 (T=384) | 1 253 | 1 617 | 0,237 |
| `gpt2` KV-cache | 124 | 1 991 | 0,193 |
| `distilgpt2` KV-cache | 210 | 3 330 | 0,115 |
| **DLM TS K=16 (T=192)** | **2 653** | **6 058** | 0,032 |
| `TinyStories-33M` KV-cache | 315 | 3 294 | 0,058 |

→ **K=16 é 1,62× mais rápido que o gpt2 (B=16)** e **20× com B=1**. K=32 empata (0,81×). Em
T=192 o DLM é **1,84×** mais rápido que o TS-33M. (O AR com B=1 é latência-bound; a comparação
justa é B=16.)

## 7. ENTREGAS 2–4 — Structured output, tool calling, lost-in-the-middle

Dados de avaliação: 400 prompts JSON, 400 de tool calling (3 schemas por prompt, escolha entre
ferramentas parecidas) e 360 de lost-in-the-middle (120 por posição), **gerados com seed diferente
do treino** (`eval2.json`, valores/passagens novos).

### 7.1 JSON válido (taxa de parse)

| modelo / sampler | JSON válido | prefixo parseável | exato |
|---|---|---|---|
| **base (18k, sem SFT)** K=32 t=.8 | **0,0%** | 5,3% | 0,0% |
| **+ SFT skills** K=32, temp .8, rep 1,1 | **23,0%** | 29,0% | 2,0% |
| + SFT, K=96 | 19,5% | 23,0% | 2,5% |
| + SFT, cfg 1,5 | 12,5% | 20,0% | 2,0% |
| + SFT, top-k 200, rep 1,3 | 16,5% | 25,5% | 1,5% |
| + SFT, temp 1,0 + cfg 0,5 | 7,5% | 13,0% | 0,0% |
| + SFT, ordem L→R (α=0,6) | 17,5% | 23,5% | 2,0% |

Exemplo real (SFT, acerto parcial):
```
exp = {"expression": "77 + 10", "result": 87}
got = {"expression".".Exp *ence", "result an exact value}, {"Get driving directions ...
```

### 7.2 Tool calling (nome + args)

| modelo | parse | nome certo | nome+args certos |
|---|---|---|---|
| base | 0,3% | 0,0% | 0,0% |
| **+ SFT** | **7,0%** | **5,5%** | **2,0%** |

O erro típico é *copiar o bloco de tools* em vez de emitir a call:
```
exp = {"name": "create_event", "arguments": {"title": "the weather", "date": "December 25", "time": "three in the afternoon"}}
got = ### Tools:
      [{"name": "Eplay_music", "description": "book_flight", "date":theSeptember 9", ...}]
```

### 7.3 Lost-in-the-middle (2 modos)

O modelo é um **denoiser**: o modo natural é *preencher o que falta*, não gerar do zero.

**(a) Geração plena** (T=384 mascarados do zero, K=32): **0,0%** em início/meio/fim.

**(b) Denoising condicionado** (mascara só a resposta, **1 forward**):

| modo | início | **meio** | fim | tok (i/m/f) |
|---|---|---|---|---|
| máscara na resposta inteira | **75,8%** | **67,5%** | **74,2%** | 92,7 / 91,6 / 93,1% |
| máscara em metade da resposta | 62,5% | 57,5% | 62,5% | 92,1 / 90,5 / 92,5% |

→ **Efeito lost-in-the-middle existe**: queda de **8,3 p.p. no meio** (75,8 → 67,5 → 74,2),
reprodutível na acurácia por token. Contexto testado: **P=384 tokens** (~300 palavras) — é o
máximo do nosso contexto; não é "long context" de 8k.

Acerto teacher-forced global nas skills (do trainer, t=0,25): **94,2%** → o conhecimento está lá;
o que falha é o **decoder iterativo partir do tudo-mascarado**.

## 8. O bug que custou 1 h de GPU (e a correção)

Ao **atar** `wte` e `head` (para ficar com 124,8M = gpt2), o head passa a usar os pesos do
embedding de **entrada**, que o PyTorch inicializa com `N(0,1)` (o `nn.Linear` do head seria
`U(±1/√d)` ≈ 0,021). Resultado: **logits com std≈11–28** → softmax saturada → **CE inicial 46,5**
(medido em teste CPU isolado; 10,8 = uniforme). O modelo então só consegue aprender a **marginal
unigram**: acc ~3,5% **plana para todo `t`** (o "sintoma" que denunciou o bug), bpt ELBO ~11,6.

Correção (`DLM._init`): init GPT-2 completo — `Linear`/`Embedding` `N(0,0.02)`, `wpe` `N(0,0.01)`,
`out_proj`/`linear2` escalados por `1/√(2·NL)`. Depois disso, CE inicial **10,27** ≈ uniforme e a
curva passa a ter dependência clara em `t` (11,9% em t=.10 vs 5,2% em t=.90 já no passo 2000).

> Vale para qualquer DLM com weight tying: **não** deixe a init padrão do PyTorch no embedding
> de entrada.

## 9. Operacional (conta nova): 3 armadilhas

1. **`LIST @stage/dir` trunca em ~917 linhas** na API de SQL (retorna só a 1ª partição do result
   set). Meu verificador de upload viu 917 de 2462 partes, achou que faltavam e ficou **re-enviando
   2 GB por rodada para sempre** (o job ficou 1 h "in progress" sem progresso aparente).
   Correção: paginar com `GET /api/v2/statements/{handle}?partition=N` (`_sfnew.rows_all`).
2. **`CREATE OR REPLACE PROCEDURE PUTB64` concorrente** entre jobs de upload trava os `CALL` de
   outros jobs. Correção: `ensure_proc()` (cria só se não existe).
3. Upload via SQL API (`PUTB64` em chunks de 1,3 MB) dá **1,3–1,8 MB/s** — é o gargalo de preparar
   dados (4,5 GB ≈ 45 min). FineWeb-Edu tokeniza a ~0,7M tok/s no runner do GH Actions.

## 10. Conclusões honestas

- **Fluência em texto real: NÃO atingida.** 1,56B tokens únicos (12,5 por param) num 124M de
  difusão deixa o modelo ~65% pior que o gpt2 em bpt, com texto temático e localmente gramatical,
  mas incoerente. O gargalo é **compute + sample-efficiency do método**, não o sampler: as curvas de
  `t` mostram que o modelo aprende normalmente, só que devagar para a entropia do texto web.
  **12–18 tokens/param não bastam para um DLM**; o Chinchilla-ótimo (20×) é para AR.
- **O que ficou bom**: (a) infra (DDP 4×A10G, 107k tok/s, currículo, ckpts atômicos, avaliadores);
  (b) **velocidade** — difusão plena ganha do KV-cache a B=16 com K=16; (c) **denoising**: 94% nas
  skills e lost-in-the-middle com a assinatura de posição; (d) **formato**: com SFT, 23% de JSON
  válido e 2% de tool call exato — pequeno, mas **> 0 e mensurável**.
- **O que ficou fraco**: geração livre de estruturas (JSON/tool) e geração livre de texto. O
  problema comum é **decodificar do tudo-mascarado** num modelo pequeno: ele sabe *corrigir*, não
  *compor*.
- **Próximos passos de maior impacto** (nesta ordem): (1) **10–20× mais tokens** (ou um currículo
  de contexto: começar em T=128 e crescer); (2) **loss com peso 1/t** ou *self-conditioning* +
  *noise schedule* aprendido (MDLM mostra ganho grande); (3) **destilar um AR** (gpt2) para o
  denoiser — o objetivo de difusão é bom em *denoise*, então destilar dá JSON/tool de graça;
  (4) **decoder híbrido** (semi-AR só para as skills) — o usuário pediu "sem semi-AR" para a
  *métrica de velocidade*, mas para qualidade em structured output ele é a alavanca óbvia;
  (5) para lost-in-the-middle de verdade, **P≥2048** (posições aprendidas não extrapolam → usar
  RoPE/ALiBi).

## 11. Artefatos no stage (`@NCM.PUBLIC.OUT`) e como reproduzir

| artefato | caminho |
|---|---|
| DLM base (124,8M, step 18 000) | `/out/runV3/dlmtext.pt` (+ `samples.txt`) |
| DLM + SFT skills (step 3 000) | `/out/runV3s/dlmtext.pt` (+ `samples.txt`) |
| DLM TinyStories (70,8M, step 10 000) | `/out/runTS/dlmtext.pt` |
| avaliação skills (JSON/tool/limitm) | `/out/evalV3/skills_*.json` |
| comparação texto real | `/out/cmpV3/cmp.txt` |
| comparação TinyStories | `/out/cmpTS/cmp.txt` |
| dados | `@NCM.PUBLIC.DATA/v3/{a.bin,c.bin,skills}`, `gpt2/`, `models/{gpt2,distilgpt2,ts33m}` |

```bash
# 1) dados (GitHub Actions -> stage)   [host koogifg-el65679, PAT no secret SF_TOKEN]
python cloud/_gh_disp.py lm @_spec_a.json        # FineWeb-Edu sample-10BT 1,6B tokens
python cloud/_gh_disp.py lm @_spec_c.json        # sample-100BT 0,66B + Dolly
python cloud/_gh_disp.py skills @_spec_skills.json   # 400k registros de skills
python cloud/_stage_hf_local.py gpt2 models/gpt2      # baselines fp16 no stage
# 2) treino base (4xA10G, ~4,6 h)
V3_STREAMS="v3/a.bin,v3/c.bin" python cloud/_sf_v3.py train 1 18000
# 3) stage-2 skills (~46 min)  e  TinyStories (~28 min)
python cloud/_sf_sft.py 3000
python cloud/_sf_ts3.py 10000
# 4) avaliações (1 GPU)
python cloud/_sf_eval.py final          # skills base+SFT + bpt/tok-s vs gpt2/distilgpt2
python cloud/_sf_eval_ts.py             # TinyStories vs TinyStories-33M
python cloud/_get_out.py cmpV3/cmp.txt evalV3/skills_B1.json --tail 20000
# limpeza
python cloud/_cleanup2.py               # DROP SERVICE * + ALTER COMPUTE POOL NCM_GPU SUSPEND
```