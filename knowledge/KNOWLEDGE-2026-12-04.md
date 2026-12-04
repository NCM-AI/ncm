# CONHECIMENTO CRÍTICO DO NCM — 04/12/2026

> **Este arquivo registra a descoberta que destravou o projeto. Não apagar.**
> Se você é o agente e acabou de acordar: leia `STATE.md` e `AGENTS.md` primeiro,
> depois este documento. Ele explica *por que* o NCM gerava "abstrato" e *o que*
> foi corrigido.

---

## TL;DR (a verdade em 6 linhas)

1. **O NCM não era o problema** — o **tokenizer coarse** era. As escalas grossas
   (1..32) eram construídas por **média de ÍNDICES do codebook** (`avg_pool(idx)`),
   que são IDs arbitrários: reconstrução de **9,7–11,7 dB** = ruído.
2. **Fix**: média no **espaço dos embeddings** + re-quantiza → **17,4–24,4 dB**
   (vs 19,5–26,8 dB dos códigos completos).
3. O loss por token é **75 % na escala 64**; as escalas de layout valiam 0,02–4,7 %.
   **Fix**: `--scale-weight equal` (peso igual por escala).
4. O filtro de dados por regex **vazava** (gato, palco, ilustração). **Fix**: filtro
   **CLIP zero-shot** ("a photo of a natural landscape" etc.), thr 0,6 →
   paisagens reais 0,88–0,995, não-paisagens 0,001–0,22.
5. Com **dataset puro + temp 0,7–0,8**, a geração paralela produz **cena coerente**
   (horizonte/morros/areia/céu), ainda **suave**. Greedy gera uma praia coerente.
6. CE por escala (landpure @142k): **1,93 média** (partida 5,93). Falta **nitidez**
   (mais treino) — não é mais tokenizer/dado.

---

## 1. O bug do tokenizer (causa raiz dos "abstratos")

### O que era
`opt/pipeline2x/build_codes_domain.py` (e o v2/v1) faziam:

```python
m = idx.reshape(n, G, G).float()                 # índices 0..255
out = F.adaptive_avg_pool2d(m[:, None], s).round().long()
```

Isso **soma IDs de codebook**. Como os IDs são arbitrários (não ordenados
semanticamente), a média não tem relação com a imagem: é ruído.

### Medição (mesma imagem, decoder forte)
| representação | PSNR |
|---|---|
| códigos completos 64×64 | 19,5–26,8 dB |
| **index-pool 2×2 (o bug)** | **9,7–11,7 dB** |
| **embed-pool 2×2 + re-quantiza** | **17,4–24,4 dB** |

### O que isso causava
CE por escala no modelo antigo (D8 paisagem):
- escala 64 (textura): **2,81** (aprendível)
- escalas 1–32 (layout): **3,9–4,3** (quase aleatório = 5,55)

Ou seja: o modelo **aprendia textura e nunca aprendia layout**. A média ponderada
(~3) escondia isso porque 75 % dos tokens são a escala fina.

### O fix
```python
def to_scales_np(idx, emb):
    embn = F.normalize(emb, dim=-1)
    e = emb[idx.long()].reshape(n, G, G, -1).permute(0, 3, 1, 2)
    out = []
    for s in SCALES:
        if s == G:
            out.append(idx.reshape(n, -1))              # fina: codes reais
            continue
        p = F.adaptive_avg_pool2d(e, s)                 # média no EMBEDDING
        q = F.normalize(p, dim=1).permute(0, 2, 3, 1).reshape(-1, p.shape[1])
        out.append((q @ embn.t()).argmax(1).reshape(n, -1))   # re-quantiza
    return torch.cat(out, 1)[:, :LSUM_STORE]
```

Localização: `opt/pipeline2x/build_codes_domain.py::to_scales_np`.
**Importante**: escala fina (64) continua sendo os índices ORIGINAIS (bit-exatos).

---

## 2. Loss balanceada por escala (`--scale-weight`)

O loss médio por token é dominado pela escala 64:

| escala | tokens | fração do CE |
|---|---|---|
| 1 | 1 | 0,02 % |
| 2 | 4 | 0,1 % |
| 4 | 16 | 0,3 % |
| 8 | 64 | 1,2 % |
| 16 | 256 | 4,7 % |
| 32 | 1024 | 18,8 % |
| 64 | 4096 | **75,0 %** |

`opt/par_train_fast.py` agora tem `--scale-weight token|sqrt|equal`
(dataclass `FastCfg.scale_weight`):
- `token` = comportamento antigo (validado: **idêntico** ao `par_ce_loss`, 5,7315).
- `sqrt` = peso ∝ √tokens.
- `equal` = cada escala pesa igual (dá gradiente ao layout).

Resultado medido (landclean @137k, `equal`): escalas 2–64 caíram para
2,70 / 2,58 / 2,35 / **1,98** / 2,10 / 2,08 (média 2,08).

---

## 3. Dataset puro: filtro CLIP zero-shot

O filtro por regex (substantivo de cena + proibir gente/bicho/interior/objeto +
aspecto paisagem) **ainda vazava**: o val trazia gato, palco de show, ilustração,
girafas. Yield 3,8 %.

### CLIP (openai/clip-vit-base-patch32, via `transformers` 5.x)
- 7 prompts positivos (landscape, mountain, beach, forest, lake/river,
  desert/canyon, field/meadow) e 7 negativos (person, animal, indoor, drawing,
  product, city street, food).
- P(paisagem) = soma das probabilidades dos positivos.
- Medido: paisagens reais **0,88–0,995**; não-paisagens **0,001–0,22**;
  ilustração ambígua ~0,67.
- **Threshold = 0,6**.
- API no transformers 5.x: usar `model.text_model(...).pooler_output` +
  `model.text_projection`; e `model.vision_model(...).pooler_output` +
  `model.visual_projection`. (`get_text_features` devolve um dataclass, não tensor.)

### Resultado
`jyrrj/ncm-codes-land-pure`: **170.000** códigos (17 shards; 160k treino + 10k val),
100 % paisagem no teste decodificado (`samples/cliptest_decoded.png`).

---

## 4. Amostragem: temperatura é decisiva

Geração paralela (`ParGen`, 7 passes) no modelo landpure @142k:

| amostragem | resultado |
|---|---|
| temp 1,0 | textura (ruído fino) |
| temp 0,85 | detalhe, mas caótico |
| **temp 0,7–0,8** | **cena coerente** (horizonte/morros/areia/céu), suave |
| **greedy** | **praia coerente** (céu/mar/areia) |
| top-k 32/64 | não superou a temp baixa |

Conclusão: **temp 1,0 estava "quente" demais na escala 64**. O modelo sabe a
composição; a nitidez é limitação de treino (o fino ainda está "aquarela").

---

## 5. Números de referência (não perder)

Modelo **landpure** (`hirespar_512_landpure.pt`) @142.000, val puro (n=8 por escala):

| escala | ce |
|---|---|
| 1 | 5,15 |
| 2 | 3,62 |
| 4 | 3,11 |
| 8 | 2,20 |
| 16 | **1,99** |
| 32 | 2,01 |
| 64 | **1,90** |
| média (token) | **1,93** |

Comparação histórica (mesmo val quando aplicável):
- partida (modelo geral no dataset novo): 5,93
- landemb @135k (index→emb fix, token loss): 2,40
- landclean @137k (equal loss + regex): 2,08
- **landpure @142k (equal + CLIP): 1,93**

⚠️ CE entre tokenizers diferentes **não é 1:1**; use os números como trajetória.

---

## 6. Como reproduzir

```bash
# 1) dados puros (CLIP) – ~1,5 h para 150k, resumível
HF_TOKEN=... CODES_OUT=jyrrj/ncm-codes-land-pure LATENT=d8 \
  SHARD_IMGS=10000 TARGET_IMGS=150000 CLIP_FILTER=1 CLIP_THR=0.6 \
  python -u build_codes_domain.py

# 2) montar treino/val
HF_TOKEN=... CODES_OUT=jyrrj/ncm-codes-land-pure \
  SEQ_NAME=seq_landpure.npy VAL_NAME=val_landpure.npy python -u prep_seq_domain.py

# 3) treinar (warm do landclean) com loss balanceada
python -u par_train_fast.py train --seq seq_landpure.npy --latent d8 --tag landpure \
  --sz 512 --dw 1024 --nl 16 --nh 16 --bs 4 --accum 8 --lr 1e-4 --steps 400000 \
  --save-every 500 --no-hf --compile --ln-bf16 --scale-weight equal --log-every 50

# 4) avaliar por escala
HF_TOKEN=... CKPT=hirespar_512_landpure.pt SEQ=val_landpure.npy N=8 python -u eval_scale_ce.py

# 5) amostrar (temp 0,7–0,8; greedy também vale)
HF_TOKEN=... CKPT=hirespar_512_landpure.pt VAL=val_landpure.npy NS=4 TEMP=0.7 \
  OUT_REPO=jyrrj/ncm-codes-land-pure python -u sample_land.py
```

> Windows: `torch.compile` falha (sem `cl`) → `TORCHDYNAMO_DISABLE=1`.
> Na GPU (molab) `--compile` funciona; bs4×accum8 cabe em ~42 GB (bs8 deu OOM).

---

## 7. Onde tudo vive (durável)

### HF (datasets)
| repo | conteúdo |
|---|---|
| **`jyrrj/ncm-codes-land-pure`** | **170k códigos D8 puros (CLIP)** + `ckpt/hirespar_512_landpure.pt` + samples |
| `jyrrj/ncm-codes-land-clean` | 130k (regex "limpo", ~50 % off-domain) + `ckpt/hirespar_512_landclean.pt` @141k |
| `jyrrj/ncm-codes-land-emb` | 150k (fix do tokenizer, dados ainda contaminados) + ckpt landemb |
| `jyrrj/ncm-codes-land-d8` | 130k (tokenizer antigo, contaminado) |
| `jyrrj/ncm-codes-land` | 100k (tentativa D16) |
| `jyrrj/ncm-codes-d16` | 3M gerais D16 + ckpt D16 @24k |
| `jyrrj/ncm-checkpoints` | pesos base: `hiresvq_512.pt`, `hiresvq_512_strong.pt`, `hirespar_512.pt` (D8 geral @134k, ce 2,848) |

### Código
- `opt/pipeline2x/build_codes_domain.py` — builder com **emb-pool** e **CLIP**.
- `opt/pipeline2x/prep_seq_domain.py` — monta treino/val (último shard = val).
- `opt/par_train_fast.py` — trainer paralelo com `--scale-weight`.
- `opt/pipeline2x/eval_ce_land.py`, `eval_scale_ce.py` — CE overall e por escala.
- `opt/pipeline2x/sample_land.py` — geração pura + reconstrução; `TOP_K`, `GREEDY`.
- `opt/pipeline2x/sample_clamp.py` — **completion/upscale**: escalas grossas reais
  (≤16) e gera as finas (32,64). **Isso já funciona** (preserva o layout).

### Amostras
- `samples/land_gen_142000_t0.70.png` (cena coerente, suave)
- `samples/land_gen_142000_greedy.png` (praia coerente)
- `samples/land_gen_142000_t0.80_k32.png`
- `samples/cliptest_decoded.png` (dataset puro — 4 paisagens)
- `samples/land_clamp_137000_16.png` (clamp: layout real + fino gerado)

---

## 8. O que ainda falta (honesto)

1. **Nitidez**: a geração é suave/aquarela. A reconstrução real é nítida → decoder OK;
   falta treinar mais o modelo fino no dataset puro (1 época ≈ 5.000 passos ≈ 3 h).
2. **Scheduled sampling** (se a nitidez não bastar): treinar com as próprias predições
   grossas para reduzir erro acumulado na geração livre.
3. **Escala 1** (1 token) tem ce ~5,1 (quase aleatório); é o elo mais fraco da cascata.
   Possíveis fixes: prior empírico, loss específica, ou condicionar em "tipo de cena".
4. **Upscale sem AR** (clamp) já é um demo real e honesto.

---

## 9. Armadilhas (não repetir)

- **Nunca** usar média de índices para escalas grossas. Sempre embeddings.
- **Nunca** avaliar só o CE médio: olhe **por escala** (o fino mascara o grosso).
- **Nunca** confiar em filtro de caption sozinho: use CLIP.
- `cfg_for(512)` usa `HIRES_DOWN` (default 16). Para D8, **setar `HIRES_DOWN=8`**
  ou usar `--latent d8`.
- `--compile` com bs8 deu OOM na RTX PRO 6000 (97 GB); **bs4×accum8** funciona.
- Avaliação sem autocast estoura memória (máscara 5461² em fp32): usar **bf16, bs2**.
- Amostrar com **temp 1,0** parece "quebrado" — é só temperatura; use 0,7–0,8.
- `sample_land.py` usa `VAL`/`OUT_REPO` por env; defaults não são os do run puro.
