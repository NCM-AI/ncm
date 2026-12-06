# PLANO — TEXT CONDITIONING v3: CROSS-ATTENTION COM TOKENS DO CLIP (06/12/2026)

> **Por que:** o condicionamento por **vetor no CLS** plateou em **CLIP ~0,231** (30k→55k
> efetivos; 1,3 épocas). Mais passos **não** melhoram. O gargalo é **arquitetura de
> condicionamento**, não treino. O próximo lever é **cross-attention com a sequência de
> 16 tokens do CLIP** (não o pooled).

## 1. Dados (em construção)

- Builder: **`exp/build_text_tokens.py`** → repo **`jyrrj/ncm-codes-land-text`**,
  pasta **`tokens/part_XXXXX.npy`** = **`(10000, 16, 512) fp16`**.
- Alinhamento: re-stream dos mesmos tars + **mesmo filtro** (caption + CLIP image 0,6);
  ordem idêntica aos shards de códigos → índice i do token = índice i do código.
- Códigos: `jyrrj/ncm-codes-land-pure/shards/part_XXXXX.u8.npy` (10k×5461).
- Tamanho: 170k × 16×512 × 2 B = **~2,8 GB** (17 shards de ~164 MB).
- Ritmo medido: **~1.320/min** → **~2,1 h** para 170k. ⚠️ O builder **não retoma** sozinho:
  se cair, rerun **sobrescreve** do tar 0 (determinístico); para acelerar, adicionar `SKIP_TARS`.
- Val: usar o **último shard** (16) como held-out (ou slice 5k do fim).

## 2. Arquitetura (a implementar)

- Base: `infer_opt.TX` (d1024/L16/NH16) + o **prefix-LM self-attn** rápido
  (`par_train_fast.encode_prefix_lm`).
- **Novo por camada:** após o self-attn e antes do FFN, uma **cross-attention**:
  `q` = tokens do modelo; `k,v` = **16 tokens de texto** projetados (`Linear(512→d)`)
  + `text_pos` (16,d) aprendido. Usar `F.scaled_dot_product_attention(q,k,v)`.
- Escala 0 (CLS): o CLS também passa pela cross-attn (o texto condiciona o global).
- Pesos: warm do **`hirespar_512_landpure.pt`** (o backbone); a cross-attn/text_proj
  são novos. Não usar o text2 (CLS) como warm do backbone? Pode usar o base landpure.
- O decoder: o **perceptual** (`vq/hiresvq_512_perc.pt`) para o look.

## 3. Treino (a implementar)

- Trainer: **`exp/exp6_text_xattn.py`** (copiar `exp4_text.py`, trocar o condicionamento
  pelo cross-attn + tokens).
- Dados: `codes` + `tokens` (alinhados); `--shards 17`, bs 4–8, lr 1e-4, steps 30k–60k.
- Ckpt: **`hirespar_512_xattn.pt`**; uploader para `jyrrj/ncm-codes-land-pure/ckpt/`.
- ETA: 60k a ~2,8 step/s ≈ **6 h** (multi-sessão; ckpt no HF).

## 4. Avaliação

- Sampler: **`exp/exp6_sample.py`** (o `exp4_sample` com o cross-attn + tokens).
- 6 prompts fixos; **CLIP-score**; baseline **0,231**; alvo **≥0,26–0,28** (real ~0,28–0,33).
- Salvar grid + o JSON dos scores.

## 5. Critério de sucesso (definido antes)

- **CLIP ≥ 0,26** nos 6 prompts **e** as imagens seguirem o prompt no olho.
- Se não: **escala** (400M / 1M imagens / TPU) — o condicionamento simples não basta.

## 6. Caminhos/estado

- Sandbox atual: URL no `STATE.md` (local) e o **token no `STATE.md`/AGENTS** (não publicar).
- Token builder rodando: log `/marimo/ncm/tokens.log`; launcher `cloud/_launch_tokens.py`.
- Ckpts: base `hirespar_512_landpure.pt` @155.5k; prompt CLS `hirespar_512_text2.pt`
  @22k local (30k efetivos, CLIP 0,233); mask @10k; perc decoder.
- Space: `jyrrj/ncm` (Text→image experimental).
