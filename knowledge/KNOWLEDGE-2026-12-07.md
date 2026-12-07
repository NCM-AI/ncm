# KNOWLEDGE — 2026-12-07 — O BUG ERA O ALINHAMENTO TEXTO↔CÓDIGO

> **Resultado do dia:** o platô de ~0,23 caiu para **0,464 top-1** (teto real 0,496; acaso
> 0,143). A causa raiz era **desalinhamento entre os text embeddings e os códigos**;
> corrigido, cross-attention + 125,7k alinhados + steps destravaram.

## 0. Regra de leitura
Ler junto com `STATE.md` e `AGENTS.md` (Verdade #4). Este doc guarda **números, erros e
comandos** para reproduzir. NCM = paralelo (prefix-LM, 7 passes); AR causal = desvio.

## 1. O erro que nos enganou: a métrica
- Usávamos **cosine CLIP médio** (~0,23) → **enganoso** (viés comum entre embeddings).
- Métrica honesta: **top-1 entre 7 cenas** (argmax sobre os prompts de cena; acaso = 0,143).
- Com ela, ficou claro que o modelo antigo gerava ~acaso, apesar do cosine "razoável".

## 2. A causa raiz: text embeddings DESALINHADOS
Teste decisivo (`exp/exp17_align_test.py`, shard 16):
- `cos(imagem, caption **verdadeiro**) = 0,1736`
- `cos(imagem, caption **embaralhado**) = 0,1729`
→ o caption verdadeiro não é melhor que um aleatório: **os shards de texto não
correspondem aos de códigos**.
- `class.npy` era 100% consistente com esses embeddings errados (o erro propagou).
- Por isso caption CLS (0,233), cross-attn (0,222) e classe (0,156) **não aderiam**:
  treinaram em pares **embaralhados**.

Causa provável: o builder de **códigos** (`opt/pipeline2x/build_codes_domain.py`) usa
**fila com threads** (ordem não reproduzível); o de **texto** é sequencial → permutação.

## 3. O codec NÃO era o gargalo (falso lead)
- `exp16_codec_eval.py` nos 14k **alinhados** (imagem→código e rótulo na MESMA passada):
  code-probe do codec **antigo** = **0,436** (não 0,26).
- Imagem real decodificada = **0,496–0,575** top-1.
- Decoder "strong" (GAN/20k) vs "perc": **0,210 vs 0,213** (empate) → decoder não é o problema.
- VQGAN novo K=1024/D=128 (8×, perceptual) treinado até 8.850: PSNR 23,4, code-probe 0,401
  @6k → **não melhor** que o antigo; parado. **Não era prioridade.**

## 4. Dataset alinhado (125,7k) — resumível
- Builder v2 `exp/exp21b_build_aligned_full.py`: para CADA imagem mantida, na MESMA iteração,
  grava `codes (5461) + labels (7) + text pooled (512) + 16 caption tokens`.
  - Saída: `jyrrj/ncm-codes-land-text/aligned/part_XXXXX_{codes,labels,text,tokens}.npy`.
  - Manifest `aligned/manifest_full.json` (`next_tar`, `done`, `n`) → morte do sandbox não
    perde progresso.
  - Otimizações: prefetch de tar (threads) + decode em threads + **commit em lote (8 tars)**.
    Antes: 1 commit/tar → **134 retries** de rate limit → 292 img/min. Depois: **0 retries,
    ~4.200 img/min**.
- Total: **125.708 imagens** (250 shards). O filtro de texto (5+ palavras, cena, sem BAD,
  aspect) é mais estrito que o do codec (170k) — por isso 125k. **Está alinhado.**

## 5. Treino cross-attention alinhado — a curva
Modelo: `exp/exp22_train_xattn_aligned.py` (TX 207M + `TextCond` 16 tokens, warm do
`hirespar_512_landpure.pt`, 2,2–2,3 step/s). Ckpt `ckpt/hirespar_512_xattn_aligned.pt`.

| passo | top-1 (40/classe, fim-a-fim = decodifica + CLIP) |
|---|---|
| 1k | 0,107 |
| 5k | 0,152 |
| 11k | 0,214 |
| 17k | 0,379 |
| **20k** | **0,464** |
| teto real | 0,496 |

Por classe @20k: **forest 0,775 · desert 0,675 · landscape 0,475 · lake 0,375 · mountain 0,35
· beach 0,325 · field 0,275**. Acaso 0,143.

## 6. Lições / erros (guardar)
1. **Não confiar em cosine médio**: usar top-1 (ou probe) para aderência.
2. **Alinhamento é necessário, não suficiente**: com 12k ficou em 0,15 (mesmo com CFG);
   só destravou com **125k + cross-attn + ~15k steps**. O 3k deu 0,179 de pico e o 5k voltou
   a 0,152 → **ruído** (16/classe); usar **≥40/classe**.
3. **CFG** (scale 1/2/3 = 0,116/0,125/0,152 no 14k) não resolve sozinho com dado pequeno.
4. **Warm-start do `text2`** (que aprendeu a ignorar texto por 28k steps) é confundidor;
   para testar texto, partir do **landpure**.
5. **Decoder/GAN não era o gargalo**; codec real = 0,496.
6. **HF `create_commit` por tar = rate limit** (134 retries). Commitar em lote.
7. Sandbox molab é **efêmero (~1–2 h)**; tudo resumível (manifest + ckpt a cada 1k).

## 7. Scripts do dia
- `exp/exp9_zshot.py` — top-1 real/gerado.
- `exp/exp11_label_quality.py` — caption vs imagem (CPU).
- `exp/exp12_decoder_compare.py` — perc vs strong.
- `exp/exp13_code_probe.py` — classe direto nos códigos.
- `exp/exp14_build_codec_data.py`, `exp15_codec_vqgan.py`, `exp16_codec_eval.py` — codec v2.
- `exp/exp17_align_test.py` — **prova do desalinhamento**.
- `exp/exp18_build_aligned_codes.py`, `exp18_class_train.py` — 14k alinhado (descartado).
- `exp/exp19_aligned_eval.py`, `exp20_sample_cfg.py` — eval/CFG.
- `exp/exp21b_build_aligned_full.py` — **builder 125,7k resumível**.
- `exp/exp22_train_xattn_aligned.py` — **treino cross-attn**.
- `exp/exp23_eval_xattn.py` — **eval fim-a-fim (40/classe)**.
- `cloud/_watch_and_train.py` — dispara o treino quando o build termina.

## 8. Reproduzir
```bash
# 1) build alinhado (resumível; ~1 h no RTX PRO 6000)
HF_TOKEN=... python -u exp/exp21b_build_aligned_full.py --target 170000
# 2) treino cross-attn (resume se cair)
HF_TOKEN=... python -u exp/exp22_train_xattn_aligned.py \
  --steps 20000 --bs 4 --lr 1e-4 --warm ckpt/hirespar_512_landpure.pt
# 3) eval fim-a-fim (40/classe)
HF_TOKEN=... python -u exp/exp23_eval_xattn.py --ckpt <local.pt> --ngen 40
```

## 9. Demo
- Space `jyrrj/ncm` → aba **Scenes (text)** com seletor de 7 cenas (modelo xattn @20k).
- `space/app.py` carrega `ckpt/hirespar_512_xattn_aligned.pt` + `class_tokens.npy` (lazy).
- Painel medido: `jyrrj/ncm-codes-land-pure/samples/xattn_aligned.png`.

## 10. Próximo
- **Texto livre**: os shards alinhados já guardam os **16 tokens de caption** — treinar
  cross-attn em caption (não só 7 classes) é o upgrade natural.
- **Escala**: 400M / 1M imagens / TPU (grants) para subir de 0,464 → ~0,496+ e diversidade.
