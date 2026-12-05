# Upscale/completion com refinamento — Experimento A (05/12/2026)

> **O que é:** o NCM recebe as escalas **grossas REAIS** (1..32) de uma imagem e gera a
> escala fina **64** — um upscale/completion **sem AR e sem segundo modelo**. O
> refinamento é **masked iterative parallel decoding** (o próprio TX, 8 rodadas).
>
> **Resultado:** a linha refinada ficou **bem melhor** que a one-shot — LPIPS 4× menor
> e muito mais detalhe, com PSNR praticamente igual.

## Números (medidos, pareado, 8 imagens)

Comparação contra a reconstrução dos códigos REAIS:

| | PSNR | HF (detalhe) | code-acc | LPIPS-proxy |
|---|---|---|---|---|
| one-shot | 23,11 dB | 0,690 | 0,446 | 0,0575 |
| **refinado (A, 8 rodadas)** | 23,07 dB | **0,909** | 0,447 | **0,0141** |

- **LPIPS −75 %** (0,0575 → 0,0141) → percepção muito melhor.
- **HF +32 %** (0,690 → 0,909) → mais alta frequência (textura/detalhe).
- **PSNR flat** (−0,04 dB) — esperado: PSNR premia borrão; o ganho é perceptual.

## Visual

Painel (`panel_A_mask.png`), linhas:
1. **recon_real** — reconstrução dos códigos reais (referência nítida)
2. **one_shot** — grosso real → fino gerado de uma vez (borrado)
3. **refined** — grosso real → **8 rodadas de refinamento** (nítido) ← **o bom**
4. **free_one_shot** — grosso amostrado → fino one-shot (ruim)
5. **free_refined** — grosso amostrado → refinado (ruim)

A **linha 3** é o resultado que vale: mesma composição da linha 1, com detalhe bem mais
definido (guarda-sóis, coqueiros, textura de areia).

## O que funciona e o que não

- ✅ **Upscale/completion** (grosso real): **ganho real**. É um demo honesto e forte:
  um único modelo, 7 passes de grosso + N rodadas de refino paralelo, sem AR.
- ❌ **Geração livre**: o refino não conserta o **grosso amostrado errado** (linhas 4–5).
- ⚠️ O fine-tune mascarado pode **piorar o one-shot "puro"** (teacher CE da escala 64
  subiu). Uso correto: **base para geração livre; mask + refino para completion**.

## Caveats (honestidade)

- Avaliado no checkpoint de **6.350 passos** (o fine-tune iria a 15k).
- O **ckpt `hirespar_512_landpure_mask.pt` se perdeu** quando o sandbox caiu (não havia
  uploader). O **resultado** está salvo (painel + eval); o peso precisa ser refeito.
- Correção para o próximo run: **uploader pro HF a cada 500–1000 passos** (resumível).

## Artefatos

- Painel: `samples/panel_A_mask.png` (local) e
  `https://huggingface.co/datasets/jyrrj/ncm-knowledge/resolve/main/audit/out_a_mask_panel.png`
- Métricas: `https://huggingface.co/datasets/jyrrj/ncm-knowledge/resolve/main/audit/out_a_mask_eval.json`
- Código: `exp/exp1_refine.py` (refino) + `exp/exp1b_finetune_mask.py` (fine-tune)
- Base ckpt: `jyrrj/ncm-codes-land-pure/ckpt/hirespar_512_landpure.pt` (@155.500)
