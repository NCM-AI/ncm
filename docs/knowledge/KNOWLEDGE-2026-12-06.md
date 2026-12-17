# CONHECIMENTO — 06/12/2026 (os testes duros que mudaram o rumo)

> Leia junto com `KNOWLEDGE-2026-12-04.md` (tokenizer/CLIP/loss) e `STATE.md`.
> Este arquivo registra **o que foi medido**, **o que deu errado** e **o que ficou decidido**.

## TL;DR (o dia em 7 linhas)

1. **Upscale de LR via VQ é PIOR que bicubic** — medido. O **codec VQ smootha** (HF 10–50× menor) e o **TX piora** (PSNR 20,9–23,4 vs guide 23,2–26,3).
2. O resultado "bom" do experimento A era **completion a partir do grosso REAL** (não upscale de LR).
3. **Text conditioning** (CLS ou prefix tokens) **não adere** em 6–8k steps: CLIP ~0,19–0,23 (real ~0,28–0,33); é **0,14–0,19 época** → subtreinado. Com **30k sobe para 0,233**; **55k = 0,231 → PLATÔ** → o gargalo é a **arquitetura (CLS-vector)**, não os passos.
4. O que é **forte e medido**: custo/velocidade/iteração — 7 passes, treino 6k=36 min, dataset 170k=2 h, **$0**.
5. **ZeroGPU**: compute 30–760 ms; **wall 1,5–3 s é overhead** (packing + fila); cota grátis ~3 min/dia.
6. **Codec**: quantização custa só 0,24 dB; K maior dá +0,3 dB; o teto (~23 dB) é o **latente/decoder**.
7. **Decoder perceptual (B)** melhora o *look* (LPIPS 0,26; HF +), mas **não quebra** o teto do codec.

---

## 1. Upscale de LR: o teste que derrubou a hipótese

Pipeline do app: LR 128 → bicubic 512 (guide) → VQ-encode → coarse (embed-pool) → TX gera/refina o fino 64 → decoder.

| | PSNR vs HR | HF (lapvar) |
|---|---|---|
| **guide (bicubic)** | **23,2–26,3 dB** | **0,0011–0,0044** |
| VQ round-trip do guide | 23,8–24,9 | **0,00005–0,0003** |
| TX (fine gerado/refinado) | **20,9–23,4** | ~0,00006 |

- **O guide ganha.** O VQ **smootha**; o TX **piora** mais.
- **Causa raiz:** o teto de reconstrução do codec (~22,7 dB) é **abaixo** do bicubic (23–26 dB) → **nenhuma** saída baseada no codec bate o guide.
- **Erro de interpretação anterior:** o "A" (LPIPS 0,0598→0,0129) usava o **grosso real da imagem 512** — é *completion*, não upscale de LR.
- **Implicação:** upscale por VQ **não é um claim**. Para SR de verdade: **modelo residual codec-free** (guide + detalhe), ou codec de maior bitrate (down=4, 4× tokens). A 1024, o latente 64×64 dá **0,03 bpp** → borrado; precisa de SR 1024 / 128×128 / TPU.
- Painéis: `samples/upscale_eval.png`, `samples/upscale_eval2.png`; HF `audit/upscale_eval2.png`.

## 2. Text conditioning (prompt)

Dados: **170k captions** do CC12M (filtro de paisagem) → **embedding CLIP pooled (512)**, alinhado aos shards de códigos (10k/shard, mesma ordem) → repo **`jyrrj/ncm-codes-land-text`** (17 shards). Build **~2 h** numa GPU.

| variante | steps | CLIP médio (6 prompts) |
|---|---|---|
| texto no **CLS** | 1k / 2k / 6k | 0,210 / 0,229 / **0,220** |
| **prefix tokens** (T=8, pooled repetido + pos) | 1,1k / 6k | 0,193 / **0,191** (pior) |
| CLS retomado (`text2`) | 8k | **0,224** |
| **CLS retomado (`text2`)** | **30k (~0,72 época)** | **0,233** (desert canyon 0,267) |
| **CLS retomado (`text2`)** | **55k (~1,33 épocas)** | **0,231** → **PLATÔ** |
| referência (foto real vs prompt) | — | ~0,28–0,33 |

- **Nenhum aderiu** de verdade. O prefixo foi **pior** que o CLS.
- **Diagnóstico:** 6–8k steps = **24–32k imagens vistas = 0,14–0,19 época**. O base precisou **155k** steps. **Não é veredito**; é subtreino.
- Próximo correto: **1–2 épocas** (30–80k steps) no CLS; se não subir, **escala** (400M/1M/TPU) e/ou **cross-attention com a sequência de tokens do CLIP** (não o pooled).
- Samplers: `exp/exp4_sample.py` (CLS), `exp/exp5_sample.py` (prefix). Trainers: `exp/exp4_text.py`, `exp/exp5_prefix.py`.

## 3. Space / ZeroGPU — erros e correções (para não repetir)

| sintoma | causa | correção |
|---|---|---|
| `Error: No API found` | `/gradio_api/info` **500**: `gradio_client` não trata `additionalProperties: bool` | **patch** de `_json_schema_to_python_type` no app → `/info` **200** |
| texto branco / abas invisíveis | tema **dark nos componentes** e light na página | CSS forçando light + `demo.load(js=remove('dark'))` |
| `AttributeError: Cannot call load outside of a gradio.Blocks context` | `demo.load` fora do `with` | colocar **dentro** do `with` (com no-op) |
| quebra ao chamar `.pil` | saída **bf16** no `Image.fromarray` | `_pil` usa `.float()` |
| quebra no ZeroGPU (CPU startup) | `EMBN`/`MASK_EMB` calculados no import (CPU) | calcular **dentro** da função (dinâmico) |
| `HfFolder` ImportError | Gradio 5.0 + huggingface_hub novo | pin **gradio 5.12 + gradio_client 1.5.4** |
| `ZeroGPUQuotaExceeded (180s vs 172s)` | `duration=120` + cota grátis ~3 min/dia | `duration=30`; cota por usuário; logar no HF |
| wall 1,5–3 s vs compute ms | packing/fila do ZeroGPU | documentado: num **GPU persistente** o wall ≈ compute |

Medições do app: **upscale 4 rodadas = 3,2 s wall / 0,74 s interno**; 0–2 rodadas **1,5 s wall / 0,03 s interno**; geração livre ~1 s. **Flash attention + bf16** cortaram o upscale de 6,5 → 3,2 s.

## 4. Codec: auditoria (K, quantização, teto)

- **k-means esférico** (corrige o teste euclidiano anterior): K=256→2048 = **+0,3 dB**; **sem quantização** (z contínuo) = 22,99 dB; com K=256 = 22,75 → **quantização custa só 0,24 dB**.
- **Corromper códigos** dói: 10% errados → 20,0 dB; 20% → 17,9 dB. O erro do TX é o lever da geração.
- **Teto ~23 dB** é o **latente/decoder**, não o codebook.
- **B (decoder perceptual, L1+LPIPS+PatchGAN)**: 6k steps; **PSNR 23,74 / LPIPS 0,2595 / HF 0,00472**; integrado no Space (`vq/hiresvq_512_perc.pt`). Melhora o *look*; não quebra o teto.

## 5. TPU / Colab

- Porte **JAX/Pallas** com paridade medida: logits `max|Δ|=1,6e-5`; CE `4,8e-7`; greedy 99,7%.
- Colab notebook validado em CPU: compile 56 s, depois **0,128 s/imagem**; escritos em `tpu/`.
- Estimado (não medido): v5e-8 a 30–50% MFU → 34–57 img/s (3–4×).

## 6. Custo / velocidade / dado (o story que se sustenta)

| etapa | tempo | custo |
|---|---|---|
| Dataset texto 170k (captions → CLIP) | **~2 h** | $0 |
| Treino text 6k steps (207M) | **36 min** (2,8–3,0 step/s) | $0 |
| Inferência (7 passes) | **~0,07 s** compute | $0 |
| Iteração completa (dado+treino) | **~2 h 40** | **$0** |

→ **dezenas de experimentos/dia**; difusão do mesmo tamanho: dias por rodada, 20–50 passos de inferência. O NCM é **7 passes**.

## 7. Erros / lições (o que NÃO repetir)

1. **Chamar completion de "upscale"**: A usava o grosso real; o upscale de LR é **pior que bicubic**. Sempre comparar com **bicubic** e com o **guide**.
2. **Teste de K confundido**: k-means euclidiano sem normalizar → conclusão errada ("K não ajuda"); refazer com **k-means esférico**.
3. **Julgar o texto com 6k steps**: era 0,14 época; não é veredito. Precisava 1–2 épocas.
4. **Confundir compute com wall**: no ZeroGPU o wall é **packing/fila**, não o modelo.
5. **Não subir o ckpt**: um sandbox caiu e o peso se perdeu; **sempre uploader** (agora está).
6. **Deploy sem testar `/info`/tema**: o Space quebrou em "No API found"/texto branco; testar `/config`, `/info` e screenshot.
7. **1024 a partir de 64×64** = 0,03 bpp → não é viável; precisa SR/128×128.
8. **Trocar de alvo toda hora**: o custo é não terminar nada. **Um alvo por vez.**

## 8. Decisões

- **Upscale VQ**: **não é claim**; fica como experimental, bicubic é melhor. SR de verdade = modelo **codec-free residual** (novo).
- **Text-to-image**: é o alvo; **treinar mais épocas** no CLS; se não aderir, **escala** (TPU/400M/1M) e cross-attention com tokens.
- **O pitch**: arquitetura 7-pass + **custo/velocidade/iteração** medidos; qualidade vem com escala.
- **1024**: SR dedicado (guide 1024) ou latente 128×128 (TPU); não o codec 64×64.

## 9. Artefatos (duráveis)

- Código/experimentos: `exp/{build_text_emb,exp4_text,exp4_sample,exp5_prefix,exp5_sample,exp3_dec_perc}.py`; `cloud/_launch_*`.
- HF: `jyrrj/ncm-codes-land-pure` (`ckpt/hirespar_512_text.pt` @6k, `ckpt/hirespar_512_text2.pt` @8k+; `vq/hirespar_512_perc.pt`), `jyrrj/ncm-codes-land-text` (17 shards), `jyrrj/ncm-knowledge` (docs/panels).
- Space: `jyrrj/ncm` (Upscale/refine, Free generation, Text→image experimental).
- Painéis: `samples/upscale_eval2.png`, `samples/text_gen_6k.png`, `samples/prefix_gen_6k.png`, `samples/text2_gen_8k.png`.
