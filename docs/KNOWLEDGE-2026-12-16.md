# KNOWLEDGE — 2026-12-16 — NCM: o que faz o modelo SEGUIR o prompt + velocidade

> Durável. Se a sessão resetar, ler este + `STATE.md` + `AGENTS.md`.
> Docs relacionados: `DIAG-BEACH-SMALL.md`, `FIX-NCM-TEXT.md`, `GOAL-5X.md`, `PLAN-BEACH-SMALL.md`, `KNOWLEDGE-2026-12-12.md`.

## ⭐ 1. O QUE FEZ O MODELO SEGUIR O PROMPT (o achado principal)
1. **PROMPT DESCRITIVO, não curto de classe.** `"a sandy beach with blue ocean"` → **praia (céu + mar turquesa + areia)**; `"a photo of a beach"` → montanha/paisagem; `"a beach with palm trees"` → costa azul (sem palmeira); `"a rocky coast at sunset"` → pôr do sol. O texto **não** estava OOD (cos 0,387 vs captions 0,346) — o modelo só responde a descrição.
2. **CFG = 2** (não 1): em CFG 1, prompt curto sai lavado; CFG 2 dá a cena; CFG 4 em prompt curto satura/artefata. (A rota rápida mantém **CFG=2**.)
3. **GPU fp16** (não CPU fp32): o mesmo ckpt/prompt na **T4 fp16** saiu **saturado/legível**; no CPU fp32 saía **lavado**. O "lavado" era CPU/CFG/prompt, **não** o decoder (`hiresvq_512_perc` é o melhor: nitidez 6–9×, CLIP igual/melhor que `strong`).
4. **CAPACIDADE (400M) > épocas**: 28M com 8 épocas (só praia) → mancha/colapso (texto só mudava cor; e1 colapsava num código por prompt); **400M com 0,5 época (~60k imgs)** → paisagem coerente, layout de praia e **mar turquesa + areia** com prompt descritivo. O 400M é o caminho.
5. **Escalas**: **e1 = cor global** (azul uniforme); **e2 (2×2) = layout** (céu/areia/mar); finas = detalhe. Pular a 64 suaviza detalhe, não a cena. Com 2 escalas já dá para "extrair" o layout.

**O que NÃO era a causa (fechado com medição):**
- **Pad do prompt**: `pad` / `zeropad` / `eos` dão imagens quase idênticas (≤0,07 nat no e1) → não é pad.
- **Extração do texto**: sampler == builder (`cos 1.000000`, `max|Δ|≈1e-5`) → não é mismatch.
- **Prompt OOD**: não (cos 0,387 vs 0,346 baseline).
- **Decoder**: `perc` é o melhor; `strong` é mais borrado. Não é o decoder.
- **Decoder/alinhamento/tokenizer**: já exonerados antes; dados de praia não faltam (29.395).

## 🧠 2. Texto no treino (medido no 400M r005, step 2000 ≈ 0,5 época)
- CE e1 (praia): true **3,63** < zero **4,44** < p_beach 3,88 < p_desert 4,28 < p_forest 5,69 → **o texto é ouvido no e1**.
- **Por token (escalas 1–16): true 1,8764 ≈ shuffled 1,8761** → **ignorado** no resto; Δclass **0,0055** (meta 0,05). O texto move só 1 token de 341.
- Com `--scale-weight sqrt`, o e1 leva **0,79%** do gradiente; **`--scale-weight equal`** → **14,3%** (o lever do treino). `--text-drop 0.1` manter.
- Meta pré-registrada (A100): **Δclass ≥0,05**, CE(e1|true) ≤3,0, top-1 praia ≥2× acaso com CFG≤2.
- **Não** trocar para captions descritivas sem A/B (descritivo já foi pior: 3,95 vs 3,88 no e1).

## ⚡ 3. Velocidade (medido)
| modelo | CPU Kaggle e2e | T4 fp16 |
|---|---|---|
| 11M@256 | **0,13–0,34 s** (o "ms") | — |
| 28M@512 | 5,4–6,4 s | — |
| **400M@512** | 70,7–75,0 s | **3,18 s / 4,07 GB** (fp32 6,5 s/5,2 GB) |

- 400M/11M = **544×** (15,9× tokens × 48,6× params); escala 64 = **80–84%** do tempo; último passe self-attn 20,3 s + MLP 16,5 s + cross 4,9 s (CPU).
- **5× na T4 (N=5, fp16)** — `docs/GOAL-5X.md`:
  - **A. CFG=2 + pula 64 + decoder 256 compilado: 0,318 s** (16,65× vs baseline da tarefa; 5,3× vs prod+mem-eff; PSNR 28,33 dB, CLIP 0,918) ← **mesma guidance**, cena coerente, detalhe fino suave.
  - **B. CFG=1 + pula 64 + dec256: 0,153–0,194 s** (27–31×; PSNR 30,93 dB vs CFG=1).
  - **C. CFG=1 + 7 escalas: 0,824–0,925 s** (5,9–6,6×; **91% códigos idênticos**, PSNR 34,3 dB).
  - **D. CFG=2 + 7 escalas, só implementação: 1,585 s** (3,34×; PSNR 29,3, CLIP 0,972). Teto exato na T4.
- Baseline re-medido 4,68–5,48 s/9,71 GB; `enable_mem_efficient_sdp(True)` sozinho = **3,1×**; KV-cache **não é equivalente** (28% códigos).
- **Diminuir escalas > otimizar atenção quadrática**: pular a 64 é fácil (4,9–6,99×); a atenção O(L²) só cai com local/linear = arquitetura + retreino.
- **2 T4 split não reduz latência** de 1 imagem (camadas/escalas sequenciais); só VRAM (4,1 GB). Decoder na RAM (CPU) economiza 1,5 GB e custa +3 s. O paralelismo real é **dentro de cada escala** (todos os tokens num forward); as 7 escalas são sequenciais.
- **4-bit (bnb NF4) não roda na T4** (sm_75; AssertionError). Testar na A100 (sm_80+).
- `dec256`, `trans128`, cortar camadas, skip32, TensorRT/INT8: rejeitados com número no doc.

## 📦 4. Dados
- `jyrrj/ncm-codes-land-text` **aligned**: 125.198; campos `_codes` (uint8 5461), `_tokens` (fp16 16×512), `_labels` (7 classes), `_text` (**embedding CLIP 512-d**, **não** caption). **Sem pixels/URLs/captions** no alinhado.
- `labels`: `["landscape","mountain","beach","forest","lake","desert","field"]`, beach=2, **29.395**; CLIP zero-shot; só **47%** das praias têm mar+areia (tem piscina/gente/ilustração).
- **`aligned2m`**: 242 parts, ~12,9 GB, mesma estrutura (cc12m/cc3m/fine/canary) — mais diverso, para não decorar.
- r005 = 2000 steps ≈ **0,5 época (~60k imgs, ~14k praia)**. 28M `equal` 8 épocas em 12k praia memorizou (gap ~7 nats: e1 treino 0,37 vs limpo 8,39).

## 🖥️ 5. Infra / contas / lições
- **Kaggle**: máx **2 sessões GPU**/conta (CPU avulsa não conta); contas "too new" bloqueadas até verificação; **TPU 20h/sem, reset sáb 00:00 UTC**; GPU 30h/sem; **fila de TPU >35 h** (conta `mglsln23`).
- Contas: `mglsln23` (roda GPU/TPU), `miguelsolanochhhhhm` (GPU ok; TPU cai em CPU), `caioandradevweewvwev` (novo; roda; TPU cai em CPU). Tokens em `cloud/`/STATE.
- **Snowflake**: política bloqueia GPU/AI em trial sem cartão; egress 509009; contas lockadas — morto sem cartão.
- **OpenToken**: proposta em **prioridade**; **~100 h A100** (~4 dias, ~19/12) → treinar o 400M com `equal` + `text-drop`.
- **Disco**: um log de shell de 20 GB encheu o C:. Limpeza: `_diagdata`, `_cpu`, `_lkdata`, `_tpu`, `cloud/tmp`, ckpt AR antigo → 35,5 GB livres.
- **Regras**: nunca CPU local para medir/treinar; Kaggle CPU p/ eval, T4 p/ 28M, A100/TPU p/ 400M treino; sem T4 p/ 400M treino (OOM bs2); honestidade (medir, olhar a imagem, dataset/épocas).

## 🎯 6. Próximo (quando A100 entrar)
1. 400M `--scale-weight equal --text-drop 0.1 --amp bf16` (A100), dados `aligned2m` ou 125k, checkpoints por CE limpo.
2. Avaliar: Δclass ≥0,05; e1 ≤3,0; top-1 praia ≥2× acaso; olhar imagens (prompt descritivo, CFG 2, fp16).
3. Testar 4-bit na A100 (VRAM) e a rota A (0,318 s T4) para inferência rápida.
4. `aligned2m` para diversidade; rebuild só-mar (CLIP de imagem) se o mar ainda faltar.
