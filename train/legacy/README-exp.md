# exp/ — experimentos decisivos (rodar no sandbox do usuário, não no PC)

Três scripts, um dia de GPU no total. Eles **não treinam** por padrão e **não tocam**
no pipeline de treino. Leia `docs/OPTIONS-SHARP.md` antes.

## 0. Pré-requisitos

- `HF_TOKEN` com acesso a `jyrrj/ncm-checkpoints`.
- Pesos: `hiresvq_512.pt`, `hiresvq_512_strong.pt` (baixados automaticamente).
- Checkpoint do TX: `hirespar_512_landpure.pt` no diretório atual (ou `--ckpt`).
- Val: `val_landpure.npy` (`(N, 5461)`, D8) ou outro `--val`.
- `pip install torch torchvision pillow numpy huggingface_hub`.
- `HIRES_DOWN=8` (o `exp1` já seta; o `exp2` não usa `cfg_for`).
- GPU de preferência ≥24 GB (o `exp2` usa ~6 GB; o `exp1` usa ~8–20 GB com `--bs 4`).

## 1. D0 — auditoria do codec (`exp2_codec_audit.py`)

```bash
HF_TOKEN=... python exp/exp2_codec_audit.py --n 600 --out exp/out_d0
```

~20–40 min. Saída: `exp/out_d0/audit.json` + `panel.png` (real | recon | z-decode | K=2048).

**O que olhar:**

| Comparação | Leitura |
|---|---|
| `z_norm` ≈ `ema_K256` (gap < 0,5 dB) | quantização não é o gargalo → o teto é encoder/decoder |
| `z_norm` 3–5 dB acima | há gap de quantização; o teste de K merece ser refeito |
| `sphk_K256` ≈ `ema_K256` | o k-means esférico está bem implementado (controle válido) |
| `sphk_K1024/2048` sobe ≥1,5 dB | capacidade do codebook importa — mas o TX teria de prever mais bits |
| `corrupt_20` cai pouco | o decoder "perdoa" erros de código → geração lisa pode ser rendering |
| `corrupt_20` cai muito | cada código errado custa caro → acertar o fino é essencial |
| `dead_codes` alto / `perplexity` baixa | codebook mal utilizado → FSQ/LFQ passa a fazer sentido |

## 2. A — refinamento mascarado (`exp1_refine.py`)

Probe (sem treino, ~10–30 min):

```bash
HF_TOKEN=... python exp/exp1_refine.py --n 64 --rounds 8 --out exp/out_a
```

Baseline (sem refino) para comparar:

```bash
HF_TOKEN=... python exp/exp1_refine.py --n 64 --rounds 0 --out exp/out_a0
```

Saída: `exp/out_a/eval.json` + `panel.png` com linhas
`recon_real | one_shot | refined | free_one_shot | free_refined`.

**O que olhar em `eval.json`:**

- `teacher_per_scale["64"].acc` — se < 0,30, o TX não sabe o detalhe: o refino não
  inventa informação; priorize mais treino (`docs/OPTIONS-SHARP.md §4.12`).
- `paired.refined.hf` vs `paired.one_shot.hf` — energia de alta frequência relativa
  ao reconstruído real. **Go:** +≥15%.
- `paired.refined.acc` vs `paired.one_shot.acc` — acerto de código. **Go:** não cair.
- `paired.*.lpips_proxy` — **Go:** −≥5% (proxy; use LPIPS oficial se disponível).
- `free.hf_refined` vs `free.hf_one_shot` — mesma leitura, em geração livre.

**Kill:** FID-proxy/LPIPS piora, code-acc cai >2 pts, ou 16 A/B cego <50%.

### Se o probe não mover (esperado, pois a máscara é OOD)

```bash
python exp/exp1b_finetune_mask.py --seq seq_landpure.npy \
  --ckpt hirespar_512_landpure.pt --steps 15000 --bs 2 --accum 2 \
  --lr 5e-5 --out hirespar_512_landpure_mask.pt
```

15k passos @ ~1,5 step/s ≈ 3 h. Ele treina o TX com máscara aleatória `p~U(0.1,1)`
na escala 64, loss **só** nas posições mascaradas, e salva `net.mask` no checkpoint.
Depois rode o refinamento com esse ckpt:

```bash
HF_TOKEN=... python exp/exp1_refine.py --ckpt hirespar_512_landpure_mask.pt \
  --start mask --rounds 8 --out exp/out_a_mask
```

`--start mask` começa com todas as posições mascaradas (o caminho one-shot com `up`
não é treinado no fine-tune mascarado). Se `--ckpt` não tiver `mask`, o script cai no
embedding CLS e avisa.

## 3. Ordem recomendada

1. `exp2` (D0) — 30 min, decide se o problema é codec ou TX.
2. `exp1 --rounds 0` — baseline pareado (30 min).
3. `exp1 --rounds 8` — probe (30 min). Se promissor, avaliar em 2k imagens.
4. Se necessário, fine-tune mascarado (3 h) + `exp1 --ckpt ..._mask.pt`.
5. Em paralelo/compartilhando a GPU: `docs/OPTIONS-SHARP.md §6.2` (decoder perceptual).

## 4. Não faça

- Não rode com `--n` grande no primeiro teste (a atenção da escala 64 é 5462²).
- Não interprete PSNR sozinho: olhe HF + LPIPS juntos.
- Não compare números absolutos com 22,7 dB usando `ref_img` (reconstrução) como
  referência; o PSNR em `paired` é **relativo** (gerado vs reconstruído real).
- Não copie este código para o pipeline de treino sem revisar shapes/dtypes.
