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
- **Novo por camada:** após o self-attn, uma **cross-attention** com os 16 tokens do texto.
- Pesos: warm do **`hirespar_512_landpure.pt`** (backbone); cross-attn/text_proj novos.
- Decoder: o **perceptual** (`vq/hiresvq_512_perc.pt`).

### Esboço de implementação (copiar/adaptar)

```python
class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)
    def forward(self, x, kv):                       # x:(B,L,d) kv:(B,16,d)
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]

class TextCond(nn.Module):
    def __init__(self, d, nh, nl, nt=16):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])
    def kv(self, tok):                              # tok:(B,16,512) fp16
        return self.proj(tok.float()) + self.pos

def encode_prefix_xattn(net, x, P, kv, xa):
    # igual a par_train_fast.encode_prefix_lm, + a cross-attn apos o self-attn
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads; hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2); k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)                       # prefix-LM, sem mascara
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = xa[i](x, kv)                            # <-- texto
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
        x = x + h
    return x
```

- Escala 0: `x = cls (B,1,d)` → `encode_prefix_xattn(net, cls, 1, kv, xa)` → head.
- Escalas 1..6: prefixo = `[cls] + codes(<si)` (pos/lev como no `ParGen`); a query
  upsampled; `P` = tamanho do prefixo; mesma função.
- Treino: `logits`/`loss` do `exp4_text.py` trocando `encode_prefix_lm` por
  `encode_prefix_xattn` e passando `kv`/`xa`.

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

## 5.1 Alternativa RÁPIDA: D16 (1365 tokens, 4× menos) — testa o texto em ~1 h
- O passo é **compute-bound** (~2,4 step/s em 5461 tokens; GPU 100%, VRAM 29%). VRAM não é o limite.
- **D16 (down=16)**: 6 escalas (1..32) = **1365 tokens** (4× menos) → passo ~3–4× mais rápido.
- Dados: **fatiar os primeiros 1365** dos códigos **puros** (já emb-pooled) — sem novo build.
- Qualidade: reconstrução do latent 32×32 ~**20,9–24,4 dB** (mais suave que D8 22,7); o decoder
  recebe o 32×32 **upsampleado 2×** para 64×64.
- Uso: testar a **aderência do texto** rápido; se funcionar, repetir no D8 (qualidade).
- Implementação: `--latent d16 --slice-codes` (cf 6 escalas/lsum 1365) + decoder upsample 2×.

## 5.2 RESULTADO v4 (06/12): CLASSE DE CENA — MELHOROU
- **Rótulos limpos**: `argmax(caption embedding × 7 prompts de cena)` → `ncm-codes-land-text/`
  `class.npy` (170k uint8), `class_pooled.npy` (7×512), `class_tokens.npy` (7×16×512).
- Trainer **`exp/exp7_class.py`** (warm text2, compile, **3,12 step/s**); ckpt
  **`hirespar_512_class.pt`**; sampler **`exp/exp7_sample.py`**.
- **CLIP @1k = 0,239** (caption CLS 0,233 @30k; cross-attn 0,222) → **o gargalo era o DADO**.
- Por classe: lake **0,271** · desert 0,241 · beach 0,240 · mountain 0,228 · forest 0,226 · field 0,223.
- Demo: **seletor de 7 cenas** (paisagem/montanha/praia/floresta/lago/deserto/campo).

## 6. Caminhos/estado

- Sandbox atual: URL no `STATE.md` (local) e o **token no `STATE.md`/AGENTS** (não publicar).
- Token builder rodando: log `/marimo/ncm/tokens.log`; launcher `cloud/_launch_tokens.py`.
- Ckpts: base `hirespar_512_landpure.pt` @155.5k; prompt CLS `hirespar_512_text2.pt`
  @22k local (30k efetivos, CLIP 0,233); mask @10k; perc decoder.
- Space: `jyrrj/ncm` (Text→image experimental).
