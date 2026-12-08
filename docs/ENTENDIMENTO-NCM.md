# Entendimento do NCM — como o modelo funciona e como iremos treiná-lo

> Baseado no código real clonado em `ncm/` (HazyResearch/ncm, MIT) e no paper
> **Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation**
> (arXiv 2610.14162, out/2026 — Kumbong, Khare, Mlauzi, Woen, Ding, Buchanan,
> Arora, Mirhoseini, Ré).
>
> Este documento é o "estado da arte do entendimento" antes de escrever qualquer
> código de treino/MLA.

---

## 0. Fatos verificados do ambiente e do repositório

| Fato | Evidência |
|---|---|
| O NCM existe e é real | repo `github.com/HazyResearch/ncm`, paper arXiv 2610.14162 |
| O repo **não tem loop de treino** | só existe `evaluate.py` + `scripts/eval_shard.py` / `eval_merge.py`. `grep` por `optimizer/backward/def train/scheduler` não acha nada |
| O repo é de **inferência/avaliação**, não de treino | README fala de treino, mas o código entregue é só geração + métricas |
| **Esta máquina não é o host de treino** | não há `nvidia-smi` nem `nvcc`; Python 3.13.5 no Windows |
| Checkpoints prontos | HuggingFace `hazyresearch/ncm-checkpoints` + `ncm-datasets` |

**Consequência prática:** o item "adapte o loop de treino" não é uma adaptação
pequena — é **escrever os dois estágios de treino do zero** (tokenizador VQ-VAE +
gerador NCM) a partir do paper, porque nada disso está no repo.

---

## 1. O que o NCM é (de verdade)

NCM é um framework **de dois estágios** para geração de texto **paralela e
coarse-to-fine**. Não é autorregressivo token-a-token, e **não é difusão**.

```
Estágio 1  →  Tokenizador VQ-VAE multiescala residual   (aprendido 1x, depois CONGELADO)
Estágio 2  →  Transformer "Next-Concept" que gera a hierarquia nível a nível
```

### 1.1 Hierarquia de códigos

O texto `x` (L tokens) vira uma hierarquia de `K` níveis de códigos discretos:

```
r_1, ..., r_K      com r_k ∈ {1..|V_k|}^{ℓ_k}      e   ℓ_1 < ℓ_2 < ... < ℓ_K = L
```

- Cada nível tem **seu próprio codebook** `V_k`.
- Cada nível **quantiza o resíduo** deixado pelos níveis anteriores
  (residual VQ, estilo VAR / RQ).
- `ℓ_k` (número de códigos do nível k) **cresce**: começa curto/grosseiro
  (resumo do "assunto") e termina longo/fino (`ℓ_K = L`).
- **Nested dropout** no treino do tokenizador força os níveis iniciais a serem
  informativos por si só (não dependerem dos finos).

**Nuance importante:** o total de códigos `Σℓ_k` é **maior** que `L` (ex.:
LM1B → `Σℓ_k = 641` para `L = 128`). Não é compressão de sequência; é uma
representação multiescala **sobredeterminada**, gerada em poucos passos.

### 1.2 Condicionamento: reconstrução cumulativa (contínua)

O gerador não condiciona nos *tokens* já gerados. Ele condiciona na
**reconstrução cumulativa**:

```
ẑ^(k) = ẑ^(k-1) + R_k( e_k(r_k) )      (contínuo, dim = embed_dim do VQ-VAE)
p(r_1:K) = Π_k p(r_k | ẑ^(k-1))
```

Dentro de um nível, os `ℓ_k` códigos são **independentes entre si** → geráveis
em **1 forward pass** (paralelo). Por isso a geração tem `K` passos (poucos),
não `L`.

### 1.3 Máscara de atenção (código: `models/next_concept.py`)

A sequência de entrada é a concatenação `[ prefixo (P) | níveis-alvo (T=Σℓ_k) ]`.
A máscara `attn_mask_for_masking` é montada em 4 blocos:

```
            prefixo(P)   níveis(T)
prefixo(Q)    zeros        -inf        ← prefixo é BIDIRECIONAL, não vê o alvo
níveis(K)     zeros      block_diag    ← alvo vê TODO o prefixo + só o próprio bloco
```

- `attn_pattern: block_diagonal` (padrão): cada bloco de nível atende só a si
  mesmo → é isso que mantém os níveis "paralelos".
- `attn_pattern: block_causal`: nível k atende níveis ≤ k (variação alternativa).
- `query_level0`: o nível 0 é gerado de "queries" aprendidas (não tem bloco de
  entrada próprio).
- RoPE é **por nível**: reinicia em 0 a cada nível; o prefixo ocupa `[0..P-1]`.
  `rope_base` = 1e4 (LM1B) / 1e5 (XSum).

### 1.4 Passo de treino (paper, Algorithm 1)

1. Tokenizador (congelado) codifica `x` → alvos `r_1:K`.
2. **Conditioning corruption**: substitui uma fração dos códigos de
   condicionamento por outros do mesmo codebook (alvos intactos) → robustez a
   erro acumulado na geração.
3. Monta `ẑ̃^(k)` resized/projetado para `ℓ_k` posições, para todo k.
4. **Um único forward** prevê TODOS os níveis de uma vez (atenção mascarada).
5. `L_NCM = -Σ_k w_k Σ_i log p_θ(r_k^i | ẑ̃^(k-1))`, com `w_k = ℓ_k^{-α}/Σ ℓ_j^{1-α}`.

### 1.5 Geração (paper, Algorithm 2) + o cache que existe de fato

- `K` forwards, nível a nível; dentro do nível, todos os códigos em paralelo.
- Decoder do VQ-VAE mapeia `ẑ^(K)` → distribuição de tokens.

**O único cache que existe é o do PREFIXO** (`prefix_len` posições), e ele é
reusado entre os `K` níveis — ver `generate(..., use_kv_cache=True)` em
`next_concept.py`: calcula `prefix_kv` 1x e depois, a cada nível, restaura esse
K/V e roda só o bloco corrente. Sem `use_kv_cache`, o prefixo é **recomputado
K vezes** (`_decode_level_logits`).

---

## 2. Números reais de duas configs

| | XSum (condicional) | LM1B-large (não-cond.) |
|---|---|---|
| `n_layer` / `n_embd` / `n_head` | 12 / 768 / 12 | 36 / 1280 / 20 |
| níveis `ℓ_k` | [4,6,10,14,20,26,32,40,48] | [1,8,16,24,32,40,52,64,76,92,108,128] |
| `Σℓ_k` (len. concat. treino) | 200 | 641 |
| `prefix_len` P | **512** | 1 |
| len. final `ℓ_K` = L | 48 | 128 |
| `rope_base` | 1e5 | 1e4 |
| Máscara | block_diagonal (+prefixo) | block_diagonal (+prefixo) |

**Observação-chave de custo.** O comprimento efetivo de atenção no treino é
`P + Σℓ_k`. Com P grande (XSum: 512), o termo dominante é **`P²`** (a
auto-atenção do prefixo): ~262k de ~371k "pares" → ~70% do custo é o prefixo.
Ou seja, **em cenário tipo chat (histórico longo = prefixo longo), o gargalo é o
prefixo**, não os níveis.

---

## 3. Correções ao documento de arquitetura original

1. **"NCM mantém o histórico de todos os níveis → estoura VRAM em >32k".**
   Meio certo, meio errado:
   - No **treino**, sim, a sequência contém todos os níveis concatenados
     (`P + Σℓ_k`) num só forward — mas isso é uma sequência *fixa*, não crescente.
   - Na **inferência** NÃO existe cache crescente de tokens. A geração é
     não-autorregressiva; o único cache é o do **prefixo** (tamanho fixo `P`).
   - O alvo real de compressão não é "o histórico de níveis", é o **cache do
     prefixo/prompt** (e a K/V efêmera do treino).

2. **"MLA precisa respeitar as fronteiras de cada nível (block-diagonal)".**
   Não. A máscara é quem separa os níveis. MLA é **ortogonal à máscara**: MLA só
   muda *como* K/V são calculados e cacheados. O que realmente precisa de cuidado
   no MLA aqui é: (a) **RoPE por nível** (o código guarda K já rotacionado no
   cache → com MLA você guarda o latente *pré-RoPE* + `k_pe`), e (b) o prefixo
   **bidirecional** (sem hipótese causal).

3. **"Quantização INT8/FP8 reduz VRAM em até 4x".**
   FP8/INT8 = **~2x** vs BF16. 4x seria INT4. (DeepSeek V3 de fato cacheia KV em
   FP8, então FP8 do latente é a escolha natural.)

4. **`ℓ_k` são comprimentos de código por nível**, e `self.L` no código é a
   *soma* `Σℓ_k` (comprimento concatenado de treino), não `ℓ_K`. Não confundir.

5. **"~1B de tokens de conversação".** O NCM foi validado em modelos pequenos
   (~400M no LM1B-large) e justamente com *menos* tokens que DLMs. 1B tokens é
   um orçamento pequeno para chat de qualidade; o teto de qualidade vira o
   **tokenizador VQ-VAE** (a reconstrução dele limita tudo).

---

## 4. Onde MLA + quantização entram de fato

Ponto de inserção natural: **`SelfAttention`** em `models/common.py` — hoje é MHA/GQA
com caminho de cache de prefixo já pronto (`cached_k/cached_v`).

- **MLA para o cache do prefixo** (e para a K/V de treino): guardar um latente
  `c = x W_down` (ex.: `d_c = 512`) + vetor RoPE `k_pe`, reconstruir K/V na
  atenção. Cache/token/camada ≈ `d_c + d_pe` em vez de `n_kv_head · hd · 2`.
- **Onde o MLA NÃO ajuda:** no *compute*. Com prefixo longo, o custo é `P²`
  de atenção; compressão de cache reduz memória, não FLOPs.
- **Quantização do latente MLA (FP8/INT8)** com escala por token: corte de ~2x
  de memória, com fine-tuning/PTQ de calibração.
- **Atenção híbrida (local/global)** é compatível: local = sliding window dentro
  do bloco do nível; global = prefixo. Cuidado: janela no prefixo pode quebrar
  coerência de longo prazo — testar.

---

## 5. Como vamos treinar (pipeline real)

```
Fase 1  Tokenizador VQ-VAE multiescala residual   ← escrever do zero
        (encoder/decoder + quantizador EMA + nested/fine-drop + code corruption)
        Loss: CE de reconstrução + commitment/latent VQ (eq. 9 do paper)

Fase 2  Gerador Next-Concept (este repo)          ← escrever loop do zero
        Congela tokenizador. Um forward para todos os níveis.
        Loss: CE ponderada (eq. 10) + conditioning corruption.
        Heads: atadas ao codebook (tie_heads_to_codebook) ou lineares.

Fase 3  Quantização do cache KV MLA (FP8/INT8)    ← depois de 1 e 2 estáveis
        PTQ com calibração; opcionalmente QAT leve.
```

Ambos os estágios precisam de: dataset → tokens → modelo → otimizador
(AdamW) → warmup de LR → bf16/amp → checkpoint/resume → logging. Nada disso
existe no repo hoje.

---

## 6. Ambiente / hardware

- **Host de treino**: RTX PRO 6000 Blackwell (96 GB, `sm_120`), **Linux**
  recomendado (Triton/`flex_attention`/compilação são frágeis no Windows).
- **PyTorch**: build com **CUDA 12.8+** (`cu128`/`cu129`) — necessário p/ Blackwell.
  `pip install torch --index-url https://download.pytorch.org/whl/cu128`.
- **bf16** nativo; `torch.compile` + `flex_attention` são o caminho para a máscara
  custom (block-diagonal + prefixo).
- Repo usa sharding por GPU em `scripts/` → multi-GPU via `torchrun`.

---

## 7. Gargalos de memória/velocidade e o que usar

1. **Prefixo `P²`** (chat com histórico longo) é o gasto dominante de compute.
   → FlashAttention ajuda no *compute/memória da atenção densa*, mas a máscara
   block-diagonal é custom.
2. **FlashAttention-2**: suporta `attn_mask` aditivo, mas não explora a
   *esparsidade* block-diagonal. **FlashAttention-3**: é Hopper (sm_90); suporte
   a Blackwell é recente/limitado. Para a máscara custom o caminho viável é
   **PyTorch FlexAttention** (`torch.nn.attention.flex_attention`) — que o próprio
   repo já implementa (`use_flex_attention`, `_get_flex_block_mask`).
3. **Recomendação**: `flex_attention` + `torch.compile` (já pronto no repo), não
   FA2/FA3 à mão. Validar `create_block_mask` no `sm_120`.
4. **Cache de prefixo recomputado K vezes** sem `use_kv_cache` → sempre usar
   `use_kv_cache=True` na geração.
5. **MLA** reduz o cache; combinar com `use_kv_cache` e quantização do latente.
6. `Σℓ_k > L`: o tokenizador é sobredeterminado → mais códigos, mais heads;
   vigiar memória das heads por nível.

---

## 8. Próximos passos propostos

1. Escrever `train_tokenizer.py` (Fase 1) + `train_ncm.py` (Fase 2) espelhando o
   paper, com o `models/` existente.
2. Implementar `MLALatentAttention` em `models/common.py` (down-proj + `k_pe`
   RoPE por nível + cache de prefixo latente), mantendo a máscara intacta.
3. Pipeline de dados de chat (OASST/UltraChat/ShareGPT) → chat template →
   pré-tokenizador (GPT-2) → `data/`.
4. Expor `use_kv_cache`/MLA/quantização em config e validar com `evaluate.py`.
5. Medir memória/compute (prefixo vs níveis) e só então calibrar FP8/INT8.
