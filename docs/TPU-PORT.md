# TPU-PORT — NCM (prefix-LM paralelo, 7 passes) em JAX/TPU

> Data: 04/12/2026. Alvo: **TPU v5e-8 / v4-8** (TRC e Colab TPU).
> Regra deste documento: **medido** = rodou e o número está no log/JSON;
> **estimado** = conta de FLOPs/analogia, ainda não medido no TPU.
> Licença do projeto: **CC BY-NC 4.0 (uso não comercial)**.

---

## 1. Decisão de stack: **JAX (+ Pallas)**, não PyTorch/XLA

| critério | **JAX/TPU (escolhido)** | PyTorch/XLA |
|---|---|---|
| atenção flash no TPU | **Pallas/splash** (`jax.experimental.pallas.ops.tpu.flash_attention`) + `jax.nn.dot_product_attention` | sem kernel próprio; depende do lowering do XLA a partir de SDPA |
| máscara block-causal sem materializar 5461² | 2 chamadas por escala (prefixo causal + queries full) — idêntico ao `_sdpa` do PyTorch | idem em teoria, mas o SDPA no XLA:TPU tem suporte irregular a `is_causal`/mask |
| sharding | `jax.jit` (= pjit) + `Mesh`/`NamedSharding`, GSPMD maduro | `xm.mark_step`, `MpDeviceLoader`, sharding manual/SPMD menos ergonômico |
| compilação | 1 executável por (bs, accum) com shapes estáticas; doação de buffers (`donate_argnums`) | XLA lazy + `mark_step`; menos controle de doação/alocação |
| maturidade TPU | stack canônica (MaxText/Pax/AlphaFold) | best-effort; ecossistema menor no TPU |
| portabilidade | CPU/GPU/TPU com o mesmo código; `attn=auto` troca o kernel | GPU/TPU; CPU ok |
| risco de "reimplementar" | médio: precisamos reescrever o `TX` (feito e **validado por paridade**) | baixo: mesmo código, mas performance/atenção pior |
| ecossistema local | `optax` (AdamW/clip/schedules) cobre o que o `par_train_fast` usa | já pronto |

Conclusão: **JAX**. O único custo real é reimplementar o `TX` — mitigado pela
paridade numérica medida (§4), que é exata em fp32. O estilo foi herdado de
`_tpu/dlm_text_xla.py` (shapes fixas, bf16, checkpoint no HF), mas com o stack JAX.

> Em JAX ≥ 0.4 **`pjit` == `jax.jit`** com `in_shardings`/`out_shardings`
> (`jax.experimental.pjit` é alias). Aqui usamos `jax.jit` com os arrays já
> shardados (`jax.device_put` + `NamedSharding`), que compila o programa para aquele
> layout e evita passar specs por folha (o `opt_state` tem leaves escalares).

---

## 2. O que foi implementado

### 2.1 Arquitetura (idêntica ao `ParFast`/`ParGen`)

Por escala `s ∈ {1,2,4,8,16,32,64}` (LSUM 5461):

```
prefixo  P = [CLS] + códigos VERDADEIROS das escalas < s     (tok + lev + pos)
queries  Q = mapa da escala s-1 upsampleado (repeat_interleave) + lev(s) + pos
x = [prefixo | queries]
atenção: prefixo causal entre si; prefixo NÃO vê queries; queries veem TUDO
head/CE só nas queries; CE por escala; agregação token|sqrt|equal
```

Equivalências mantidas com o caminho rápido (e checadas na paridade):

* atenção block-causal == `SDPA(prefixo, causal) + SDPA(queries, full)` — **sem**
  tensor `(P+Q)²` (o pico de memória do caminho `mask`);
* embedding **incremental** do prefixo (cada código é embedado 1×);
* upsample **inteiro** (`repeat_interleave`) e não `interpolate(float)`;
* LayerNorm com acumulação fp32 e saída no dtype do compute (como o autocast);
* `[CLS] = tok.weight[K] + pos.weight[0]`; `pos` do código `i` é `i+1`.

### 2.2 Performance (o que foi de fato otimizado)

| técnica | onde | efeito |
|---|---|---|
| sem máscara materializada | `ncm_jax._attn_prefix_lm` | mata o `(5461)²` fp32 = 119 MB/alvo e o caminho MATH lento |
| **Pallas splash attention** | `_attn_pallas` (KV pad p/ múltiplo de 128 + `segment_ids=-1` no padding) | kernel de flash do TPU; `head_dim=64` suportado |
| fallback XLA | `jax.nn.dot_product_attention` | portabilidade (CPU/paridade) e plano B |
| bf16 no compute, fp32 master | `cast_tree` 1×/passo | ~2× FLOPs vs fp32; Adam em fp32/bf16 opcional |
| `donate_argnums=(0,1)` | `make_step` | não copia params/opt_state a cada passo |
| acumulação em `lax.scan` com carry fp32 | `make_step` | `accum` micro-passos **sem** empilhar `accum` gradientes de 0.8 GB |
| `jax.checkpoint` por bloco | `_encode` (`remat=True`) | ativações ~1× por camada; permite bs maior |
| shapes 100% estáticas | tudo | 1 compilação por (bs, accum); XLA sem re-trace |
| input uint8 no host + `device_put` assíncrono | `SeqFeeder` | 1 byte/código; sem mmap no passo |
| sharding `dp` (+`tp` opcional) | `Mesh`, `NamedSharding` | batch dividido; redução global correta (medida, §4.4) |
| loss/CE em fp32 | `_ce_sum` | estabilidade (igual ao `F.cross_entropy` com `.float()`) |

Custo por amostra (analítico, **estimado**): `2·N·tokens` só do FF ≈ 3.03 TFLOP com
N=207.7 M e 7.285 tokens de ativação; atenção (prefixo causal + bloco de queries)
≈ 1.53 TFLOP; total **fwd ≈ 4.58 TFLOP/amostra**, **fwd+bwd ≈ 13.7 TFLOP**.
(`jax` faz fwd+bwd ≈ 3× fwd; a fórmula está em `ncm_jax.flops_per_sample` e é a
mesma usada no log do trainer.)

### 2.3 Escala

* Default: **data parallel** em todos os chips (`dp = n_devices`), pesos replicados
  (207.7 M params → 0.83 GB fp32 + 1.66 GB Adam fp32 ⇒ ~2.5 GB/chip; cabe nos 16 GB
  do v5e). `bs` global 32, `accum` 4 ⇒ 1 amostra/chip/micro.
* `--tp N` existe e foi **validado numericamente** (selfcheck), mas é
  *weight-sharded conservador* (matmuls grandes no eixo contratado → soma parcial +
  all-reduce). Serve para memória, **não** para throughput; no v5e-8 o modelo cabe
  replicado (por isso `tp=1` é o default).
* Recomendação de tuning: pelo menos **2 amostras/chip/micro** para GEMMs eficientes
  (`bs=64, accum=4, dp=8` ⇒ micro 16 global, 2/chip). Medir os dois.

---

## 3. Paridade: como foi checada

`tpu/parity_cpu.py` compara, no **mesmo peso**:

1. **logits por escala** — `M.teacher_logits` (JAX) vs `ParGen.teacher_logits` (PyTorch);
2. **CE** — JAX vs `scale_par.par_ce_loss` (token) e vs
   `opt/par_train_fast.py::ParFast(scale_weight=token|equal|sqrt)`;
3. **bf16** — JAX(bf16) vs `torch.autocast("cpu", bf16)` (mesma aritmética) e vs fp32
   (custo do formato);
4. **geração greedy** — `M.gen_codes(greedy=True)` vs `ParGen.gen(greedy=True)`.

O peso é carregado **de verdade** (`_opt/w/hirespar_256.pt`, step 6000, d=384/L=6/nh=6,
5 escalas, LSUM 341) e convertido por `state_dict_to_params` (transpose das lineares,
split do `in_proj`); o inverso (`params_to_torch_state_dict`, usado no `--torch-save`)
foi verificado por round-trip: `torch(jax→.pt)` vs `jax` = **1.2e-5**.
Entrada: 2 amostras reais (`data/real/shards/part_00000.u8.npy[:341]`).

### 3.1 Resultado medido (CPU, fp32) — `tpu/parity_256.json`

| escala | logits `max|Δ|` | rel | argmax igual |
|---|---|---|---|
| 1 | 3.58e-06 | 5.9e-07 | 1.000000 |
| 2 | 5.25e-06 | 7.4e-07 | 1.000000 |
| 4 | 5.25e-06 | 6.9e-07 | 1.000000 |
| 8 | 7.15e-06 | 7.8e-07 | 1.000000 |
| 16 | 1.62e-05 | 1.3e-06 | 1.000000 |

| CE (fp32) | PyTorch | JAX | `|Δ|` |
|---|---|---|---|
| `par_ce_loss` (token) | 6.577110 | 6.577110 | **4.8e-07** |
| `equal` | 4.938903 | 4.938903 | 4.8e-07 |
| `sqrt` | 5.925596 | 5.925595 | 4.8e-07 |

> ⚠️ O **valor** da CE (6.58/4.94) não significa nada aqui: é o ckpt D16 avaliado
> nas primeiras 341 colunas de um `seq` D8 e com targets que não são o dataset de
> treino dele. O que importa é o **delta** (4.8e-7) e o argmax (100 %).

Sanidade do próprio repo: `par_ce_loss == ParFast(token)` com `|Δ| = 0`.

### 3.2 bf16 (o que roda no TPU) — medido

| comparação | `max|Δ|` logits | argmax | `|Δ|` CE token | `|Δ|` CE equal |
|---|---|---|---|---|
| JAX(bf16) vs torch(bf16 autocast) | 2.19e-01 (rel 1.7e-2) | 0.99375 | 3.6e-04 | 1.8e-04 |
| JAX(bf16) vs torch(fp32) | 1.38e-01 | — | 1.1e-03 | — |

Leitura: o **erro de formato** bf16 (vs fp32) é ~1e-3 na CE; o **erro entre
implementações bf16** é ~3e-4. O desvio de logits é grande em valor absoluto porque
este ckpt tem logits de magnitude alta; a métrica que importa (CE/argmax) está
dentro do esperado para bf16. `fp32` é a prova de que a matemática é a mesma.

### 3.3 Geração greedy — medido

Tokens idênticos ao `ParGen` por escala: `1.0 / 1.0 / 0.9375 / 1.0 / 1.0`
(geral **99.71 %**). A única diferença é **1 token da escala 4** (empate técnico de
argmax); escala 16 e 8 batem 100 %. Ou seja: prefixo incremental + upsample +
queries estão corretos. (Com amostragem, os códigos **não** têm que bater: RNG do
torch ≠ RNG do JAX. Num modelo **não treinado** os empates são muitos — no teste
sintético a concordância cai para 88 %; por isso o teste de referência usa o ckpt
treinado.)

### 3.4 Sharding — medido (`--selfcheck`, 2 devices de CPU)

| mesh | loss | `max|Δ|` gradiente | rel |
|---|---|---|---|
| `dp=2, tp=1` vs `dp=1, tp=1` | 5.749632 = 5.749632 | 3.0e-08 | 2.2e-07 |
| `dp=1, tp=2` vs `dp=1, tp=1` | 5.641813 = 5.641813 | 4.5e-08 | 1.6e-07 |

Isso valida que a **redução global** (batch shardado em `dp`) e os **all-reduces** do
modo `tp` não mudam o objetivo. `--selfcheck` roda em segundos no TPU e é o primeiro
comando do runbook.

---

## 4. Throughput: estimado no TPU (não medido)

Base: **13.73 TFLOP por amostra** (fwd+bwd), 7285 tokens de ativação, 5461 labels.

| chip | MFU | eff. TFLOPS | bs=32 → step/s | img/s | tok/s (label) |
|---|---|---|---|---|---|
| v5e-8 (8×197 TF bf16) | 30 % | 473 | 1.08 | 34 | 188 k |
| v5e-8 | 40 % | 630 | 1.44 | 46 | 251 k |
| v5e-8 | 50 % | 788 | 1.79 | 57 | 313 k |
| v4-8 (8×275 TF bf16) | 30 % | 660 | 1.50 | 48 | 263 k |
| v4-8 | 40 % | 880 | 2.00 | 64 | 350 k |

(bs=64 só aumenta o tempo/passo, não o throughput — mesmos img/s.)

Referência **medida** no molab (RTX PRO 6000, `par_train_fast`, caminho GPU):
**66 k tok/s** (≈12 img/s). Ou seja: a estimativa honesta é **3–4× o GPU** num
v5e-8, com um pico teórico ~8× (8 chips × mesma faixa de TFLOPS/chip).

Geração (só fwd, 4.58 TFLOP/amostra, medido em FLOPs/estimado em tempo):
**~100–140 img/s** num v5e-8 se a MFU for a mesma do treino (na prática será menor:
7 passes pequenos e batch N fixo; use N≥8 para amortizar).

**O que ainda NÃO foi medido:** step/s e MFU reais no TPU; A/B `pallas` vs `xla`;
`remat` on/off; saturação de bs. O trainer imprime tudo (`step/s`, `tok/s`,
`TFLOP/s` calculado com a fórmula acima), então a primeira execução no TRC fecha
esses números em ~20 linhas de log.

---

## 5. Runbook do TRC (o que rodar e o que registrar)

```bash
# ambiente
pip install "jax[tpu]" optax -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# 1) paridade no proprio host (jax CPU no TPU VM; torch ja' vem nas VMs)
python tpu/parity_cpu.py --weights real --batch 2 \
       --seq data/real/shards/part_00000.u8.npy --json tpu/parity_256.json

# 2) sharding: tem que dar OK (loss igual, grad rel < 1e-4 em fp32)
python tpu/par_train_tpu.py --selfcheck --synthetic --bs 32 --accum 4 --steps 4

# 3) smoke (compila + 2 passos; ~1-3 min incluindo traducao XLA)
python tpu/par_train_tpu.py --seq seq_landpure.npy --steps 2 --dry-run --bs 32 --accum 4

# 4) A/B de atencao e de batch (20-40 passos cada, --log-every 5)
XLA_FLAGS="--xla_tpu_scoped_vmem_limit_kib=98304" \
  python tpu/par_train_tpu.py --seq seq_landpure.npy --attn pallas  --steps 30 --bs 32 --accum 4 --json ab_pallas.json
  python tpu/par_train_tpu.py --seq seq_landpure.npy --attn xla     --steps 30 --bs 32 --accum 4 --json ab_xla.json
  python tpu/par_train_tpu.py --seq seq_landpure.npy --steps 30 --bs 64 --accum 4 --json ab_bs64.json

# 5) treino (resume do ckpt de producao; o .pt e' lido direto)
python tpu/par_train_tpu.py --seq seq_landpure.npy --warm hirespar_512_landpure.pt \
  --steps 400000 --bs 32 --accum 4 --lr 1e-4 --scale-weight equal \
  --save-every 500 --out /tmp/ncm_tpu --torch-save --hf-repo <repo_privado> --log-every 20

# 6) amostras (decode VQ na CPU da VM)
python tpu/sample_tpu.py --pkl /tmp/ncm_tpu/tpu_s400000.pkl --n 8 --temp 0.75 \
  --out /tmp/ncm_tpu/samples
```

**Falta medir (dono: quem rodar o TRC):**
1. `step/s`, `tok/s`, `TFLOP/s` a `bs=32/64` e `accum 4/8` → preencher a tabela §4.
2. `--attn pallas` × `--attn xla` (qual vira default; hoje `auto` = pallas no TPU).
3. `--no-remat` × remat (VRAM × velocidade).
4. Paridade **512/D8 completa** (2 amostras): o script roda, mas em CPU de PC é
   proibitivo (4.6 TFLOP/amostra só fwd). Rodar no host do TPU com `--batch 1` e/ou
   comparar a CE do **mesmo batch fixo** entre JAX-TPU e PyTorch-GPU do molab.
5. Qualidade: gerar com temp 0.7–0.8 no TPU e comparar com `samples/` do molab
   (mesmo ckpt, greedy deve reproduzir; amostragem muda).

---

## 6. Riscos e limitações (honesto)

1. **Pallas não testado em hardware**: o caminho `pallas` foi escrito contra a API de
   `jax.experimental.pallas.ops.tpu.flash_attention` (JAX 0.12) e as restrições do
   kernel (`kv_seq_len % 128 == 0`, `q_seq_len ≥ 128`, `head_dim < 128` é suportado).
   O mascaramento do padding (KV pad + `segment_ids = -1`) foi validado contra
   atenção densa em CPU: `python tpu/test_attn_pad.py` → **max|Δ| = 0** em 5 casos
   (incluindo T=1366/KV=1366 causal). No TPU o `auto` escolhe pallas por escala
   (q_len ≥ 128) e XLA nas escalas pequenas. Se compilar/travar, `--attn xla` é o
   fallback de 1 flag (mede-se no §5.2).
2. **bf16 não é bit-exato** entre implementações (medido: `|Δ|CE ≈ 3.6e-4` entre JAX
   e torch bf16). O treino não depende disso; a paridade de **matemática** é o fp32.
3. **Paridade medida em 5 escalas (1..16, d384/L6)**, não nas 7 do 512. O código não
   tem branch por escala (loop Python unrolled, formas estáticas), então o risco das
   escalas 32/64 é de **forma/tempo**, não de fórmula. Rodar §5.4 fecha isso.
4. **Decoder fora do TPU**: `sample_tpu.py` gera códigos no TPU e decodifica com o VQ
   em PyTorch (CPU default; `--decode cuda` se houver GPU). É o decoder D8
   (`hiresvq_512.pt`); sem ele, `--decode none` grava só `.npy`.
5. **Dropout**: default `0.1` (igual ao run de produção, que manteve o dropout
   residual/MLP). Para comparar com `--zero-dropout` do GPU, use `--dropout 0`.
6. **Multi-host**: o `SeqFeeder` gera o batch *global* em cada processo e deixa o JAX
   fatiar por `dp` (padrão JAX: a entrada é "replicada" no host). Funciona, mas cada
   host carrega a `seq` inteira na RAM e cada processo sorteia o seu batch — o batch
   global vira uma mistura dos shards (estatisticamente equivalente). Para v5e-8
   (1 host) não é problema.
7. **Checkpoint**: `.pkl` (JAX, params+opt, resume exato) e `.pt` opcional com as
   chaves exatas do `TX` (validado por round-trip 1.2e-5) — dá para continuar no
   molab/GPU. `--resume` exige a **mesma config de otimizador** (o `opt_state` é
   reconstruído pela estrutura; trocar `--opt-fp32`/clip muda o pytree). Não há
   upload automático sem `--hf-repo`/`HF_TOKEN` (sem segredos).
8. **CPU bf16**: bug de codegen do XLA de CPU no backward (LLVM `v8bf16`); smoke em
   CPU só em `--dtype fp32`.

---

## 7. Próximos passos sugeridos

1. Rodar §5.1–5.4 no TRC (30–60 min) → preencher a tabela §4 e escolher
   `attn`/`bs`/`remat` com número, não com opinião.
2. Se pallas estiver mais lento que XLA (possível com `head_dim=64`), avaliar
   `--nh 8` (head_dim 128) — **muda a arquitetura**, só com retreino/warm parcial.
3. Continuar o run de nitidez (dataset puro, `--scale-weight equal`) no TPU: a 34–57
   img/s um passo de 5.000 atualizações (`bs=32`) leva ~1,5-2,5 h (vs ~3 h no GPU),
   com log por escala para ver a escala 64 subir sem mascarar as grossas.
4. Paridade 512 completa + `scheduled sampling` (se a nitidez não vier só de compute).
