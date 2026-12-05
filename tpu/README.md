# NCM no TPU (JAX) — treino paralelo + geração

Porte do **NCM (Non-autoregressive Coarse-to-fine Modeling)** — prefix-LM paralelo,
**7 forwards** (1 por escala 1→64, LSUM 5461) — para **TPU**, em **JAX/Flax-style**
(`jax.jit` = pjit + sharding, Pallas/splash attention, bf16, `optax`).

> **Licença:** o projeto é **CC BY-NC 4.0 — uso não comercial**. Este código herda a
> mesma licença. Nenhum segredo/token está no repositório: use a env `HF_TOKEN` se
> quiser subir checkpoints.

## Arquivos

| arquivo | o que é |
|---|---|
| `tpu/ncm_jax.py` | núcleo: params, forward por escala (prefix-LM), loss por escala, geração (ParGen), conversão `.pt` ⇄ JAX, feeder de dados uint8 |
| `tpu/par_train_tpu.py` | treino paralelo: bf16, `jax.jit` com mesh `dp`(+`tp`), acumulação em `lax.scan`, `jax.checkpoint`, AdamW/optax, save/resume, log de tok/s e TFLOPS |
| `tpu/sample_tpu.py` | geração 7 passes no TPU + decode VQ (PyTorch, **fora do TPU**) → PNG |
| `tpu/parity_cpu.py` | paridade **medida** em CPU: JAX vs PyTorch (`par_ce_loss`, `ParFast`, `ParGen`) |
| `tpu/test_attn_pad.py` | prova (CPU, segundos) que o padding/`segment_ids` do Pallas == atenção densa |
| `tpu/parity_256.json` | resultado medido da paridade (ckpt `hirespar_256.pt`) |
| `docs/TPU-PORT.md` | decisões, paridade, estimativas, riscos e o que falta medir |

## Instalação (TPU VM / Colab TPU)

```bash
pip install "jax[tpu]" optax -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
python -c "import jax; print(jax.devices())"   # deve listar 8/4 TPU v5e/v4
```

Para o **decode** (PNG) também é preciso `torch` + `Pillow` **na CPU/GPU da VM** —
o decoder **não** roda no TPU (é conv pequena; CPU basta).

## Dados

`seq*.npy` uint8 `(N, 5461)` — exatamente o que `opt/pipeline2x/prep_seq_domain.py`
gera (`seq_landpure.npy`). 1 byte/código; o batch é montado no host e enviado com
sharding `dp` de forma assíncrona.

## Comece por aqui (ordem recomendada)

```bash
# 0) paridade numerica (CPU, curto): JAX vs PyTorch
python tpu/parity_cpu.py --weights real --batch 2 \
       --seq data/real/shards/part_00000.u8.npy --json tpu/parity_256.json
python tpu/test_attn_pad.py          # padding/segment_ids do Pallas == atenção densa

# 1) sanidade do sharding: loss/grad com dp=N == dp=1, e tp=N == tp=1
python tpu/par_train_tpu.py --selfcheck --synthetic \
       --sz 512 --down 8 --bs 32 --accum 4 --steps 4

# 2) smoke no TPU (compila e roda 2 passos, nao grava)
python tpu/par_train_tpu.py --seq seq_landpure.npy --steps 2 --dry-run \
       --bs 32 --accum 4 --scale-weight equal

# 3) treino de verdade (warm start do ckpt de producao)
python tpu/par_train_tpu.py --seq seq_landpure.npy --warm hirespar_512_landpure.pt \
       --steps 400000 --bs 32 --accum 4 --lr 1e-4 --scale-weight equal \
       --save-every 500 --out /tmp/ncm_tpu --torch-save --log-every 20

# 4) gerar (temp 0.7-0.8; greedy tambem vale)
python tpu/sample_tpu.py --ckpt hirespar_512_landpure.pt --n 8 --temp 0.75 \
       --out /tmp/ncm_tpu/samples
python tpu/sample_tpu.py --pkl /tmp/ncm_tpu/tpu_s400000.pkl --n 4 --greedy
```

Flags que importam:

* `--bs` = imagens por **update** (global, todos os chips); `--accum` = micro-passos.
  Default `bs=32, accum=4` (1 amostra/chip/micro num `dp=8`).
* `--scale-weight equal` reproduz o run de produção (`token` = `par_ce_loss` puro).
* `--dtype bf16` (default) / `--dtype fp32` (paridade/smoke em CPU — ver aviso abaixo).
* `--attn auto` = **Pallas/splash no TPU**, XLA no CPU; `--attn xla` p/ A/B.
* `--no-remat` desliga o grad checkpointing (mais VRAM, talvez mais rápido).
* `--warm` aceita o `.pt` do PyTorch direto (converte as chaves do `TX`).
* `--torch-save` grava também um `.pt` compatível com o `par_train_fast.py` do molab.

### Aviso (Windows/CPU)

O XLA de CPU tem um bug de codegen **bf16 no backward** (`LLVM ERROR: Cannot select
… v8bf16`). Em CPU use `--dtype fp32` para smoke; no TPU `bf16` é o caminho nativo.
Em CPU também **não** existe Pallas (o `auto` cai para XLA sozinho).

## Estado medido vs estimado

* **Medido (CPU):** paridade fp32 `max|Δ| = 1.6e-5` nos logits e `|Δ|CE = 4.8e-7`
  vs `par_ce_loss`/`ParFast`; geração greedy 99.7 % idêntica ao `ParGen`; dp/tp
  selfcheck com gradiente rel. `~2e-7`. Detalhes e comandos: `docs/TPU-PORT.md`.
* **Estimado (TPU, não medido):** ~4.6 TFLOP/amostra (fwd) e ~13.7 TFLOP (fwd+bwd);
  em v5e-8 a 30–50 % de MFU → **34–57 img/s / 190–310k tok/s** no treino.
  O número real sai do log do trainer (`step/s`, `tok/s`, `TFLOP/s` medidos).
