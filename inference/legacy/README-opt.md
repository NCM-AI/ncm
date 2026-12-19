# opt/ — CAMINHOS DE OTIMIZAÇÃO (EXPERIMENTAL / TESTE)

> ⚠️ A versão **ESTÁVEL, em produção**, é a de `_opt/` — é o que está treinando no molab.
> Esta pasta guarda as otimizações v3. **NÃO** usar no run ao vivo até validar.

## Inferência 512px + decoder FORTE (v5) — `fast6.py`
- Doc: **`docs/OPT-INFER-5X.md`**; números medidos: **`opt/results-5x/README.md`**.
- **Corrige o config de 512**: `cfg_for(512)` dava `down=16/g=32`; o checkpoint real é
  **`down=8/g=64/lsum=5461`** (`fast6.cfg512/load_512`).
- **`FastStrongDec`**: liga o `hiresvq_512_strong.pt` (classe `StrongDec ch=160/nres=2/nd=3`,
  NÃO `VQ.dec`) com fusão sub-pixel, NHWC/fp16/Inductor/1 CUDA graph. É **qualidade**
  (+26% nitidez em códigos gerados; 87% em reconstrução real), custa **~4,2×** o decoder fraco.
- **`PipelineGraph`**: **um** CUDA/HIP graph para os **7 passes + decode** (1 replay/imagem).
- **`fast_gn.py`**: GroupNorm com stats em milhares de blocos (Triton, NCHW+NHWC; fallback
  exato). GPU **não medida**; rodar `python opt/fast6.py gn --device cuda` antes.
- **Paridade medida (CPU, pesos reais)**: códigos **1.000000** (512 e 1024); decoder
  mesma-arquitetura **bit-idêntico**; sub-pixel fp32 **128,8 dB** (512) / **102,5 dB** (1024);
  decoder forte fundido **120,3 dB** vs eager.
- **Honestidade**: sem GPU nesta sessão (Daytona só CPU). Números de GPU citados são do
  `OPT-INFER-3X-v3.md`; os novos caminhos GPU estão prontos mas **não medidos**.
- Rodar: `bash opt/run_gpu_fast6.sh /root/weights` (CUDA) ou
  `bash opt/run_rocm_fast6.sh /root/weights` (ROCm). Perfil: `python opt/prof6.py --sz 512`.

## Inferência do modelo PEQUENO (`small512.pt`, d512) no **CPU** — `OPT-INFER-SMALL`
- Doc: **`docs/OPT-INFER-SMALL.md`**; números medidos em kernel **CPU do Kaggle**
  (`opt/results/kg_out{,2,3,4}/`), 4 sessões, N=5.
- `opt/kg_cpu/run.py` — harness autocontido (baixa ckpt/CLIP/decoder do HF; `TX`/`TextCond`/
  `Dec` copiados de `exp/exp6_sample.py`); mede CLIP/7 escalas/decode, threads 2×4, CFG on/off,
  `FastGen`/`FastDec`, int8, `torch.compile`, paridade teacher-forced.
- `opt/infer_small.py` — wrapper + CLI (`python opt/infer_small.py --prompt ... --out x.png`).
- `opt/flops_small.py` — FLOPs analíticos (677 GFLOP CFG / 486 GFLOP decode).
- Resultado: **~1,15× exato** (1,14/1,14/1,16/1,18 em 4 sessões), **1,8–1,9× sem CFG**;
  bf16/fp16 **6–7× mais lento**, `channels_last`/sub-pixel/`jit.trace`/compile ≈ **0**,
  int8 quebra os códigos. Escala 64×64 = **84 %** da geração; atenção = 52 % dela.
- Rodar: `python -m kaggle kernels push -p opt/kg_cpu` → `... status` → `... output -p opt/results/kg_outN`.

## Inferência (v3) — `fast5.py`
- Gargalo medido: **GroupNorm do decoder VQ** (64% do tempo do decoder).
- `FastVQ`: fusão sub-pixel (`Upsample+Conv3x3 -> Conv(4C)+PixelShuffle`), fp16+channels_last, Inductor, **1 CUDA graph** pro decode.
- Resultado: **e2e ~4–5×** vs baseline; decoder 61→5 ms; `code match=1.000000`.
- Doc: `opt/docs/OPT-INFER-3X-v3.md`. Rodar: `bash opt/run_gpu_fast5.sh`.
- ⚠️ Validar `fast5 --amp` no `hirespar_512` (d1024/L16) antes de produção.

## Treino (v3) — `par_train_fast.py`
- Teto medido **2,3×** (3× é fisicamente impossível). `--compile` **1,43–1,54×** (pico ~72 GB), `--graph`, `--ln-bf16`, `--zero-dropout`; corrige bug do SDPA.
- Doc: `opt/docs/OPT-TRAIN-3X-v3.md`.

## Treino 5× / D16 — `par_train_fast.py` + `bench5x.py`
- **O que é 5×:** só **D16** (arquitetura: LSUM 1365, 4× menos tokens, 16× menos pares). No
  mesmo **512/D8** o teto medido continua **2,3×** (implementação).
- Doc: **`docs/OPT-TRAIN-5X.md`**. Código: `--latent d16` (ckpt `hirespar_512_d16.pt`,
  não colide com produção), `build_codes_d16.py` (D8 5461 → D16 1365 sem VQ novo),
  `bench5x.py` (`matrix`/`d16`/`equiv`/`profile`/`roofline`).
- Rodar: `bash opt/run_gpu_5x.sh` (CUDA) ou `bash opt/run_rocm_5x.sh` (MI300X).
  ⚠️ O harness **recusa CPU** para throughput (um passo D8/d384 leva ~45 s e satura a máquina).

## Promoção
1. Validar paridade (códigos) no modelo real.
2. Testar throughput no molab com o modelo grande.
3. Só então trocar `_opt/` pelo `opt/`.

## Quantização de pesos (v1) — `wquant.py`
- Doc: **`docs/OPT-TERNARY-v1.md`**. Resultados: `opt/results/*.json`, amostras em `opt/samples_quant/`.
- Medido no `hirespar_512` **step 96k congelado** (207,67 M, 512/D8, LSUM 5461), 32 seqs reais, RTX PRO 6000
  (GPU compartilhada com o treino do 1M; tudo intercalado):
  **int3-grupo128 é o único ponto bom** (CE +0,031 nats = ppl 1,03×, **4,2× menos memória**,
  **98,9 %** dos códigos greedy iguais ao bf16 / imagem a 56 dB);
  **ternary pós-treino quebra** (+1,37 nats = 3,94× ppl; com escala por mínimos quadrados +0,63);
  **2-bit affine** é pior (+2,00 / +1,36 com grupo-128).
- **Memória**: bf16 427,6 MB → ternary 2-bit 75,4 MB (5,7×) → base-3 65,3 MB (6,6×) → int3 100,9 MB (4,2×).
- **Latência: não melhora.** PyTorch dequantiza → GEMM bf16: stream **2,8× mais lento**
  (158 vs 56 ms), cached **igual** (55,4 ms) e sem ganho de memória. O workload é
  **compute-bound** (4,57 TFLOP/imagem a ~82 TFLOP/s, só 50 GB/s de peso) ⇒ weight-only
  não corta FLOP; só um MMA/LUT de baixa precisão cortaria — não existe para ternary aqui.
- **Encoding ternary**: 2-bit × 3-bit × base-3 (3⁵/byte) dão **CE idêntica** (mesmos valores);
  só muda o armazenamento (50,4 / 75,6 / 40,3 MB). 3-bit não se justifica.
- ⚠️ O checkpoint é reescrito pelo treino a cada 500 steps: **congele** antes de medir
  (`cp _opt/hirespar_512.pt opt/ckpt_frozen.pt` e `CKPT=...`).
- Rodar: `bash opt/run_gpu_quant.sh equiv|quality|speed|gen|all`.
