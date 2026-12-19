#!/usr/bin/env bash
# =====================================================================================
#  TREINO paralelo (prefix-LM / NCM) no caminho RÁPIDO — execução em GPU.
#
#  v3 (docs/OPT-TRAIN-3X-v3.md): o step já está ~90 % do pico de GEMM e ~85 % do pico
#  de atenção; o que sobra é kernel launch + elementwise.  Os levers da v3 são:
#     GRAPH=1        CUDA graph do fwd+bwd     (~1.09×)  [GPU, formas fixas]
#     LN_BF16=1      LayerNorm nativo bf16     (~1.06×)  [mata o cast fp32 do autocast]
#     ZERO_DROPOUT=1 p=0 em todos os Dropout   (~1.2×)   [MUDA a regularização]
#     COMPILE=1      torch.compile             (~1.5×)   [lento p/ buildar: ~6 min]
#  Use `bench` p/ medir na SUA placa antes de escolher; os números acima são da
#  RTX PRO 6000 (molab).
#
#    bash _opt/run_gpu_par_train.sh bench     # ladder intercalado v2 × v3 (2-4 min)
#    bash _opt/run_gpu_par_train.sh train     # treino de verdade (hirespar_<SZ>.pt)
#    bash _opt/run_gpu_par_train.sh equiv     # equivalência numérica (ParGen)
#    bash _opt/run_gpu_par_train.sh all
#
#  Variáveis (defaults entre parênteses):
#    SZ=512  DOWN=8    # DOWN=8 → LSUM 5461 (nítido, 4× mais caro) | 16 → LSUM 1365
#    DW=1024 NL=16 NH=16   # modelo "grande" do STATE.md; DW=384 NL=6 NH=6 = 11M
#    BS=8 ACCUM=1 STEPS=2000 NV=20000 SAVE_EVERY=500 THREADS=8
#    AMP=bf16          # bf16 (estável) | fp16 (GradScaler) | none
#    GRAPH=1 LN_BF16=1 ZERO_DROPOUT=1 COMPILE=0   # levers da v3
#    CODES=real        # real = códigos do VQ (procedural) | random = só throughput
#    SEQ=              # caminho de seq_u8.npy/seq512.pt (N,LSUM uint8) — preferível
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

SZ=${SZ:-512}
DOWN=${DOWN:-8}
DW=${DW:-1024}
NL=${NL:-16}
NH=${NH:-16}
BS=${BS:-8}
ACCUM=${ACCUM:-1}
STEPS=${STEPS:-2000}
NV=${NV:-20000}
SAVE_EVERY=${SAVE_EVERY:-500}
THREADS=${THREADS:-8}
AMP=${AMP:-bf16}
GRAPH=${GRAPH:-1}
LN_BF16=${LN_BF16:-1}
ZERO_DROPOUT=${ZERO_DROPOUT:-1}
COMPILE=${COMPILE:-0}
CODES=${CODES:-real}
SEQ=${SEQ:-}
MODE=${1:-all}

export HIRES_DOWN="$DOWN"
export NCM_D="$DW" NCM_NL="$NL" NCM_NH="$NH"

FLAGS=""
if [ "$GRAPH" = "1" ]; then FLAGS="$FLAGS --graph"; fi
if [ "$LN_BF16" = "1" ]; then FLAGS="$FLAGS --ln-bf16"; fi
if [ "$ZERO_DROPOUT" = "1" ]; then FLAGS="$FLAGS --zero-dropout"; fi
if [ "$COMPILE" = "1" ]; then FLAGS="$FLAGS --compile"; fi
if [ -n "$SEQ" ]; then FLAGS="$FLAGS --seq $SEQ"; fi

run_equiv() {
  echo "== EQUIVALÊNCIA (logits/CE vs ParGen; CPU/fp32, bit-exato) =="
  python _opt/par_train_fast.py equiv --sz "$SZ" --down "$DOWN" --bs 8 --threads "$THREADS"
}

run_bench() {
  echo "== A/B v2 × v3 (intercalado, wall-clock na GPU) =="
  python -u _opt/bench_v3.py --sz "$SZ" --down "$DOWN" --dw "$DW" --nl "$NL" --nh "$NH" \
      --bs "$BS" --steps 3 --rounds 3 --sweep 8,16 --only step,traj
}

run_train() {
  echo "== TREINO v3 sz=$SZ down=$DOWN d=$DW L=$NL H=$NH bs=$BS accum=$ACCUM =="
  echo "   levers: graph=$GRAPH ln_bf16=$LN_BF16 zero_dropout=$ZERO_DROPOUT compile=$COMPILE"
  # --graph  : fwd+bwd num CUDA graph (formas fixas; requer bs/accum fixos)
  # --ln-bf16: LayerNorm nativo bf16 (sem cast fp32 do autocast)
  # --compile: torch.compile (build ~6 min; ganho ~1.5× mas memória de pico alta)
  # salva `hirespar_<SZ>.pt` no MESMO formato do scale_par.py (step/cf/mode/tx)
  python -u _opt/par_train_fast.py train --sz "$SZ" --down "$DOWN" --dw "$DW" --nl "$NL" \
      --nh "$NH" --bs "$BS" --accum "$ACCUM" --amp "$AMP" --attn-dropout 0 \
      $FLAGS --steps "$STEPS" --nv "$NV" --save-every "$SAVE_EVERY" \
      --codes "$CODES" --threads "$THREADS"
}

case "$MODE" in
  equiv) run_equiv ;;
  bench) run_bench ;;
  train) run_train ;;
  all)   run_equiv; run_train ;;
  *) echo "uso: $0 [equiv|bench|train|all]"; exit 2 ;;
esac
