#!/usr/bin/env bash
# =====================================================================================
#  TREINO paralelo (prefix-LM / NCM) no caminho RÁPIDO — execução em GPU.
#
#  Alvo: RTX PRO 6000 96 GB (molab), 1×A10G, A100.  Não rode no Windows sem `cl.exe`
#  (nesse caso: TORCHDYNAMO_DISABLE=1 e NÃO passe --compile).
#
#    bash _opt/run_gpu_par_train.sh bench     # A/B baseline × fast (escada de ablação)
#    bash _opt/run_gpu_par_train.sh train     # treino de verdade (salva hirespar_<SZ>.pt)
#    bash _opt/run_gpu_par_train.sh equiv     # prova de equivalência numérica
#    bash _opt/run_gpu_par_train.sh all
#
#  Variáveis (defaults entre parênteses):
#    SZ=512  DOWN=16   # DOWN=8 → LSUM 5461 (nítido, 4× mais caro) | 16 → LSUM 1365
#    DW=1024 NL=16 NH=16   # modelo "grande" do STATE.md; use DW=384 NL=6 NH=6 p/ o 11M
#    BS=16 ACCUM=1 STEPS=2000 NV=20000 SAVE_EVERY=500 THREADS=8
#    AMP=bf16          # bf16 (estável) | fp16 (GradScaler já ligado) | none
#    COMPILE=1         # torch.compile(default); em GPU pequena tente reduce-overhead
#    CODES=real        # real = códigos do VQ (procedural) | random = só throughput
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

SZ=${SZ:-512}
DOWN=${DOWN:-16}
DW=${DW:-1024}
NL=${NL:-16}
NH=${NH:-16}
BS=${BS:-16}
ACCUM=${ACCUM:-1}
STEPS=${STEPS:-2000}
NV=${NV:-20000}
SAVE_EVERY=${SAVE_EVERY:-500}
THREADS=${THREADS:-8}
AMP=${AMP:-bf16}
COMPILE=${COMPILE:-1}
CODES=${CODES:-real}
MODE=${1:-all}

export HIRES_DOWN="$DOWN"
export NCM_D="$DW" NCM_NL="$NL" NCM_NH="$NH"

COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then COMPILE_FLAG="--compile"; fi

run_equiv() {
  echo "== EQUIVALÊNCIA (logits/CE vs ParGen) =="
  python _opt/par_train_fast.py equiv --sz "$SZ" --down "$DOWN" --bs 8 --threads "$THREADS"
}

run_bench() {
  echo "== A/B: step/s e tok/s (o bench mede wall-clock na GPU) =="
  # --steps 12 na escada + headline no mesmo bs; ~2-4 min numa 6000
  python -u _opt/bench_par_train.py --sz "$SZ" --down "$DOWN" --bs "$BS" --hbs "$BS" \
      --steps 12 --threads "$THREADS" --codes "$CODES" --no-latent --big
}

run_train() {
  echo "== TREINO (caminho novo) sz=$SZ down=$DOWN d=$DW L=$NL H=$NH bs=$BS accum=$ACCUM =="
  # - fused AdamW + bf16 + SDPA sem máscara + head só nas queries + compile
  # - salva `hirespar_<SZ>.pt` no MESMO formato do scale_par.py (step/cf/mode/tx)
  python -u _opt/par_train_fast.py train --sz "$SZ" --down "$DOWN" --dw "$DW" --nl "$NL" \
      --nh "$NH" --bs "$BS" --accum "$ACCUM" --amp "$AMP" --attn-dropout 0 \
      $COMPILE_FLAG --steps "$STEPS" --nv "$NV" --save-every "$SAVE_EVERY" \
      --codes "$CODES" --threads "$THREADS"
}

case "$MODE" in
  equiv) run_equiv ;;
  bench) run_bench ;;
  train) run_train ;;
  all)   run_equiv; run_bench; run_train ;;
  *) echo "uso: $0 [equiv|bench|train|all]"; exit 2 ;;
esac