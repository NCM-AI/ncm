#!/usr/bin/env bash
# Roda o benchmark de inferencia do NCM no GPU (RTX PRO 6000 / A10G / qualquer CUDA).
#
# Uso (no sandbox/box com GPU e internet):
#     bash _opt/run_gpu_3x.sh            # baixa os pesos do HF e mede tudo
#     bash _opt/run_gpu_3x.sh /caminho/pesos   # usa pesos locais (hiresvq_1024.pt etc.)
#
# O que ele mede (tudo em rodadas intercaladas, min + mediana):
#   ParGen (baseline atual) | FastParGen (SDPA) | FastParGen+compile | GraphParGen4
#   (+ GraphParGen4 com Inductor) e o decode VQ fp32 vs FusedVQ fp16.
#   Tambem imprime paridade greedy (code match) e PSNR.
#
# Saida: _opt/bench_fast4_<sz>_b<batch>_cuda.json
set -e
cd "$(dirname "$0")/.."

PY=${PY:-python}
LOCAL=${1:-}

if [ -n "$LOCAL" ]; then
  export NCM_LOCAL_DIR="$LOCAL"
fi

echo "== 0) ambiente =="
$PY - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          "| sm", torch.cuda.get_device_capability(0),
          "| mem", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
EOF

echo "== 1) paridade exata (greedy) =="
$PY _opt/bench_fast4.py equiv --sz 1024 --n 8

echo "== 2) latencia B=1: ParGen vs SDPA vs Grafos vs Inductor =="
$PY _opt/bench_fast4.py bench --sz 1024 --batch 1 --rounds 5 --gpu --compile --bf16-weights --roofline

echo "== 3) throughput B=8 (amortiza o custo POR-KERNEL, que domina no B=1) =="
$PY _opt/bench_fast4.py bench --sz 1024 --batch 8 --rounds 5 --gpu --compile --bf16-weights --roofline

echo "== 4) 256px (mais rapido; bom p/ iterar) =="
$PY _opt/bench_fast4.py bench --sz 256 --batch 1 --rounds 5 --gpu --compile --bf16-weights --roofline

echo "== pronto. JSONs: =="
ls -la _opt/bench_fast4_*_cuda.json