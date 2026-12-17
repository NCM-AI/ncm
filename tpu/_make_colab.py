"""Cria tpu/colab_demo.ipynb (teste de inferência do NCM no Colab/TPU)."""
import json
import os

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


md("""
# NCM no Colab — inferência (7 passes paralelos)

Gera paisagens com o **NCM** (Non-autoregressive Coarse-to-fine Modeling) em **7 forwards**
(1→2→4→…→64), **sem AR causal**. Este notebook roda o porte **JAX/TPU** (`tpu/`).

- **Runtime recomendado:** *Runtime → Change runtime type → TPU*.
- Em CPU também roda (troque `jax[tpu]` por `jax[cpu]` e espere alguns minutos).
- Licença: **CC BY-NC 4.0** (uso não comercial livre).
""")

md("""
## 1) Instalar JAX (TPU) e dependências

Se estiver em **CPU**, troque a primeira linha por:
`!pip install -q "jax[cpu]" optax`
""")
code("""
!pip install -q "jax[tpu]" optax -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
!pip install -q huggingface_hub pillow
import jax
print("devices:", jax.devices())
""")

md("## 2) Clonar o repositório")
code("""
!git clone -q https://github.com/NCM-AI/ncm /content/ncm
%cd /content/ncm
""")

md("""
## 3) Baixar pesos (públicos)

- TX: `hirespar_512_landpure.pt` (~207M, D8, LSUM 5461)
- VQ/decoder: `hiresvq_512.pt`
""")
code("""
from huggingface_hub import hf_hub_download
hf_hub_download("jyrrj/ncm-codes-land-pure", "ckpt/hirespar_512_landpure.pt",
                repo_type="dataset", local_dir=".")
hf_hub_download("jyrrj/ncm-codes-land-pure", "vq/hiresvq_512.pt",
                repo_type="dataset", local_dir=".")
print("pesos ok")
""")

md("""
## 4) Gerar (7 passes)

`temp 0.7–0.8` é o ponto bom (temp 1.0 sai textura). O decode VQ roda fora do TPU (CPU).
""")
code("""
!python tpu/sample_tpu.py --ckpt ckpt/hirespar_512_landpure.pt --vq vq/hiresvq_512.pt \\
    --n 4 --temp 0.7 --out out
""")

md("## 5) Ver o resultado")
code("""
from PIL import Image
Image.open("out/grid_t0.70.png")
""")

md("""
## 6) (Opcional) Greedy e top-k
""")
code("""
!python tpu/sample_tpu.py --ckpt ckpt/hirespar_512_landpure.pt --vq vq/hiresvq_512.pt \\
    --n 2 --greedy --out out_greedy
Image.open("out_greedy/grid_greedy.png")
""")

md("""
---
**Limitações honestas:** cenas coerentes porém **suaves** (o codec VQ satura em ~22,7 dB);
domínio de paisagens. O gargalo restante é a nitidez do latente/decoder — não o número de códigos.

Links: [repo](https://github.com/NCM-AI/ncm) · [relatório](https://github.com/NCM-AI/ncm/blob/main/knowledge/NCM-Report-2026-12.pdf) · [Space](https://huggingface.co/spaces/jyrrj/ncm)
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"colab": {"provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}},
      "cells": cells}
out = os.path.join("tpu", "colab_demo.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("NB_OK", out, os.path.getsize(out))
