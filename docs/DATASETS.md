# DATASETS-GRANDES — Catálogo de fontes de IMAGEM free no Hugging Face

> Atualizado 28/11/2026. Meta nova: **modelo 4B params** → 4B × 20 tok/param = 80B códigos.
> @512/D8 = 5.461 códigos/img → **~14,6 MILHÕES de imagens**.
> Meta antiga (1B): 3,7M. Hoje: ~100k (`cloud/amd_prep_big.py`, 5 fontes, ~375 img/s, 78,6 GB).
>
> **Método (evidência real):** API `huggingface.co/api/datasets/<repo>` (GB, licença, gated),
> `datasets-server` (`/info` tipos de coluna, `/size` linhas+bytes) e **sonda de BYTES por
> HTTP Range** (`cloud/probe_catalog.py`: lê os 1ºs MB de um shard e **decodifica** a imagem,
> ou extrai dimensões de JPEG/PNG embutidos em parquet). Nada aqui é copiado de README.

## 0) Legenda

- **T** = imagem em bytes no shard (`.tar`/`.parquet`/imagefolder) → **streamável**, serve pra treino.
- **U** = só metadado (`url`/`image_url`) → precisa `img2dataset` (rebaixar da web). ❌ p/ agora.
- **res** = lado menor mediano (sonda). **%≥512/%≥1024** = fração das imagens.
- **img/h** = imgs/MB × 3600 × **20 MB/s** (banda medida no pod AMD; PC local = 0,7 MB/s).
- **4B?** = ✅ (volume ≥100k **e** res útil) · ◐ (diversidade, mas pequeno/baixa-res) · ✗ (restrito/tiny).

---

## 1) CATÁLOGO — 67 fontes NOVAS (mais as 12 anteriores = 79)

### Natural / fotos / web
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `gmongaras/Imagenet21K` | 13,15M | ~300–500 | — | 3.877 | T | n/v | n/v | 245k | 995 `.parquet` |
| `Salmonnn/imagenet-21k` | ~14M | 334 | — | 1.101 | T | 0% | 0% | 756k | `.tar` (10,5 img/MB) |
| `finedet/openimages` | 1,89M | 768 | CC-BY-4.0 | 597 | **T** | 100% | 12% | 230k | 45 `.parquet` |
| `detection-datasets/coco` | 122k | 427 | (COCO) | 26 | **T** | 6% | 0% | 440k | 40 `.parquet` |
| `finedet/lvis` | 120k | 478 | CC-BY-4.0 | 19,6 | **T** (verif.) | 15% | 0% | 440k | 41 `.parquet` |
| `Voxel51/LVIS` | 12k | 640×480 | (LVIS) | 6,7 | T | 100% | 0% | ~ - | imagefolder jpg |
| `ljnlonoljpiljm/visual_genome` | 108k | 600 | (VG) | 15,6 | **T** | 76% | 0% | 497k | 20 `.parquet` |
| `ljnlonoljpiljm/places365-256px` | 1,80M | 256 | (Places) | 24,7 | T | 0% | 0% | **5,3M** | `.parquet` |
| `haideraltahan/wds_places365` | ~0,5M | 512×768 | — | 16,6 | **T** (verif.) | 91% | 0% | 187k | `.tar` |
| `1aurent/ADE20K` | 27,6k | ~ - | BSD | 5,9 | T | n/v | n/v | 331k | `.parquet` |
| `1aurent/SUN397` | 108k | 242 | — | 39,5 | **T** | 27% | 18%* | 202k | 93 `.parquet` |
| `nlphuji/flickr30k` | 31k | n/v | — | 30,4 | T | n/v | n/v | 518k | `.parquet` |

### Pessoas / rostos
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `gaunernst/ffhq-1024-wds` | ~72k | **1024** | **CC-BY-NC-SA** | 104,5 | **T** (verif.) | 100% | 100% | 72k | `.tar` (1 img/MB) |
| `nielsr/CelebA-faces` | 202k | 178 | (CelebA) | 7,0 | **T** | 1% | 1% | 10,5M* | 3 `.parquet` |
| `flwrlabs/celeba` | 202k | ~178 | other | 11,7 | T | n/v | n/v | 1,25M | `.parquet` |
| `korexyz/celeba-hq-256x256` | 30k | 256 | — | 6,3 | T | n/v | n/v | 727k | `.parquet` |
| `Bingsu/wider_face_yolo` | 32k | ~ - | **CC-BY-NC-ND** | 3,3 | T | n/v | n/v | ~700k | `.parquet` |
| `marcelohaps/lfw` | 13k | ~250 | other | 0,4 | T | n/v | n/v | 5M | `.parquet` |

### Arte / anime / sintético
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `picollect/danbooru` | ~10M+ | 544 | other | **12.977** | **T** (verif.) | 57% | 4% | 482k | `images/*.tar` |
| `Photoroom/midjourney-v6-recap` | 1,23M | **1024** | MIT | 578,6 | **T** | 100% | 100% | 460k | `.parquet` |
| `huggan/wikiart` | 11k | **1382** | unknown | 49,5 | **T** | 100% | 100% | ~150k | 72 `.parquet` |
| `Artificio/WikiArt_Full` | 103k | 256 | — | 21,7 | **T** | 0% | 0% | 2,3M | 7 `.parquet` |
| `Thunderbeast/anime-faces` | 86k | **64** | CC0-1.0 | 0,5 | T | 0% | 0% | ~ - | `data.zip` |
| `huggan/anime-faces` | ~63k | ~64 | CC0-1.0 | 0,5 | T | 0% | 0% | ~ - | imagefolder |

### Documentos / páginas
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `creative-graphic-design/PubLayNet` | 358k | 601×792 | **CDLA-Permissive-1.0** | 215 | **T** | 100% | 0% | 238k | 7 `.parquet` |
| `chainyo/rvl-cdip` | 115k | n/v | other (IIT-CDIP) | 85,9 | T | n/v | n/v | 583k | `.parquet` |
| `docling-project/DocLayNet-v1.2` | 80,9k | n/v | — | 39,8 | T | n/v | n/v | 144k | 7 `.parquet` |
| `lmms-lab-encoder/DocVQA` | 16,6k | **~página (grande)** | apache-2.0 | 12,1 | **T** | 100% | 100% | 440k | 6 `.parquet` |
| `jsdnrs/ICDAR2019-SROIE` | 987 | n/v | CC-BY-4.0 | 0,5 | T | n/v | n/v | ~ - | `.parquet` |
| `nielsr/funsd` | 199 | n/v | — | 0,02 | T | n/v | n/v | ~ - | `.parquet` |
| `wendlerc/RenderedText` | ~12M | n/v | — | **12.875** | **T** (verif.) | n/v | n/v | ~ 0,9 img/MB | `.tar` |

### UI / screenshots
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `bevaya/RICO-Screen2Words` | 22,4k | **1080×1920** | CC-BY-4.0 | 6,7 | **T** | 100% | 83% | 655k | 2 `.parquet` |
| `biglab/webui-70k-elements` | 173k | n/v | — | 22,6 | T | n/v | n/v | 1,09M | 26 `.parquet` |
| `gbenson/webui-dom-snapshots` | 4,5k | n/v | CC0-1.0 | 5,9 | T | n/v | n/v | 165k | 6 `.parquet` |

### Gráficos / charts
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `HuggingFaceM4/ChartQA` | 32,7k | n/v | GPL-3.0 | 1,0 | T | n/v | n/v | 2,4M | `.parquet` |
| `ahmed-masry/ChartQA` | 32,7k | ~ - | GPL-3.0 | 1,9 | T* | n/v | n/v | ~ - | `.parquet` |
| `vikhyatk/figureqa` | 100k | ~ - | — | 2,2 | T | n/v | n/v | 3,2M | `.parquet` |
| `jrc/cleaned-plotqa-v2` | 199k | n/v | — | 0,1 | T? | n/v | n/v | n/v | `.parquet` |

### Médico
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `danjacobellis/chexpert` | 223k | 320 | (CheXpert: pesquisa) | 11,5 | **T** | 0% | 0% | 1,4M | 23 `.parquet` |
| `timm/nih-chest-xray-14` | 112k | **1024** | other | 21,6 | **T** | 100% | 100% | 374k | 10 `.parquet` |
| `flaviagiammarino/path-vqa` | 32,6k | ~ - | MIT | 13,1 | T | n/v | n/v | 3M | `.parquet` |
| `saedm4151-irl/skin-cancer-isic-2018` | 10k | ~600 | **CC-BY-NC** | 2,8 | T | n/v | n/v | 3,1M* | `.parquet` |
| `dz-osamu/MedMNIST` | ~700k? | 28 | — | 2,0 | ◐ (QA) | 0% | 0% | ~ - | `.parquet` |

### Satélite / remoto
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `torchgeo/bigearthnet` | 590k patches | ~120 | other | 123,6 | T (tif) | 0% | 0% | 1,2M | `.tar`/`.parquet` |
| `blanchon/EuroSAT_RGB` | 27k | **64** | unknown | 2,4 | **T** (verif.) | 0% | 0% | 11M | `.parquet` |
| `blanchon/RESISC45` | 31,5k | **256** | unknown | 0,4 | **T** (verif.) | 0% | 0% | ~5,6M | imagefolder jpg |

### Comida / plantas / animais
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `ethz/food101` | 101k | **512** | unknown | 5,1 | **T** (verif.) | 60% | 0% | 1,44M | 8 `.parquet` |
| `pkuHaowei/cub-200-2011-birds` | 11,8k | ~ - | — | 0,4 | T | n/v | n/v | 2,3M | `.parquet` |
| `haideraltahan/wds_inaturalist` | ~0,2M | 600×800 | — | 60,4 | **T** (verif.) | 83% | 0% | 100k | `.tar` |
| `torch-uncertainty/inaturalist` | 10k | ~ - | — | 7,9 | T | n/v | n/v | 180k | `.parquet` |
| `chocp/fgvc-aircraft-2013b` | 10k | ~ - | — | 2,8 | U/metadado | n/v | n/v | n/v | `.parquet` |

### Carros / robótica / autônomo
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `dronefreak/BDD100K` | 100k | ~1280×720 | other (BDD) | 6,0 | **T** | 100% | 100% | ~1,2M | `.parquet` |
| `oceanfish/kitti` | 34k | 375×1242 | MIT | 97,0 | **T** (verif.) | 0% | 0% | 410k | `.tar` |
| `Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT` | 34k | ~1600×900 | (nuScenes) | 5,5 | T | n/v | n/v | 447k | `.parquet` |
| `dwzdwz123/waymo` | 18,7k | sync | — | 2,6 | T | n/v | n/v | 518k | `.parquet` |

### Textura / material / 3D
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `cansa/Describable-Textures-Dataset-DTD` | 5,6k | 300 | — | 1,9 | **T** | 0% | 0% | 648k | imagefolder jpg |
| `mcimpoi/minc-2500_split_1` | 57,5k | 362 | CC-BY-4.0 | 4,6 | **T** | 1% | 1% | 1,76M | `.parquet` |
| `Sandflow/sand3d-objaverse` | 66,9k | ~ - | CC-BY-4.0 | 182,6 | **T** (render) | n/v | n/v | 3M | `.parquet` |

### Desenho / sketch
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `Xenova/quickdraw` | ~50M | **28×28** | CC-BY-4.0 | 23,9 | **T** | 0% | 0% | ~191M* | `.parquet` |
| `mteb/sketchy` | ~91M* | 224 | — | 2,9 | T | 0% | 0% | n/v | `.parquet` |

### OCR / texto-em-imagem
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `lmms-lab-encoder/textvqa` | 45,3k | **798×1024** | — | 8,1 | **T** | 100% | 27% | 400k | 4 `.parquet` |
| `MiXaiLL76/TextOCR_OCR` | 112k | n/v | MIT | 11,4 | T | n/v | n/v | 3,3M | `.parquet` |
| `Berzerker/ocr_hiertext` | 8,3k | n/v | — | 22,9 | T | n/v | n/v | 367k | `.parquet` |

### Multilíngue / outros
| repo | imgs | res | licença | GB | T/U | %≥512 | %≥1024 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---:|---|
| `pixparse/cc3m-wds` | 3,3M | 480×640 | conceptual-3m | 293 | **T** (verif.) | 43% | 0% | 842k | 996+ `.tar` |
| `nlphuji/flickr30k` | 31k | n/v | — | 30,4 | T | n/v | n/v | 518k | `.parquet` |
| `DiffusionLight/unsplash-25k-light` | 25k | 256 | MIT | 6,7 | T | 0% | 0% | 482k | imagefolder |
| `visheratin/google_landmarks_photos` | ~1M | — | — | 0,1 | **U** (url) | — | — | — | — |
| `eaglewatch/sbucaptions` | ~0,9M | — | apache-2.0 | 0,1 | **U** (url) | — | — | — | — |

\* densidades extremas (imagens 28–256px ou linhas duplicadas) → img/h não é comparável; valor de treino baixo p/ 512.

---

## 2) As 12 FONTES ANTERIORES (mantidas)

| repo | imgs | res | licença | GB | tipo | img/h |
|---|---:|---|---|---:|---|---:|
| `pixparse/cc12m-wds` | ~12M | 512 | CC-BY-4.0 | 541 | T | 655k |
| `dalle-mini/wit` | ~11M | 512 | CC-BY-SA | 368 | T | 583k |
| `jyrrj/ncm-image-mix-1024` | ~0,35M | **1024** | nosso | 63,7 | T | 432k |
| `jackyhate/text-to-image-2M` | ~2,6M | 512/1024 | MIT | 423 | T | 137k |
| `poloclub/diffusiondb` | 2M | 512 | CC0 | 7.833 | T | ~100k |
| `Spawning/pd12m-full` | ~12,4M | **1536** | CDLA-Permissive-2.0 | 11.657 | T | 79k |
| `wikimedia/wit_base` | ~11M | 512 | CC-BY-SA-4.0 | 308 | T | — |
| `ma-xu/fine-t2i` | ~1M+ | var | apache-2.0 | 530 | T | 22k |
| `LucasFang/FLUX-Reason-6M` | 6M | **1024** | apache-2.0 | 744 | T | — |
| `HuggingFaceM4/FineVisionMax` | ~24M | var | research | 4.839 | T | — |
| `imageomics/TreeOfLife-10M` | ~10M | var | CC | 2.003 | T | — |
| `dalle-mini/open-images` | ~9M | var | (OpenImages) | 1.037 | T | — |

**TIPO U (só URL, precisa img2dataset):** `mlfoundations/datacomp_1b`, `DataComp-12M`,
`apple/DataCompDR-1B`, `UCSC-VLAA/Recap-DataComp-1B`, `laion/relaion2B-*`, `kakaobrain/coyo-700m`,
`Salesforce/blip3-*`, `tomg-group-umd/pixelprose`, `allenai/pixmo-cap`, `HuggingFaceM4/OBELICS`,
`kdexd/red_caps`, `google-research-datasets/conceptual_captions`, `bitmind/open-images-v7`.

### Fontes RESTRITAS / gated (NÃO usar sem permissão)
- **NC (não-comercial)**: `gaunernst/ffhq-1024-wds` (CC-BY-NC-SA), `Bingsu/wider_face_yolo` (NC-ND),
  `saedm4151-irl/skin-cancer-isic-2018` (CC-BY-NC).
- **Pesquisa/registro**: `danjacobellis/chexpert` / `StanfordAIMI/CheXpert-v1.0-512` (manual),
  `MLforHealthcare/mimic-cxr` (MIMIC-CXR exige credenciamento), `torchgeo/bigearthnet` ("other").
- **Gated "auto"** (aceitar termos no Hub): `laion/relaion2B-en-research-safe`,
  `laion/relaion-high-resolution`, `ILSVRC/imagenet-1k`, `danielz01/BigEarthNet-S2-v1.0`,
  `timm/imagenet-*-wds`.
- **Copyright incerto** (booru/web): `picollect/danbooru`, `chainyo/rvl-cdip` (IIT-CDIP).

---

## 3) PLANO PARA 14,6M IMAGENS (modelo 4B)

Prioriza **densidade (img/MB)** para volume e **diversidade** para cobertura. Banda do pod ~20MB/s.

### Grupo 1 — base natural/web (~7M imgs, ~940 GB, ~13 h)
| fonte | imgs | img/MB | GB | h |
|---|---:|---:|---:|---:|
| `pixparse/cc12m-wds` | 4.000.000 | 9,1 | 440 | 6,1 |
| `pixparse/cc3m-wds` | 3.000.000 | 11,7 | 256 | 3,6 |

> ⚠️ `dalle-mini/wit` (CC-BY-SA) e `wds_places365` (unknown) **saíram** por licença (ver §6).

### Grupo 2 — foto curada / alta-res (~4M imgs, ~1.253 GB, ~17 h)
| fonte | imgs | img/MB | GB | h |
|---|---:|---:|---:|---:|
| `finedet/openimages` | 1.890.000 | 3,2 | 591 | 8,2 |
| `gmongaras/Imagenet21K` | 2.000.000 | 3,4 | 588 | 8,2 |
| `Photoroom/midjourney-v6-recap` | 100.000 | 6,4 | 16 | 0,2 |
| `detection-datasets/coco` + `finedet/lvis` + `visual_genome` | 350.000 | 6,3 | 56 | 0,8 |

### Grupo 3 — diversidade (só PERMISSIVAS) (~2,0M imgs, ~300 GB, ~4 h)
docs/CAD/UI: `PubLayNet` 200k (CDLA) · `crello` 23k (CDLA) · `DeepPatent` 100k (BSD-3) · `webui-70k` 173k ·
OCR/arte/textura: `TextOCR` 112k (MIT) · `DTD`/`minc-2500` (CC-BY) · sketch `quickdraw` (CC-BY) ·
produto: `fashionpedia` 47k + `fashion200k` 200k (CC-BY/apache) · remoto: `dacl10k` 8k · `SeaDronesSee` 10k (CC0) ·
`waikato_aerial` 13k · bio: `plantorgans` (CDLA) · `sweet-corals` (CC-BY).
> (Excluídas daqui por licença: `places365`, `danbooru`, `rvl-cdip`, `chexpert` — ver §6.)

### Grupo 4 — parquet permissivo por streaming (`amd_prep_big_parquet.py`) (~1,3M)
`LLaVA-85M` 1M (apache) · `ChartNet` 100k (CDLA) · `WebSight` 100k (CC-BY) · `Docmatix` 50k (MIT) · `FairFace` 50k.

**Total ≈ 14,6M imgs · ~2,4 TB · ~33 h de download (pod @20MB/s).**

### Truque de volume (se 256px servir para uma parte)
`places365-256px` tem **73 img/MB** → 5,3M img/h: 1,8M imgs em **~25 GB / ~20 min**.
Usar 256px para ~30% do dataset é aceitável num modelo multi-resolução e barateia muito.

### ⚠️ Operação (pod cai ~1h)
O download somado dá ~34 h → precisa de **loop resumível** + **salvar cada `.npy` no HF**
(`jyrrj/ncm-*`) a cada pod. `cloud/amd_prep_big.py` já é resumível (`<OUT>.state.json`) e grava
`BIG_OUT` sem tocar no `data.npy` do supervisor. Alternativa: downloader estável/CI.

---

## 4) COMO BAIXAR

```bash
# 1) direto por tar (webdataset) -> builder multi-fonte (resumível, NÃO toca no data.npy)
HF_TOKEN=*** HF_HUB_ENABLE_HF_TRANSFER=1 BIG_N=2000000 BIG_SZ=512 BIG_OUT=/workspace/cc12m.npy \
  BIG_SOURCES='[{"repo":"pixparse/cc12m-wds","match":".tar"}]' python -u cloud/amd_prep_big.py

# 2) parquet/imagens por streaming (datasets.load_dataset) -> rampa p/ fontes parquet
python - <<'PY'
from datasets import load_dataset
ds = load_dataset("finedet/openimages", split="train", streaming=True)
for i, ex in enumerate(ds):
    im = ex["image"]                 # PIL.Image (bytes reais!)
    if i >= 5: break
    print(ex["width"], ex["height"], im.size)
PY

# 3) sondas (ficam no repo)
python cloud/probe_catalog.py    # T/U + resolução + densidade por bytes (Range)
python cloud/probe_tars.py       # prova imagem-vs-url em .tar
python cloud/bench_sources.py    # velocidade + densidade
python cloud/verify_shards.py    # baixa 1 shard e decodifica (integridade)
```

Builder aceito por `BIG_SOURCES` (JSON). Exemplo pronto p/ 14,6M (rodar em blocos):
```json
[{"repo":"pixparse/cc12m-wds","match":".tar"},
 {"repo":"dalle-mini/wit","match":".tar"},
 {"repo":"pixparse/cc3m-wds","match":".tar"},
 {"repo":"finedet/openimages","match":".parquet"},
 {"repo":"gmongaras/Imagenet21K","match":".parquet"},
 {"repo":"Photoroom/midjourney-v6-recap","match":".parquet"},
 {"repo":"detection-datasets/coco","match":".parquet"},
 {"repo":"finedet/lvis","match":".parquet"},
 {"repo":"ljnlonoljpiljm/places365-256px","match":".parquet"},
 {"repo":"kensho/PubTables-v2","match":"images.tar.gz"},
 {"repo":"vaishaal/ImageNetV2","match":".tar.gz"}]
```
> Obs.: `amd_prep_big.py` hoje só lê `.tar`/`.tar.gz`; fontes `.parquet`/imagefolder exigem o caminho (2)
> ou uma variante do builder com `load_dataset(streaming=True)` (a fazer).

---

## 5) Evidência (medições cruas)

- `cloud/probe_catalog.py` (Range+decode): ffhq 1024px (100%≥1024); danbooru 544×750;
  places365 512×768; inaturalist 600×800; kitti 375×1242; cc3m 480×640; imagenet-21k 334px;
  coco 427×640; openimages 768×1024; lvis 478×640; RICO 1080×1920; textvqa 798×1024;
  chexpert 320×379; food101 512; wikiart 1382; nih 1024; visual_genome 600×800; midjourney 1024.
- `cloud/verify_shards.py` (shard inteiro): `finedet/lvis` 28MB/170 imgs → 640×428 etc.;
  `blanchon/EuroSAT_RGB` 35MB/5400 imgs → 64×64; `Voxel51/LVIS` jpgs 640×480.
- `datasets-server /info`: colunas `image:[Image]` (T) vs `url:string` (U) p/ triagem.
- GB = `usedStorage` da API do HF. Linhas = `/size` do datasets-server.

---

## 6) SEGUNDA ONDA — +36 fontes PERMISSIVAS verificadas (28/11)

Busca por **licença permissiva** (CC-BY / CC0 / MIT / Apache / PD / CDLA / ODbL) + variados
conteúdos (fashion, logos, documentos, tabelas, charts, remote sensing/drone, interior, mão,
caligrafia, coral/planta, médico-permissivo, panoramas/streetview, patentes/CAD, 3D renders).
Todas **T** (sonda de bytes) e **sem gate**. `img/h` = `rows/GB` × 72000.

> **DECISÃO (28/11) — licenças:** **CC-BY-SA está FORA** (share-alike é ambíguo para pesos de
> modelo). Aceitos **somente**: CC-BY, CC0, MIT, Apache, PD, CDLA-Permissive, ODbL.
> Portanto **NÃO usar** (linhas abaixo ficam só como referência): `common-canvas/commoncatalog-cc-by-sa`,
> `Reza2kn/persian-handwriting-pages-369k`, `dronefreak/RDD2022`, `Voxel51/VisDrone2019-DET`.
> Também fora por "unknown"/share-alike do builder: `dalle-mini/wit` (Wikipedia CC-BY-SA),
> `haideraltahan/wds_places365`, `haideraltahan/wds_inaturalist`.

| repo | imgs | res | licença | GB | T/U | %≥512 | img/h | baixar |
|---|---:|---|---|---:|---|---:|---:|---|
| `mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M` | 91,5M | web | apache-2.0 | 46.982 | T | alta | 140k | 63 `.parquet`/dir |
| `ibm-granite/ChartNet` | 33,9M | charts | CDLA-Permissive-2.0 | 7.014 | T | n/v | 348k | `.parquet` |
| `common-canvas/commoncatalog-cc-by-sa` | 7,89M | produto | CC-BY-SA-4.0 | 13.608 | T | n/v | 42k | webdataset |
| `HuggingFaceM4/WebSight` | 2,75M | ~1280 web | CC-BY-4.0 | 330 | T | n/v | 600k | 71 `.parquet` |
| `HuggingFaceM4/Docmatix` | 2,55M | doc páginas | MIT | 1.024 | T | n/v | 179k | `.parquet` |
| `Angais/pixel-art-atlas-1.4m` | 1,41M | pixel art | CC0-1.0 | 1,2 | T | 0% | alto | `.parquet` |
| `guica/license-plates-700k` | ~700k | 512×288 | MIT | n/v | T | 0% | n/v | imagefolder |
| `Reza2kn/persian-handwriting-pages-369k` | 369k | **1267×1608** | CC-BY-SA-3.0+GFDL | 173 | T | 100% | 153k | `.parquet` |
| `Ritabrata04/masscount-cf` | 327k | n/v | CC-BY-4.0 | 20,4 | T | n/v | 1,15M | `.parquet` |
| `YijingGuo/PanoCity` | 239k | **4096×2048** | CC-BY-4.0 | 1.510 | T | 100% | 11k | imagefolder png |
| `kensho/PubTables-v2` | ~223k+ | tabelas | CDLA-Permissive-2.0 | 233 | T | n/v | 69k | `.tar.gz` |
| `Marqo/fashion200k` | 201k | 194×495 | apache-2.0 | 3,5 | T | 0% | 4,1M | `.parquet` |
| `HuggingFaceM4/FairFace` | 195k | 224 | CC-BY-4.0 | 2,7 | T | 0% | 5,2M | `.parquet` |
| `Project-AgML/Plant_leaf_diseases_dataset_classification` | 117k | 256 | CC-BY-4.0 | 1,8 | T | 0% | 4,7M | `.parquet` |
| `Voxel51/DeepPatent` | ~100k+ | **1712×847** | BSD-3-Clause | 16,8 | T | 100% | n/v | imagefolder png |
| `Alfaxad/wildlife-sentinel` | 66,8k | n/v | CDLA-Permissive-2.0 | 58,6 | T | n/v | 82k | imagefolder |
| `detection-datasets/fashionpedia` | 46,8k | **682×1024** | CC-BY-4.0 | 14,1 | T | 95% | 239k | 7 `.parquet` |
| `dronefreak/RDD2022` | 38,4k | 512×512 | CC-BY-SA-4.0 | 11,1 | T | 0% | 249k | imagefolder |
| `Hajorda/flameye-wildfire-detection` | 15,6k | n/v | CC-BY-4.0 | 8,9 | T | n/v | 126k | `.parquet` |
| `jobcher/flower-datasets` | 14,7k | n/v | MIT | 1,9 | T | n/v | 1,7M | `.parquet` |
| `dinushiTJ/waikato_aerial_imagery_2017` | 13k | n/v | CC-BY-4.0 | 1,1 | T | n/v | 851k | `.parquet` |
| `everettshen/StreetView360AtoZ` | 12,7k | **3328×1664** | MIT | 4,5 | T | 100% | 203k | imagefolder |
| `stochastic/random_streetview_images_pano_v0.0.2` | 11k | **561×3030** | MIT | 621 | T | 100% | 1,3k | `.parquet` |
| `dronefreak/SeaDronesSee` | 10,5k | **5456×3632** | CC0-1.0 | 7,4 | T | 100% | 102k | imagefolder |
| `Voxel51/VisDrone2019-DET` | 8,6k | **1920×1080** | CC-BY-SA-3.0 | 9,8 | T | 100% | 63k | imagefolder |
| `Voxel51/dacl10k` | 7,9k | **1024×768** | CC-BY-4.0 | 9,8 | T | 100% | 58k | imagefolder |
| `farmaieu/plantorgans` | 7,2k | **3024×4032** | CDLA-Permissive-2.0 | 255 | T | 100% | 2k | `.parquet` |
| `cyberagent/crello` | 23,3k | 540×1024 | CDLA-Permissive-2.0 | 100 | T | 64% | 17k | `.parquet` |
| `vaishaal/ImageNetV2` | 30k | ~400 | MIT | 7,5 | T | n/v | 583k | `.tar.gz` |
| `MedOtter/LIDC-IDRI` | 1018 | CT | CC-BY-3.0 | 70,9 | T | n/v | 1k | `.parquet` |
| `MedOtter/BraTS-TCGA` | 167 | MRI | CC-BY-3.0 | 1,4 | T | n/v | 8,6k | `.parquet` |
| `Voxel51/American-Sign-Language-MNIST` | ~87k | 28×28 | MIT | 0,1 | T | 0% | n/v | imagefolder |
| `wildflow/sweet-corals` | 1,2k | **5372×4696** | CC-BY-4.0 | 340 | T | 100% | 0,25k | imagefolder |
| `u5753411/MIT-Indoor-Scenes` | ~15k | 500×368 | ODbL | 2,6 | T | 0% | n/v | imagefolder |
| `evijit/massgis_2023_aerial_imagery` | tiles | 256 | ODbL | 412 | T | 0% | n/v | `.parquet` |
| `sarkarghya/power-plant-satellite-imagery` | 17,8k | satélite | CC-BY-4.0 | 20,1 | T | n/v | 64k | imagefolder |

> `n/v` = não verificado (não medido). `%≥512` só quando medido por sonda de bytes.
> **CC-BY-SA** (commoncatalog, persian-handwriting) é share-alike → manter atribuição.
> **Renders/3D** (`nvidia/USDCraft-10K`, apache) não são imagem → excluído.

### Onde a 2ª onda entra no plano dos 14,6M
Os 3 melhores por **volume permissivo** são `LLaVA-85M` (91M), `ChartNet` (34M) e
`commoncatalog` (7,9M) — qualquer um cobre a meta sozinho, mas com densidade baixa (2, 4,8, 0,6
img/MB ⇒ 140k, 348k, 42k img/h). Combinar:
- **+2M do `LLaVA-85M`** (web diverso, ~1TB, ~2h) substitui parte do G1.
- **+1M `ChartNet`** (charts, ~200GB, ~0,6h) cobre gráficos.
- **+0,8M `WebSight`** (screenshots, ~95GB) + **`PubTables-v2`** (tabelas) cobrem UI/documentos.
- **+1M `commoncatalog`** (produtos) e **`fashionpedia`+`fashion200k`** (moda) cobrem objetos/produto.
- Alta-res pontual: `PanoCity` (4096), `SeaDronesSee` (5456), `plantorgans` (4032), `sweet-corals`
  (5372), `everettshen/StreetView` (3328), `DeepPatent` (1712), `persian-handwriting` (1608).

---

## 7) BUILDER PARQUET por STREAMING — `cloud/amd_prep_big_parquet.py`

Complementa `amd_prep_big.py` (que só lê `.tar`/`.tar.gz`). Consome as fontes **grandes em
`.parquet`/imagefolder** por `datasets.load_dataset(..., streaming=True)` — **sem baixar o repo
inteiro** (ex.: `LLaVA-85M` = 47 TB): o HF só serve os row-groups necessários (Range).

- Seleciona **automaticamente a 1ª coluna de imagem** (`Image` ou `Sequence[Image]`).
- Converte p/ **RGB**, redimensiona p/ `SZ` (512) e grava `(N,3,SZ,SZ)` **uint8** num `.npy`.
- **Resumível**: `<OUT>.state.json` = `{k, src:{repo: quantas já pegou}}`.
- Não toca na GPU nem no dataset do supervisor (grava em `BIG_OUT`).

Envs: `BIG_OUT` (saída .npy), `BIG_N` (teto global), `BIG_SZ` (512), `HF_TOKEN`,
`BIG_SOURCES` = JSON `[{"repo":..,"config":..,"split":..,"n":..}, ...]`.

```bash
# fontes permissivas grandes (exemplo pronto). Rodar no pod (banda ~20MB/s).
HF_TOKEN=*** BIG_SZ=512 BIG_OUT=/workspace/pq_web.npy \
  BIG_SOURCES='[
    {"repo":"mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M","config":"coyo/EN","n":2000000},
    {"repo":"HuggingFaceM4/WebSight","n":800000},
    {"repo":"ibm-granite/ChartNet","n":1000000},
    {"repo":"HuggingFaceM4/Docmatix","n":500000},
    {"repo":"detection-datasets/fashionpedia","n":50000},
    {"repo":"HuggingFaceM4/FairFace","config":"0.25","n":200000},
    {"repo":"Marqo/fashion200k","n":200000},
    {"repo":"YijingGuo/PanoCity","n":100000}
  ]' python -u cloud/amd_prep_big_parquet.py
```

**Validação local (28/11, PC @0,7 MB/s):** 3 fontes (`fashionpedia` 60 + `FairFace` 60 +
`Plant_leaf` 30) → **150 imgs @512**, `(150,3,512,512)` uint8, **150/150 não-zero**, grid salvo.
Resume testado (2ª execução = `DONE 40 em 0s`). Exit code 0.

> Só estas fontes parquet são **permissivas** e entram: `LLaVA-85M` (apache), `WebSight` (CC-BY),
> `Docmatix` (MIT), `ChartNet` (CDLA), `fashionpedia` (CC-BY), `FairFace` (CC-BY), `Marqo/fashion200k`
> (apache), `PanoCity` (CC-BY), `crello` (CDLA), `Plant_leaf` (CC-BY). **Fora:** `commoncatalog`
> (CC-BY-SA).

