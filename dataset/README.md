# dataset/

Aligned dataset builders (reorganized from original `exp/` and `opt/`):

- `exp21i_build_aligned_general.py` — general aligned builder.
- `exp21c_build_aligned_fast.py`, `exp21c_build_aligned_multi.py` — fast/multi builders.
- `exp21b_build_aligned_full.py`, `exp21g_build_aligned_parquet.py`,
  `exp21h_build_aligned_parquet_fast.py`, `exp21_build_aligned_full.py` — WebDataset/Parquet builders.
- `build_text_tokens.py`, `build_text_emb.py` — CLIP text tokens / embeddings.
- `build_class_labels.py`, `exp14_build_codec_data.py`, `exp18_build_aligned_codes.py`,
  `exp17_align_test.py`, `build_codes_d16.py` — labels, VQ codes and alignment checks.

Datasets/checkpoints are hosted on HF: https://huggingface.co/jyrrj (`ncm-codes-land-pure`,
`ncm-codes-land-text`). See `docs/CODE-INDEX.md` and `docs/DATASETS*.md` for formats/commands.
