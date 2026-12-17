"""RÓTULOS DE CENA limpos (7 classes) a partir dos embeddings de texto já salvos.
Para cada imagem: a classe = argmax(similaridade caption x 7 prompts de cena).
Salva class.npy (N uint8), class_pooled.npy (7x512) e class_tokens.npy (7x16x512)."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import CLIPModel, CLIPProcessor

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
TEXT = "jyrrj/ncm-codes-land-text"
N = int(os.environ.get("N", "170000"))
POS = ["a photo of a natural landscape", "a photo of a mountain", "a photo of a beach",
       "a photo of a forest", "a photo of a lake or river", "a photo of a desert or canyon",
       "a photo of a green field or meadow"]
SHORT = ["landscape", "mountain", "beach", "forest", "lake", "desert", "field"]

m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    t = p(text=POS, return_tensors="pt", padding=True).to(DEV)
    pooled = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)
    t2 = p(text=POS, return_tensors="pt", padding="max_length", truncation=True,
           max_length=16).to(DEV)
    tokens = m.text_model(**t2).last_hidden_state.float().cpu().numpy().astype(np.float16)
class_pooled = pooled.float().cpu().numpy().astype(np.float16)

emb = []
for i in range(17):
    pth = hf_hub_download(TEXT, "text/part_%05d.npy" % i, repo_type="dataset", token=TOK)
    emb.append(np.load(pth).astype(np.float32))
    print("shard", i, emb[-1].shape, flush=True)
emb = np.concatenate(emb, 0)[:N]
sim = emb @ class_pooled.astype(np.float32).T
labels = sim.argmax(1).astype(np.uint8)
print("labels", labels.shape, "counts", np.bincount(labels, minlength=7).tolist(), flush=True)

np.save("/tmp/class.npy", labels)
np.save("/tmp/class_pooled.npy", class_pooled)
np.save("/tmp/class_tokens.npy", tokens)
api = HfApi(token=TOK)
for name in ("class.npy", "class_pooled.npy", "class_tokens.npy"):
    api.upload_file(path_or_fileobj="/tmp/" + name, path_in_repo=name,
                    repo_id=TEXT, repo_type="dataset")
print("CLASSES_OK", SHORT, flush=True)
