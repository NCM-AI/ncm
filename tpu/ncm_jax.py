"""NCM (Non-autoregressive Coarse-to-fine Modeling) em **JAX/TPU** — núcleo compartilhado.

Mesma matemática do caminho rápido do repo (`opt/par_train_fast.py::ParFast` /
`_opt/scale_par.py::ParGen`), reescrita em JAX:

  * prefix-LM **sem máscara materializada**: por escala, a atenção = 2 chamadas
    (prefixo causal + queries sobre [prefixo|queries] sem máscara);
  * head/CE só nas queries (o prefixo não precisa de logits);
  * embedding do prefixo **incremental** (cada código é embedado 1x);
  * upsample **inteiro** (`repeat_interleave`) em vez de `interpolate(float)`;
  * bf16 no compute + pesos mestre fp32 (como o autocast da GPU);
  * backends de atenção plugáveis: `xla` (portável/CPU/paridade) ou `pallas`
    (flash/splash attention do TPU, com KV pad + `segment_ids`, sem máscara 5461²).

Custo por amostra (7 passes, d=1024/L16): ~7.285 tokens de ativação (o forward
de sequência cheia seria 5.461), o que é a vantagem do NCM paralelo.

Este módulo NÃO importa torch. A conversão de/para checkpoints `.pt` vive em
`torch_ckpt_to_params` / `params_to_torch_state_dict` (importam torch sob demanda).

Licença do projeto: CC BY-NC 4.0 (uso não comercial).
"""
from __future__ import annotations

import dataclasses
import json
import math
import pickle
import sys
from typing import Any, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

K_HIRES = 256          # codebook do VQ D8 (K=256)
MAX_K = K_HIRES


# ====================================================================================== #
# config                                                                                 #
# ====================================================================================== #
@dataclasses.dataclass(frozen=True)
class NCfg:
    """Config estática (hashable) do NCM. Tudo aqui é conhecido em tempo de trace."""

    scales: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    lsum: int = 5461
    K: int = K_HIRES
    d: int = 1024
    nl: int = 16
    nh: int = 16
    eps: float = 1e-5
    dtype: str = "bf16"          # compute: bf16 | fp32
    attn: str = "auto"           # auto | xla | pallas
    remat: bool = True           # jax.checkpoint por bloco (treino)
    dropout: float = 0.0        # residual/MLP (a GPU de produção usou 0.1)
    scale_weight: str = "equal"  # token | sqrt | equal

    # ---------------- derivados ---------------- #
    @property
    def nscales(self) -> int:
        return len(self.scales)

    @property
    def offsets(self) -> Tuple[int, ...]:
        o, out = 0, []
        for s in self.scales:
            out.append(o)
            o += s * s
        return tuple(out)

    @property
    def hd(self) -> int:
        return self.d // self.nh

    def as_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["scales"] = list(self.scales)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NCfg":
        d = dict(d)
        if "scales" in d:
            d["scales"] = tuple(int(x) for x in d["scales"])
        keep = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in keep})


def scales_from_lsum(lsum: int) -> Tuple[int, ...]:
    """`5461 -> (1,2,4,...,64)`; `341 -> (1,...,16)`; valida a pirâmide."""
    out, total, s = [], 0, 1
    while total < int(lsum):
        out.append(s)
        total += s * s
        s *= 2
    if total != int(lsum):
        raise ValueError("lsum=%d não é uma soma de pirâmide 1,4,16,... (%d)"
                         % (lsum, total))
    return tuple(out)


def cfg_for(sz: int = 512, down: int = 8, **kw) -> NCfg:
    """Igual a `infer_opt.cfg_for` + dims do TX (d/nl/nh) por flag kw."""
    g = int(sz) // int(down)
    scales = tuple(1 << i for i in range(0, int(round(math.log2(g))) + 1))
    lsum = sum(s * s for s in scales)
    return NCfg(scales=scales, lsum=lsum, **kw)


def prod_dims(sz: int) -> Tuple[int, int, int]:
    """d, nl, nh do run de produção por tamanho (512 = 1024/16/16)."""
    return (1024, 16, 16) if int(sz) >= 512 else (384, 6, 6)


# ====================================================================================== #
# init / conversão de dtypes                                                             #
# ====================================================================================== #
def _linear(key, n_in: int, n_out: int, bias: bool = True):
    """Init estilo `nn.Linear` (kaiming-uniform ±1/sqrt(fan_in)) + bias uniform."""
    k1, k2 = jax.random.split(key, 2)
    b = 1.0 / math.sqrt(max(1, n_in))
    w = jax.random.uniform(k1, (n_in, n_out), minval=-b, maxval=b)
    if not bias:
        return {"w": w}
    return {"w": w, "b": jax.random.uniform(k2, (n_out,), minval=-b, maxval=b)}


def init_params(cfg: NCfg, seed: int = 0) -> Dict[str, Any]:
    """Pesos mestre em fp32 com a MESMA semântica do `TX` do PyTorch."""
    k = jax.random.PRNGKey(int(seed))
    keys = jax.random.split(k, 4 + 4 * cfg.nl)
    i = 0
    params: Dict[str, Any] = {}
    params["tok"] = jax.random.normal(keys[i], (cfg.K + 1, cfg.d)); i += 1
    params["lev"] = jax.random.normal(keys[i], (cfg.nscales, cfg.d)); i += 1
    params["blocks"] = []
    for _ in range(cfg.nl):
        blk = {}
        blk["qkv"] = _linear(keys[i], cfg.d, 3 * cfg.d); i += 1
        blk["out"] = _linear(keys[i], cfg.d, cfg.d); i += 1
        blk["l1"] = _linear(keys[i], cfg.d, 4 * cfg.d); i += 1
        blk["l2"] = _linear(keys[i], 4 * cfg.d, cfg.d); i += 1
        blk["n1_w"] = jnp.ones((cfg.d,), jnp.float32)
        blk["n1_b"] = jnp.zeros((cfg.d,), jnp.float32)
        blk["n2_w"] = jnp.ones((cfg.d,), jnp.float32)
        blk["n2_b"] = jnp.zeros((cfg.d,), jnp.float32)
        params["blocks"].append(blk)
    params["pos"] = jax.random.normal(keys[i], (cfg.lsum + 1, cfg.d)); i += 1
    params["ln_w"] = jnp.ones((cfg.d,), jnp.float32)
    params["ln_b"] = jnp.zeros((cfg.d,), jnp.float32)
    params["head"] = _linear(keys[i], cfg.d, cfg.K)
    return params


def cast_tree(tree, dtype: str):
    """Converte um pytree de arrays para o dtype de compute (bf16/fp32)."""
    if dtype in (None, "", "fp32", "float32", "none"):
        return tree
    dt = jnp.bfloat16 if dtype in ("bf16", "bfloat16") else jnp.float16
    return jax.tree.map(lambda x: x.astype(dt), tree)


def n_params(params) -> int:
    return int(sum(x.size for x in jax.tree.leaves(params)))


# ====================================================================================== #
# atenção                                                                                #
# ====================================================================================== #
def _using_tpu() -> bool:
    try:
        return jax.default_backend() == "tpu"
    except Exception:                                                # pragma: no cover
        return False


def _attn_xla(q, k, v, causal: bool):
    """`jax.nn.dot_product_attention` (BTNH): no TPU o XLA funde em atenção."""
    return jax.nn.dot_product_attention(q, k, v, is_causal=bool(causal),
                                        implementation=None)


def _attn_pallas(q, k, v, causal: bool, block: int = 128):
    """Flash/splash attention do TPU (Pallas), sem materializar máscara.

    Constraint do kernel: `kv_seq_len % block == 0`. Padding à direita com
    `segment_id = -1` (nunca casa com nenhuma query) => chaves de padding ficam
    fora do softmax. `head_dim < 128` é suportado (o kernel fatia o broadcast).
    """
    from jax.experimental.pallas.ops.tpu import flash_attention as fa

    B, T, nh, hd = q.shape
    KV = k.shape[1]
    pad = (-KV) % block
    if pad:
        k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
    seg_q = jnp.zeros((B, T), jnp.int32)
    seg_kv = jnp.concatenate(
        [jnp.zeros((B, KV), jnp.int32), jnp.full((B, pad), -1, jnp.int32)], 1)
    qt = jnp.transpose(q, (0, 2, 1, 3))
    kt = jnp.transpose(k, (0, 2, 1, 3))
    vt = jnp.transpose(v, (0, 2, 1, 3))
    out = fa.flash_attention(qt, kt, vt, fa.SegmentIds(q=seg_q, kv=seg_kv),
                             causal=bool(causal), sm_scale=hd ** -0.5)
    return jnp.transpose(out, (0, 2, 1, 3))


def _attn_call(q, k, v, causal: bool, cfg: NCfg):
    """Escolhe o kernel. `auto` = Pallas no TPU quando as formas permitem."""
    mode = cfg.attn
    if mode == "auto":
        mode = "pallas" if _using_tpu() else "xla"
        # O kernel Pallas exige q_seq_len >= block_q (128).
        if mode == "pallas" and q.shape[1] < 128:
            mode = "xla"
    if mode == "pallas":
        return _attn_pallas(q, k, v, causal)
    return _attn_xla(q, k, v, causal)


def _attn_prefix_lm(q, k, v, P: int, cfg: NCfg):
    """q,k,v: (B, L, nh, hd). Prefixo [0,P) causal; queries [P,L) vêem tudo.

    Idêntico ao padrão block-causal do `ParGen`, mas **sem** tensor de máscara:
      * `m[:P,:P]` causal, `m[:P,P:]=-inf`, `m[P:,:]=0`.
    """
    L = q.shape[1]
    if P <= 0:
        return _attn_call(q, k, v, False, cfg)
    if P >= L:
        return _attn_call(q, k, v, True, cfg)
    y_pre = _attn_call(q[:, :P], k[:, :P], v[:, :P], True, cfg)
    y_q = _attn_call(q[:, P:], k, v, False, cfg)
    return jnp.concatenate([y_pre, y_q], axis=1)


# ====================================================================================== #
# blocos do transformer                                                                  #
# ====================================================================================== #
def _ln(x, w, b, eps: float):
    """LayerNorm com acumulação fp32 e saída no dtype de `x` (igual ao autocast)."""
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mu), axis=-1, keepdims=True)
    y = (xf - mu) * lax.rsqrt(var + eps)
    y = y * w.astype(jnp.float32) + b.astype(jnp.float32)
    return y.astype(x.dtype)


def _dropout(x, rng, p: float, train: bool):
    if (not train) or p <= 0.0 or rng is None:
        return x
    keep = 1.0 - p
    mask = jax.random.bernoulli(rng, keep, x.shape)
    return jnp.where(mask, x / keep, 0.0).astype(x.dtype)


def _block(x, p, cfg: NCfg, P: int, rng, train: bool):
    B, L, _ = x.shape
    nh, hd = cfg.nh, cfg.hd
    n = _ln(x, p["n1_w"], p["n1_b"], cfg.eps)
    qkv = n @ p["qkv"]["w"] + p["qkv"]["b"]
    q, k, v = jnp.split(qkv, 3, axis=-1)
    q = q.reshape(B, L, nh, hd)
    k = k.reshape(B, L, nh, hd)
    v = v.reshape(B, L, nh, hd)
    y = _attn_prefix_lm(q, k, v, P, cfg).reshape(B, L, cfg.d)
    x = x + _dropout(y @ p["out"]["w"] + p["out"]["b"], rng, cfg.dropout, train)
    h = _ln(x, p["n2_w"], p["n2_b"], cfg.eps)
    h = jax.nn.gelu(h @ p["l1"]["w"] + p["l1"]["b"], approximate=False)
    h = _dropout(h, rng, cfg.dropout, train)
    x = x + _dropout(h @ p["l2"]["w"] + p["l2"]["b"], rng, cfg.dropout, train)
    return x


def _encode(params, x, P: int, cfg: NCfg, rng=None, train: bool = False):
    """Roda as nl camadas. `remat` troca ativação por recomputação no backward."""
    for i, bp in enumerate(params["blocks"]):
        r = None
        if cfg.dropout > 0.0 and rng is not None:
            r = jax.random.fold_in(rng, i)
        if cfg.remat and train:
            fn = jax.checkpoint(lambda x, bp=bp, r=r: _block(x, bp, cfg, P, r, train),
                                prevent_cse=False)
            x = fn(x)
        else:
            x = _block(x, bp, cfg, P, r, train)
    return x


def _head(params, h, cfg: NCfg):
    return _ln(h, params["ln_w"], params["ln_b"], cfg.eps) @ params["head"]["w"] \
        + params["head"]["b"]


# ====================================================================================== #
# embeddings (idênticos ao ParFast/ParGen)                                               #
# ====================================================================================== #
_LEV_CACHE: Dict[Tuple[int, ...], np.ndarray] = {}
_POS_CACHE: Dict[int, np.ndarray] = {}


def lev_table(cfg: NCfg) -> jnp.ndarray:
    a = _LEV_CACHE.get(cfg.scales)
    if a is None:
        a = np.concatenate([np.full((s * s,), j, np.int32)
                            for j, s in enumerate(cfg.scales)])
        _LEV_CACHE[cfg.scales] = a
    return jnp.asarray(a)


def pos_ids(cfg: NCfg) -> jnp.ndarray:
    a = _POS_CACHE.get(cfg.lsum)
    if a is None:
        a = np.arange(cfg.lsum + 1, dtype=np.int32)
        _POS_CACHE[cfg.lsum] = a
    return jnp.asarray(a)


def cls_emb(params, cfg: NCfg, B: int):
    e = params["tok"][cfg.K] + params["pos"][0]
    return jnp.broadcast_to(e.reshape(1, 1, -1), (B, 1, cfg.d))


def code_emb(params, cfg: NCfg, codes, a: int, b: int):
    """Embedding dos códigos VERDADEIROS em [a,b): tok + lev + pos (pos = i+1)."""
    lev = lev_table(cfg)[a:b]
    pos = pos_ids(cfg)[a + 1:b + 1]
    return (params["tok"][codes[:, a:b]] + params["lev"][lev][None]
            + params["pos"][pos][None]).astype(params["tok"].dtype)


def query_emb(params, cfg: NCfg, prev, si: int):
    """Query da escala `si`: mapa anterior up-sampleado (nearest) + lev(s) + pos."""
    s, sp = cfg.scales[si], cfg.scales[si - 1]
    B = prev.shape[0]
    f = s // sp
    up = jnp.repeat(jnp.repeat(prev.reshape(B, sp, 1, sp, 1), f, axis=2),
                    f, axis=4).reshape(B, s * s)
    off = cfg.offsets[si]
    lev = lev_table(cfg)[off:off + s * s]
    pos = pos_ids(cfg)[off + 1:off + 1 + s * s]
    return (params["tok"][up] + params["lev"][lev][None]
            + params["pos"][pos][None]).astype(params["tok"].dtype)


# ====================================================================================== #
# forward / logits / loss                                                                #
# ====================================================================================== #
def teacher_logits(params, seq, cfg: NCfg, rng=None, train: bool = False):
    """Lista de logits (B, s*s, K) por escala — só queries (como `ParGen`).

    `seq` deve ser inteiro (uint8 -> chamador converte 1x). bf16/fp32 = `cfg.dtype`.
    """
    B = seq.shape[0]
    pc = cast_tree(params, cfg.dtype)
    outs: List[jnp.ndarray] = []
    prefix = cls_emb(pc, cfg, B)
    h = _encode(pc, prefix, 1, cfg, rng, train)
    outs.append(_head(pc, h, cfg))
    for si in range(1, cfg.nscales):
        off = cfg.offsets[si]
        prefix = jnp.concatenate(
            [prefix, code_emb(pc, cfg, seq, cfg.offsets[si - 1], off)], axis=1)
        q = query_emb(pc, cfg, seq[:, cfg.offsets[si - 1]:off], si)
        P = prefix.shape[1]
        r = None if rng is None else jax.random.fold_in(rng, 100 + si)
        h = _encode(pc, jnp.concatenate([prefix, q], axis=1), P, cfg, r, train)
        outs.append(_head(pc, h[:, P:], cfg))
    return outs


def _ce_sum(logits, targets):
    """Soma da CE (fp32) de um bloco `logits (N,K)` vs `targets (N,)`."""
    lg = logits.astype(jnp.float32)
    m = jnp.max(lg, axis=-1, keepdims=True)
    lse = m + jnp.log(jnp.sum(jnp.exp(lg - m), axis=-1, keepdims=True))
    t = jnp.take_along_axis(lg, targets[:, None], axis=1)
    return jnp.sum(lse - t)


def par_loss(params, seq, cfg: NCfg, rng=None, train: bool = False, aux: bool = True):
    """CE por escala; agregação `token` (idêntica a `par_ce_loss`) | sqrt | equal.

    Retorna (loss, means) com `means` = CE médio de cada escala (para o log).
    """
    seq = seq.astype(jnp.int32)
    B = seq.shape[0]
    means, sizes = [], []
    o = 0
    for lg, s in zip(teacher_logits(params, seq, cfg, rng, train), cfg.scales):
        n = s * s
        ce = _ce_sum(lg.reshape(-1, cfg.K), seq[:, o:o + n].reshape(-1))
        means.append(ce / (B * n))
        sizes.append(float(n))
        o += n
    means_a = jnp.stack(means)
    if cfg.scale_weight == "equal":
        loss = jnp.mean(means_a)
    elif cfg.scale_weight == "sqrt":
        w = jnp.asarray([math.sqrt(x) for x in sizes], jnp.float32)
        loss = jnp.sum(means_a * w) / jnp.sum(w)
    else:  # token
        w = jnp.asarray(sizes, jnp.float32)
        loss = jnp.sum(means_a * w) / float(cfg.lsum)
    return (loss, means_a) if aux else loss


def par_loss_token(params, seq, cfg: NCfg):
    """Referência p/ paridade: só a CE média por token (== `par_ce_loss`)."""
    return par_loss(params, seq, cfg, aux=False)


# ====================================================================================== #
# geração paralela por escala (ParGen)                                                   #
# ====================================================================================== #
def _sample(logits, rng, temp: float, greedy: bool, top_k: int = 0):
    lg = logits.astype(jnp.float32)
    if top_k and top_k > 0 and top_k < lg.shape[-1]:
        kth = jnp.sort(lg, axis=-1)[..., -int(top_k)][..., None]
        lg = jnp.where(lg >= kth, lg, -1e30)
    if greedy or temp <= 0:
        return jnp.argmax(lg, axis=-1)
    return jax.random.categorical(rng, lg / temp, axis=-1)


def gen_codes(params, cfg: NCfg, rng, B: int = 1, temp: float = 0.7,
              greedy: bool = False, top_k: int = 0):
    """7 passes (1 forward por escala) -> códigos (B, lsum), como `ParGen.gen`."""
    pc = cast_tree(params, cfg.dtype)
    k0, rng = jax.random.split(rng)
    prefix = cls_emb(pc, cfg, B)
    h = _encode(pc, prefix, 1, cfg)
    lg = _head(pc, h, cfg)[:, 0]
    codes = [_sample(lg, k0, temp, greedy, top_k).reshape(B, 1)]
    for si in range(1, cfg.nscales):
        off = cfg.offsets[si]
        prefix = jnp.concatenate(
            [prefix, code_emb(pc, cfg, jnp.concatenate(codes, axis=1), 0, off)],
            axis=1)
        q = query_emb(pc, cfg, codes[-1], si)
        P = prefix.shape[1]
        h = _encode(pc, jnp.concatenate([prefix, q], axis=1), P, cfg)
        lg = _head(pc, h[:, P:], cfg)
        r, rng = jax.random.split(rng)
        codes.append(_sample(lg.reshape(-1, cfg.K), r, temp, greedy, top_k).reshape(
            B, cfg.scales[si] ** 2))
    return jnp.concatenate(codes, axis=1)


# ====================================================================================== #
# checkpoint: npz (JAX) <-> state_dict .pt (PyTorch)                                     #
# ====================================================================================== #
def save_ckpt(path: str, params, opt_state, step: int, meta: Dict[str, Any]):
    """Salva params+opt_state como numpy pickled (sem pickle de objetos arbitrários)."""
    leaves = [np.asarray(x) for x in jax.tree.leaves((params, opt_state))]
    payload = {"step": int(step), "meta": meta, "leaves": leaves}
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    return path


def load_ckpt(path: str, params_like, opt_like):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    treedef = jax.tree.structure((params_like, opt_like))
    leaves = [jnp.asarray(x) for x in payload["leaves"]]
    params, opt_state = jax.tree.unflatten(treedef, leaves)
    return params, opt_state, int(payload.get("step", 0)), payload.get("meta", {})


def _np(t) -> np.ndarray:
    return np.asarray(t.detach().to("cpu").float()) if hasattr(t, "detach") else np.asarray(t)


def state_dict_to_params(st, cfg: NCfg) -> Dict[str, Any]:
    """`state_dict` do `TX` (PyTorch) -> params JAX. Sem torch (aceita numpy)."""
    p: Dict[str, Any] = {}
    p["tok"] = jnp.asarray(_np(st["tok.weight"]))
    p["lev"] = jnp.asarray(_np(st["lev.weight"]))
    p["pos"] = jnp.asarray(_np(st["pos.weight"]))
    nb = len({k.split(".")[2] for k in st if k.startswith("blocks.layers.")})
    if nb != cfg.nl:
        raise ValueError("ckpt tem %d blocos; cfg.nl=%d" % (nb, cfg.nl))
    p["blocks"] = []
    for i in range(cfg.nl):
        pre = "blocks.layers.%d." % i
        blk = {
            "qkv": {"w": jnp.asarray(_np(st[pre + "self_attn.in_proj_weight"]).T),
                    "b": jnp.asarray(_np(st[pre + "self_attn.in_proj_bias"]))},
            "out": {"w": jnp.asarray(_np(st[pre + "self_attn.out_proj.weight"]).T),
                    "b": jnp.asarray(_np(st[pre + "self_attn.out_proj.bias"]))},
            "l1": {"w": jnp.asarray(_np(st[pre + "linear1.weight"]).T),
                   "b": jnp.asarray(_np(st[pre + "linear1.bias"]))},
            "l2": {"w": jnp.asarray(_np(st[pre + "linear2.weight"]).T),
                   "b": jnp.asarray(_np(st[pre + "linear2.bias"]))},
            "n1_w": jnp.asarray(_np(st[pre + "norm1.weight"])),
            "n1_b": jnp.asarray(_np(st[pre + "norm1.bias"])),
            "n2_w": jnp.asarray(_np(st[pre + "norm2.weight"])),
            "n2_b": jnp.asarray(_np(st[pre + "norm2.bias"])),
        }
        p["blocks"].append(blk)
    p["ln_w"] = jnp.asarray(_np(st["ln.weight"]))
    p["ln_b"] = jnp.asarray(_np(st["ln.bias"]))
    p["head"] = {"w": jnp.asarray(_np(st["head.weight"]).T),
                 "b": jnp.asarray(_np(st["head.bias"]))}
    _check_shapes(p, cfg)
    return p


def torch_ckpt_to_params(path: str, cfg: NCfg):
    """Carrega `hirespar_<SZ>.pt` -> (params, step, meta). Importa torch só aqui."""
    import torch

    sd = torch.load(path, map_location="cpu", weights_only=False)
    st = sd["tx"] if isinstance(sd, dict) and "tx" in sd else sd
    params = state_dict_to_params(st, cfg)
    meta = {}
    if isinstance(sd, dict):
        meta = {k: sd[k] for k in ("step", "cf", "mode") if k in sd}
    return params, int(sd.get("step", 0)) if isinstance(sd, dict) else 0, meta


def restrict_params(params, cfg: NCfg, cfg_sub: NCfg):
    """Restringe um modelo a um prefixo de escalas (offsets são idênticos).

    Útil p/ paridade/smoke: escalas grossas de um ckpt real sem tocar no fino.
    """
    if tuple(cfg.scales[:cfg_sub.nscales]) != tuple(cfg_sub.scales):
        raise ValueError("cfg_sub não é prefixo de cfg")
    p = jax.tree.map(lambda x: x, params)
    p["lev"] = p["lev"][:cfg_sub.nscales]
    p["pos"] = p["pos"][:cfg_sub.lsum + 1]
    _check_shapes(p, cfg_sub)
    return p


def _check_shapes(p, cfg: NCfg):
    exp = {"tok": (cfg.K + 1, cfg.d), "lev": (cfg.nscales, cfg.d),
           "pos": (cfg.lsum + 1, cfg.d)}
    for k, s in exp.items():
        got = tuple(np.shape(p[k]))
        if got != s:
            raise ValueError("shape %s: ckpt %s != cfg %s" % (k, got, s))


def params_to_torch_state_dict(params, cfg: NCfg) -> Dict[str, Any]:
    """params JAX -> state_dict com as MESMAS chaves do `TX` (p/ subir no HF)."""
    import torch

    def t(x):
        a = np.array(np.asarray(x), dtype=np.float32, copy=True)
        return torch.from_numpy(a)

    p = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), params)
    st: Dict[str, Any] = {
        "tok.weight": t(p["tok"]),
        "lev.weight": t(p["lev"]),
        "pos.weight": t(p["pos"]),
        "ln.weight": t(p["ln_w"]),
        "ln.bias": t(p["ln_b"]),
        "head.weight": t(p["head"]["w"].T),
        "head.bias": t(p["head"]["b"]),
    }
    for i, b in enumerate(p["blocks"]):
        pre = "blocks.layers.%d." % i
        st[pre + "self_attn.in_proj_weight"] = t(b["qkv"]["w"].T)
        st[pre + "self_attn.in_proj_bias"] = t(b["qkv"]["b"])
        st[pre + "self_attn.out_proj.weight"] = t(b["out"]["w"].T)
        st[pre + "self_attn.out_proj.bias"] = t(b["out"]["b"])
        st[pre + "linear1.weight"] = t(b["l1"]["w"].T)
        st[pre + "linear1.bias"] = t(b["l1"]["b"])
        st[pre + "linear2.weight"] = t(b["l2"]["w"].T)
        st[pre + "linear2.bias"] = t(b["l2"]["b"])
        st[pre + "norm1.weight"] = t(b["n1_w"])
        st[pre + "norm1.bias"] = t(b["n1_b"])
        st[pre + "norm2.weight"] = t(b["n2_w"])
        st[pre + "norm2.bias"] = t(b["n2_b"])
    return st


def save_torch_ckpt(path: str, params, cfg: NCfg, step: int):
    import torch

    torch.save({"tx": params_to_torch_state_dict(params, cfg), "step": int(step),
                "cf": {"scales": list(cfg.scales), "lsum": cfg.lsum,
                       "down": 0, "sz": 0},
                "mode": "parallel", "backend": "jax-tpu"}, path)
    return path


# ====================================================================================== #
# dados: (N, lsum) uint8 -> batches shardados                                            #
# ====================================================================================== #
def load_seq(path: str, lsum: int | None = None, allow_slice: bool = False) -> np.ndarray:
    """Carrega `seq*.npy` (N, LSUM) uint8 na RAM (1 byte/código)."""
    a = np.load(path, mmap_mode="r")
    if a.ndim != 2:
        raise SystemExit("--seq: esperado (N, LSUM); veio %s" % (a.shape,))
    if lsum and a.shape[1] != lsum:
        if allow_slice and a.shape[1] > lsum:
            a = a[:, :lsum]
        else:
            raise SystemExit("--seq: %d colunas != lsum %d" % (a.shape[1], lsum))
    return np.array(a, dtype=np.uint8)          # materializa (mmap no passo custa caro)


class SeqFeeder:
    """Gather de batches uint8 no host + `device_put` assíncrono com sharding `dp`.

    O custo no host é ~B*5461 bytes por passo, então isto é essencialmente de graça;
    a thread só evita que o host pare o device no primeiro passo lento.
    """

    def __init__(self, seq: np.ndarray, bs: int, accum: int, sharding=None,
                 seed: int = 0, prefetch: int = 2):
        import queue
        import threading

        self.seq = seq
        self.bs = int(bs)
        self.accum = int(accum)
        self.sharding = sharding
        self.rng = np.random.default_rng(int(seed))
        self.q: "queue.Queue" = queue.Queue(maxsize=max(1, int(prefetch)))
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.stop = False
        self.thread.start()

    def _make(self) -> np.ndarray:
        n = self.seq.shape[0]
        idx = self.rng.integers(0, n, size=(self.accum, self.bs))
        return self.seq[idx]                        # (accum, bs, L) uint8

    def _loop(self):
        while not self.stop:
            b = self._make()
            if self.sharding is not None:
                b = jax.device_put(b, self.sharding)
            self.q.put(b)

    def next(self):
        return self.q.get()

    def close(self):
        self.stop = True


# ====================================================================================== #
# utilidades                                                                             #
# ====================================================================================== #
def describe() -> str:
    try:
        devs = jax.devices()
    except Exception as e:                                          # pragma: no cover
        return "sem jax.devices (%s)" % e
    kinds = sorted({d.platform for d in devs})
    return "%d devices %s" % (len(devs), kinds)


def activation_tokens(cfg: NCfg) -> int:
    """Tokens processados nos 7 forwards: 1 (só CLS) + Σ (1 + offset_s + s²)."""
    total = 1
    for si, s in enumerate(cfg.scales):
        if si == 0:
            continue
        total += 1 + cfg.offsets[si] + s * s
    return total


def flops_per_sample(cfg: NCfg, mult: float = 3.0) -> float:
    """FLOPs por amostra (fwd × mult). `mult=3` = fwd+bwd (regra 2+1).

    Por camada: 12 d² MACs/token (= 24 d² FLOPs) × tokens de ativação;
    atenção: prefixo causal P(P+1)/2 pares + bloco de queries Q×(P+Q);
    head só nas queries (lsum tokens). Tudo × nl camadas.
    """
    act = activation_tokens(cfg)
    ff = 24.0 * cfg.d * cfg.d * act
    att = 0.0
    for si in range(1, cfg.nscales):
        Pm = 1 + cfg.offsets[si]
        Q = cfg.scales[si] ** 2
        # FLOPs = P(P+1)*d (causal) + 4*d*Q*(P+Q) (2 matmuls)
        att += Pm * (Pm + 1) * cfg.d + 4.0 * cfg.d * Q * (Pm + Q)
    head = 2.0 * cfg.d * cfg.K * cfg.lsum
    return (ff + att + head) * cfg.nl * mult


def est_cfg_json(cfg: NCfg) -> str:
    return json.dumps(cfg.as_dict(), indent=2)
