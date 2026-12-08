"""TREINO do NCM **paralelo** (prefix-LM) — caminho RÁPIDO, mesma matemática.

O caminho atual de treino e' `_opt/scale_par.py::cmd_train`, cujo passo e'
`par_ce_loss(net, cf, seq)` -> `ParGen.teacher_logits(seq)`: **um forward por escala**
(6-7 no total) com uma **máscara aditiva block-causal `(P+Q)x(P+Q)` materializada a
cada chamada**, fp32 eager, AdamW nao-fused, head aplicada na sequencia INTEIRA
(depois cortada) e as embeddings do prefixo recalculadas em cada escala.

Este arquivo NAO mexe em `scale_par.py`. Ele reimplementa o MESMO objetivo
(`par_ce_loss` = CE média sobre todos os tokens de todas as escalas) trocando só a
EXECUÇÃO:

  (1) **prefix-LM sem máscara** (`impl="sdpa"`): a atenção da escala vira 2 chamadas de
      `F.scaled_dot_product_attention`
          - prefixo (0..P-1): `is_causal=True`      (nunca vê as queries)
          - queries (P..L-1): atenção sobre [prefixo | queries], SEM máscara
      que e' EXATAMENTE o padrão da máscara block-causal do `ParGen` (`m[:P,:P]` causal,
      `m[:P,P:]=-inf`, `m[P:,:]=0`). Ganhos: (a) nenhum tensor de máscara é alocado/
      preenchido/copiado; (b) o kernel flash/mem-efficient fica elegível na GPU (a
      máscara aditiva float força o caminho MATH/mem-eff lento); (c) o triângulo
      superior do bloco de prefixo (que a máscara *calculava* e descartava) deixa de
      ser computado.
  (2) **head/CE só nas queries** — o prefixo nunca precisa de logits.
  (3) **embedding incremental do prefixo** — cada código verdadeiro e' embedado UMA vez
      (o prefixo da escala i+1 = prefixo da escala i + bloco novo), em vez de re-embedar
      `seq[:, :off]` em cada escala.
  (4) **upsample inteiro** (`repeat_interleave`) em vez de `F.interpolate(float)`.
  (5) **attn dropout = 0** (default) — o dropout nas probs de atenção e' caríssimo e o
      baseline usa 0.1. Mantém o dropout residual/MLP do modelo.
  (6) **bf16/fp16 autocast** (+ GradScaler p/ fp16), **AdamW fused**, acumulo de
      gradiente, clip opcional, e `torch.compile` opcional (GPU).

Tudo isso e' trocável por flag (`FastCfg`), para o A/B atribuir cada ganho.

Uso:
    # treino (drop-in do `scale_par.py train`, mesmo formato de ckpt `hirespar_<SZ>.pt`)
    python _opt/par_train_fast.py train --sz 256 --steps 4000 --bs 16 --nv 4000
    python _opt/par_train_fast.py train --sz 512 --dw 1024 --nl 16 --nh 16 --bs 8 \\
        --amp bf16 --compile --save-every 1000

    # equivalência numérica vs `ParGen` (logits e CE)
    python _opt/par_train_fast.py equiv --sz 256

    # bench rápido (o A/B completo está em `_opt/bench_par_train.py`)
    python _opt/par_train_fast.py bench --sz 256 --steps 10 --bs 16
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from infer_opt import cfg_for, K_HIRES, TX, VQ, resolve_weight   # noqa: E402
from scale_par import (ParGen, make_gen_images, build_codes, hf_up,   # noqa: E402
                       par_ce_loss, dev_name)
import opt_utils as ou                                            # noqa: E402


# ===================================================================================== #
# flags                                                                                #
# ===================================================================================== #
@dataclass
class FastCfg:
    impl: str = "sdpa"          # sdpa | mask     (mask = caminho do ParGen, p/ A/B)
    incr_emb: bool = True       # prefixo embedado 1x, incremental
    query_head: bool = True     # LN+head so' nas queries
    int_upsample: bool = True   # repeat_interleave (exato) em vez de interpolate float
    attn_dropout: float = 0.0   # dropout nas probs de atenção (baseline do ParGen: 0.1)
    amp: str = "bf16"           # none | bf16 | fp16
    fused: bool = True          # AdamW(fused=True) quando disponível
    accum: int = 1              # micro-passos por update (batch efetivo = bs*accum)
    clip: float = 1.0           # 0/None desliga
    compile: bool = False       # torch.compile(loss) (GPU)
    compile_mode: str = "default"
    sdpa_backend: str = "auto"  # auto | flash | mem_eff | math

    def as_dict(self):
        return dict(self.__dict__)

    @classmethod
    def baseline_like(cls) -> "FastCfg":
        """Tudo desligado: deve reproduzir o custo do `ParGen` (sanidade do A/B)."""
        return cls(impl="mask", incr_emb=False, query_head=False, int_upsample=False,
                   attn_dropout=0.1, amp="none", fused=False, accum=1, clip=1.0,
                   compile=False)


# ===================================================================================== #
# atenção prefix-LM (a peça central)                                                    #
# ===================================================================================== #
def _sdpa(q, k, v, P: int, dropout_p: float = 0.0):
    """Atenção prefix-LM sem máscara materializada.

    q,k,v: (B, nh, L, hd).  Posições < P = prefixo (causal), >= P = queries (vêem tudo).
    """
    L = q.shape[2]
    if P <= 0:                                  # só queries (não acontece hoje)
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
    if P >= L:                                  # só prefixo -> causal puro (flash)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                              dropout_p=dropout_p)
    y_pre = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P],
                                           is_causal=True, dropout_p=dropout_p)
    y_q = F.scaled_dot_product_attention(q[:, :, P:], k, v, dropout_p=dropout_p)
    return torch.cat([y_pre, y_q], dim=2)


def encode_prefix_lm(net, x, P: int, attn_dropout: float = 0.0):
    """`net.blocks` (nn.TransformerEncoder, norm_first=True, GELU) com a atenção acima.

    Reproduz `TransformerEncoderLayer.forward` (norm_first) linha a linha:
        x = x + dropout1(out_proj(attn(norm1(x))))
        x = x + dropout2(linear2(dropout(act(linear1(norm2(x))))))
    """
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    for layer in layers:
        n = layer.norm1(x)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P, attn_dropout if layer.training else 0.0)
        y = y.transpose(1, 2).reshape(B, L, d)
        x = x + layer.dropout1(layer.self_attn.out_proj(y))
        h = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x)))))
        x = x + layer.dropout2(h)
    return x


def _kernel_ctx(name: str):
    """Força um backend do SDPA (útil p/ A/B: flash × mem_eff × math)."""
    if name in (None, "", "auto"):
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception:                                              # torch < 2.3
        return contextlib.nullcontext()
    m = {"flash": SDPBackend.FLASH_ATTENTION,
         "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH}
    if name not in m:
        return contextlib.nullcontext()
    return sdpa_kernel([m[name]])


# ===================================================================================== #
# o objetivo paralelo, executado do jeito rápido                                       #
# ===================================================================================== #
class ParFast:
    """`ParGen`-compatível, mas treinável e rápido (mesma matemática / mesmos pesos)."""

    def __init__(self, net, cf, cfg: FastCfg | None = None):
        self.net = net
        self.cf = cf
        self.cfg = cfg or FastCfg()
        self.scales = list(cf["scales"])
        self.lsum = int(cf["lsum"])
        self.K = K_HIRES
        self.d = net.tok.embedding_dim
        offs, o = [], 0
        for s in self.scales:
            offs.append(o)
            o += s * s
        self.offs = offs
        self._masks = {}

    # ---------------- embeddings -------------------------------- #
    def _cls(self, B: int):
        net = self.net
        return (net.tok.weight[net.K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)

    def _code_emb(self, seq, a: int, b: int):
        """Embedding dos códigos VERDADEIROS em [a, b) (lev + pos como no ParGen)."""
        net = self.net
        return (net.tok(seq[:, a:b])
                + net.lev(net.lev_table[a:b])[None]
                + net.pos(net.pos_ids[a + 1:b + 1])[None])

    def _q_emb(self, seq, si: int, B: int):
        """Embedding das queries da escala `si`: mapa anterior upsampleado (nearest)."""
        net = self.net
        s, sp = self.scales[si], self.scales[si - 1]
        off = self.offs[si]
        Ls = s * s
        prev = seq[:, self.offs[si - 1]:off]
        if self.cfg.int_upsample:
            f = s // sp
            up = (prev.reshape(B, sp, 1, sp, 1)
                  .expand(B, sp, f, sp, f).reshape(B, Ls))
        else:
            up = F.interpolate(prev.reshape(B, sp, sp).float()[:, None],
                               size=(s, s), mode="nearest")[:, 0].reshape(B, Ls).long()
        return (net.tok(up)
                + net.lev(net.lev_table[off:off + Ls])[None]
                + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])

    # ---------------- encoder ----------------------------------- #
    def _mask(self, T: int, device, dtype):
        key = (T, str(device), dtype)
        m = self._masks.get(key)
        if m is None:
            m = torch.zeros(T, T, device=device, dtype=dtype)
            m[:] = torch.triu(torch.full((T, T), float("-inf"), device=device, dtype=dtype), 1)
            self._masks[key] = m
        return m

    def _encode_mask(self, x, P: int):
        """Caminho do ParGen: máscara block-causal aditiva + nn.TransformerEncoder."""
        T = x.shape[1]
        m = torch.zeros(T, T, device=x.device, dtype=x.dtype)
        m[:P, :P] = torch.triu(torch.full((P, P), float("-inf"), device=x.device,
                                          dtype=x.dtype), 1)
        m[:P, P:] = float("-inf")
        return self.net.blocks(x, mask=m)

    def _encode(self, x, P: int):
        if self.cfg.impl == "mask":
            return self._encode_mask(x, P)
        return encode_prefix_lm(self.net, x, P, self.cfg.attn_dropout)

    def _head(self, h):
        return self.net.head(self.net.ln(h))

    # ---------------- logits / loss ------------------------------ #
    def logits(self, seq):
        """Lista de logits (B, s*s, K) por escala — só as queries (como o `ParGen`)."""
        net, cfg = self.net, self.cfg
        B = seq.shape[0]
        outs = []
        h = self._encode(self._cls(B), 1)                 # escala 0: só o CLS
        outs.append(self._head(h))
        prefix = self._cls(B)
        for si in range(1, len(self.scales)):
            off = self.offs[si]
            if cfg.incr_emb:
                prefix = torch.cat([prefix, self._code_emb(seq, self.offs[si - 1], off)], 1)
            else:
                prefix = torch.cat([self._cls(B), self._code_emb(seq, 0, off)], 1)
            q = self._q_emb(seq, si, B)
            P = prefix.shape[1]
            h = self._encode(torch.cat([prefix, q], 1), P)
            if cfg.query_head:
                outs.append(self._head(h[:, P:]))
            else:
                outs.append(self._head(h)[:, P:])
        return outs

    def loss(self, seq):
        """CE média sobre TODOS os tokens (idêntica a `par_ce_loss`)."""
        B = seq.shape[0]
        total = None
        o = 0
        for lg, s in zip(self.logits(seq), self.scales):
            n = s * s
            ce = F.cross_entropy(lg.reshape(-1, self.K).float(), seq[:, o:o + n].reshape(-1),
                                 reduction="sum")
            total = ce if total is None else total + ce
            o += n
        return total / (B * self.lsum)


def par_ce_loss_fast(net, cf, seq, cfg: FastCfg | None = None):
    """Drop-in de `scale_par.par_ce_loss` (mesmo valor, execução otimizada)."""
    return ParFast(net, cf, cfg).loss(seq)


# ===================================================================================== #
# trainer                                                                              #
# ===================================================================================== #
class ParTrainer:
    """Loop de treino paralelo: AMP + fused AdamW + acumulo + clip + compile opcional."""

    def __init__(self, net, cf, seq_all, device="cpu", cfg: FastCfg | None = None,
                 lr: float = 1e-4, weight_decay: float = 0.01, bs: int = 16,
                 log_every: int = 50, seed: int = 0):
        self.cfg = cfg or FastCfg()
        self.net = net.to(device)
        self.cf = cf
        self.seq_all = seq_all
        self.device = device
        self.bs = int(bs)
        self.lr = lr
        self.wd = weight_decay
        self.log_every = log_every
        self.fast = ParFast(net, cf, self.cfg)
        self.opt = ou.make_adamw(self.params(), lr, weight_decay, fused=self.cfg.fused)
        self.amp = ou.AMP(self.cfg.amp, device)
        self._kctx = _kernel_ctx(self.cfg.sdpa_backend)
        self._gen = torch.Generator(device="cpu")   # indexamos seq_all na CPU (1 byte/codigo)
        self._gen.manual_seed(seed)
        self._fixed = None
        self._loss_fn = self.fast.loss
        self.compile_error = None
        if self.cfg.compile:
            try:
                self._loss_fn = torch.compile(self.fast.loss, mode=self.cfg.compile_mode,
                                              dynamic=False, fullgraph=False)
                self._loss_fn(self.seq_all[:self.bs].to(device).long())   # dispara o inductor
            except Exception as e:                              # pragma: no cover
                self.compile_error = str(e)[:200]
                print("[par_train_fast] torch.compile indisponivel (%s) -> eager"
                      % self.compile_error, flush=True)
                self._loss_fn = self.fast.loss

    # ------------------------------------------------------------------ #
    def params(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def batch_codes(self):
        if self._fixed is not None:                      # p/ testes de trajetória
            seq = self.seq_all[self._fixed]
        else:
            i = torch.randint(0, self.seq_all.shape[0], (self.bs,),
                              device="cpu", generator=self._gen)
            seq = self.seq_all[i]
        if seq.dtype != torch.int64:                     # uint8 -> int64 (1 byte/código)
            seq = seq.long()
        return seq.to(self.device, non_blocking=True)

    def _micro(self):
        seq = self.batch_codes()
        with self._kctx:
            return self._loss_fn(seq)

    def step(self):
        """Um update (= `accum` micro-batches). Devolve a loss (float)."""
        last = [0.0]

        def micro():
            loss = self._micro()
            last[0] = float(loss.detach())
            return loss

        self.amp.optimize(self.opt, self.params(),
                          [micro for _ in range(max(1, self.cfg.accum))],
                          clip=(self.cfg.clip or None))
        return last[0]

    # ------------------------------------------------------------------ #
    def run(self, steps: int, step0: int = 0, t0: float | None = None, on_log=None,
            on_save=None, save_every: int = 0):
        """Roda `steps` updates e loga step/s + tok/s (CE tokens)."""
        self.net.train()
        t0 = time.time() if t0 is None else t0
        done = 0
        for step in range(step0 + 1, step0 + steps + 1):
            loss = self.step()
            done += 1
            if self.log_every and (step % self.log_every == 0 or done == 1):
                dt = time.time() - t0
                sps = done / dt
                toks = sps * self.bs * self.cfg.accum * self.cf["lsum"]
                msg = ("  par_fast step %d ce %.4f  %.2f step/s  %.0f tok/s (bs=%d a=%d)"
                       % (step, loss, sps, toks, self.bs, self.cfg.accum))
                print(msg, flush=True)
                if on_log:
                    on_log(step, loss, sps)
            if save_every and step % save_every == 0 and on_save:
                on_save(step)
        return time.time() - t0, done

    def save(self, path, step):
        torch.save({"tx": self.net.state_dict(), "step": int(step), "cf": self.cf,
                    "mode": "parallel"}, path)
        return path


# ===================================================================================== #
# modelos                                                                              #
# ===================================================================================== #
def build_net(cf, d=None, nl=None, nh=None, device="cpu"):
    """TX do `infer_opt` com dimensões explícitas (para o modelo grande: d1024/L16)."""
    d = int(d or os.environ.get("NCM_D", 384))
    nl = int(nl or os.environ.get("NCM_NL", 6))
    nh = int(nh or os.environ.get("NCM_NH", 6))
    return TX(K_HIRES, cf["scales"], cf["lsum"], d=d, nl=nl, nh=nh).to(device)


def load_weights_into(net, sz, prefer_par=True, local_dir=None):
    """Carrega `hirespar_<sz>.pt` (paralelo, preferido) ou `hirestx_<sz>.pt` (AR).

    Devolve (step, fonte).  Levanta se nenhum existir.
    """
    names = (["hirespar_%d.pt" % sz, "hirestx_%d.pt" % sz] if prefer_par
             else ["hirestx_%d.pt" % sz, "hirespar_%d.pt" % sz])
    last = None
    for name in names:
        try:
            p = resolve_weight(name, local_dir)
            sd = torch.load(p, map_location="cpu", weights_only=False)
            st = sd["tx"] if "tx" in sd else sd
            net.load_state_dict(st)
            return int(sd.get("step", 0)), name
        except Exception as e:                                     # noqa: BLE001
            last = e
    raise RuntimeError("sem pesos para sz=%d (%s)" % (sz, str(last)[:120]))


def build_vq(cf, sz=None, local_dir=None, device="cpu"):
    """VQ congelado (p/ gerar os códigos do dataset).  None se os pesos nao existirem."""
    vq = VQ(cf)
    try:
        pv = resolve_weight("hiresvq_%d.pt" % (sz or cf["sz"]), local_dir)
        vq.load_state_dict(torch.load(pv, map_location="cpu", weights_only=False)["vq"])
        return vq.eval().to(device)
    except Exception as e:                                         # noqa: BLE001
        print("[par_train_fast] sem hiresvq (%s)" % str(e)[:90], flush=True)
        return None


def random_codes(nv, lsum, device="cpu", seed=0):
    """Códigos sintéticos (só p/ medir throughput; a CE nao e' realista)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, K_HIRES, (nv, lsum), generator=g).to(device)


def load_codes_file(path, lsum=None, device="cpu"):
    """Códigos REAIS de um arquivo (`seq_u8.npy` = (N, LSUM) uint8, ou .pt).

    Mantém uint8 na memória (1 byte/código: 100k×5461 = 546 MB em vez de 4,4 GB em
    int64) e converte por batch no trainer.
    """
    if path.endswith(".npy"):
        import numpy as np
        a = np.load(path)
        t = torch.from_numpy(np.asarray(a))
    else:
        t = torch.load(path, map_location="cpu")
        if isinstance(t, dict):
            t = t.get("seq", t.get("codes"))
    if t.dim() != 2:
        raise SystemExit("--seq: esperado (N, LSUM); veio %s" % (tuple(t.shape),))
    if lsum and t.shape[1] != lsum:
        raise SystemExit("--seq: LSUM %d != cf.lsum %d (use --down p/ bater)"
                         % (t.shape[1], lsum))
    return t.to(device)


def real_codes(cf, vq, nv, device="cpu"):
    """Códigos do dataset procedural (o MESMO de `scale_par.cmd_train`)."""
    gen = make_gen_images(cf["sz"], device)
    return build_codes(vq, gen, cf, nv)


# ===================================================================================== #
# CLI                                                                                  #
# ===================================================================================== #
def _resolve_amp(name, device):
    """`auto` = bf16 na GPU, **none** na CPU (bf16 em AVX2 é 31× mais lento — medido)."""
    if name in (None, "", "auto"):
        return "bf16" if str(device).startswith("cuda") else "none"
    return name


def _cfg_from_args(a) -> FastCfg:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return FastCfg(impl=a.impl, incr_emb=not a.no_incr_emb,
                   query_head=not a.no_query_head, int_upsample=not a.no_int_upsample,
                   attn_dropout=a.attn_dropout, amp=_resolve_amp(a.amp, dev),
                   fused=not a.no_fused,
                   accum=a.accum, clip=a.clip, compile=a.compile,
                   compile_mode=a.compile_mode, sdpa_backend=a.sdpa_backend)


def _add_common(p):
    p.add_argument("--sz", type=int, default=256)
    p.add_argument("--down", type=int, default=0, help="HIRES_DOWN (0 = padrão do sz)")
    p.add_argument("--dw", type=int, default=0, help="d_model (0 = NCM_D/384)")
    p.add_argument("--nl", type=int, default=0)
    p.add_argument("--nh", type=int, default=0)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--nv", type=int, default=2000)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--amp", default="auto",
                   choices=["auto", "none", "bf16", "fp16"],
                   help="auto = bf16 em GPU / none em CPU (bf16 em CPU é 31x mais lento)")
    p.add_argument("--attn-dropout", type=float, default=0.0)
    p.add_argument("--impl", default="sdpa", choices=["sdpa", "mask"])
    p.add_argument("--sdpa-backend", default="auto",
                   choices=["auto", "flash", "mem_eff", "math"])
    p.add_argument("--no-incr-emb", action="store_true")
    p.add_argument("--no-query-head", action="store_true")
    p.add_argument("--no-int-upsample", action="store_true")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--codes", default="real", choices=["real", "random"])
    p.add_argument("--seq", default="", help="caminho de seq_u8.npy (N,LSUM) uint8/.pt")
    p.add_argument("--no-hf", action="store_true", help="não tentar subir o ckpt pro HF")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    p.add_argument("--cg", action="store_true",
                   help="modelo sintético (nao baixa pesos do HF)")


def _prepare(a, device):
    if a.down:
        os.environ["HIRES_DOWN"] = str(a.down)
    cf = cfg_for(a.sz)
    net = build_net(cf, a.dw or None, a.nl or None, a.nh or None, device)
    src = "random"
    if not a.cg:
        try:
            st, name = load_weights_into(net, a.sz, local_dir=a.local_dir)
            src = "%s@%d" % (name, st)
        except Exception as e:                                     # noqa: BLE001
            print("[par_train_fast] pesos indisponiveis (%s) -> init aleatoria"
                  % str(e)[:100], flush=True)
    npar = sum(p.numel() for p in net.parameters())
    print("=== cf %s | params %.2fM | pesos=%s | device=%s ==="
          % ({k: cf[k] for k in ("sz", "down", "g", "lsum")}, npar / 1e6, src,
             dev_name() if device == "cuda" else "cpu"), flush=True)
    return cf, net, src


def cmd_train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ou.setup_backend(device, threads=a.threads or None)
    cf, net, src = _prepare(a, device)
    if a.seq:
        print("  carregando codigos reais de %s" % a.seq, flush=True)
        seq_all = load_codes_file(a.seq, cf["lsum"], device="cpu")
    elif a.codes == "real":
        vq = build_vq(cf, a.sz, a.local_dir, device)
        if vq is not None:
            print("  gerando %d seqs de codigos (VQ real)..." % a.nv, flush=True)
            seq_all = real_codes(cf, vq, a.nv, device)
        else:
            seq_all = random_codes(a.nv, cf["lsum"], device)
    else:
        seq_all = random_codes(a.nv, cf["lsum"], device)
    print("  codigos %s dtype=%s" % (tuple(seq_all.shape), seq_all.dtype), flush=True)

    step0 = 0
    try:
        step0, nm = load_weights_into(net, a.sz, local_dir=a.local_dir)
        print("  RESUME %s -> step %d" % (nm, step0), flush=True)
    except Exception:
        pass

    cfg = _cfg_from_args(a)
    tr = ParTrainer(net, cf, seq_all, device, cfg, lr=a.lr, bs=a.bs,
                    log_every=500)
    print("  cfg %s" % json.dumps(cfg.as_dict()), flush=True)

    def on_save(step):
        p = tr.save(os.path.join(HERE, "hirespar_%d.pt" % cf["sz"]), step)
        if not a.no_hf:
            hf_up(p, os.path.basename(p))

    t_train, done = tr.run(a.steps, step0, on_save=on_save, save_every=max(1, a.save_every))
    p = tr.save(os.path.join(HERE, "hirespar_%d.pt" % cf["sz"]), step0 + done)
    if not a.no_hf:
        hf_up(p, os.path.basename(p))
    print("PAR_FAST_TRAIN_DONE %.2f step/s  (%.1fs)" % (done / t_train, t_train), flush=True)


def cmd_equiv(a):
    """Equivalência numérica: logits (por escala) e CE vs `ParGen` — em fp32/eval."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(a.threads or torch.get_num_threads())
    cf, net, _ = _prepare(a, device)
    net.eval()                                        # sem dropout -> comparação exata
    seq = random_codes(a.bs, cf["lsum"], device, seed=7)
    pg = ParGen(net, cf)
    with torch.no_grad():
        ref = pg.teacher_logits(seq)
        ref_ce = F.cross_entropy(torch.cat([o.reshape(seq.shape[0], -1, K_HIRES)
                                            for o in ref], 1).reshape(-1, K_HIRES),
                                 seq.reshape(-1)).item()
        for name, cfg in [
                ("mask (reimpl)", FastCfg.baseline_like()),
                ("sdpa", replace(FastCfg.baseline_like(), impl="sdpa")),
                ("sdpa+flags", replace(FastCfg(), amp="none")),
        ]:
            pf = ParFast(net, cf, cfg)
            got = pf.logits(seq)
            dmax = max((x - y).abs().max().item() for x, y in zip(ref, got))
            agree = min((x.argmax(-1) == y.argmax(-1)).float().mean().item()
                        for x, y in zip(ref, got))
            ce = pf.loss(seq).item()
            print("  %-14s max|dlogit|=%.3e  min argmax-agree=%.6f  CE %.6f (ref %.6f, d=%+.2e)"
                  % (name, dmax, agree, ce, ref_ce, ce - ref_ce), flush=True)


def cmd_bench(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ou.setup_backend(device, threads=a.threads or None)
    cf, net, _ = _prepare(a, device)
    seq_all = random_codes(a.nv, cf["lsum"], device)
    print("  baseline par_ce_loss (ParGen) vs par_train_fast", flush=True)

    def timeit(fn, steps=8, warm=2):
        for _ in range(warm):
            fn()
        ou.sync(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            fn()
        ou.sync(device)
        return (time.perf_counter() - t0) / steps

    optb = torch.optim.AdamW(net.parameters(), lr=a.lr)
    b = torch.randint(0, a.nv, (a.bs,), device=device)

    def baseline():
        loss = par_ce_loss(net, cf, seq_all[b])
        optb.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optb.step()

    net.train()
    tb = timeit(baseline, a.steps)
    print("  baseline  %.3f step/s  %.0f tok/s" % (1 / tb, a.bs * cf["lsum"] / tb), flush=True)

    for amp in ("none", a.amp):
        cfg = replace(FastCfg(), amp=amp, compile=a.compile, sdpa_backend=a.sdpa_backend)
        tr = ParTrainer(net, cf, seq_all, device, cfg, lr=a.lr, bs=a.bs, log_every=0)
        tt = timeit(tr.step, a.steps)
        print("  fast amp=%-4s %.3f step/s  %.0f tok/s  (%.2fx)"
              % (amp, 1 / tt, a.bs * cf["lsum"] / tt, tb / tt), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "equiv", "bench"):
        p = sub.add_parser(name)
        _add_common(p)
        if name == "train":
            p.add_argument("--save-every", type=int, default=500)
    a = ap.parse_args(argv)
    if getattr(a, "local_dir", None):
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    {"train": cmd_train, "equiv": cmd_equiv, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()

def _ln(norm, x, bf16):
    if not bf16 or x.dtype not in (torch.bfloat16, torch.float16):
        return norm(x)
    w = norm.weight
    b = norm.bias
    w = w.to(x.dtype) if w is not None else None
    b = b.to(x.dtype) if b is not None else None
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x, norm.normalized_shape, w, b, norm.eps)
