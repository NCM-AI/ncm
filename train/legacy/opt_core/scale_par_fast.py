"""PARALELO-POR-ESCALA RAPIDO (>=3x) — versao otimizada de `_opt/scale_par.py::ParGen`.

Este arquivo NAO altera `_opt/scale_par.py` (baseline) nem o codigo de treino. Ele
reusa EXATAMENTE os mesmos pesos (`hiresvq`/`hirestx`/`hirespar`) e os mesmos passos
algoritmicos do `ParGen`, mas troca o gargalo real do `ParGen` (que e' *launch-bound*,
nao FLOP-bound) por kernels fundidos:

  * a mascara block-causal aditiva `(P+Q)x(P+Q)` (com `-inf`, materializada a cada
    forward e com cara de `F.multi_head_attention_forward` lento) e' SUBSTITUIDA por
    `torch.nn.functional.scaled_dot_product_attention`:
        - prefixo  : SDPA causal (kernel flash/mem-efficient);
        - queries  : SDPA sobre [prefixo | queries] sem mascara (flash puro),
                     porque, por construcao, as queries veem TODO o prefixo e todas
                     as queries. Matematica IDENTICA a block-causal do ParGen.
      (Com `force_causal_q=True` o mask inteiro vira causal -> um unico SDPA causal.)
  * `torch.inference_mode()` (sem autograd);
  * autocast bf16/fp16 opcional (tensor cores);
  * `torch.compile(mode="reduce-overhead", dynamic=False)` opcional por escala
    (shapes estaticas -> CUDA graphs, mata o overhead de despacho de CPU).

A saida (codigos / logits) e' numericamente equivalente a do `ParGen`: em greedy os
codigos sao identicos (ruido de fp32 nao muda argmax). Ver `bench_infer.py --equiv`.

Uso:
    python _opt/scale_par_fast.py bench  --sz 1024 [--batch 1] [--runs 3] [--compile] [--amp bf16]
    python _opt/scale_par_fast.py equiv  --sz 1024
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import cfg_for, load_image_model, _timeit, _amp_ctx, resolve_weight, K_HIRES  # noqa: E402
from scale_par import ParGen, make_gen_images, build_codes, dev_name  # noqa: E402


# --------------------------------------------------------------------------- #
# Encoder "prefix-LM" com SDPA (substitui nn.TransformerEncoder + mask aditiva) #
# --------------------------------------------------------------------------- #
def encoder_sdpa(net, x, P, force_causal_q=False):
    """Mesmo `nn.TransformerEncoder` do `TX` (norm_first=True), mas:

      * prefixo (0..P-1): atencao CAUSAL;
      * queries (P..L-1): atencao sobre TUDO (prefixo + queries), sem mascara.

    Se `force_causal_q`, tudo vira um unico SDPA causal (`is_causal=True`).

    `x` (B, L, d) ja' esta' com as embeddings (tok+lev+pos). Devolve (B, L, d).
    """
    B, L, _ = x.shape
    nh = net.blocks.layers[0].self_attn.num_heads
    hd = net.tok.embedding_dim // nh
    causal_all = force_causal_q
    for layer in net.blocks.layers:
        n = layer.norm1(x)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        if causal_all or P >= L:
            # um unico SDPA causal (flash) — cobre prefix-only tambem (P==L).
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            parts = []
            if P > 0:
                parts.append(F.scaled_dot_product_attention(
                    q[:, :, :P], k[:, :, :P], v[:, :, :P], is_causal=True))
            if P < L:
                # queries veem todo o prefixo (e todas as queries): sem mascara -> flash
                parts.append(F.scaled_dot_product_attention(q[:, :, P:], k, v))
            y = torch.cat(parts, dim=2)
        y = y.transpose(1, 2).reshape(B, L, net.tok.embedding_dim)
        x = x + layer.self_attn.out_proj(y)
        x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
    return x


class FastParGen(ParGen):
    """`ParGen` com o encoder em SDPA (+compile/AMP opcionais). Mesma matematica.

    `compile_scale=True` compila UM passo completo por escala (embeddings + encoder +
    LN + head) com shapes estaticos -> CUDA graphs (mode='reduce-overhead'). Como cada
    escala tem shapes fixos e um grafo proprio, nao ha recompilacao por comprimento.
    """

    def __init__(self, net, cf, force_causal_q=False, compile_enc=False, amp=None,
                 compile_scale=False, compile_mode="reduce-overhead"):
        super().__init__(net, cf, force_causal_q=force_causal_q)
        self.amp = amp
        self.compile_enc = compile_enc
        self.compile_scale = compile_scale
        self.compile_mode = compile_mode
        self._enc = encoder_sdpa
        self._steps = {}
        if compile_enc or compile_scale:
            try:
                torch._dynamo.config.recompile_limit = max(
                    getattr(torch._dynamo.config, "recompile_limit", 8), 64)
                torch._dynamo.config.cache_size_limit = max(
                    getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
            except Exception:
                pass
        if compile_enc:
            try:
                self._enc = torch.compile(encoder_sdpa, mode="reduce-overhead",
                                          dynamic=False, fullgraph=False)
            except Exception as e:                                  # pragma: no cover
                print("[fast] torch.compile(enc) indisponivel (%s)" % str(e)[:80], flush=True)

    # --- encoder (mask substituida por SDPA) ------------------------------- #
    def _run_fast(self, x, P):
        h = self._enc(self.net, x, P, self.force_causal_q)
        return self.net.ln(h)

    def _run(self, x, mask, P=None):
        if P is None:
            P = x.shape[1]
        return self._run_fast(x, P)

    # --- passo por escala (com shapes estaticos por escala) ---------------- #
    def _get_step(self, si):
        st = self._steps.get(si)
        if st is not None:
            return st
        net = self.net
        off = self.offs[si]
        force = self.force_causal_q
        if self.compile_scale:
            def step(prefix_codes, up_codes):
                return _scale_step(net, prefix_codes, up_codes, off, force)
            try:
                step = torch.compile(step, mode=self.compile_mode, dynamic=False,
                                     fullgraph=False)
            except Exception as e:                                  # pragma: no cover
                print("[fast] compile(step %d) falhou (%s)" % (si, str(e)[:70]), flush=True)
        else:
            def step(prefix_codes, up_codes):
                return _scale_step(net, prefix_codes, up_codes, off, force)
        self._steps[si] = step
        return step

    @staticmethod
    def _upsample(codes_prev, sp, s, f):
        # nearest por repeat_interleave (escalas sao potencias de 2): exato, sem float
        B = codes_prev.shape[0]
        return (codes_prev.reshape(B, sp, 1, sp, 1)
                .expand(B, sp, f, sp, f).reshape(B, s * s))

    # --- geracao (identica a ParGen.gen, mas com SDPA/graphs) -------------- #
    @torch.no_grad()
    def gen(self, B=1, temp=1.0, greedy=False, seed=None):
        net = self.net
        if seed is not None:
            torch.manual_seed(seed)
        codes = [None] * len(self.scales)
        x = self._cls(B)
        lg = net.head(self._run_fast(x, x.shape[1]))[:, 0] / temp
        codes[0] = self._sample(lg, temp, greedy).reshape(B, 1)
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            sp = self.scales[si - 1]
            Ls = s * s
            f = s // sp
            prefix_codes = torch.cat(codes[:si], 1)
            up = self._upsample(codes[si - 1], sp, s, f)
            lg = self._get_step(si)(prefix_codes, up) / temp
            codes[si] = self._sample(lg.reshape(-1, lg.shape[-1]), temp, greedy).reshape(B, Ls)
        return torch.cat(codes, 1)

    @torch.no_grad()
    def gen_timed(self, B=1, seed=None, greedy=True):
        """Como `gen`, devolvendo tambem o tempo (ms) de CADA escala."""
        net = self.net
        cu = self.dev.type == "cuda"
        if seed is not None:
            torch.manual_seed(seed)

        def tick():
            if cu:
                torch.cuda.synchronize()
        codes = [None] * len(self.scales)
        ts = []
        tick(); t0 = __import__("time").perf_counter()
        x = self._cls(B)
        lg = net.head(self._run_fast(x, x.shape[1]))[:, 0]
        codes[0] = self._sample(lg, 1.0, greedy).reshape(B, 1)
        tick(); ts.append((__import__("time").perf_counter() - t0) * 1e3)
        for si in range(1, len(self.scales)):
            s = self.scales[si]; sp = self.scales[si - 1]; Ls = s * s; f = s // sp
            tick(); t0 = __import__("time").perf_counter()
            prefix_codes = torch.cat(codes[:si], 1)
            up = self._upsample(codes[si - 1], sp, s, f)
            lg = self._get_step(si)(prefix_codes, up)
            codes[si] = self._sample(lg.reshape(-1, lg.shape[-1]), 1.0, greedy).reshape(B, Ls)
            tick(); ts.append((__import__("time").perf_counter() - t0) * 1e3)
        return torch.cat(codes, 1), ts

    # --- logits teacher-forced por escala (metrica de qualidade) ----------- #
    def teacher_logits(self, seq):
        net = self.net
        B = seq.shape[0]
        outs = []
        h = self._run_fast(self._cls(B), 1)
        outs.append(net.head(h)[:, 0:1])
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            Ls = s * s
            off = self.offs[si]
            pre = self._prefix_emb(seq[:, :off])
            sp = self.scales[si - 1]
            up = F.interpolate(seq[:, self.offs[si - 1]:self.offs[si]].reshape(B, sp, sp).float()[:, None],
                               size=(s, s), mode="nearest")[:, 0].reshape(B, -1).long()
            q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
                 + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
            P = pre.shape[1]
            hh = self._run_fast(torch.cat([pre, q], 1), P)
            outs.append(net.head(hh)[:, P:])
        return outs


def _scale_step(net, prefix_codes, up_codes, off, force):
    """Forward de UMA escala: prefixo (`off` codigos) + CLS + queries (`up_codes`).

    Identico ao trecho de `ParGen.gen` para a escala si, com `off = self.offs[si]`.
    Devolve logits (B, Ls, K) das queries (sem o prefixo).
    """
    B = prefix_codes.shape[0]
    Ls = up_codes.shape[1]
    cl = (net.tok.weight[net.K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    if off > 0:
        ce = (net.tok(prefix_codes) + net.lev(net.lev_table[:off])[None]
              + net.pos(net.pos_ids[1:off + 1])[None])
        pre = torch.cat([cl, ce], 1)
    else:
        pre = cl
    P = off + 1
    q = (net.tok(up_codes) + net.lev(net.lev_table[off:off + Ls])[None]
         + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
    x = torch.cat([pre, q], 1)
    h = encoder_sdpa(net, x, P, force)
    return net.head(net.ln(h))[:, P:]


# --------------------------------------------------------------------------- #
# equivalencia numerica: FastParGen vs ParGen (greedy) -> codigos identicos     #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify_codes(sz=1024, device="cpu", n=8, seed=0, amp=None):
    cf, vq, net = load_image_model(sz, device)
    pg = ParGen(net, cf)
    fg = FastParGen(net, cf, amp=amp)
    cb = pg.gen(B=n, temp=1.0, greedy=True, seed=seed)
    cf_ = fg.gen(B=n, temp=1.0, greedy=True, seed=seed)
    match = (cb == cf_).float().mean().item()
    # logits teacher-forced
    lg_ref = pg.teacher_logits(cb)
    lg_new = fg.teacher_logits(cb)
    dlogit = max((a - b).abs().max().item() for a, b in zip(lg_ref, lg_new))
    print("verify sz=%d n=%d greedy: code match=%.6f  max|dlogit|=%.3e" %
          (sz, n, match, dlogit), flush=True)
    return match, dlogit


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["equiv", "bench"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--amp", default="bf16", choices=["none", "bf16", "fp16"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--force-causal-q", action="store_true")
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = a.amp if device == "cuda" else "none"
    if a.cmd == "equiv":
        verify_codes(a.sz, device, a.n, amp=None)
        return
    cf, vq, net = load_image_model(a.sz, device)
    vq.eval(); net.eval()
    pg = ParGen(net, cf, force_causal_q=a.force_causal_q)
    t_par = _timeit(lambda: pg.gen(B=a.batch, seed=0), max(a.runs, 3), device)
    print("ParGen        : %8.3f ms / %d img" % (t_par * 1e3 / a.batch, a.batch), flush=True)
    for tag, comp, am in [("fast", False, "none"), ("fast+amp", False, amp),
                          ("fast+compile", True, amp)]:
        fg = FastParGen(net, cf, force_causal_q=a.force_causal_q, compile_enc=comp, amp=am)
        def run():
            with _amp_ctx(device, am):
                return fg.gen(B=a.batch, seed=0)
        t = _timeit(run, max(a.runs, 3), device)
        print("%-13s : %8.3f ms / %d img  %.2fx" %
              (tag, t * 1e3 / a.batch, a.batch, t_par / t), flush=True)


if __name__ == "__main__":
    main()
