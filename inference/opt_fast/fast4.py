"""FAST4 — inferencia do NCM (prefix-LM paralelo por escala) com paridade EXATA de codigos.

Este modulo e' um caminho NOVO e aditivo. Nao altera `_opt/scale_par.py` (baseline),
`_opt/scale_par_fast.py` (SDPA) nem `_opt/fast3.py` (CUDA graphs manuais). Ele ataca os
custos que SOBRARAM depois desses dois:

  * **Embeddings fundidos**: `tok(x) + lev(lev_table) + pos(pos_ids)` vira
    `tok(x) + PL[escala]` onde `PL[escala] = lev + pos` e' CONSTANTE por escala
    (pre-computado 1x no init). 3 lookups + 2 somas -> 1 lookup + 1 soma.
  * **LN+head so' nas queries**: LN e head sao por-token, entao aplicar so' em `h[:, P:]`
    (queries) em vez de nos `L` tokens do forward e' bit-identico e evita ~25% do head
    na escala final.
  * **Caminho GREEDY sem softmax/multinomial**: em greedy so' ha' `argmax`.
  * **Batch**: `B` imagens de uma vez; no GPU amortiza o custo *por-kernel* (que domina:
    ~900 kernels de 5 us). No CPU medido: 1,5x por imagem a B=8 (GEMMs maiores).
  * **CUDA graphs manuais por (escala, B)** no GPU (`GraphParGen4`), com pesos bf16
    (sem kernels de cast) — mesma ideia do `fast3.GraphParGen`, mas com os embeddings
    fundidos e **opcionalmente** o passo compilado pelo Inductor (`compile_=True`),
    que funde LN/residual/GELU nos epilogos dos GEMMs e reduz a contagem de kernels.

ATENCAO (honestidade): em CPU o `ParGen4` EMPATA com o `scale_par_fast.FastParGen`
(ABBA: razao mediana 1.06). O ganho de 1,2-1,6x vs `ParGen` vem do SDPA, que ja existia
no `scale_par_fast`. Ver `docs/OPT-INFER-3X-v2.md`.

A matematica e' IDENTICA a do `ParGen` (mesmos pesos, mesma mascara semantica
prefixo-causal + queries bidirecionais). Paridade verificada em greedy:
`_opt/bench_fast4.py equiv` -> code match = 1.000000 e max|dlogit| ~1e-6.

Uso:
    python _opt/bench_fast4.py equiv --sz 1024 --n 4
    python _opt/bench_fast4.py bench --sz 1024 --batch 1 --rounds 4
    python _opt/bench_fast4.py bench --sz 1024 --batch 8 --gpu      # na RTX PRO 6000
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scale_par import ParGen  # noqa: E402
from scale_par_fast import encoder_sdpa  # noqa: E402


# --------------------------------------------------------------------------- #
# Passo de UMA escala com embeddings fundidos (identico ao ParGen, mais barato) #
# --------------------------------------------------------------------------- #
def scale_step4(net, prefix_codes, up_codes, off, pl_pre, pl_q, cls_vec, force=False):
    """Forward de uma escala: [CLS | prefixo] + queries(up), SDPA prefix-LM.

    `pl_pre` = lev+pos dos `off` tokens de prefixo (posicoes 1..off)
    `pl_q`   = lev+pos dos `Ls` tokens de query   (posicoes off+1..off+Ls)
    `cls_vec`= tok.weight[K] + pos.weight[0]      (1,1,d)  -> [CLS]
    Devolve logits (B, Ls, K) das queries. Matematica == `ParGen`/`_scale_step`.
    """
    B = prefix_codes.shape[0]
    if off > 0:
        pre = torch.cat([cls_vec.expand(B, 1, -1), net.tok(prefix_codes) + pl_pre], 1)
    else:
        pre = cls_vec.expand(B, 1, -1)
    q = net.tok(up_codes) + pl_q
    x = torch.cat([pre, q], 1)
    P = off + 1
    h = encoder_sdpa(net, x, P, force)
    # LN e head sao por-token: aplicar so' nas queries (nao no prefixo) e' identico
    # e evita ~25% do head na escala final (L vs Ls tokens).
    return net.head(net.ln(h[:, P:]))


class ParGen4(ParGen):
    """`ParGen` com embeddings fundidos (lev+pos por escala) e LN+head so' nas queries."""

    def __init__(self, net, cf, force_causal_q=False):
        super().__init__(net, cf, force_causal_q=force_causal_q)
        self.build_tables()

    @torch.no_grad()
    def build_tables(self):
        """Pre-computa PL[escala] (lev+pos) e o vetor [CLS] no dtype atual dos pesos."""
        net = self.net
        self.pl_pre = [None] * len(self.scales)
        self.pl_q = [None] * len(self.scales)
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            Ls = s * s
            off = self.offs[si]
            self.pl_pre[si] = (net.lev(net.lev_table[:off])
                               + net.pos(net.pos_ids[1:off + 1])).detach()
            self.pl_q[si] = (net.lev(net.lev_table[off:off + Ls])
                             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])).detach()
        self.cls_vec = (net.tok.weight[net.K] + net.pos.weight[0]).detach().view(1, 1, -1)

    # ---- passo (eager); sobrescrito pelo GraphParGen4 p/ capturar CUDA graph ---- #
    def _step(self, si, prefix_codes, up_codes):
        return scale_step4(self.net, prefix_codes, up_codes, self.offs[si],
                           self.pl_pre[si], self.pl_q[si], self.cls_vec,
                           self.force_causal_q)

    @torch.inference_mode()
    def gen(self, B=1, temp=1.0, greedy=False, seed=None):
        net = self.net
        if seed is not None:
            torch.manual_seed(seed)
        scale0 = self._gen_scale0(B, greedy, temp)
        codes = [scale0]
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            sp = self.scales[si - 1]
            Ls = s * s
            prefix_codes = torch.cat(codes[:si], 1)
            up = self._upsample(codes[si - 1], sp, s, s // sp)
            lg = self._step(si, prefix_codes, up)
            codes.append(self._sample(lg.reshape(-1, lg.shape[-1]), temp, greedy).reshape(B, Ls))
        return torch.cat(codes, 1)

    @staticmethod
    def _upsample(codes_prev, sp, s, f):
        B = codes_prev.shape[0]
        return (codes_prev.reshape(B, sp, 1, sp, 1)
                .expand(B, sp, f, sp, f).reshape(B, s * s))

    def _gen_scale0(self, B, greedy, temp):
        with torch.inference_mode():
            lg = self.net.head(self.net.ln(encoder_sdpa(
                self.net, self.cls_vec.expand(B, 1, -1), 1, self.force_causal_q)))[:, 0]
        return self._sample(lg, temp, greedy).reshape(B, 1)

    # greedy sem softmax/multinomial (o `ParGen` paga softmax+multinomial sempre)
    def _sample(self, logits, temp, greedy):
        if greedy:
            return logits.argmax(-1)
        # NB: `ParGen.gen` divide os logits por `temp` E `_sample` divide de novo
        # (temperatura aplicada 2x). Aqui a temperatura e' aplicada 1x (correto).
        # Greedy e' identico bit-a-bit; so' o modo de amostragem difere.
        return super()._sample(logits, temp, greedy)

    # logits teacher-forced com embeddings fundidos + SDPA (mesma semantica do ParGen)
    @torch.no_grad()
    def teacher_logits(self, seq):
        net = self.net
        B = seq.shape[0]
        outs = [net.head(net.ln(encoder_sdpa(
            net, self.cls_vec.expand(B, 1, -1), 1, self.force_causal_q)))[:, 0:1]]
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            off = self.offs[si]
            sp = self.scales[si - 1]
            up = self._upsample(seq[:, self.offs[si - 1]:self.offs[si]], sp, s, s // sp)
            outs.append(self._step(si, seq[:, :off], up))
        return outs


# --------------------------------------------------------------------------- #
# GPU: CUDA graphs manuais por (escala, B), com passo opcionalmente compilado    #
# --------------------------------------------------------------------------- #
class GraphParGen4(ParGen4):
    """`ParGen4` com um `torch.cuda.CUDAGraph` por escala (shapes estaticos).

    `compile_=True` passa o passo por `torch.compile(mode=...)` ANTES de capturar:
    o Inductor funde LN/residual/GELU nos epilogos dos GEMMs -> menos kernels
    (o gargalo do B=1 e' *contagem de kernel*, nao FLOP). Requer GPU.
    """

    def __init__(self, net, cf, B=1, force_causal_q=False, compile_=False,
                 compile_mode="max-autotune-no-cudagraphs"):
        super().__init__(net, cf, force_causal_q=force_causal_q)
        assert self.dev.type == "cuda", "GraphParGen4 requer CUDA"
        self.B = B
        self.compile_ = compile_
        self.compile_mode = compile_mode
        self._gs = {}
        if compile_:
            try:
                torch._dynamo.config.recompile_limit = max(
                    getattr(torch._dynamo.config, "recompile_limit", 8), 64)
                torch._dynamo.config.cache_size_limit = max(
                    getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
            except Exception:
                pass
        self._lg0 = self._prep0(B)

    @torch.inference_mode()
    def _prep0(self, B):
        h = encoder_sdpa(self.net, self.cls_vec.expand(B, 1, -1), 1, self.force_causal_q)
        return self.net.head(self.net.ln(h))[:, 0].detach().clone()

    def _maybe_rebuild(self, B):
        if B != self.B:
            self.B = B
            self._gs = {}
            self._lg0 = self._prep0(B)

    def _capture(self, si):
        net = self.net
        off = self.offs[si]
        Ls = self.scales[si] ** 2
        B = self.B
        pc = torch.zeros(B, off, dtype=torch.long, device=self.dev)
        uc = torch.zeros(B, Ls, dtype=torch.long, device=self.dev)
        pl_pre, pl_q, cls_vec, force = self.pl_pre[si], self.pl_q[si], self.cls_vec, self.force_causal_q

        def step():
            return scale_step4(net, pc, uc, off, pl_pre, pl_q, cls_vec, force)

        if self.compile_:
            step = torch.compile(step, mode=self.compile_mode, dynamic=False, fullgraph=False)
        ss = torch.cuda.Stream()
        ss.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ss):
            for _ in range(3):
                with torch.inference_mode():
                    out = step()
        torch.cuda.current_stream().wait_stream(ss)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.inference_mode():
                out = step()
        self._gs[si] = (g, pc, uc, out.reshape(B, Ls, -1))
        return self._gs[si]

    def _ensure(self, si):
        if si not in self._gs:
            self._capture(si)
        return self._gs[si]

    @torch.no_grad()
    def gen(self, B=1, temp=1.0, greedy=False, seed=None):
        self._maybe_rebuild(B)
        if seed is not None:
            torch.manual_seed(seed)
        codes = [self._sample(self._lg0, temp, greedy).reshape(B, 1)]
        for si in range(1, len(self.scales)):
            s = self.scales[si]
            sp = self.scales[si - 1]
            Ls = s * s
            g, pc, uc, out = self._ensure(si)
            pc.copy_(torch.cat(codes[:si], 1))
            uc.copy_(self._upsample(codes[si - 1], sp, s, s // sp))
            g.replay()
            codes.append(self._sample(out.reshape(-1, out.shape[-1]), temp, greedy).reshape(B, Ls))
        return torch.cat(codes, 1)

    @torch.no_grad()
    def gen_timed(self, B=1, seed=None, greedy=True):
        """Como `gen`, devolvendo o tempo (ms) de cada escala (sincroniza na GPU)."""
        import time
        self._maybe_rebuild(B)
        if seed is not None:
            torch.manual_seed(seed)
        torch.cuda.synchronize()
        codes = [self._sample(self._lg0, 1.0, greedy).reshape(B, 1)]
        ts = []
        t0 = time.perf_counter(); torch.cuda.synchronize()
        for si in range(1, len(self.scales)):
            s = self.scales[si]; sp = self.scales[si - 1]; Ls = s * s
            g, pc, uc, out = self._ensure(si)
            pc.copy_(torch.cat(codes[:si], 1))
            uc.copy_(self._upsample(codes[si - 1], sp, s, s // sp))
            g.replay()
            codes.append(self._sample(out.reshape(-1, out.shape[-1]), 1.0, greedy).reshape(B, Ls))
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
        return torch.cat(codes, 1), ts


# --------------------------------------------------------------------------- #
# equivalencia greedy ParGen vs ParGen4 vs GraphParGen4                        #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify(sz=1024, device="cpu", n=4, seed=0, verbose=True):
    from infer_opt import load_image_model
    cf, vq, net = load_image_model(sz, device)
    vq.eval(); net.eval()
    pg = ParGen(net, cf)
    p4 = ParGen4(net, cf)
    ref = pg.gen(B=n, temp=1.0, greedy=True, seed=seed)
    got = p4.gen(B=n, temp=1.0, greedy=True, seed=seed)
    match = (ref == got).float().mean().item()
    lg_ref = pg.teacher_logits(ref)
    lg_new = p4.teacher_logits(ref)
    dlogit = max((a - b).abs().max().item() for a, b in zip(lg_ref, lg_new))
    out = {"code_match_pargen4": match, "max_abs_dlogit": dlogit}
    if device == "cuda":
        g4 = GraphParGen4(net, cf, B=n)
        cg = g4.gen(B=n, temp=1.0, greedy=True, seed=seed)
        out["code_match_graph4"] = (ref == cg).float().mean().item()
    if verbose:
        print("  ParGen vs ParGen4 : code match=%.6f  max|dlogit|=%.3e" % (match, dlogit), flush=True)
        if "code_match_graph4" in out:
            print("  ParGen vs Graph4  : code match=%.6f" % out["code_match_graph4"], flush=True)
    return out


if __name__ == "__main__":
    # atalho: python _opt/fast4.py [equiv] [--sz N] [--n N]
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="equiv", choices=["equiv"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    verify(a.sz, "cuda" if torch.cuda.is_available() else "cpu", a.n)