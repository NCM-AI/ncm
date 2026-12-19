"""Otimizacao de INFERENCIA do modelo de imagem/video (VQ-VAE + transformer coarse->fine).

Custo do `sample()` original (train/image_hires.py, train/image_color.py): a cada
token ele re-roda o transformer sobre o PREFIXO INTEIRO -> O(L^3) total, em fp32,
sem `inference_mode`, sem `compile`. Para 1024px (LSUM=1365) isso e' proibitivo.

Este arquivo entrega uma decodificacao AUTOREGRESSIVA CAUSAL com **KV cache**, que
roda cada token em O(L) (atencao) em vez de O(L^2), reduzindo o total de O(L^3) para
O(L^2). Reusa os pesos treinados sem nenhuma re-treinagem (carrega o mesmo state_dict).

Compara, no MESMO hardware:
  * baseline   -- `sample()` original (recomputa o prefixo; nn.TransformerEncoder)
  * cached     -- KV cache + SDPA + inference_mode + matmul 'high'
  * cached-bf16-- idem + autocast bf16 (se ganhar)
  * batch      -- N imagens em paralelo (amortiza o custo por-token do Python/CPU)

Uso:
    python _opt/infer_opt.py image --sz 256 --batch 1
    python _opt/infer_opt.py image --sz 1024 --batch 1 --runs 1
    python _opt/infer_opt.py verify --sz 256          # equivalencia numerica
    python _opt/infer_opt.py video                     # masked diffusion

Os pesos vem do HF (`migueldbsfnz/ncm-vision`, repo_type=dataset) via
`huggingface_hub`; token opcional (repo publico) em `HF_TOKEN`.
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.environ.get("NCM_REPO", "migueldbsfnz/ncm-vision")
CH = 3
K_HIRES = 256
D_CODE = 64
D_MODEL = int(os.environ.get("NCM_D", "384"))
NL = int(os.environ.get("NCM_NL", "6"))
NH = int(os.environ.get("NCM_NH", "6"))


# --------------------------------------------------------------------------- #
# config derivada do SZ (identica a train/image_hires.py)                     #
# --------------------------------------------------------------------------- #
def cfg_for(sz):
    down = int(os.environ.get("HIRES_DOWN", 0)) or (32 if sz >= 1024 else 16)
    g = sz // down
    nd = int(round(math.log2(down)))
    scales = [1 << i for i in range(0, int(round(math.log2(g))) + 1)]
    lsum = sum(s * s for s in scales)
    return {"sz": sz, "down": down, "g": g, "nd": nd, "scales": scales, "lsum": lsum}


def resolve_weight(name, local_dir=None):
    """Baixa (ou acha em cache) um arquivo de peso do HF. Nome local opcional."""
    local_dir = local_dir or os.environ.get("NCM_LOCAL_DIR")
    if local_dir:
        p = os.path.join(local_dir, name)
        if os.path.exists(p):
            return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name, repo_type="dataset",
                           token=os.environ.get("HF_TOKEN") or None)


# --------------------------------------------------------------------------- #
# Modelos (replicados EXATAMENTE de train/image_hires.py; so' o state_dict      #
# importa, portanto os pesos treinados carregam sem alteracao)                 #
# --------------------------------------------------------------------------- #
def conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.GroupNorm(8, o), nn.GELU())


class VQ(nn.Module):
    def __init__(self, cf):
        super().__init__()
        self.cf = cf
        nd, d, k, g = cf["nd"], D_CODE, K_HIRES, cf["g"]
        enc = [nn.Conv2d(CH, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.GELU()]
        c = 64
        for i in range(nd - 1):
            enc += [nn.Conv2d(c, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU()]
            c = 128
        enc += [nn.Conv2d(c, d, 1)]
        self.enc = nn.Sequential(*enc)
        dec = [conv(d, 128), conv(128, 128)]
        for i in range(nd):
            dec += [nn.Upsample(scale_factor=2), conv(128, 128)]
        dec += [nn.Conv2d(128, CH, 3, 1, 1)]
        self.dec = nn.Sequential(*dec)
        self.codebook = nn.Embedding(k, d)
        self.register_buffer("ema_n", torch.zeros(k))
        self.register_buffer("ema_w", self.codebook.weight.data.clone())

    def encode(self, x):
        z = self.enc(x).permute(0, 2, 3, 1).reshape(-1, D_CODE)
        idx = (F.normalize(z, dim=-1) @ F.normalize(self.codebook.weight, dim=-1).t()).argmax(1)
        return idx, z

    def to_map(self, flat):
        g = self.cf["g"]
        return flat.reshape(-1, g, g, D_CODE).permute(0, 3, 1, 2)

    def decode(self, idx):
        return self.dec(self.to_map(self.codebook(idx)))


class TX(nn.Module):
    """Transformer causal coarse->fine. `forward` = o original (sem cache)."""

    def __init__(self, k, scales, lsum, d=D_MODEL, nl=NL, nh=NH):
        super().__init__()
        self.K = k
        self.lsum = lsum
        self.tok = nn.Embedding(k + 1, d)
        self.lev = nn.Embedding(len(scales), d)
        self.pos = nn.Embedding(lsum + 1, d)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, nl)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, k)
        lev = torch.cat([torch.full((s * s,), j) for j, s in enumerate(scales)]).long()
        self.register_buffer("lev_table", lev, persistent=False)
        self.register_buffer("pos_ids", torch.arange(lsum + 1), persistent=False)

    def forward(self, codes):
        # codes: (B, L) -> logits (B, L+1, K); posicao i prediz o codigo i.
        B, L = codes.shape
        ce = self.tok(codes) + self.lev(self.lev_table[:L])[None] + self.pos(self.pos_ids[1:L + 1])[None]
        cl = (self.tok.weight[self.K] + self.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
        x = torch.cat([cl, ce], 1)
        mask = torch.triu(torch.full((L + 1, L + 1), float("-inf"), device=codes.device), diagonal=1)
        return self.head(self.ln(self.blocks(x, mask=mask)))


def load_image_model(sz, device="cpu", dtype=torch.float32, local_dir=None):
    cf = cfg_for(sz)
    vq = VQ(cf)
    net = TX(K_HIRES, cf["scales"], cf["lsum"])
    pv = resolve_weight("hiresvq_%d.pt" % sz, local_dir)
    pt = resolve_weight("hirestx_%d.pt" % sz, local_dir)
    vq.load_state_dict(torch.load(pv, map_location="cpu", weights_only=False)["vq"])
    net.load_state_dict(torch.load(pt, map_location="cpu", weights_only=False)["tx"])
    vq.eval().to(device)
    net.eval().to(device)
    if dtype != torch.float32:
        vq.to(dtype)
        net.to(dtype)
    return cf, vq, net


# --------------------------------------------------------------------------- #
# BASELINE: sample() original (reconstroi o prefixo inteiro a cada token)      #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_baseline(net, B=1, lsum=None, temp=1.0, greedy=False, seed=None, device="cpu"):
    lsum = lsum or net.lsum
    if seed is not None:
        torch.manual_seed(seed)
    out = torch.zeros(B, lsum, dtype=torch.long, device=device)
    for j in range(lsum):
        lg = net(out[:, :j])[:, -1] / temp
        if greedy:
            out[:, j] = lg.argmax(-1)
        else:
            out[:, j] = torch.multinomial(torch.softmax(lg, -1), 1).squeeze(1)
    return out


# --------------------------------------------------------------------------- #
# OTIMIZADO: decoder causal com KV cache (o coracao da otimizacao)             #
# --------------------------------------------------------------------------- #
class CachedDecoder:
    """Decoder causal com KV cache, reusando os pesos de um `TX` ja' carregado.

    Reimplementa o bloco `nn.TransformerEncoderLayer(norm_first=True)` com
    `F.scaled_dot_product_attention`, mantendo K/V pre-alocados por camada. Cada
    novo token custa O(L) (atencao sobre o cache) em vez de O(L^2).

    `forward(x, start)` processa T tokens novos nas posicoes globais
    `start..start+T-1`, atende ao cache (posicoes anteriores) + causal dentro do bloco.
    """

    def __init__(self, net, max_len, static_attn=False):
        self.net = net
        self.layers = list(net.blocks.layers)
        d = net.tok.embedding_dim
        self.d = d
        self.nh = self.layers[0].self_attn.num_heads
        self.hd = d // self.nh
        self.max_len = max_len
        self.static_attn = static_attn
        self.device = net.tok.weight.device
        self.dtype = net.tok.weight.dtype
        if static_attn:
            # atencao sempre sobre `max_len` chaves (shapes 100% estaticos -> torch.compile)
            self._pos = torch.arange(max_len, device=self.device)
        self.B = 1
        self._alloc(1)

    def _alloc(self, B):
        self.B = B
        dev, dt = self.device, self.dtype
        self.ck = [torch.empty(B, self.nh, self.max_len, self.hd, device=dev, dtype=dt)
                   for _ in self.layers]
        self.cv = [torch.empty_like(self.ck[0]) for _ in self.layers]
        self.cur = 0

    def reset(self, B=None):
        if B is not None and B != self.B:
            self._alloc(B)
        self.cur = 0

    def _qkv(self, attn, x):
        qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        B, T, _ = x.shape
        nh, hd = self.nh, self.hd
        return (q.view(B, T, nh, hd).transpose(1, 2),
                k.view(B, T, nh, hd).transpose(1, 2),
                v.view(B, T, nh, hd).transpose(1, 2))

    def forward(self, x, start):
        B, T, _ = x.shape
        self.cur = start + T
        keylen = self.cur
        for li, layer in enumerate(self.layers):
            n = layer.norm1(x)
            q, k, v = self._qkv(layer.self_attn, n)
            self.ck[li][:, :, start:start + T] = k
            self.cv[li][:, :, start:start + T] = v
            if self.static_attn:
                # shapes 100% estaticos (sempre max_len chaves) -> torch.compile/CUDA graph.
                # Bloqueia chaves futuras: posicao-chave <= start + query_idx.
                ml = self.max_len
                kk = self.ck[li][:, :, :ml]
                vv = self.cv[li][:, :, :ml]
                if T == 1:
                    m = (self._pos <= start).unsqueeze(0)            # (1, ml)
                else:
                    qi = torch.arange(T, device=self.device).unsqueeze(1)
                    m = self._pos.unsqueeze(0) <= (start + qi)        # (T, ml)
                y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=m)
            else:
                keylen = start + T
                kk = self.ck[li][:, :, :keylen]
                vv = self.cv[li][:, :, :keylen]
                if T == 1:
                    y = F.scaled_dot_product_attention(q, kk, vv)
                else:
                    # mascara causal alinhada (query i ve' chaves <= start+i)
                    m = torch.ones(T, keylen, dtype=torch.bool, device=self.device).tril(diagonal=start)
                    y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=m)
            y = y.transpose(1, 2).reshape(B, T, self.d)
            y = layer.self_attn.out_proj(y)
            x = x + y
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return x

    def step(self, x, start):
        """Um passo (cache + head). Compile este metodo para fundir kernels na GPU."""
        return self.head(self.forward(x, start))

    def cls_emb(self, B):
        return (self.net.tok.weight[self.net.K] + self.net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)

    def code_emb(self, code, j):
        # codigo j (0-based) -> posicao global j+1
        t = self.net.tok(code) + self.net.lev(self.net.lev_table[j]) + self.net.pos(self.net.pos_ids[j + 1])
        return t.unsqueeze(1)

    def head(self, x):
        return self.net.head(self.net.ln(x))[:, -1]


@torch.inference_mode()
def sample_cached(dec, B=1, temp=1.0, greedy=False, seed=None):
    """Geracao AR completa com KV cache. Retorna (B, LSUM) de codigos."""
    lsum = dec.net.lsum
    if seed is not None:
        torch.manual_seed(seed)
    dec.reset(B)
    out = torch.zeros(B, lsum, dtype=torch.long, device=dec.device)
    logits = dec.step(dec.cls_emb(B), 0)
    for j in range(lsum):
        if greedy:
            out[:, j] = logits.argmax(-1)
        else:
            out[:, j] = torch.multinomial(torch.softmax(logits / temp, -1), 1).squeeze(1)
        if j < lsum - 1:
            logits = dec.step(dec.code_emb(out[:, j], j), j + 1)
    return out


def build_cached(net, static_attn=False, compile_step=False):
    """Cria o decoder com KV cache.

    `static_attn=True` deixa as formas estaticas (atencao sempre sobre `max_len`),
    o que permite `torch.compile`/CUDA graph sem recompilar por comprimento.
    `compile_step=True` compila o passo (inductor). Em Windows/CPU pode falhar:
    o primeiro `step` cai para eager com FallbackWrapper. Valide no pod.
    """
    dec = CachedDecoder(net, max_len=net.lsum + 1, static_attn=static_attn or compile_step)
    if compile_step:
        try:
            dec.step = torch.compile(dec.step, mode="reduce-overhead", dynamic=False,
                                     fullgraph=False)
            print("[infer_opt] torch.compile(step, reduce-overhead) habilitado", flush=True)
        except Exception as e:                              # pragma: no cover
            print("[infer_opt] torch.compile indisponivel (%s); usando eager" % str(e)[:80],
                  flush=True)
    return dec


# --------------------------------------------------------------------------- #
# Equivalencia numerica: logits do cache vs. forward teacher-forced            #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify_equivalence(sz=256, device="cpu", n=64, seed=0):
    cf, vq, net = load_image_model(sz, device)
    torch.manual_seed(seed)
    codes = torch.randint(0, K_HIRES, (1, n), device=device)
    ref = net(codes)[0]                                   # (n+1, K)
    dec = build_cached(net)
    dec.reset(1)
    got = []
    got.append(dec.step(dec.cls_emb(1), 0)[0])
    for j in range(n):
        got.append(dec.step(dec.code_emb(codes[:, j], j), j + 1)[0])
    got = torch.stack(got)                                # (n+1, K)
    diff = (ref - got).abs().max().item()
    agree = (ref.argmax(-1) == got.argmax(-1)).double().mean().item()
    print("verify sz=%d n=%d: max|dlogit|=%.3e  argmax agreement=%.6f" %
          (sz, n, diff, agree), flush=True)
    return diff, agree


# --------------------------------------------------------------------------- #
# Bench                                                                        #
# --------------------------------------------------------------------------- #
def _timeit(fn, runs, device, warmup=1):
    """Tempo por execucao (media). Usa eventos CUDA quando disponivel."""
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(runs):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / 1e3 / runs
    t = time.time()
    for _ in range(runs):
        fn()
    return (time.time() - t) / runs


def _amp_ctx(device, amp):
    """autocast: bf16 por padrao (estavel); fp16 na GPU; no-op em CPU fp32."""
    if amp in (None, "none", "fp32"):
        from contextlib import nullcontext
        return nullcontext()
    if amp == "fp16" and device != "cuda":
        amp = "bf16"                       # CPU autocast so' suporta bf16
        dt = torch.bfloat16
    else:
        dt = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast("cuda" if device == "cuda" else "cpu", dtype=dt)


def bench_image(sz, batch, runs, device, temp, seed, do_baseline=True, amp="bf16",
                compile_step=False, save=False):
    torch.set_num_threads(int(os.environ.get("NC", "4")))
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    cf, vq, net = load_image_model(sz, device)
    lsum, g = cf["lsum"], cf["g"]
    print("=== image sz=%d DOWN=%d G=%d LSUM=%d batch=%d runs=%d device=%s threads=%d amp=%s compile=%s ===" %
          (sz, cf["down"], g, lsum, batch, runs, device, torch.get_num_threads(), amp, compile_step),
          flush=True)

    results = {}

    # ---- baseline ----
    if do_baseline:
        dt = _timeit(lambda: sample_baseline(net, B=batch, temp=temp, seed=seed, device=device),
                     runs, device)
        results["baseline"] = dt
        print("  baseline     : %8.3f s / %d img = %7.3f s/img  (%d tokens)" %
              (dt, batch, dt / batch, lsum), flush=True)

    # ---- cached (fp32) ----
    dec = build_cached(net)
    codes_c = None
    dt = _timeit(lambda: sample_cached(dec, B=batch, temp=temp, seed=seed), runs, device)
    codes_c = sample_cached(dec, B=batch, temp=temp, seed=seed)
    results["cached_fp32"] = dt
    print("  cached fp32  : %8.3f s / %d img = %7.3f s/img" % (dt, batch, dt / batch), flush=True)

    # VQ decode (uma vez)
    with torch.inference_mode():
        dtv = _timeit(lambda: vq.decode(codes_c[:, -g * g:].reshape(-1, g, g)).clamp(0, 1),
                      1, device)
        img = vq.decode(codes_c[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)
    results["vq_decode"] = dtv
    print("  vq decode    : %8.3f s / %d img = %7.4f s/img" % (dtv, batch, dtv / batch), flush=True)
    print("  sharpen (std): %.4f" % img.reshape(batch, -1).std(1).mean().item(), flush=True)

    # ---- cached + AMP ----
    if amp not in (None, "none", "fp32"):
        try:
            dec16 = build_cached(net)
            def sample_amp():
                with _amp_ctx(device, amp):
                    return sample_cached(dec16, B=batch, temp=temp, seed=seed)
            dt = _timeit(sample_amp, runs, device)
            results["cached_" + amp] = dt
            print("  cached %-4s  : %8.3f s / %d img = %7.3f s/img" % (amp, dt, batch, dt / batch), flush=True)
        except Exception as e:
            print("  cached %-4s  : falhou (%s)" % (amp, str(e)[:80]), flush=True)

    # ---- cached + torch.compile ----
    if compile_step:
        try:
            decc = build_cached(net, compile_step=True)
            dt = _timeit(lambda: sample_cached(decc, B=batch, temp=temp, seed=seed), runs, device)
            results["cached_compile"] = dt
            print("  cached+comp  : %8.3f s / %d img = %7.3f s/img" % (dt, batch, dt / batch), flush=True)
        except Exception as e:
            print("  cached+comp  : falhou (%s)" % str(e)[:100], flush=True)

    # ---- batch throughput reference (cached) ----
    if batch == 1:
        Bb = 8
        dec8 = build_cached(net)
        dt = _timeit(lambda: sample_cached(dec8, B=Bb, temp=temp, seed=seed), runs, device)
        results["cached_b8"] = dt
        print("  cached B=%d   : %8.3f s -> %6.3f s/img (throughput)" % (Bb, dt, dt / Bb), flush=True)

    # ---- speedups ----
    if do_baseline and results.get("baseline"):
        base = results["baseline"]
        print("--- speedup vs baseline (mesmo batch) ---", flush=True)
        for k in ("cached_fp32", "cached_" + amp, "cached_compile", "cached_b8"):
            if k in results:
                print("  %-14s %.2fx" % (k, base / results[k]), flush=True)

    if save and codes_c is not None:
        arr = (img[0].permute(1, 2, 0).detach().float().cpu().numpy() * 255).astype("uint8")
        try:
            from PIL import Image
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_%d.png" % sz)
            Image.fromarray(arr).save(out)
            print("  salvo %s" % out, flush=True)
        except Exception as e:
            print("  png err %s" % str(e)[:60], flush=True)
    return results


# --------------------------------------------------------------------------- #
# VIDEO: masked diffusion (sample_mdlm) -- forward bidirecional com SDPA        #
# --------------------------------------------------------------------------- #
# A arquitetura do video_mdlm.py (D=320, NH=8, NL=5, K=512, T=16, G=8, L=1024).
D_V, NH_V, NL_V, K_V, T_V, G_V = 320, 8, 5, 512, 16, 8
L_V = T_V * G_V * G_V


class MDLM(nn.Module):
    """Igual a train/video_mdlm.py; `forward` usa SDPA em vez de MHA."""

    def __init__(self, fast_attn=True):
        super().__init__()
        self.fast_attn = fast_attn
        D = D_V
        self.tok = nn.Embedding(K_V + 1, D)
        self.lev = nn.Embedding(T_V, D)
        self.pos = nn.Embedding(L_V + 1, D)
        self.cls = nn.Embedding(10, D)
        self.temb = nn.Sequential(nn.Linear(1, D), nn.GELU(), nn.Linear(D, D))
        layer = nn.TransformerEncoderLayer(D, NH_V, 4 * D, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, NL_V)
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, K_V)
        self.register_buffer("LEV", torch.arange(T_V).repeat_interleave(G_V * G_V), persistent=False)
        self.register_buffer("POSV", torch.arange(L_V + 1), persistent=False)

    def forward(self, codes, cls, t):
        B = codes.shape[0]
        if not self.fast_attn:
            ce = (self.tok(codes) + self.lev(self.LEV)[None] + self.pos(self.POSV[1:])[None]
                  + self.temb(t.view(-1, 1)).unsqueeze(1))
            cl = (self.tok.weight[K_V] + self.pos.weight[0] + self.cls(cls)).unsqueeze(1)
            x = torch.cat([cl, ce], 1)
            x = self.blocks(x)
            return self.head(self.ln(x[:, 1:]))
        return self._forward_sdpa(codes, cls, t)

    def _forward_sdpa(self, codes, cls, t):
        B = codes.shape[0]
        D = D_V
        te = self.temb(t.view(-1, 1)).unsqueeze(1)
        x = self.tok(codes) + self.lev(self.LEV)[None] + self.pos(self.POSV[1:])[None] + te
        cl = (self.tok.weight[K_V] + self.pos.weight[0] + self.cls(cls)).unsqueeze(1)
        x = torch.cat([cl, x], 1)                              # (B, L+1, D)
        nh, hd = NH_V, D // NH_V
        for layer in self.blocks.layers:
            n = layer.norm1(x)
            qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            T = x.shape[1]
            q = q.view(B, T, nh, hd).transpose(1, 2)
            k = k.view(B, T, nh, hd).transpose(1, 2)
            v = v.view(B, T, nh, hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v)        # bidirecional, sem mascara
            y = y.transpose(1, 2).reshape(B, T, D)
            x = x + layer.self_attn.out_proj(y)
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return self.head(self.ln(x[:, 1:]))


@torch.no_grad()
def sample_mdlm(net, cls, Kp, temp=1.0):
    """MaskGIT original (train/video_mdlm.py), passo a passo."""
    B = cls.shape[0]
    codes = torch.full((B, L_V), K_V, dtype=torch.long, device=cls.device)
    known = torch.zeros(B, L_V, dtype=torch.bool, device=cls.device)
    for r in range(Kp):
        t = torch.full((B,), 1.0 - r / Kp, device=cls.device)
        lg = net(codes, cls, t)
        probs = torch.softmax(lg / temp, -1)
        conf, pred = probs.max(-1)
        conf = conf.masked_fill(known, -1.0)
        n = int(round(L_V * (1 - math.cos(math.pi / 2 * (r + 1) / Kp))))
        need = max(1, n - int(known.sum(1)[0].item()))
        idx = conf.topk(min(need, L_V), dim=1).indices
        codes.scatter_(1, idx, pred.gather(1, idx))
        known.scatter_(1, idx, True)
    return codes


@torch.inference_mode()
def sample_mdlm_fast(net, cls, Kp, temp=1.0):
    """MaskGIT acelerado: inference_mode + SDPA + (opcional) autocast bf16."""
    B = cls.shape[0]
    dev = cls.device
    codes = torch.full((B, L_V), K_V, dtype=torch.long, device=dev)
    known = torch.zeros(B, L_V, dtype=torch.bool, device=dev)
    L = L_V
    for r in range(Kp):
        t = torch.full((B,), 1.0 - r / Kp, device=dev)
        lg = net(codes, cls, t)
        conf, pred = torch.softmax(lg / temp, -1).max(-1)
        conf = conf.masked_fill(known, -1.0)
        n = int(round(L * (1 - math.cos(math.pi / 2 * (r + 1) / Kp))))
        need = max(1, n - int(known.sum(1)[0].item()))
        idx = conf.topk(min(need, L), dim=1).indices
        codes.scatter_(1, idx, pred.gather(1, idx))
        known.scatter_(1, idx, True)
    return codes


def bench_video(batch, runs, Kp, temp, seed, device="cpu", use_bf16=True):
    torch.set_num_threads(int(os.environ.get("NC", "4")))
    torch.manual_seed(seed)
    net_slow = MDLM(fast_attn=False).eval().to(device)
    net_fast = MDLM(fast_attn=True).eval().to(device)
    net_fast.load_state_dict(net_slow.state_dict())
    # tenta pesos reais
    try:
        pv = resolve_weight("video_mdlm.pt")
        sd = torch.load(pv, map_location="cpu", weights_only=False)
        net_slow.load_state_dict(sd["model"])
        net_fast.load_state_dict(sd["model"])
        print("video_mdlm.pt carregado (step %s)" % sd.get("step"), flush=True)
    except Exception as e:
        print("aviso: pesos de video indisponiveis (%s) -> inicializacao aleatoria" % str(e)[:60], flush=True)
    cls = torch.arange(10, device=device)[:min(batch, 10)].clone()
    if cls.numel() < batch:
        cls = torch.randint(0, 10, (batch,), device=device)
    print("=== video MDLM L=%d K=%d Kp=%d batch=%d device=%s ===" % (L_V, K_V, Kp, batch, device), flush=True)

    dt0 = _timeit(lambda: sample_mdlm(net_slow, cls, Kp, temp), runs, device)
    c0 = sample_mdlm(net_slow, cls, Kp, temp)
    print("  mdlm baseline: %8.3f s / %d vid = %7.3f s/vid" % (dt0, batch, dt0 / batch), flush=True)

    dt1 = _timeit(lambda: sample_mdlm_fast(net_fast, cls, Kp, temp), runs, device)
    c1 = sample_mdlm_fast(net_fast, cls, Kp, temp)
    print("  mdlm fast    : %8.3f s / %d vid = %7.3f s/vid  (%.2fx)" %
          (dt1, batch, dt1 / batch, dt0 / dt1), flush=True)
    print("  same-seed code match=%.3f" % (c1 == c0).float().mean().item(), flush=True)

    if use_bf16:
        try:
            def run16():
                with _amp_ctx(device, "bf16"):
                    return sample_mdlm_fast(net_fast, cls, Kp, temp)
            dt2 = _timeit(run16, runs, device)
            print("  mdlm fast bf16: %8.3f s -> %6.3f s/vid  (%.2fx vs baseline)" %
                  (dt2, dt2 / batch, dt0 / dt2), flush=True)
        except Exception as e:
            print("  mdlm bf16 falhou (%s)" % str(e)[:80], flush=True)
    return dt0, dt1


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("image")
    pi.add_argument("--sz", type=int, default=256, choices=[128, 256, 1024])
    pi.add_argument("--batch", type=int, default=1)
    pi.add_argument("--runs", type=int, default=1)
    pi.add_argument("--temp", type=float, default=1.0)
    pi.add_argument("--seed", type=int, default=0)
    pi.add_argument("--no-baseline", action="store_true")
    pi.add_argument("--amp", default="auto", choices=["auto", "none", "fp32", "bf16", "fp16"],
                    help="autocast na geracao com cache (auto=cuda:bf16, cpu:none)")
    pi.add_argument("--compile", action="store_true",
                    help="torch.compile(step) com formas estaticas (valide no pod)")
    pi.add_argument("--save", action="store_true")

    pv_ = sub.add_parser("verify")
    pv_.add_argument("--sz", type=int, default=256)
    pv_.add_argument("--n", type=int, default=64)

    pd = sub.add_parser("video")
    pd.add_argument("--batch", type=int, default=10)
    pd.add_argument("--runs", type=int, default=1)
    pd.add_argument("--kp", type=int, default=32)
    pd.add_argument("--temp", type=float, default=1.0)
    pd.add_argument("--seed", type=int, default=0)
    pd.add_argument("--no-bf16", action="store_true")

    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = a.amp
    if amp == "auto":
        amp = "bf16" if device == "cuda" else "none"
    if a.cmd == "image":
        bench_image(a.sz, a.batch, a.runs, device, a.temp, a.seed,
                    do_baseline=not a.no_baseline, amp=amp, compile_step=a.compile,
                    save=a.save)
    elif a.cmd == "verify":
        verify_equivalence(a.sz, device, a.n)
    elif a.cmd == "video":
        bench_video(a.batch, a.runs, a.kp, a.temp, a.seed, device, use_bf16=not a.no_bf16)


if __name__ == "__main__":
    main()
