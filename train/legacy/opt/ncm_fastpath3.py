"""FASTPATH 3 (treino): empacotamento all-token exato (prefixo 1x + todas as queries juntas).

Mesma matematica de exp6_text_xattn / ncm_fastpath / ncm_fastpath2:
- prefixo (CLS + codigos reais escalas 1..32 = 1366 tokens) processado causal 1x;
- todas as queries das escalas 2..64 (5460 tokens) concatenadas no MESMO stream tokenwise
  (um LN1/qkv/xattn/MLP por camada em M=bs*6826), com SDPA por escala:
    y_pre = SDPA(q_pre, k_pre, v_pre, is_causal=True)
    y_i   = SDPA(q_i, cat(k_pre[:P_i], k_i), cat(v_pre[:P_i], v_i))   (full)
- net.ln + net.head so' nas posicoes de query (+ CLS) -> logits por escala.
Reduz launches/loop Python de 7 passes para 1 (grafo de compile ~3-5x menor) e consolida
GEMMs pequenos das escalas grossas em M grande. FLOPs exatos -4.63% vs producao (mesmo
prefix-once do fast2); ganho extra vs fast2 = consolidacao/launches.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("HF_TOKEN", "")

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "_opt"), os.path.join(ROOT, "exp"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ncm_fastpath as NF  # noqa: E402
from par_train_fast import _ln  # noqa: E402

SCALES = NF.SCALES
LSUM = NF.LSUM
K = NF.K
OFFS = NF.OFFS


def _layer_fast3(xall, layer, xa, xkv_i, pre_len, qinfo, contig, bf16):
    B, L, d = xall.shape
    nh = layer.self_attn.num_heads
    hd = d // nh
    n = _ln(layer.norm1, xall, bf16)
    qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
    q, k, v = qkv.chunk(3, -1)
    q = q.view(B, L, nh, hd).transpose(1, 2)
    k = k.view(B, L, nh, hd).transpose(1, 2)
    v = v.view(B, L, nh, hd).transpose(1, 2)
    if contig:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    # prefixo causal 1x (1366 tokens)
    qp = q[:, :, :pre_len]
    kp = k[:, :, :pre_len]
    vp = v[:, :, :pre_len]
    if contig:
        qp, kp, vp = qp.contiguous(), kp.contiguous(), vp.contiguous()
    yp = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True)
    ys = [yp]
    for (start, Q, P) in qinfo:
        qb = q[:, :, start:start + Q]
        kb = k[:, :, start:start + Q]
        vb = v[:, :, start:start + Q]
        kkb = torch.cat([k[:, :, :P], kb], dim=2)
        vvb = torch.cat([v[:, :, :P], vb], dim=2)
        if contig:
            qb = qb.contiguous()
            kkb = kkb.contiguous()
            vvb = vvb.contiguous()
        ys.append(F.scaled_dot_product_attention(qb, kkb, vvb))
    y = torch.cat(ys, dim=2)
    xall = xall + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
    ca = xa.ca
    W, b = ca.in_proj_weight, ca.in_proj_bias
    nq = xa.norm(xall)
    q2 = F.linear(nq, W[:d], (b[:d] if b is not None else None))
    q2 = q2.view(B, L, nh, hd).transpose(1, 2)
    if contig:
        q2 = q2.contiguous()
    kk2, vv2 = xkv_i
    y2 = F.scaled_dot_product_attention(q2, kk2, vv2)
    xall = xall + F.linear(y2.transpose(1, 2).reshape(B, L, d),
                           ca.out_proj.weight, ca.out_proj.bias)
    h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, xall, bf16))))
    return xall + h


def _encode_fast3(net, tc, xall, pre_len, qinfo, xkv, bf16_res=False, contig=False,
                  grad_ckpt=False):
    if bf16_res and xall.dtype != torch.bfloat16:
        xall = xall.to(torch.bfloat16)
    bf16 = xall.dtype in (torch.bfloat16, torch.float16)
    layers = net.blocks.layers
    use_ckpt = grad_ckpt and torch.is_grad_enabled()
    if use_ckpt:
        from torch.utils.checkpoint import checkpoint
    for i, layer in enumerate(layers):
        if use_ckpt:
            xall = checkpoint(_layer_fast3, xall, layer, tc.xa[i], xkv[i],
                              pre_len, qinfo, contig, bf16, use_reentrant=False)
        else:
            xall = _layer_fast3(xall, layer, tc.xa[i], xkv[i], pre_len, qinfo, contig, bf16)
    return xall


def logits_fast3(net, tc, x, tok, bf16_res=False, contig=False, grad_ckpt=False):
    nh = net.blocks.layers[0].self_attn.num_heads
    xkv = NF._xattn_kv(tc, tok, nh, dtype=torch.bfloat16 if bf16_res else None)
    B = x.shape[0]
    pl = net.lev(net.lev_table) + net.pos(net.pos_ids[1:])
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    # prefixo: CLS + codigos reais anteriores a escala 64 (escalas 1..32 = 1365)
    pre_codes = x[:, :OFFS[6]]
    pre = torch.cat([cls, net.tok(pre_codes) + pl[:OFFS[6]][None]], dim=1)
    pre_len = pre.shape[1]  # 1366
    qlist, qinfo = [], []
    pos = pre_len
    for si in range(1, len(SCALES)):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        up = NF._up_int(x[:, prev_off:off], prev, SCALES[si])
        q = net.tok(up) + pl[off:off + Ls][None]
        qlist.append(q)
        qinfo.append((pos, Ls, 1 + off))  # P_i = 1 + OFFS[si]
        pos += Ls
    xall = torch.cat([pre] + qlist, dim=1)
    h = _encode_fast3(net, tc, xall, pre_len, qinfo, xkv, bf16_res=bf16_res, contig=contig,
                      grad_ckpt=grad_ckpt)
    outs = [net.head(net.ln(h[:, 0:1]))]
    for (start, Q, P) in qinfo:
        outs.append(net.head(net.ln(h[:, start:start + Q])))
    return outs


def loss_fn_fast3(net, tc, x, tok, scale_weight="token", ce_chunk=0,
                  bf16_res=False, contig=False, grad_ckpt=False):
    outs = logits_fast3(net, tc, x, tok, bf16_res=bf16_res, contig=contig, grad_ckpt=grad_ckpt)
    B = x.shape[0]
    per = []
    o = 0
    for lg, s in zip(outs, SCALES):
        n = s * s
        per.append((NF._ce(lg, x[:, o:o + n].reshape(-1), ce_chunk), n))
        o += n
    if scale_weight == "token":
        return sum(ce for ce, _ in per) / (B * LSUM)
    total = 0.0
    wsum = 0.0
    for ce, n in per:
        mean_ce = ce / (B * n)
        w = 1.0 if scale_weight == "equal" else (n ** 0.5)
        total = total + w * mean_ce
        wsum += w
    return total / wsum
