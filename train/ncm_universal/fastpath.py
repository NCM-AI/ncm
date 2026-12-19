"""Self-contained exact NCM fast path (fast4: prefix-once + layout/LN optimizations).

All-token packing matches exp6_text_xattn exactly:
- prefix (CLS + codes scales 1..32 = 1366 tokens) processed causal once;
- queries of scales 2..64 (5460 tokens) concatenated in one token-wise stream;
  per-scale attention uses prefix[:P_i] + own query block;
- scale64 is packed right after prefix so its attention K/V is a contiguous slice
  (descending layout) and no large torch.cat copy is needed;
- xa.norm uses native bf16 LayerNorm `_ln` (same as LN1/LN2) instead of autocast fp32;
- optional partial gradient checkpointing: grad_ckpt = bool or int K (checkpoint first K
  layers; 1/True = all, 0/False = none, K>=2 = first K layers).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = 256
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s


def _ln(norm, x, bf16):
    if not bf16 or x.dtype not in (torch.bfloat16, torch.float16):
        return norm(x)
    w = norm.weight
    b = norm.bias
    w = w.to(x.dtype) if w is not None else None
    b = b.to(x.dtype) if b is not None else None
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x, norm.normalized_shape, w, b, norm.eps)


def _ce(logits, tgt, chunk=0):
    if not chunk or tgt.numel() <= chunk:
        return F.cross_entropy(logits.reshape(-1, K), tgt, reduction="sum")
    lg = logits.reshape(-1, K)
    total = lg.new_zeros(())
    for a in range(0, tgt.numel(), chunk):
        b = min(a + chunk, tgt.numel())
        total = total + F.cross_entropy(lg[a:b], tgt[a:b], reduction="sum")
    return total


def _up_int(codes_prev, sp, s):
    B = codes_prev.shape[0]
    f = s // sp
    m = codes_prev.reshape(B, sp, sp)
    m = torch.repeat_interleave(m, f, dim=1)
    m = torch.repeat_interleave(m, f, dim=2)
    return m.reshape(B, s * s)


def _xattn_kv(tc, tok, nh, dtype=None):
    kv = tc.kv(tok)
    if dtype is not None:
        kv = kv.to(dtype)
    B, nt, d = kv.shape
    hd = d // nh
    out = []
    for xa in tc.xa:
        ca = xa.ca
        W = ca.in_proj_weight
        b = ca.in_proj_bias
        wkv = W[d:]
        bkv = b[d:] if b is not None else None
        kkv = F.linear(kv, wkv, bkv)
        kk, vv = kkv.chunk(2, -1)
        kk = kk.view(B, nt, nh, hd).transpose(1, 2)
        vv = vv.view(B, nt, nh, hd).transpose(1, 2)
        out.append((kk, vv))
    return out


def _sdpa_dispatch_call(q, k, v, is_causal=False, sdpa_dispatch="default"):
    if sdpa_dispatch == "cudnn_large" and (not is_causal) and q.shape[-2] >= 512:
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        except Exception:
            try:
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
            except Exception:
                pass
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


def _layer_fast(xall, layer, xa, xkv_i, pre_len, qinfo, contig, bf16, xa_bf16_ln=True,
                sdpa_dispatch="default", xattn_impl="sdpa"):
    B, L, d = xall.shape
    nh = layer.self_attn.num_heads
    hd = d // nh
    n = _ln(layer.norm1, xall, bf16)
    qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
    q, k, v = qkv.split([d, d, d], dim=-1)
    q = q.view(B, L, nh, hd).transpose(1, 2)
    k = k.view(B, L, nh, hd).transpose(1, 2)
    v = v.view(B, L, nh, hd).transpose(1, 2)
    # Split/cat autograd graph: avoids many full-size slice_backward zero+scatter ops.
    q_sizes = [pre_len] + [Q for (_start, Q, _P, _si) in qinfo]
    q_parts = torch.split(q, q_sizes, dim=2)
    q_pre = q_parts[0]
    q_blocks = q_parts[1:]
    first = qinfo[0] if qinfo else None
    contiguous_first = bool(first is not None and first[0] == pre_len and first[2] == pre_len)
    k_for = v_for = None
    if contiguous_first:
        rest_sizes = [Q for (_s, Q, _P, _si) in qinfo[1:]]
        k_hi, *k_rest = torch.split(k, [pre_len + first[1]] + rest_sizes, dim=2)
        v_hi, *v_rest = torch.split(v, [pre_len + first[1]] + rest_sizes, dim=2)
        k_pre = k_hi[:, :, :pre_len]
        v_pre = v_hi[:, :, :pre_len]
        k_for = [k_hi] + k_rest
        v_for = [v_hi] + v_rest
    else:
        k_pre = k[:, :, :pre_len]
        v_pre = v[:, :, :pre_len]
    qp, kp, vp = q_pre, k_pre, v_pre
    if contig:
        qp, kp, vp = qp.contiguous(), kp.contiguous(), vp.contiguous()
    yp = _sdpa_dispatch_call(qp, kp, vp, True, sdpa_dispatch)
    ys = [yp]
    for j, (start, Q, P, si) in enumerate(qinfo):
        qb = q_blocks[j]
        if start == P:
            kkb = k_for[j] if k_for is not None else k[:, :, :P + Q]
            vvb = v_for[j] if v_for is not None else v[:, :, :P + Q]
            if contig:
                qb, kkb, vvb = qb.contiguous(), kkb.contiguous(), vvb.contiguous()
        else:
            kpre_i = k_pre[:, :, :P]
            vpre_i = v_pre[:, :, :P]
            kb = k_for[j] if k_for is not None else k[:, :, start:start + Q]
            vb = v_for[j] if v_for is not None else v[:, :, start:start + Q]
            kkb = torch.cat([kpre_i, kb], dim=2)
            vvb = torch.cat([vpre_i, vb], dim=2)
            if contig:
                qb = qb.contiguous()
        ys.append(_sdpa_dispatch_call(qb, kkb, vvb, False, sdpa_dispatch))
    y = torch.cat(ys, dim=2)
    xall = xall + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
    ca = xa.ca
    W, b = ca.in_proj_weight, ca.in_proj_bias
    nq = _ln(xa.norm, xall, bf16) if xa_bf16_ln else xa.norm(xall)
    q2 = F.linear(nq, W[:d], (b[:d] if b is not None else None))
    q2 = q2.view(B, L, nh, hd).transpose(1, 2)
    if contig:
        q2 = q2.contiguous()
    kk2, vv2 = xkv_i
    if xattn_impl == "manual":
        sc = torch.matmul(q2, kk2.transpose(-2, -1)) * (hd ** -0.5)
        pr = torch.softmax(sc, dim=-1, dtype=torch.float32).to(q2.dtype)
        y2 = torch.matmul(pr, vv2)
    elif xattn_impl == "eff":
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                y2 = F.scaled_dot_product_attention(q2, kk2, vv2, is_causal=False)
        except Exception:
            y2 = _sdpa_dispatch_call(q2, kk2, vv2, False, sdpa_dispatch)
    else:
        y2 = _sdpa_dispatch_call(q2, kk2, vv2, False, sdpa_dispatch)
    xall = xall + F.linear(y2.transpose(1, 2).reshape(B, L, d),
                           ca.out_proj.weight, ca.out_proj.bias)
    h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, xall, bf16))))
    return xall + h


def _encode_fast(net, tc, xall, pre_len, qinfo, xkv, bf16_res=False, contig=False,
                 grad_ckpt=0, xa_bf16_ln=True, sdpa_dispatch="default", xattn_impl="sdpa"):
    if bf16_res and xall.dtype != torch.bfloat16:
        xall = xall.to(torch.bfloat16)
    bf16 = xall.dtype in (torch.bfloat16, torch.float16)
    layers = net.blocks.layers
    if grad_ckpt is True:
        n_ck = len(layers)
    elif isinstance(grad_ckpt, int):
        n_ck = len(layers) if grad_ckpt == 1 else (0 if grad_ckpt <= 0 else min(grad_ckpt, len(layers)))
    else:
        n_ck = len(layers) if grad_ckpt else 0
    use_ckpt = n_ck > 0 and torch.is_grad_enabled()
    if use_ckpt:
        from torch.utils.checkpoint import checkpoint
    for i, layer in enumerate(layers):
        if use_ckpt and i < n_ck:
            xall = checkpoint(_layer_fast, xall, layer, tc.xa[i], xkv[i],
                              pre_len, qinfo, contig, bf16, xa_bf16_ln, sdpa_dispatch,
                              xattn_impl, use_reentrant=False)
        else:
            xall = _layer_fast(xall, layer, tc.xa[i], xkv[i], pre_len, qinfo,
                               contig, bf16, xa_bf16_ln, sdpa_dispatch, xattn_impl)
    return xall


def _forward_h(net, tc, x, tok, bf16_res=False, contig=False, grad_ckpt=0,
               xa_bf16_ln=True, sdpa_dispatch="default", xattn_impl="sdpa"):
    nh = net.blocks.layers[0].self_attn.num_heads
    xkv = _xattn_kv(tc, tok, nh, dtype=torch.bfloat16 if bf16_res else None)
    B = x.shape[0]
    pl = net.lev(net.lev_table) + net.pos(net.pos_ids[1:])
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    pre_codes = x[:, :OFFS[6]]
    pre = torch.cat([cls, net.tok(pre_codes) + pl[:OFFS[6]][None]], dim=1)
    pre_len = pre.shape[1]
    qlist, qinfo = [], []
    pos = pre_len
    for si in range(len(SCALES) - 1, 0, -1):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        up = _up_int(x[:, prev_off:off], prev, SCALES[si])
        q = net.tok(up) + pl[off:off + Ls][None]
        qlist.append(q)
        qinfo.append((pos, Ls, 1 + off, si))
        pos += Ls
    xall = torch.cat([pre] + qlist, dim=1)
    h = _encode_fast(net, tc, xall, pre_len, qinfo, xkv, bf16_res=bf16_res, contig=contig,
                     grad_ckpt=grad_ckpt, xa_bf16_ln=xa_bf16_ln, sdpa_dispatch=sdpa_dispatch,
                     xattn_impl=xattn_impl)
    return h, pre_len, qinfo


def logits_fast(net, tc, x, tok, bf16_res=False, contig=False, grad_ckpt=0,
                xa_bf16_ln=True, sdpa_dispatch="default", xattn_impl="sdpa"):
    h, pre_len, qinfo = _forward_h(net, tc, x, tok, bf16_res=bf16_res, contig=contig,
                                   grad_ckpt=grad_ckpt, xa_bf16_ln=xa_bf16_ln,
                                   sdpa_dispatch=sdpa_dispatch, xattn_impl=xattn_impl)
    outs = [None] * len(SCALES)
    outs[0] = net.head(net.ln(h[:, 0:1]))
    for (start, Q, P, si) in qinfo:
        outs[si] = net.head(net.ln(h[:, start:start + Q]))
    return outs


def _target_perm(x):
    return torch.cat([
        x[:, 0:1],
        x[:, 1365:5461],
        x[:, 341:1365],
        x[:, 85:341],
        x[:, 21:85],
        x[:, 5:21],
        x[:, 1:5],
    ], dim=1)


def _loss_coef(scale_weight, device, dtype=torch.float32):
    ns = [s * s for s in SCALES]
    if scale_weight == "token":
        return torch.full((LSUM,), 1.0 / LSUM, device=device, dtype=dtype)
    ws = [1.0 if scale_weight == "equal" else (n ** 0.5) for n in ns]
    W = sum(ws)
    order = [0, 6, 5, 4, 3, 2, 1]
    coefs = [torch.full((ns[si],), ws[si] / (W * ns[si]), device=device, dtype=dtype)
             for si in order]
    return torch.cat(coefs)


def loss_fn_fast(net, tc, x, tok, scale_weight="equal", ce_chunk=0,
                 bf16_res=True, contig=False, grad_ckpt=0, xa_bf16_ln=True,
                 sdpa_dispatch="default", xattn_impl="sdpa", merge_head=True):
    if merge_head:
        h, pre_len, _qinfo = _forward_h(net, tc, x, tok, bf16_res=bf16_res, contig=contig,
                                        grad_ckpt=grad_ckpt, xa_bf16_ln=xa_bf16_ln,
                                        sdpa_dispatch=sdpa_dispatch, xattn_impl=xattn_impl)
        B = x.shape[0]
        hout = torch.cat([h[:, 0:1], h[:, pre_len:]], dim=1)
        lg = net.head(net.ln(hout))
        tgt = _target_perm(x)
        ce = F.cross_entropy(lg.reshape(-1, K), tgt.reshape(-1), reduction="none").view(B, LSUM)
        coef = _loss_coef(scale_weight, ce.device, torch.float32)[None, :]
        return (ce.float() * coef).sum(dim=1).mean()
    outs = logits_fast(net, tc, x, tok, bf16_res=bf16_res, contig=contig,
                       grad_ckpt=grad_ckpt, xa_bf16_ln=xa_bf16_ln,
                       sdpa_dispatch=sdpa_dispatch, xattn_impl=xattn_impl)
    B = x.shape[0]
    per = []
    o = 0
    for lg, s in zip(outs, SCALES):
        n = s * s
        per.append((_ce(lg, x[:, o:o + n].reshape(-1), ce_chunk), n))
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


def flops_legacy(d, nl, tc_nl, nh):
    """Original production 7-pass analytical FLOPs/sample (used in historical logs)."""
    toks, pairs = 0, 0
    P = 1
    for si, s in enumerate(SCALES):
        Q = s * s
        L = 1 if si == 0 else P + Q
        toks += L
        if si == 0:
            pairs += 1
        else:
            pairs += P * (P + 1) // 2 + Q * (P + Q)
        P += Q
    tx_gemm_mac = toks * nl * 12 * d * d
    xa_gemm_mac = toks * tc_nl * 2 * d * d
    xa_kv_mac = 7 * tc_nl * 16 * 2 * d * d
    attn_mac = pairs * nl * 2 * d
    head_mac = LSUM * K * d
    fwd = 2.0 * (tx_gemm_mac + xa_gemm_mac + xa_kv_mac + attn_mac + head_mac)
    return 3.0 * fwd / 1e12


def flops_fast(d, nl, tc_nl, nh):
    """Actual FLOPs/sample executed by fast4 packing (prefix once, K/V once)."""
    T = 1366 + sum(s * s for s in SCALES[1:])  # 6826
    pairs = (1366 * 1367) // 2
    for si in range(1, len(SCALES)):
        Q = SCALES[si] ** 2
        P = 1 + OFFS[si]
        pairs += Q * (P + Q)
    tx = 2.0 * T * nl * 12 * d * d
    xa = 2.0 * T * tc_nl * 2 * d * d
    xakv = 2.0 * tc_nl * 16 * 2 * d * d
    attn = 2.0 * pairs * nl * 2 * d
    head = 2.0 * LSUM * K * d
    return 3.0 * (tx + xa + xakv + attn + head) / 1e12
