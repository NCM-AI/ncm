"""Export NCM pieces to ONNX with fixed shapes for Qualcomm AI Hub (QNN/NPU).

Pieces:
  dec512      : z [1,64,64,64] float32 -> image [1,3,512,512] float32
  textcond_kv : tok [1,16,512] float32 -> kv [1,16,512] float32 (small512 TextCond.kv)
  clip_text   : CLIP ViT-B/32 text transformer -> last_hidden_state [1,16,512]
  scale_<s>   : one NCM scale forward (small512, d=512/L=6/H=8) with fixed (P,L):
                tok [1,16,512], x [1,L,512] -> logits [1,L,256]
                (x = token+level+position embeddings of the [prefix|queries] row,
                 prepared on the host exactly like FastGen._prep does).

The scale wrapper replaces `F.scaled_dot_product_attention` with explicit
matmul+softmax+matmul using a constant additive block-causal mask, because QNN
does not accept PyTorch SDPA as an opaque op.  Math is identical in fp32.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ncm_models import Dec, K, OFFS, SCALES, TX, TextCond, load_small  # noqa: E402

OUT = os.path.join(HERE, "models")
os.makedirs(OUT, exist_ok=True)


class ScaleLinear(nn.Module):
    """NCM single-scale forward using explicit attention (ONNX/QNN friendly).

    `q_block`: if set, query positions (>= P) attend to all L keys in blocks of
    this many queries (exact same math as full unmasked attention, but avoids
    materialising an [L,L] fp32 mask/score tensor: scale64 on-device memory).
    Prefix positions (< P) keep the causal additive mask over [P,P].
    """

    def __init__(self, net: TX, tc: TextCond, P: int, L: int, q_block: int = 0):
        super().__init__()
        self.net = net
        self.tc = tc
        self.P = int(P)
        self.L = int(L)
        self.q_block = int(q_block)
        nh = net.blocks.layers[0].self_attn.num_heads
        d = net.blocks.layers[0].self_attn.embed_dim
        self.nh = nh
        self.hd = d // nh
        if self.q_block:
            P = self.P
            t = torch.arange(P)[:, None]
            j = torch.arange(P)[None, :]
            allowed = t >= j
            mp = torch.zeros(P, P).masked_fill(~allowed, -1e9)
            self.register_buffer("mask_pre", mp.view(1, 1, P, P), persistent=False)
        else:
            # block-causal mask: query t<P sees keys <= t; query t>=P sees all keys
            t = torch.arange(L)[:, None]
            j = torch.arange(L)[None, :]
            allowed = ((t < self.P) & (j <= t)) | (t >= self.P)
            mask = torch.zeros(L, L)
            mask = mask.masked_fill(~allowed, -1e9)
            self.register_buffer("mask", mask.view(1, 1, L, L), persistent=False)

    def _attn(self, q, k, v):
        if not self.q_block:
            scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / (self.hd ** 0.5))
            scores = scores + self.mask
            p = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            return torch.matmul(p, v)
        P = self.P
        scale = 1.0 / (self.hd ** 0.5)
        qp, kp, vp = q[:, :, :P], k[:, :, :P], v[:, :, :P]
        sp = torch.matmul(qp, kp.transpose(-1, -2)) * scale + self.mask_pre
        pp = torch.softmax(sp.float(), dim=-1).to(sp.dtype)
        yp = torch.matmul(pp, vp)
        outs = [yp]
        qq = q[:, :, P:]
        qb = self.q_block
        for start in range(0, qq.shape[2], qb):
            qc = qq[:, :, start:start + qb]
            sc = torch.matmul(qc, k.transpose(-1, -2)) * scale
            pc = torch.softmax(sc.float(), dim=-1).to(sc.dtype)
            outs.append(torch.matmul(pc, v))
        return torch.cat(outs, dim=2)

    def _xattn(self, xa, x, kv):
        d = x.shape[-1]
        ca = xa.ca
        W = ca.in_proj_weight
        b = ca.in_proj_bias
        n = xa.norm(x)
        q = nn.functional.linear(n, W[:d], b[:d] if b is not None else None)
        k = nn.functional.linear(kv, W[d:2 * d], b[d:2 * d] if b is not None else None)
        v = nn.functional.linear(kv, W[2 * d:], b[2 * d:] if b is not None else None)
        B, Lq, _ = x.shape
        Lt = kv.shape[1]
        q = q.view(B, Lq, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, Lt, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, Lt, self.nh, self.hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / (self.hd ** 0.5))
        p = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        y = torch.matmul(p, v)
        y = y.transpose(1, 2).reshape(B, Lq, d)
        out = nn.functional.linear(y, ca.out_proj.weight, ca.out_proj.bias)
        return x + out

    def forward(self, tok, x):
        # tok: [B,16,512] CLIP hidden states; x: [B,L,d] embedded [prefix|queries]
        net = self.net
        tc = self.tc
        kv = tc.kv(tok)
        B, L, d = x.shape
        nh, hd = self.nh, self.hd
        for i, layer in enumerate(net.blocks.layers):
            n = layer.norm1(x)
            qkv = nn.functional.linear(n, layer.self_attn.in_proj_weight,
                                       layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, -1)
            q = q.view(B, L, nh, hd).transpose(1, 2)
            k = k.view(B, L, nh, hd).transpose(1, 2)
            v = v.view(B, L, nh, hd).transpose(1, 2)
            y = self._attn(q, k, v)
            y = y.transpose(1, 2).reshape(B, L, d)
            x = x + nn.functional.linear(y, layer.self_attn.out_proj.weight,
                                         layer.self_attn.out_proj.bias)
            x = self._xattn(tc.xa[i], x, kv)
            h = nn.functional.linear(
                layer.activation(layer.linear1(layer.norm2(x))),
                layer.linear2.weight, layer.linear2.bias)
            x = x + h
        return net.head(net.ln(x))


class DecWrap(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, z):
        return self.dec(z)


class TCKvWrap(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.tc = tc

    def forward(self, tok):
        return self.tc.kv(tok)


class CLIPTextWrap(nn.Module):
    """CLIP text transformer: input_ids [B,16] + attention_mask [B,16] -> [B,16,512]."""

    def __init__(self, text_model):
        super().__init__()
        self.m = text_model

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids.long(),
                      attention_mask=attention_mask).last_hidden_state


def _export(model, args, path, input_names, output_names, dynamic=False):
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model, args, path, input_names=input_names, output_names=output_names,
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    print("EXPORTED", path, os.path.getsize(path), "bytes", flush=True)


def build_clip(device="cpu"):
    from transformers import CLIPTextConfig, CLIPTextModel
    cfg = CLIPTextConfig.from_pretrained("openai/clip-vit-base-patch32")
    m = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
    m.to(device).eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pieces", default="dec,tc,scale1,scale2,scale4,scale8,clip")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--chunk64", action="store_true",
                    help="chunk attention for scale64 (low memory)")
    ap.add_argument("--chunk-tags", default="",
                    help="comma separated scale tags to export with chunked query attention")
    ap.add_argument("--q-block", type=int, default=512)
    a = ap.parse_args()
    pieces = set(a.pieces.split(","))
    wdir = os.path.join(HERE, "weights")
    net, tc, dec, meta = load_small(wdir)
    B = a.batch

    if "dec" in pieces:
        m = DecWrap(dec).eval()
        z = torch.randn(B, 64, 64, 64)
        _export(m, (z,), os.path.join(OUT, "dec512.onnx"), ["z"], ["image"])
        np.save(os.path.join(OUT, "dec512_in.npy"), z.numpy())
        with torch.no_grad():
            out = m(z).numpy()
        np.save(os.path.join(OUT, "dec512_out.npy"), out)
        print("dec out", out.shape, float(out.min()), float(out.max()))

    if "tc" in pieces:
        m = TCKvWrap(tc).eval()
        tok = torch.randn(B, 16, 512)
        _export(m, (tok,), os.path.join(OUT, "textcond_kv.onnx"), ["tok"], ["kv"])
        np.save(os.path.join(OUT, "textcond_kv_in.npy"), tok.numpy())
        with torch.no_grad():
            out = m(tok).numpy()
        np.save(os.path.join(OUT, "textcond_kv_out.npy"), out)

    for tag in ["scale1", "scale2", "scale4", "scale8", "scale16", "scale32", "scale64"]:
        if tag not in pieces:
            continue
        s = int(tag.replace("scale", ""))
        si = SCALES.index(s)
        P = 1 + OFFS[si]
        L = P + s * s
        chunk_tags = set(x for x in a.chunk_tags.split(",") if x)
        if a.chunk64:
            chunk_tags.add("scale64")
        qb = a.q_block if tag in chunk_tags else 0
        m = ScaleLinear(net, tc, P, L, q_block=qb).eval()
        tok = torch.randn(B, 16, 512)
        x = torch.randn(B, L, net.tok.embedding_dim) * 0.1
        # quick fp32 parity check against reference encode_prefix_xattn on one batch
        with torch.no_grad():
            out = m(tok, x)
        if B == 1 and L <= 342:
            from reference import encode_prefix_xattn
            ref = encode_prefix_xattn(net, tc, x, P, tc.kv(tok))
            ref_lg = net.head(net.ln(ref))
            md = float((out - ref_lg).abs().max())
            print(f"{tag} P={P} L={L} parity max|d|={md:.3e}")
        suffix = "_chunked" if qb else ""
        path = os.path.join(OUT, f"ncm_{tag}{suffix}.onnx")
        _export(m, (tok, x), path, ["tok", "x"], ["logits"])
        np.save(os.path.join(OUT, f"ncm_{tag}{suffix}_tok.npy"), tok.numpy())
        np.save(os.path.join(OUT, f"ncm_{tag}{suffix}_x.npy"), x.numpy())
        np.save(os.path.join(OUT, f"ncm_{tag}{suffix}_out.npy"), out.numpy())
        print(tag, "out", tuple(out.shape))

    if "clip" in pieces:
        m = build_clip()
        w = CLIPTextWrap(m).eval()
        from transformers import CLIPProcessor
        cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        tt = cp(text=["a beach with palm trees and blue ocean at sunset"],
                return_tensors="pt", padding="max_length", truncation=True,
                max_length=16)
        ids = tt["input_ids"].to(torch.int32)
        am = tt["attention_mask"].to(torch.int32)
        with torch.no_grad():
            out = w(ids, am).numpy()
            ref = m(input_ids=tt["input_ids"],
                    attention_mask=tt["attention_mask"]).last_hidden_state.numpy()
        print("clip parity max|d|", float(np.abs(out - ref).max()), flush=True)
        _export(w, (ids, am), os.path.join(OUT, "clip_text.onnx"),
                ["input_ids", "attention_mask"], ["last_hidden_state"])
        np.save(os.path.join(OUT, "clip_text_ids.npy"), ids.numpy())
        np.save(os.path.join(OUT, "clip_text_mask.npy"), am.numpy())
        np.save(os.path.join(OUT, "clip_text_out.npy"), out)


if __name__ == "__main__":
    main()
