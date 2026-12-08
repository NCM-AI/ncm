"""Probe: attention cost on THIS cpu: masked additive (baseline path) vs split SDPA.

Not a deliverable; used to pick the implementation before writing the trainer.
"""
import time

import torch
import torch.nn.functional as F


def t(fn, n=5, w=2):
    for _ in range(w):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def bench(B, P, Q, d=384, nh=6, tag=""):
    torch.manual_seed(0)
    L = P + Q
    x = torch.randn(B, L, d)
    wi = torch.randn(3 * d, d)
    bi = torch.randn(3 * d)
    wo = torch.randn(d, d)
    hd = d // nh

    def qkv(z):
        q, k, v = F.linear(z, wi, bi).chunk(3, -1)
        return (q.view(B, -1, nh, hd).transpose(1, 2),
                k.view(B, -1, nh, hd).transpose(1, 2),
                v.view(B, -1, nh, hd).transpose(1, 2))

    m = torch.zeros(L, L)
    m[:P, :P] = torch.triu(torch.full((P, P), float("-inf")), 1)
    m[:P, P:] = float("-inf")

    def masked():
        q, k, v = qkv(x)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return y

    def split():
        q, k, v = qkv(x)
        a = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P], is_causal=True)
        b = F.scaled_dot_product_attention(q[:, :, P:], k, v)
        return torch.cat([a, b], 2)

    def split_nomask_prefix():  # prefix causal via math mask (fallback check)
        q, k, v = qkv(x)
        pm = torch.triu(torch.full((P, P), float("-inf")), 1)
        a = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P], attn_mask=pm)
        b = F.scaled_dot_product_attention(q[:, :, P:], k, v)
        return torch.cat([a, b], 2)

    tm, ts_, tp = t(masked), t(split), t(split_nomask_prefix)
    # equivalence
    with torch.no_grad():
        a = masked().float()
        b = split().float()
    err = (a - b).abs().max().item()
    print("%-8s B=%2d P=%5d Q=%5d | masked %7.1f ms | split %7.1f ms (%.2fx) | "
          "split-mathprefix %7.1f ms | maxdiff %.2e"
          % (tag, B, P, Q, tm * 1e3, ts_ * 1e3, tm / ts_, tp * 1e3, err), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    for B in (4, 16):
        bench(B, 341, 1024, tag="g32")
        bench(B, 1365, 4096, tag="g64")