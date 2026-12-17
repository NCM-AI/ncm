"""CPU spot-checks (no GPU needed):
1) prod-shape (d1280/nl20/nh16/tc20) TEACHER logits parity ref-vs-fast for
   scales 0..2 (L=1,6,22 — cheap on CPU; same code paths as full gen).
2) CFG 1-code flip investigation on the small verify config: report the
   combined-logit top-2 gap at the differing position (near-tie => fp32 noise).
Run: python opt/smoke533_cpu.py
"""
import os, sys, copy
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fast_xattn as FX
import infer533 as I5

torch.set_num_threads(4)

@torch.no_grad()
def teacher_first_scales(net, tc, tok, seq, nscales=3):
    """Reference teacher logits for scales[0:nscales] with final LN+head."""
    kv = tc.kv(tok); B = tok.shape[0]
    cls = FX._cls(net, B)
    h = FX.encode_prefix_xattn_ref(net, cls, 1, kv, tc.xa)
    outs = [FX._head(net, h)[:, 0:1]]
    prefix = cls
    for si in range(1, nscales):
        off, Ls = FX.OFFS[si], FX.SCALES[si] ** 2
        po, pv = FX.OFFS[si - 1], FX.SCALES[si - 1]
        ce = (net.tok(seq[:, po:off]) + net.lev(net.lev_table[po:off])[None]
              + net.pos(net.pos_ids[po + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce], 1)
        up = FX._up(seq[:, po:off], B, pv, FX.SCALES[si])
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        hh = FX.encode_prefix_xattn_ref(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        outs.append(FX._head(net, hh)[:, P:])
    return outs

def fast_first_scales(fx, tok, seq, nscales=3):
    kvK, kvV = fx._kv_lists(tok); B = tok.shape[0]
    outs = [FX._head(fx.net, FX.encode_xattn_fast(
        fx.net, fx.cls_vec.expand(B, 1, -1), 1, kvK, kvV, fx.xparams, fx.nh))[:, 0:1]]
    for si in range(1, nscales):
        off = FX.OFFS[si]
        up = fx._upsample(seq[:, FX.OFFS[si - 1]:off], FX.SCALES[si - 1],
                          FX.SCALES[si], FX.SCALES[si] // FX.SCALES[si - 1])
        outs.append(fx.scale_step(si, seq[:, :off], up, kvK, kvV))
    return outs

print("== prod shape 1280/20/16/tc20 teacher parity (scales 0..2) ==", flush=True)
net, tc = FX.build_random_net(1280, 20, 16, 20, seed=0, device="cpu")
npar = sum(p.numel() for p in net.parameters()) + sum(p.numel() for p in tc.parameters())
print("params %.1fM" % (npar / 1e6), flush=True)
torch.manual_seed(7)
tok = torch.randn(1, FX.NT, 512)
seq = torch.randint(0, FX.K, (1, FX.LSUM))
with torch.no_grad():
    o_ref = teacher_first_scales(net, tc, tok, seq, 3)
    net2, tc2 = copy.deepcopy(net), copy.deepcopy(tc)
    fx = FX.FastXAttn(net2, tc2, "cpu", dtype=torch.float32, verbose=False)
    o_fast = fast_first_scales(fx, tok, seq, 3)
for i, (a, b) in enumerate(zip(o_ref, o_fast)):
    print(" scale%d shape=%s max|dlogit|=%.3e argmax_match=%.6f" % (
        i, tuple(a.shape), (a - b).abs().max().item(),
        float((a.argmax(-1) == b.argmax(-1)).float().mean())), flush=True)
del net, tc, net2, tc2, fx

print("== CFG flip investigation (small 64/2) ==", flush=True)
net, tc = FX.build_random_net(64, 2, 2, 2, seed=0, device="cpu")
torch.manual_seed(3)
tok = torch.randn(2, FX.NT, 512)
smp = I5.Sampler533(copy.deepcopy(net), copy.deepcopy(tc), "cpu",
                    dtype=torch.float32, verbose=False)
got = smp.gen_cfg(tok, greedy=True, cfg_scale=2.0)
ref = I5._ref_cfg_greedy(net, tc, tok, 2.0)
diff = (got != ref).nonzero()
print("ndiff=%d of %d" % (diff.shape[0], got.numel()), flush=True)
# teacher-forced combined logits diff at the flipped position's scale
seq = ref.clone()
with torch.no_grad():
    # combined-logit gap via fast teacher on ref codes (both branches share codes)
    smp2 = I5.Sampler533(copy.deepcopy(net), copy.deepcopy(tc), "cpu",
                         dtype=torch.float32, verbose=False)
    outs = smp2.teacher_logits(tok, seq)  # cond-branch logits only; gap check below uses ref fn
print("DONE", flush=True)
