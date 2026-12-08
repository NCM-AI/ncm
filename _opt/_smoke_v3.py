"""Smoke local (CPU) da v3: paridade numérica + trainer roda em todas as combinações."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HIRES_DOWN", "16")

import par_train_fast as P                                        # noqa: E402
from infer_opt import cfg_for                                     # noqa: E402

torch.set_num_threads(2)
cf = cfg_for(256)
print("cf", {k: cf[k] for k in ("sz", "down", "lsum")}, "scales", cf["scales"])
torch.manual_seed(0)
net0 = P.build_net(cf, 64, 2, 2, "cpu")
sd = {k: v.detach().clone() for k, v in net0.state_dict().items()}
seq = P.random_codes(16, cf["lsum"], "cpu", seed=3)

# 1) equivalência do objetivo (inalterada): mask reimpl / sdpa / v3 flags
net0.eval()
ref = P.ParFast(net0, cf, P.FastCfg.baseline_like()).loss(seq).item()
for name, cfg in [("sdpa v2", P.FastCfg(amp="none")),
                  ("v3 flags", P.FastCfg(amp="none", ln_bf16=True, zero_dropout=True,
                                         ce_bf16=False))]:
    v = P.ParFast(net0, cf, cfg).loss(seq).item()
    print("  %-9s CE %.7f  d=%+.2e" % (name, v, v - ref))

# 2) trainer: cada variante roda e a CE anda
for name, ov in [("v2", dict(amp="none")),
                 ("v3-no-graph", dict(amp="none", ln_bf16=True, zero_dropout=True)),
                 ("v3-ce-bf16", dict(amp="none", ln_bf16=True, zero_dropout=True,
                                     ce_bf16=True)),
                 ("v3-graph(cpu=fallback)", dict(amp="none", ln_bf16=True,
                                                 zero_dropout=True, graph=True))]:
    net0.load_state_dict(sd)
    tr = P.ParTrainer(net0, cf, seq, "cpu", P.FastCfg(**ov), lr=1e-3, bs=4, log_every=0,
                      seed=1)
    ces = [tr.step() for _ in range(3)]
    print("  %-22s CE %.4f %.4f %.4f  graph_err=%s"
          % (name, ces[0], ces[1], ces[2], (tr.graph_error or "")[:40]))
print("SMOKE OK")
