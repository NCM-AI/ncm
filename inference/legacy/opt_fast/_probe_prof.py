"""Sonda: onde o tempo do step de treino (`scale_par.par_ce_loss`) está no CPU.

Achado principal: `aten::bernoulli_` = **28 %** do step (dropout nas probs de atenção,
aplicado à matriz `(B,nh,L,L)` em cada escala) — é isso que o `attn_dropout=0` do
`par_train_fast` mata. Também mostra `mm`+`addmm` = 41 % (trabalho real) e o custo do
otimizador/clip.

Uso:  python _opt/_probe_prof.py            # bs=8, sz=256 (LSUM 341)
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.profiler import profile, ProfilerActivity
import par_train_fast as P
from infer_opt import cfg_for
from scale_par import par_ce_loss

torch.set_num_threads(2)
cf = cfg_for(256)
net = P.build_net(cf, None, None, None, "cpu")
seq = P.random_codes(256, cf["lsum"], "cpu", seed=1)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
b = torch.randint(0, 256, (8,))
net.train()


def step():
    loss = par_ce_loss(net, cf, seq[b])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()


step()
ts = []
for _ in range(3):
    c0 = time.process_time()
    step()
    ts.append(time.process_time() - c0)
print("cpu-s/step", ["%.2f" % t for t in ts])

with profile(activities=[ProfilerActivity.CPU]) as prof:
    step()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))