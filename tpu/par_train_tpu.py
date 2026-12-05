"""TREINO NCM paralelo no TPU — JAX + pjit (`jax.jit` com sharding) + bf16.

Recria o objetivo do `opt/par_train_fast.py` (prefix-LM por escala, 7 forwards,
CE por escala com `--scale-weight equal`), mas:

  * **XLA/pjit**: um único executável compilado por (bs, acumulo); shapes 100% fixas;
    `optax.adamw` (fp32 master) + `jax.value_and_grad` + `lax.scan` de acumulação
    (gradiente acumulado em fp32 no carry, sem empilhar `accum` cópias de 0.8 GB);
  * **bf16 no compute** (pesos mestre fp32), LayerNorm em fp32 como o autocast;
  * **atenção flash/Pallas** (splash) quando disponível — **nunca** materializa a
    máscara 5461²; cai para `jax.nn.dot_product_attention` (XLA) se preciso;
  * **grad checkpointing** (`jax.checkpoint`) por bloco — ligado por padrão;
  * **sharding**: batch nos eixos `dp` (dados); pesos replicados (default). `--tp N`
    liga um modo *weight-sharded* conservador (só matmuls grandes), útil só se
    faltar memória (o modelo de 208M cabe replicado num v5e-8);
  * pipeline de input `uint8` (host -> device assíncrono, `SeqFeeder`);
  * checkpoints `.pkl` (JAX, resume exato) e, opcional, `.pt` (mesmas chaves do
    `TX` do PyTorch — dá pra continuar no molab/GPU);
  * log medido de step/s, tok/s e TFLOPS estimados (fwd+bwd = 3x).

Uso (TRC / Colab TPU):
    python tpu/par_train_tpu.py --seq seq_landpure.npy --steps 400000 \\
        --bs 32 --accum 4 --lr 1e-4 --scale-weight equal --out /tmp/ncm

    # smoke (2 steps, sem gravar):            --steps 2 --dry-run
    # conferir redução dp=1 vs dp=N:           --selfcheck
    # warm start do ckpt de produção (D8):     --warm hirespar_512_landpure.pt

Licença do projeto: CC BY-NC 4.0 (uso não comercial).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

import ncm_jax as M  # noqa: E402


# ====================================================================================== #
# sharding                                                                               #
# ====================================================================================== #
def make_mesh(dp: int, tp: int):
    devs = jax.devices()
    n = len(devs)
    if dp * tp > n:
        raise SystemExit("dp*tp=%d > %d devices (%s)" % (dp * tp, n, M.describe()))
    if dp * tp != n:
        print("[shard] AVISO: usando %d de %d devices (dp=%d tp=%d)"
              % (dp * tp, n, dp, tp), flush=True)
    mesh = Mesh(np.array(devs[:dp * tp]).reshape(dp, tp), ("dp", "tp"))
    return mesh


def spec_fn(mesh, cfg: M.NCfg, tp: int):
    """Função leaf -> Sharding (uma por folha, aplicada com `jax.tree.map`)."""
    rep = NamedSharding(mesh, P())

    def leaf(x):
        # modo weight-sharded: só matmuls "grandes", no eixo CONTRATADO (axis 0).
        # Correção primeiro: cada matmul vira soma parcial + all-reduce. Só use se
        # faltar memória — no v5e-8 o modelo de 208M cabe replicado (dp=8).
        if tp > 1 and hasattr(x, "ndim") and x.ndim == 2:
            if (x.shape[0] >= cfg.d and x.shape[0] % cfg.d == 0
                    and x.shape[1] % cfg.d == 0):
                return NamedSharding(mesh, P("tp", None))
        return rep

    return leaf


def put_tree(tree, leaf):
    return jax.tree.map(lambda x: jax.device_put(x, leaf(x)), tree)


def data_sharding(mesh):
    """Batch (accum, B_global, L): eixo 1 nos chips `dp`."""
    return NamedSharding(mesh, P(None, "dp", None))


# ====================================================================================== #
# passo de treino                                                                        #
# ====================================================================================== #
def make_step(cfg: M.NCfg, optim, accum: int):
    """Um update = `accum` micro-batches (scan) + optax. Devolve (params, opt, loss, ce)."""

    def loss_aux(pc, mb, rng):
        return M.par_loss(pc, mb, cfg, rng=rng, train=True, aux=True)

    vg = jax.value_and_grad(loss_aux, has_aux=True)

    @jax.jit
    def step(params, opt_state, batch, rng):
        pc = M.cast_tree(params, cfg.dtype)             # 1 cast por passo (não por escala)
        g0 = jax.tree.map(lambda x: jnp.zeros(x.shape, jnp.float32), params)
        rngs = jax.random.split(rng, accum)

        def body(gacc, carry):
            mb, r = carry
            (loss, means), g = vg(pc, mb, r)
            gacc = jax.tree.map(lambda a, b: a + b.astype(jnp.float32), gacc, g)
            return gacc, (loss, means)

        g, (losses, means) = jax.lax.scan(body, g0, (batch, rngs))
        g = jax.tree.map(lambda x: x / accum, g)
        upd, opt_state = optim.update(g, opt_state, params)
        params = optax.apply_updates(params, upd)
        return params, opt_state, jnp.mean(losses), jnp.mean(means, axis=0)

    return step


def make_optim(cfg: M.NCfg, a):
    warm = int(max(0, min(a.warmup, max(0, a.steps - 1))))
    sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=a.lr, warmup_steps=warm,
        decay_steps=max(1, a.steps), end_value=a.lr * a.lr_end_frac)
    chain = []
    if a.clip and a.clip > 0:
        chain.append(optax.clip_by_global_norm(a.clip))
    chain.append(optax.adamw(sched, b1=0.9, b2=0.999, eps=1e-8,
                             weight_decay=a.weight_decay,
                             mu_dtype=None if a.opt_fp32 else jnp.bfloat16))
    return optax.chain(*chain)


# ====================================================================================== #
# main                                                                                   #
# ====================================================================================== #
def build_cfg(a) -> M.NCfg:
    if a.lsum:
        scales = M.scales_from_lsum(a.lsum)
        lsum = int(a.lsum)
    else:
        g = int(a.sz) // int(a.down)
        scales = tuple(1 << i for i in range(0, int(round(np.log2(g))) + 1))
        lsum = sum(s * s for s in scales)
    d, nl, nh = (a.d, a.nl, a.nh)
    return M.NCfg(scales=scales, lsum=lsum, d=int(d), nl=int(nl), nh=int(nh),
                  dtype=a.dtype, attn=a.attn, remat=not a.no_remat,
                  dropout=a.dropout, scale_weight=a.scale_weight)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="", help="seq*.npy (N, LSUM) uint8")
    p.add_argument("--sz", type=int, default=512)
    p.add_argument("--down", type=int, default=8)
    p.add_argument("--lsum", type=int, default=0, help="alternativa a sz/down")
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--nl", type=int, default=16)
    p.add_argument("--nh", type=int, default=16)
    p.add_argument("--bs", type=int, default=32, help="imagens por update (GLOBAL, todos os chips)")
    p.add_argument("--accum", type=int, default=4, help="micro-passos por update")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-end-frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--scale-weight", default="equal", choices=["token", "sqrt", "equal"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--attn", default="auto", choices=["auto", "xla", "pallas"])
    p.add_argument("--no-remat", action="store_true", help="desliga grad checkpointing")
    p.add_argument("--dp", type=int, default=0, help="0 = todos os devices")
    p.add_argument("--tp", type=int, default=1, help=">1 = weight-sharded (memória)")
    p.add_argument("--opt-fp32", action="store_true", help="momentos Adam em fp32 (default bf16)")
    p.add_argument("--out", default=os.environ.get("NCM_TPU_OUT", "tpu_out"))
    p.add_argument("--tag", default="tpu")
    p.add_argument("--warm", default="", help="ckpt .pt (TX) para warm start")
    p.add_argument("--resume", default="", help="ckpt .pkl (JAX) para resume exato")
    p.add_argument("--resume-params-only", action="store_true")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--time-limit-min", type=float, default=0)
    p.add_argument("--synthetic", action="store_true", help="codigos aleatorios (so throughput)")
    p.add_argument("--slice-codes", action="store_true", help="aceita seq D8 e corta p/ lsum")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch-save", action="store_true", help="salva tambem .pt (TX, p/ GPU)")
    p.add_argument("--hf-repo", default="", help="repo HF p/ subir os ckpts (opcional)")
    p.add_argument("--dry-run", action="store_true", help="2 steps e sai (compila/valida)")
    p.add_argument("--selfcheck", action="store_true",
                   help="compara loss/params com dp=1 e dp=N (checa a reducao)")
    p.add_argument("--json", default="")
    return p.parse_args()


def main():
    a = parse()
    cfg = build_cfg(a)
    n = len(jax.devices())
    dp = int(a.dp or n // max(1, a.tp))
    mesh = make_mesh(dp, a.tp)
    leaf = spec_fn(mesh, cfg, a.tp)
    data_sh = data_sharding(mesh)

    print("=== NCM/TPU treino ===", flush=True)
    print("  jax %s | %s | mesh dp=%d tp=%d" % (jax.__version__, M.describe(), dp, a.tp),
          flush=True)
    print("  cfg scales=%s lsum=%d d=%d nl=%d nh=%d | compute=%s attn=%s remat=%s"
          % (list(cfg.scales), cfg.lsum, cfg.d, cfg.nl, cfg.nh, cfg.dtype, cfg.attn,
             cfg.remat), flush=True)
    print("  bs(global)=%d accum=%d -> %d/img por chip por micro-passo"
          % (a.bs, a.accum, max(1, a.bs // (a.accum * dp))), flush=True)

    if a.bs % (a.accum * dp) != 0:
        raise SystemExit("--bs %d deve ser divisivel por accum*dp = %d"
                         % (a.bs, a.accum * dp))
    mb_global = a.bs // a.accum

    # ---------------- dados ---------------- #
    if a.synthetic:
        seq = np.random.default_rng(a.seed).integers(0, cfg.K, (4096, cfg.lsum),
                                                     dtype=np.uint8)
        print("  dados: SINTETICOS %s (CE nao e' realista)" % (seq.shape,), flush=True)
    else:
        if not a.seq:
            raise SystemExit("--seq obrigatorio (ou --synthetic)")
        seq = M.load_seq(a.seq, cfg.lsum, allow_slice=a.slice_codes)
        print("  dados: %s %s uint8 (%.1f MB)" % (a.seq, seq.shape, seq.nbytes / 1e6),
              flush=True)

    # ---------------- params ---------------- #
    params = None
    step0 = 0
    if a.resume and os.path.exists(a.resume):
        tmpl = M.init_params(cfg, a.seed)
        tmpl_opt = make_optim(cfg, a).init(tmpl)
        params, opt_state, step0, _ = M.load_ckpt(a.resume, tmpl, tmpl_opt)
        print("  RESUME %s @%d" % (a.resume, step0), flush=True)
    else:
        params = M.init_params(cfg, a.seed)
        if a.warm:
            p2, st2, _ = M.torch_ckpt_to_params(a.warm, cfg)
            params = p2
            print("  WARM %s @%d (params do TX)" % (a.warm, st2), flush=True)
        else:
            print("  init aleatoria", flush=True)
        opt_state = make_optim(cfg, a).init(params)

    params = put_tree(params, leaf)
    optim = make_optim(cfg, a)
    opt_state = put_tree(opt_state, leaf)
    step_fn = make_step(cfg, optim, a.accum)
    fs = M.flops_per_sample(cfg)

    # ---------------- selfcheck (reducao dp / tp) ---------------- #
    if a.selfcheck:
        import dataclasses as _dc
        cfg0 = _dc.replace(cfg, dropout=0.0)               # sem dropout: comparacao exata
        ns = a.accum * dp
        fixed = seq[:ns]
        if fixed.shape[0] < ns:
            fixed = np.resize(seq, (ns, cfg.lsum))
        data = fixed.reshape(a.accum, dp, cfg.lsum)

        def grad_fn(accum_):
            @jax.jit
            def g(params, batch):
                pc = M.cast_tree(params, cfg0.dtype)
                g0 = jax.tree.map(lambda x: jnp.zeros(x.shape, jnp.float32), params)

                def body(acc, mb):
                    (l), gg = jax.value_and_grad(
                        lambda p: M.par_loss(p, mb, cfg0, aux=False))(pc)
                    acc = jax.tree.map(lambda a, b: a + b.astype(jnp.float32), acc, gg)
                    return acc, l

                acc, ls = jax.lax.scan(body, g0, batch)
                return jax.tree.map(lambda x: x / accum_, acc), jnp.mean(ls)
            return g

        gA, lA = grad_fn(a.accum)(params, jax.device_put(data, data_sh))
        m1 = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("dp", "tp"))
        leaf1 = spec_fn(m1, cfg0, 1)
        p1 = put_tree(params, leaf1)
        b1 = jax.device_put(data.reshape(1, ns, cfg.lsum), data_sharding(m1))
        gB, lB = grad_fn(1)(p1, b1)
        dl = abs(float(np.asarray(lA)) - float(np.asarray(lB)))
        dg = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in
                 zip(jax.tree.leaves(gA), jax.tree.leaves(gB)))
        gref = max(float(np.max(np.abs(np.asarray(y)))) for y in jax.tree.leaves(gB))
        print("  [selfcheck] loss(mesh dp=%d tp=%d)=%.6f vs loss(dp=1,tp=1)=%.6f |d|=%.2e"
              % (dp, a.tp, float(np.asarray(lA)), float(np.asarray(lB)), dl), flush=True)
        print("  [selfcheck] grad max|d|=%.2e (|grad|max=%.2e) rel=%.1e"
              % (dg, gref, dg / max(gref, 1e-12)), flush=True)
        tol = 1e-4 if cfg0.dtype in ("fp32", "float32") else 5e-3
        print("  [selfcheck] %s (tol=%.1e)"
              % ("OK" if dl < tol and dg < tol * max(gref, 1.0) else "DIVERGIU", tol),
              flush=True)
        return 0

    # ---------------- treino ---------------- #
    feeder = M.SeqFeeder(seq, mb_global, a.accum, sharding=data_sh,
                         seed=a.seed + 1000 * jax.process_index(), prefetch=2)
    os.makedirs(a.out, exist_ok=True)
    rng = jax.random.PRNGKey(a.seed + 17 * jax.process_index())

    def save(step):
        name = "%s_%s_s%d.pkl" % (os.path.basename(a.out), a.tag, step)
        path = os.path.join(a.out, name)
        M.save_ckpt(path, params, opt_state, step,
                    {"cfg": cfg.as_dict(), "bs": a.bs, "accum": a.accum,
                     "dp": dp, "tp": a.tp, "seq": os.path.basename(a.seq or "-")})
        print("  [save] %s" % path, flush=True)
        if a.torch_save:
            try:
                p = os.path.join(a.out, "hirespar_tpu_%s_s%d.pt"
                                 % (a.tag, step))
                M.save_torch_ckpt(p, params, cfg, step)
                print("  [save] %s (TX p/ GPU)" % p, flush=True)
            except Exception as e:                                # noqa: BLE001
                print("  [save] .pt falhou: %s" % str(e)[:120], flush=True)
        if a.hf_repo:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=os.environ.get("HF_TOKEN") or None)
                api.create_repo(a.hf_repo, repo_type="dataset", exist_ok=True)
                for f in os.listdir(a.out):
                    api.upload_file(path_or_fileobj=os.path.join(a.out, f),
                                    path_in_repo="tpu/" + f, repo_id=a.hf_repo,
                                    repo_type="dataset")
            except Exception as e:                                # noqa: BLE001
                print("  [hf] err %s" % str(e)[:120], flush=True)

    t0 = time.time()
    t_first = None
    step = step0
    last_loss = float("nan")
    last_ce = np.zeros(cfg.nscales)
    while step < step0 + a.steps:
        batch = feeder.next()
        params, opt_state, loss, ce = step_fn(params, opt_state, batch, rng)
        rng = jax.random.fold_in(rng, 1)
        loss = float(loss)                       # sync (1x por passo)
        ce = np.asarray(ce)
        step += 1
        if t_first is None:
            t_first = time.time()
            print("  [compile/1o passo] %.2f s (inclui traducao XLA)" % (t_first - t0),
                  flush=True)
        last_loss, last_ce = loss, ce
        if step % a.log_every == 0 or step == step0 + 1:
            dt = time.time() - t_first
            sps = (step - step0 - 1) / max(dt, 1e-9)
            tok_s = sps * a.bs * cfg.lsum
            act_s = sps * a.bs * M.activation_tokens(cfg)
            tflops = sps * a.bs * fs / 1e12
            print("  step %d loss %.4f ce %s | %.2f step/s %.0f tok/s (%.0f act-tok/s) "
                  "%.1f img/s %.2f TFLOP/s | %.0f min"
                  % (step, loss,
                     " ".join("%.2f" % x for x in ce),
                     sps, tok_s, act_s, sps * a.bs, tflops, (time.time() - t0) / 60),
                  flush=True)
        if a.save_every and step % a.save_every == 0:
            save(step)
        if a.time_limit_min and (time.time() - t0) / 60 >= a.time_limit_min:
            print("  [limite de tempo] %.1f min" % ((time.time() - t0) / 60), flush=True)
            break
        if a.dry_run and step >= step0 + 2:
            break

    feeder.close()
    if not a.dry_run:
        save(step)
    dt = time.time() - t0
    print("PAR_TRAIN_TPU_DONE steps=%d %.2f step/s %.0f tok/s loss=%.4f ce=%s (%.1fs)"
          % (step - step0, (step - step0) / dt, (step - step0) / dt * a.bs * cfg.lsum,
             last_loss, np.round(last_ce, 3).tolist(), dt), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"steps": step, "cfg": cfg.as_dict(), "bs": a.bs, "accum": a.accum,
                       "dp": dp, "tp": a.tp, "loss": last_loss,
                       "ce": np.asarray(last_ce).tolist(),
                       "step_s": (step - step0) / dt,
                       "tok_s": (step - step0) / dt * a.bs * cfg.lsum,
                       "tflops_est": (step - step0) / dt * a.bs * fs / 1e12}, f, indent=2)
        print("  -> %s" % a.json, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
