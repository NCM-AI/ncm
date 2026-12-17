"""DiLoCo (Distributed Low-Communication) para o exp22 / xattn alinhado.

Cada rank (1 CONTA = 1 pod GPU) treina `--local-steps` passos com AdamW local;
no fim da rodada todos sobem o state_dict (SO MODELO) e o rank 0 tira a media:

    pg_r  = mean_k(w_k^r) - w^{r-1}          (pseudo-gradiente)
    u_r   = outer_momentum * u_{r-1} + pg_r  (momento externo)
    w^r   = w^{r-1} + outer_lr * u_r         (outer_lr=1.0 => media simples)

Arquivos no repo HF (`--repo`, default jyrrj/ncm-codes-land-pure):
    diloco/<run>/r000_k0.pt ... r000_k3.pt   pesos de cada rank (so tx/textcond)
    diloco/<run>/r000_avg.pt                 media (escrita pelo rank 0)
    diloco/<run>/r000_ABORT                  marcador: alguem desistiu / timeout
    diloco/<run>/state.json                  {round, params, d/nl/nh/tc_nl, lr, bs}
Local: <save-dir>/resume_k<rank>.pt (modelo + otimizador + contador) p/ reinicio.

PLATAFORMAS
  * AMD: cloud/_diloco_launch.py (1 conta = 1 pod MI300X, /marimo).
  * Zo:  cloud/zo_diloco_launch.py (1 conta = 1 B200, /opt/ncm, exp/ + _opt/).
    Este script NAO lanca pods. Paths: `--save-dir`, `--cache-dir` (defaults AMD).

DECISAO ln (10/12) — usar `net.ln` (arquitetura igual ao 207M landpure)
  O fix de ln em `exp6_text_xattn.logits` (e samplers) e CORRETO: o forward
  original do TX tambem faz `head(ln(blocks(x)))`. Mas o ckpt 400m_sqrt_32950
  foi treinado SEM ln (o head aprendeu a esperar o residuo cru) => nao serve de
  warm. Por isso o run Zo parte de `ckpt/hirespar_512_landpure.pt` (--warm
  slice), que foi treinado COM ln. NAO use --resume-hf do ckpt sem-ln.

HONESTIDADE / REGRAS
  * 4 contas. Sem 4 ranks nao roda: `--nranks` tem que ser >= 4 e cada rank precisa
    do proprio pod (1 conta = 1 pod).
  * Rank timeout (`--timeout`s esperando os pares) => ABORTA a rodada (nao faz media
    parcial silenciosa). `--on-timeout keep` mantem os pesos locais e segue.
  * O treino local e IDENTICO ao exp22 (mesma loss/dados/otimizador); a unica
    diferenca e a media periodica + `--scale-weight`/`--text-drop` (os mesmos do
    exp22 para CFG). Nao muda arquitetura.

Exemplo (um por pod):
  HF_TOKEN=... python -u exp/exp22_diloco.py --yes --rank 0 --nranks 4 \
      --rounds 30 --local-steps 500 --bs 12 --lr 1e-4 --d 1280 --nl 20 --tc_nl 20 \
      --scale-weight sqrt --text-drop 0.1 --run zo400m --save-dir /opt/ncm \
      --out hirespar_512_xattn_zo400m.pt
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
from huggingface_hub import HfApi, hf_hub_download   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# exp6_text_xattn le HF_TOKEN no import; validamos de verdade no main()
os.environ.setdefault("HF_TOKEN", "")
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp6_text_xattn as E6                          # noqa: E402
from infer_opt import K_HIRES, TX                     # noqa: E402
from exp22_train_xattn_aligned_400m import (          # noqa: E402
    K, LSUM, PURE, SCALES, load_data, maybe_compile, partial_warm, log)

DEV = "cuda"
MK = ["tx", "textcond"]


class DiLoCoAbort(RuntimeError):
    pass


# --------------------------------------------------------------------------- HF #
def _files(api, repo, prefix):
    """Nomes (basename) dos arquivos em `prefix`. hf_hub >=1.x usa .path (nao .rfilename)."""
    try:
        out = set()
        for f in api.list_repo_tree(repo, path_in_repo=prefix, repo_type="dataset",
                                    recursive=False):
            p = getattr(f, "path", None) or getattr(f, "rfilename", None)
            if p:
                out.add(p.split("/")[-1])
        return out
    except Exception:
        return set()


def _upload(api, repo, src, remote, tries=4):
    """upload_file com retry: o HF as vezes rejeita o commit LFS (400 'pointer
    to a file that does not exist') logo apos varios uploads grandes; repetir
    resolve (validado 10/12)."""
    last = None
    for i in range(tries):
        try:
            api.upload_file(path_or_fileobj=src, path_in_repo=remote, repo_id=repo,
                            repo_type="dataset")
            return
        except Exception as e:
            last = e
            log("upload %s tentativa %d/%d falhou: %s"
                % (remote, i + 1, tries, str(e)[-160:]))
            if i + 1 < tries:
                time.sleep(15 * (i + 1))
    raise last


def _download(repo, remote, dest, tok):
    p = hf_hub_download(repo, remote, repo_type="dataset", token=tok)
    if os.path.abspath(p) != os.path.abspath(dest):
        __import__("shutil").copyfile(p, dest)
    return dest


# ---------------------------------------------------------------------- estados #
def save_state(path, net, tc, opt, step, outer, meta):
    torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(), "step": step,
                "opt": opt.state_dict(), "outer": outer, **meta}, path)


def save_sync(path, net, tc):
    """Payload da sincronizacao: SO os pesos (tx/textcond).

    O estado do AdamW fica local (resume_k<rank>.pt); a media do DiLoCo so usa os
    pesos. Reduz o trafego no HF de ~5GB para ~2GB por rank/rodada. Nao muda a
    matematica: `average_into` sempre leu apenas sd['tx']/sd['textcond'].
    """
    torch.save({"tx": net.state_dict(), "textcond": tc.state_dict()}, path)


def load_state(path, net, tc, opt, meta_keys):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"])
    tc.load_state_dict(sd["textcond"])
    if opt is not None and "opt" in sd:
        opt.load_state_dict(sd["opt"])
        for st in opt.state.values():            # mover estado do otimizador p/ GPU
            for k, v in list(st.items()):
                if torch.is_tensor(v):
                    st[k] = v.to(DEV)
    return sd


# ------------------------------------------------------------------------ media #
@torch.no_grad()
def average_into(net, tc, paths, outer, start_weights, outer_lr, outer_momentum):
    """Media os state_dicts de `paths` -> net/tc com momento externo (DiLoCo)."""
    n = len(paths)
    acc = {}
    for i, p in enumerate(paths):
        sd = torch.load(p, map_location="cpu", weights_only=False)
        for part in MK:
            for name, t in sd[part].items():
                t = t.float()
                if i == 0:
                    acc[(part, name)] = t.clone()
                else:
                    acc[(part, name)] += t
        log("avg carregou %s" % os.path.basename(p))
    for part, mod in zip(MK, (net, tc)):
        new, tgt = {}, mod.state_dict()
        for name in tgt:
            if (part, name) not in acc:
                continue
            mean = acc[(part, name)] / n
            if start_weights is not None and outer_lr != 1.0:
                w0 = start_weights[(part, name)].float()
                pg = mean - w0
                u = outer.get((part, name))
                u = pg if u is None else outer_momentum * u.to(pg.dtype) + pg
                outer[(part, name)] = u
                new[name] = (w0 + outer_lr * u).to(tgt[name].dtype)
            else:
                new[name] = mean.to(tgt[name].dtype)
        mod.load_state_dict(new, strict=False)
    return outer


# -------------------------------------------------------------------------- main #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--nranks", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-steps", type=int, default=500)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scale-weight", default="token", choices=["token", "sqrt", "equal"],
                    help="peso por escala no CE (igual ao exp22; 'sqrt' p/ o run Zo)")
    ap.add_argument("--text-drop", type=float, default=0.0,
                    help="fracao de amostras com texto zerado (habilita CFG)")
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--nl", type=int, default=20)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=20)
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--warm-mode", default="slice", choices=["slice", "exact", "skip"])
    ap.add_argument("--repo", default=PURE)
    ap.add_argument("--run", default="400m")
    ap.add_argument("--resume", default="", help="resume_k<rank>.pt local")
    ap.add_argument("--resume-hf", default="",
                    help="caminho no repo (ex. diloco/zo400m/r010_avg.pt): retoma a "
                         "rodada a partir da media publicada (rotacao de contas; Adam reinicia)")
    ap.add_argument("--start-round", type=int, default=0,
                    help="rodada ja concluida quando --resume-hf nao traz 'round'")
    ap.add_argument("--out", default="hirespar_512_xattn_aligned_400m.pt")
    ap.add_argument("--save-every", type=int, default=1, help="rodadas entre uploads do ckpt")
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--outer-lr", type=float, default=1.0)
    ap.add_argument("--timeout", type=int, default=3600, help="s esperando os pares")
    ap.add_argument("--poll", type=int, default=20)
    ap.add_argument("--on-timeout", default="abort", choices=["abort", "keep"])
    ap.add_argument("--compile", default="default",
                    choices=["off", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--limit", type=int, default=0,
                    help="n de parts a baixar (0=tudo; Zo: 300 ou menos p/ caber nos 16GB)")
    ap.add_argument("--cache-tag", default="2m", help="sufixo do cache local")
    ap.add_argument("--data-prefixes", default="aligned,aligned2m")
    ap.add_argument("--save-dir", default="/marimo")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hf", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="valida args/plano, nao treina")
    ap.add_argument("--selftest", action="store_true",
                    help="testa o plumbing (upload/list/media) com modelo minusculo")
    ap.add_argument("--verify-round", type=int, default=0,
                    help="baixa r<N>_k*.pt + r<N>_avg.pt do HF e confere avg==media; sai")
    ap.add_argument("--yes", action="store_true",
                    help="confirma que ha 4 contas/pods")
    a = ap.parse_args()

    if a.selftest:
        if not os.environ.get("HF_TOKEN"):
            raise SystemExit("defina HF_TOKEN (o selftest usa o HF como transporte)")
        sys.exit(selftest(os.environ["HF_TOKEN"], repo=a.repo))

    if a.verify_round > 0:
        if not os.environ.get("HF_TOKEN"):
            raise SystemExit("defina HF_TOKEN (a verificacao le o HF)")
        sys.exit(verify_round(os.environ["HF_TOKEN"], a.repo, a.run,
                              a.verify_round, a.nranks))

    if not a.yes:
        raise SystemExit("recusado: DiLoCo exige 4 contas/pods -> passe --yes "
                         "(veja cloud/_diloco_launch.py e docs/AMD-USAGE.md §10)")
    if a.nranks < 4:
        raise SystemExit("DiLoCo do NCM: --nranks>=4 (cada rank = 1 conta/pod; "
                         "AMD=cloud/_diloco_launch.py, Zo=cloud/zo_diloco_launch.py)")

    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)
    plan = dict(rank=a.rank, nranks=a.nranks, rounds=a.rounds, local_steps=a.local_steps,
                bs=a.bs, lr=a.lr, outer_momentum=a.outer_momentum, outer_lr=a.outer_lr,
                repo=a.repo, run=a.run, **size)
    log("DILOCO", json.dumps(plan))
    if a.dry_run:
        log("dry-run: nada treinado, nada escrito")
        return
    if not a.no_hf and not os.environ.get("HF_TOKEN"):
        raise SystemExit("defina HF_TOKEN (media via HF)")

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    os.makedirs(a.save_dir, exist_ok=True)
    pre = "diloco/%s" % a.run

    if a.rank == 0:
        try:
            _upload(api, a.repo,
                    _json(os.path.join(a.save_dir, "_diloco_plan.json"), plan),
                    pre + "/state.json")
        except Exception as e:
            log("state.json", str(e)[:80])

    torch.manual_seed(a.seed + a.rank)     # cada rank ve ordens diferentes
    np.random.seed(a.seed + a.rank)
    torch.set_float32_matmul_precision("high")
    codes, toks = load_data(tok, a.cache_dir, a.limit,
                            tuple(x.strip() for x in a.data_prefixes.split(",") if x.strip()),
                            a.cache_tag)

    net = TX(K, SCALES, LSUM, d=a.d, nl=a.nl, nh=a.nh)
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    sd = torch.load(hf_hub_download(a.repo, a.warm, repo_type="dataset", token=tok),
                    map_location="cpu", weights_only=False)
    if a.warm_mode == "skip":
        pass
    elif sd["tx"]["tok.weight"].shape == net.state_dict()["tok.weight"].shape:
        net.load_state_dict(sd["tx"], strict=False)
        if "textcond" in sd:
            tc.load_state_dict(sd["textcond"], strict=False)
    else:
        c, t, s = partial_warm(net, tc, sd)
        log("warm slice %d/%d (%d pulados)" % (c, t, s))
    net.to(DEV).train()
    tc.to(DEV).train()

    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=bool(a.fused))
    from functools import partial
    fn, how = maybe_compile(partial(E6.loss_fn, scale_weight=a.scale_weight), a.compile)
    log("compile=%s scale_weight=%s text_drop=%g"
        % (how, a.scale_weight, a.text_drop))

    state_path = os.path.join(a.save_dir, "resume_k%d.pt" % a.rank)
    start_round, step0 = 0, 0
    outer = {}
    if a.resume_hf:
        sdr = torch.load(hf_hub_download(a.repo, a.resume_hf, repo_type="dataset",
                                         token=tok), map_location="cpu", weights_only=False)
        net.load_state_dict(sdr["tx"])
        tc.load_state_dict(sdr["textcond"])
        outer = sdr.get("outer", {}) or {}
        start_round = int(sdr.get("round", a.start_round))
        step0 = int(sdr.get("step", 0))
        log("resume-hf round %d step %d (%s)" % (start_round, step0, a.resume_hf))
    if a.resume and os.path.exists(a.resume):
        sd2 = load_state(a.resume, net, tc, opt, size)
        start_round = int(sd2.get("round", 0))
        step0 = int(sd2.get("step", 0))
        outer = sd2.get("outer", {})
        log("resume round %d step %d" % (start_round, step0))

    if start_round >= a.rounds:
        log("nada a fazer: start_round %d >= rounds %d (loop vazio)" % (start_round, a.rounds))
        return 0
    g = torch.Generator().manual_seed(a.seed + 7 * a.rank)
    step = step0
    for rnd in range(start_round + 1, a.rounds + 1):
        t_round = time.time()
        w0 = None
        if a.outer_lr != 1.0:                       # precisa do w do inicio da rodada
            w0 = {("tx", n): t.detach().float().cpu().clone() for n, t in net.state_dict().items()}
            w0.update({("textcond", n): t.detach().float().cpu().clone()
                       for n, t in tc.state_dict().items()})
        # ---- passos locais (identicos ao exp22) ----
        tw = time.time()
        for i in range(a.local_steps):
            idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
            x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
            tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
            if a.text_drop > 0:
                _m = torch.rand(tk.shape[0], generator=g).to(tk.device) < a.text_drop
                if _m.any():
                    tk = tk.clone()
                    tk[_m] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(net, tc, x, tk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            step += 1
            if (i + 1) % a.log_every == 0:
                torch.cuda.synchronize()
                now = time.time()
                sps = a.log_every / (now - tw)
                log("r%d step %d ce %.4f %.2f step/s %.1f samp/s"
                    % (rnd, step, float(loss.detach()), sps, sps * a.bs))
                tw = now
        # ---- checkpoint local ANTES de sincronizar (nada se perde) ----
        save_state(state_path, net, tc, opt, step, outer,
                   {"round": rnd, "rank": a.rank, **size})
        log("local salvo", state_path)
        if a.no_hf:
            log("no-hf: sem media (rank %d)" % a.rank)
            break
        # ---- sobe o meu estado e espera os pares ----
        mine = "%s/r%03d_k%d.pt" % (pre, rnd, a.rank)
        sync_local = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, a.rank))
        save_sync(sync_local, net, tc)
        try:
            _upload(api, a.repo, sync_local, mine)
        except Exception as e:
            log("upload falhou", str(e)[:120])
            raise DiLoCoAbort("upload rank %d" % a.rank)
        want = {"r%03d_k%d.pt" % (rnd, k) for k in range(a.nranks)}
        t0 = time.time()
        while True:
            have = _files(api, a.repo, pre)
            if "r%03d_ABORT" % rnd in have:
                raise DiLoCoAbort("rank par abortou a rodada %d" % rnd)
            miss = want - have
            if not miss:
                break
            if time.time() - t0 > a.timeout:
                log("TIMEOUT esperando %s" % sorted(miss))
                if a.rank == 0:
                    abort_local = os.path.join(a.save_dir, "_diloco_abort")
                    open(abort_local, "w").write(str(miss))
                    try:
                        _upload(api, a.repo, abort_local,
                                "%s/r%03d_ABORT" % (pre, rnd))
                    except Exception:
                        pass
                if a.on_timeout == "abort":
                    raise DiLoCoAbort("timeout rodada %d (%s)" % (rnd, sorted(miss)))
                log("on-timeout=keep: sigo com os pesos locais")
                break
            time.sleep(a.poll)
        have = _files(api, a.repo, pre)
        if want - have:
            continue
        # ---- media (rank 0) e leitura (todos) ----
        avg = "%s/r%03d_avg.pt" % (pre, rnd)
        if a.rank == 0:
            paths = []
            for k in range(a.nranks):
                p = os.path.join(a.save_dir, "r%03d_k%d.pt" % (rnd, k))
                if k != a.rank:                    # o proprio ja esta em disco
                    _download(a.repo, "%s/r%03d_k%d.pt" % (pre, rnd, k), p, tok)
                paths.append(p)
            outer = average_into(net, tc, paths, outer, w0, a.outer_lr, a.outer_momentum)
            tmp = os.path.join(a.save_dir, "r%03d_avg.pt" % rnd)
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "round": rnd, "step": step, "outer": outer, **size}, tmp)
            _upload(api, a.repo, tmp, avg)
            log("AVG rodada %d publicada" % rnd)
        else:
            t0 = time.time()
            while avg.split("/")[-1] not in _files(api, a.repo, pre):
                if time.time() - t0 > a.timeout:
                    raise DiLoCoAbort("sem media na rodada %d" % rnd)
                time.sleep(a.poll)
            p = os.path.join(a.save_dir, "r%03d_avg.pt" % rnd)
            _download(a.repo, avg, p, tok)
            sd3 = torch.load(p, map_location="cpu", weights_only=False)
            net.load_state_dict(sd3["tx"])
            tc.load_state_dict(sd3["textcond"])
            outer = sd3.get("outer", {})
            log("AVG rodada %d carregada" % rnd)
        # ---- ckpt publico (rank 0 sobe; todos salvam local, a cada save_every) ----
        if rnd % a.save_every == 0 or rnd == a.rounds:
            out = os.path.join(a.save_dir, a.out)
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "step": step, "round": rnd, "xattn": True, "aligned": True,
                        "diloco": a.nranks, **size}, out)
            if a.rank == 0:               # os 4 sao identicos apos a media
                try:
                    _upload(api, a.repo, out, "ckpt/" + a.out)
                except Exception as e:
                    log("hf", str(e)[:80])
            save_state(state_path, net, tc, opt, step, outer,
                       {"round": rnd, "rank": a.rank, **size})
            log("SAVED", a.out, "round", rnd)
        log("rodada %d ok em %.0fs" % (rnd, time.time() - t_round))
    log("DILOCO_DONE rank %d round %d step %d" % (a.rank, rnd, step))


def _json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)
    return path


# -------------------------------------------------------------------- verificacao #
def verify_round(tok, repo, run, rnd, nranks):
    """Confere no HF que `r<rnd>_avg.pt` == media dos `r<rnd>_k*.pt` (e as normas).

    Roda em qualquer pod (nao precisa de GPU): baixa os arquivos de sync (so pesos)
    e compara em float32. Devolve 0 se a media bateu (erro relativo < 1e-5).
    """
    import tempfile
    api = HfApi(token=tok)
    pre = "diloco/%s" % run
    have = _files(api, repo, pre)
    want = {"r%03d_k%d.pt" % (rnd, k) for k in range(nranks)}
    avg_name = "r%03d_avg.pt" % rnd
    miss = (want | {avg_name}) - have
    if miss:
        log("VERIFY: faltam %s" % sorted(miss))
        return 2
    d = tempfile.mkdtemp()
    acc = {}
    for k in range(nranks):
        p = _download(repo, "%s/r%03d_k%d.pt" % (pre, rnd, k),
                      os.path.join(d, "k%d.pt" % k), tok)
        sd = torch.load(p, map_location="cpu", weights_only=False)
        for part in MK:
            for name, t in sd[part].items():
                t = t.float()
                key = (part, name)
                acc[key] = t.clone() if key not in acc else acc[key] + t
        os.remove(p)
    ap = _download(repo, "%s/%s" % (pre, avg_name), os.path.join(d, "avg.pt"), tok)
    sd = torch.load(ap, map_location="cpu", weights_only=False)
    ok = True
    worst = ("", 0.0, 0.0)
    for part in MK:
        norm = 0.0
        for name, t in sd[part].items():
            mean = acc[(part, name)] / nranks
            err = float((t.float() - mean).abs().max())
            scale = max(float(mean.abs().max()), 1e-12)
            norm += float(mean.pow(2).sum())
            if err / scale > worst[2]:
                worst = ("%s/%s" % (part, name), err, err / scale)
            if err / scale > 1e-5:
                ok = False
        log("VERIFY %s: norma_L2 %.4f | pior %s abs %.3e rel %.2e"
            % (part, norm ** 0.5, worst[0], worst[1], worst[2]))
    log("VERIFY round %d step=%s round_meta=%s -> %s"
        % (rnd, sd.get("step"), sd.get("round"), "OK" if ok else "FALHOU"))
    os.remove(ap)
    for k in range(nranks):
        try:
            os.remove(os.path.join(d, "k%d.pt" % k))
        except Exception:
            pass
    return 0 if ok else 1


# ------------------------------------------------------------------- selftest #
def selftest(tok, repo="jyrrj/ncm-codes-land-pure", run="_selftest", n=4):
    """Testa o plumbing do DiLoCo (upload/list/download/media) com modelo MINUSCULO.

    Nao treina e nao precisa de 4 contas: simula 4 ranks sequencialmente no mesmo pod
    e confere que a media publicada == media das 4 copias.
    """
    import shutil
    import tempfile
    api = HfApi(token=tok)
    pre = "diloco/%s" % run
    d, nl, nh, tcnl = 64, 1, 4, 1
    torch.manual_seed(0)
    net0 = TX(K, SCALES, LSUM, d=d, nl=nl, nh=nh)
    tc0 = E6.TextCond(d=d, nh=nh, nl=tcnl)
    tmp = tempfile.mkdtemp()
    paths = []
    for k in range(n):
        net = TX(K, SCALES, LSUM, d=d, nl=nl, nh=nh)
        tc = E6.TextCond(d=d, nh=nh, nl=tcnl)
        net.load_state_dict(net0.state_dict())
        tc.load_state_dict(tc0.state_dict())
        with torch.no_grad():
            for p in list(net.parameters()) + list(tc.parameters()):
                p.add_(torch.randn_like(p) * 0.01 * (k + 1))
        pth = os.path.join(tmp, "r000_k%d.pt" % k)
        torch.save({"tx": net.state_dict(), "textcond": tc.state_dict()}, pth)
        _upload(api, repo, pth, "%s/r000_k%d.pt" % (pre, k))
        paths.append(pth)
        log("selftest: subiu k%d" % k)
    have = _files(api, repo, pre)
    want = {"r000_k%d.pt" % k for k in range(n)}
    t0 = time.time()
    while not want <= have and time.time() - t0 < 120:
        log("selftest: listando de novo (%s)" % sorted(want - have))
        time.sleep(10)
        have = _files(api, repo, pre)
    if not want <= have:
        log("selftest FALHOU: faltam %s" % sorted(want - have))
        return 1
    m_net = TX(K, SCALES, LSUM, d=d, nl=nl, nh=nh)
    m_tc = E6.TextCond(d=d, nh=nh, nl=tcnl)
    got = [os.path.join(tmp, "dl_k%d.pt" % k) for k in range(n)]
    for k in range(n):
        _download(repo, "%s/r000_k%d.pt" % (pre, k), got[k], tok)
    average_into(m_net, m_tc, got, {}, None, 1.0, 0.9)
    ok = True
    for part, mod in (("tx", m_net), ("textcond", m_tc)):
        for name, t in mod.state_dict().items():
            acc = None
            for p in got:
                s = torch.load(p, map_location="cpu", weights_only=False)[part][name].float()
                acc = s.clone() if acc is None else acc + s
            err = float((t.float() - acc / n).abs().max())
            if err > 1e-6:
                log("selftest DIFERENTE em %s/%s: %.2e" % (part, name, err))
                ok = False
    log("selftest media: %s" % ("OK (4 ranks, erro < 1e-6)" if ok else "FALHOU"))
    # ida-e-volta do arquivo da media
    avg_local = os.path.join(tmp, "r000_avg.pt")
    torch.save({"tx": m_net.state_dict(), "textcond": m_tc.state_dict()}, avg_local)
    _upload(api, repo, avg_local, "%s/r000_avg.pt" % pre)
    back = os.path.join(tmp, "dl_avg.pt")
    _download(repo, "%s/r000_avg.pt" % pre, back, tok)
    sd = torch.load(back, map_location="cpu", weights_only=False)
    rtt = max(float((sd["tx"][k].float() - m_net.state_dict()[k].float()).abs().max())
              for k in m_net.state_dict())
    log("selftest round-trip avg: erro %.2e" % rtt)
    try:
        for k in range(n):
            api.delete_file("%s/r000_k%d.pt" % (pre, k), repo_id=repo, repo_type="dataset")
        api.delete_file("%s/r000_avg.pt" % pre, repo_id=repo, repo_type="dataset")
        log("selftest: limpo no HF")
    except Exception as e:
        log("selftest: limpeza parcial (%s)" % str(e)[:80])
    for p in paths + got + [avg_local, back]:
        try:
            os.remove(p)
        except Exception:
            pass
    del shutil
    return 0 if (ok and rtt < 1e-6) else 1


if __name__ == "__main__":
    try:
        main()
    except DiLoCoAbort as e:
        log("DILOCO_ABORT", str(e))
        sys.exit(3)
