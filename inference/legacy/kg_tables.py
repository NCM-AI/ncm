"""Gera as tabelas markdown do relatorio a partir do JSON do kernel do Kaggle.

Uso: python opt/kg_tables.py opt/results/kg_out3/infer_small_cpu.json
"""
import json
import sys

try:
    sys.stdout = __import__("io").TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
except Exception:
    pass


def ms(x, nd=1):
    return ("%." + str(nd) + "f") % (x * 1e3)


def s(x, nd=2):
    return ("%." + str(nd) + "f") % x


def row(cells):
    return "| " + " | ".join(cells) + " |"


def main():
    p = sys.argv[1] if len(sys.argv) > 1 else "opt/results/kg_out2/infer_small_cpu.json"
    d = json.load(open(p, encoding="utf-8"))
    sp = d["specs"]
    print("SPECS: cpu=%s nproc=%s ram=%sGB torch=%s cap=%s threads_default=%s"
          % (sp.get("cpu_model", sp.get("cpu")), sp.get("nproc"), sp.get("ram_gb"),
             sp.get("torch"), sp.get("cpu_capability"), sp.get("torch_threads_default")))
    V = {v["name"]: v for v in d["variants"]}
    print("\nvariantes:", ", ".join(V))

    # ---------- tabela por etapa ----------
    pick = [n for n in ("base_cfg_t2", "base_cfg_t4", "fast_t4_subpix",
                        "fast_t4_compile", "fast_t4_1x", "fast_t4_compile_1x") if n in V]
    stages = ["text"] + [str(i) for i in range(7)] + ["total_gen", "decode"]
    print("\n### etapa x variante (s, media +- desvio)\n")
    print(row(["etapa"] + [n for n in pick]))
    print(row(["---"] * (len(pick) + 1)))
    for st in stages:
        cells = [st]
        for n in pick:
            r = V[n]["rows"].get(st)
            cells.append("—" if not r else "%s ± %s" % (s(r["mean"]), s(r["std"])))
        print(row(cells))
    e2e = {}
    for n in pick:
        g, dd = V[n]["rows"]["total_gen"], V[n]["rows"]["decode"]
        e2e[n] = g["mean"] + dd["mean"]
        cells = [n, s(g["mean"]), s(g["mean"] + dd["mean"])]
        print("  %-20s gen %s s | decode %s s | e2e %s s"
              % (n, s(g["mean"]), s(dd["mean"]), s(e2e[n])))
    if "base_cfg_t2" in e2e:
        print("\nganhos (e2e) vs base_cfg_t2 = %s s:" % s(e2e["base_cfg_t2"]))
        for n in pick:
            print("  %-22s %.2fx" % (n, e2e["base_cfg_t2"] / e2e[n]))

    # ---------- ablacao ----------
    print("\n### ablacao\n")
    print(row(["variante", "threads", "CFG", "gen (s)", "decode (s)", "e2e (s)", "vs base_t2"]))
    print(row(["---"] * 7))
    for n, v in V.items():
        g, dd = v["rows"]["total_gen"], v["rows"]["decode"]
        base = (e2e.get("base_cfg_t2") or 1.0)
        print(row([n, str(v.get("threads")), "sim" if v.get("cfg", True) else "não",
                   s(g["mean"]), s(dd["mean"]), s(g["mean"] + dd["mean"]),
                   "%.2fx" % (base / (g["mean"] + dd["mean"]))]))

    # ---------- probes ----------
    pr = d.get("probes") or {}
    if pr:
        print("\n### sondas (escala 64x64, B=2, L=5462)\n")
        for k in sorted(pr):
            v = pr[k]
            if isinstance(v, dict) and "mean" in v:
                print("- `%s`: %s s" % (k, s(v["mean"])))
            elif k == "attn_kernels":
                for kk, vv in v.items():
                    print("- `%s`: %d chamadas, %s s" % (kk, vv["calls"], s(vv["self_ms"] / 1e3)))
            else:
                print("- `%s`: %s" % (k, str(v)[:120]))

    # ---------- quant ----------
    q = d.get("quant") or {}
    if q:
        print("\n### int8 / compile\n")
        print(row(["experimento", "gen (s)", "decode (s)", "qualidade"]))
        print(row(["---"] * 4))
        for k in ("fp32_gen", "fp32_decode", "gen_int8", "dec_int8", "dec_compile"):
            v = q.get(k)
            if not isinstance(v, dict):
                continue
            st = v.get("s") or {}
            ql = []
            for kk in ("psnr_db", "code_match", "img_psnr_db_vs_fp32", "max_abs_d"):
                if kk in v:
                    ql.append("%s=%s" % (kk, v[kk] if not isinstance(v[kk], float)
                                         else round(v[kk], 3)))
            print(row([k, s(st["mean"]) if st else "—",
                       s(st["mean"]) if (st and "dec" in k) else "—",
                       ", ".join(ql) or "erro: " + str(v.get("error", ""))[:60]]))

    # ---------- profiler ----------
    for k, title in (("gen_ops", "geração (1 passe) — ops"), ("dec_ops", "decoder VQ — ops")):
        tab = (d.get("prof") or {}).get(k)
        if tab:
            print("\n### %s\n```\n%s```" % (title, tab))


if __name__ == "__main__":
    main()
