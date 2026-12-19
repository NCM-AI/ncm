"""Render opt/results/t4_5x_r*/results/t4_5x.json as markdown tables for docs/GOAL-5X.md.

Usage: python opt/t4_5x_report.py <path-to-t4_5x.json>
(Pure formatting of measured numbers -- nothing is estimated.)
"""
import json
import sys


def main(path):
    d = json.load(open(path, encoding="utf-8"))
    print("gpu:", d.get("gpu"), "sm:", d.get("sm"), "torch:", d.get("torch"),
          "N:", d.get("N"), "total_s:", d.get("total_s"))
    print("sdpa flags before:", d.get("sdpa_flags_before"))
    print("sdpa probe ms:", d.get("sdpa_probe_ms"))
    print("subpix check maxabs/psnr:", d.get("subpix_max_abs_err"), d.get("subpix_psnr"))
    print("last_pass ms:", d.get("last_pass_ms"))
    print("per_scale_s:", d.get("per_scale_s"))
    print("flops_analytic:", d.get("flops_analytic"))
    print("code_equiv_vs_prod_cfg1:", d.get("code_equiv_vs_prod_cfg1"))
    print("model:", json.dumps(d.get("model", {}), ensure_ascii=False))
    v = d.get("variants", {})
    b_task = v.get("base_task_cfg2_math_full512", {}).get("e2e_s", {}).get("mean")
    b_mem = v.get("base_cfg2_memeff_full512", {}).get("e2e_s", {}).get("mean")
    print("\nbase_task (math, fp16 dec) e2e =", b_task, " base_memeff (fp16 dec) e2e =", b_mem)
    print("\n| variant | cfg | skip | sdpa | encoder | decoder | gen (s) | dec (s) | e2e (s) "
          "| x vs task | x vs mem_eff | PSNR cfg2 | PSNR cfg1 | CLIPimg cfg2 | CLIPtxt | peak GB | codes cfg1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for n, r in v.items():
        rows.append((n, r.get("e2e_s", {}).get("mean"), r))
    for n, e, r in sorted(rows, key=lambda t: (t[1] is None, t[1] if t[1] else 0)):
        if e is None:
            print("| `%s` | FAIL | %s |" % (n, str(r.get("error", ""))[:200].replace("\n", " ").replace("|", "/")))
            continue
        x1 = round(b_task / e, 2) if b_task else "-"
        x2 = round(b_mem / e, 2) if b_mem else "-"
        print("| `%s` | %s | %s | %s | %s | %s | %.3f | %.3f | %.3f | %s | %s | %s | %s | %s | %s | %s | %s |"
              % (n, r.get("cfg"), r.get("skip", "-"), r.get("sdpa", "mem_eff"),
                 r.get("enc"), r.get("decoder"),
                 r["gen_s"]["mean"], r["dec_s"]["mean"], e, x1, x2,
                 r.get("psnr_vs_cfg2"), r.get("psnr_vs_cfg1"), r.get("clip_img_vs_cfg2"),
                 r.get("clip_txt"), r.get("peak_gb"), r.get("code_match_vs_cfg1")))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "opt/results/t4_5x_r5/results/t4_5x.json")
