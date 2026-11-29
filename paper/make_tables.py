"""Build every number in draft.md from the result JSONs (paper/inputs/, read-only copies).

Run: python3 make_tables.py  -> writes tables.md.  If a number in draft.md disagrees with tables.md,
tables.md (i.e. the JSON) is right.
"""
import json
from pathlib import Path

import numpy as np

IN = Path(__file__).resolve().parent / "inputs"
OUT = Path(__file__).resolve().parent / "tables.md"
L = []
pc = lambda x: "—" if x is None else f"{100 * x:.1f}"


def load(f):
    p = IN / f
    return json.load(open(p)) if p.exists() else None


def t_three_domain(t):
    L.append("## T1. Three synthetic domains (track7_cash.json, 3 seeds x 3 domains x 60 test items)\n")
    L.append("| condition | mean acc A/B/C | 95% CI (seeds) | general G |")
    L.append("|---|---|---|---|")
    for k, v in t["aggregate"].items():
        a = v.get("avg_abc") or next(iter(v.values()))
        g = v.get("G", {}).get("mean")
        L.append(f"| {k} | {pc(a['mean'])} | [{pc(a['ci95'][0])}, {pc(a['ci95'][1])}] | {pc(g)} |")
    L.append("\nPaired comparisons (items pooled over seeds, exact McNemar):\n")
    L.append("| comparison | acc a | acc b | diff | p |")
    L.append("|---|---|---|---|---|")
    for k, c in t["comparisons_pooled_over_seeds"].items():
        L.append(f"| {k} | {pc(c['acc_a'])} | {pc(c['acc_b'])} | {100 * c['diff']:+.1f} | {c['mcnemar_p']:.1e} |")
    L.append("")


def t_scaling(d, name):
    L.append(f"## T2{name}. Scaling N (cash_scaling{'_confirm' if name == 'b' else ''}.json, seeds {d['seeds']})\n")
    cols = ["merged", "merged_constrained", "cash", "hybrid", "base_constrained", "oracle", "free_valid_rate", "pseudo_label_acc"]
    L.append("| method:N | " + " | ".join(cols) + " | gated |")
    L.append("|---" * (len(cols) + 2) + "|")
    tau = d.get("gate", {}).get("tau", 0.9)
    gated_gain = []
    for key, agg in d["aggregate"].items():
        g = []
        for s in d["per_seed"].values():
            c = s["by_N"][key]
            g.append(c["cash"] if c["free_valid_rate"] < tau else c["merged"])
            gated_gain.append(g[-1] - c["merged"])
        L.append(f"| {key} | " + " | ".join(pc(agg[c]["mean"]) for c in cols) + f" | {pc(float(np.mean(g)))} |")
    L.append(f"\nGate tau={tau}: gated - merged, mean over {len(gated_gain)} (method,N,seed) cells = "
             f"{100 * np.mean(gated_gain):+.1f}pp; min = {100 * min(gated_gain):+.1f}pp.")
    L.append("Hypotheses: " + json.dumps(d["hypotheses"], ensure_ascii=False) + "\n")


def t_mech(m):
    v = m["hypotheses"]["_values"]
    L.append("## T3. Mechanism at N=10 (cash_mech.json, 3 seeds x 2 methods x 10 domains x 40 items)\n")
    L.append("| quantity | base | expert | merged | CASH |")
    L.append("|---|---|---|---|---|")
    L.append(f"| linear probe (last prompt token) | {pc(v['base_probe'])} | {pc(v['expert_probe'])} | {pc(v['merged_probe'])} | {pc(v['cash_probe'])} |")
    L.append(f"| free generation | — | — | {pc(v['merged_free'])} | {pc(v['cash_free'])} |")
    L.append(f"| label-constrained decoding | {pc(v['base_constrained'])} | {pc(v['expert_constrained'])} | {pc(v['merged_constrained'])} | {pc(v['cash_constrained'])} |")
    L.append(f"\nmerged errors that are format-invalid: {pc(v['merged_err_format_frac'])}%; "
             f"probability mass on valid label first tokens: {pc(v['merged_valid_label_mass'])}%; "
             f"gold first token is top-1: {pc(v['merged_gold_top1_rate'])}%.")
    for k in ("_mcnemar_base_vs_merged_probe", "_mcnemar_base_vs_merged_constrained"):
        L.append(f"{k}: " + "; ".join(f"{meth} {pc(r['acc_a'])}->{pc(r['acc_b'])} p={r['p']:.1e}" for meth, r in m["hypotheses"][k].items()))
    ns = m["hypotheses"].get("_secondary_non_saturated_cells")
    if ns:
        L.append(f"Non-saturated cells only ({ns['n_non_saturated']}/{ns['n_cells']}): base probe {pc(ns['base_probe'])}, "
                 f"expert {pc(ns['expert_probe'])}, merged {pc(ns['merged_probe'])}.")
    H = {k: v for k, v in m["hypotheses"].items() if not k.startswith("_")}
    L.append("Hypotheses: " + json.dumps(H) + "\n")


def t_latebind(lb):
    L.append("## T4. Late binding (cash_latebind.json)\n")
    H = lb.get("hypotheses", {})
    L.append("Hypotheses: " + json.dumps(H, ensure_ascii=False)[:2000] + "\n")


def t_real(lb, rm):
    """T5: real data, 8 datasets x 2 seeds x 200 (cash_latebind_real + cash_regmean_real; same experts and items)."""
    rows = [("own everywhere", lb["table"]["every:own:free"]),
            ("RegMean cache -> own", None, "rm->own"), ("router-free over RegMean cache", None, "router_free(rm)"),
            ("router-free, full reads", lb["table"]["rf:full:mass"]),
            ("avg cache -> own", lb["table"]["late:avg:k3:free"]), ("TA0.4 cache -> own", lb["table"]["late:ta0.4:k3:free"]),
            ("wrong-expert cache -> own", lb["table"]["late:wrong:k3:free"]), ("base cache -> own", lb["table"]["late:base:k3:free"]),
            ("router-free over base cache", lb["table"]["rf:base:mass"]),
            ("RegMean model, correct-dataset labels", None, "rm_everywhere:cons"),
            ("RegMean model, union of labels", None, "rm_everywhere:union_cons"), ("RegMean model, free", None, "rm_everywhere:free")]
    doms = lb["per_seed"][str(lb["seeds"][0])]["domains"]
    L.append("## T5. Real data (8 datasets x 2 seeds x 200 = 3,200 items; k=3)\n")
    L.append("| arm | pooled | " + " | ".join(doms) + " |")
    L.append("|---|---|" + "---|" * len(doms))
    for r in rows:
        if r[1] is not None:
            pooled, per = r[1]["pooled"]["rate"], [r[1]["per_dataset"][d] for d in doms]
        else:
            fl = [rm["per_seed"][str(s)]["flags"][r[2]] for s in rm["seeds"]]
            per = [sum(sum(f[j]) for f in fl) / sum(len(f[j]) for f in fl) for j in range(len(doms))]
            pooled = sum(sum(sum(x) for x in f) for f in fl) / sum(sum(len(x) for x in f) for f in fl)
        L.append(f"| {r[0]} | {pooled*100:.1f} | " + " | ".join(f"{x*100:.1f}" for x in per) + " |")
    L.append("\nHRL: " + json.dumps(lb["hypotheses"]) + "\n\nHGR: " + json.dumps(rm["hypotheses"]) + "\n")


def main():
    L.append("# Tables (generated by make_tables.py — do not edit by hand)\n")
    if (t := load("track7_cash.json")):
        t_three_domain(t)
    if (d := load("cash_scaling.json")):
        t_scaling(d, "a")
    if (d := load("cash_scaling_confirm.json")):
        t_scaling(d, "b")
    if (m := load("cash_mech.json")):
        t_mech(m)
    if (lb := load("cash_latebind.json")):
        t_latebind(lb)
    if (lr := load("cash_latebind_real.json")) and (rr := load("cash_regmean_real.json")):
        t_real(lr, rr)
    for f in ("cash_real.json", "cash_scale_model.json"):  # cancelled 2026-11-14 by the user's stop; not part of the paper
        if not (IN / f).exists():
            L.append(f"- NOT RUN (cancelled 2026-11-14): {f}")
    for f in ("cash_lbe.json", "cash_regmean_union.json", "cash_doccache.json", "genqa_latebind.json"):
        if not (IN / f).exists():
            L.append(f"- PENDING: {f} not yet available.")
    OUT.write_text("\n".join(L) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
