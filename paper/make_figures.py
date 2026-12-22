"""Figures for the draft, from paper/inputs/*.json only.  Writes paper/fig/*.png (+ .pdf)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN, FIG = HERE / "inputs", HERE / "fig"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"oracle": "#222222", "merged": "#c0392b", "mc": "#e67e22", "cash": "#2471a3", "base": "#7f8c8d", "avg": "#1e8449"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_scaling():
    d = json.load(open(IN / "cash_scaling_confirm.json"))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for ax, meth in zip(axes, ("linear", "symmetric_svd")):
        Ns = d["Ns"]
        get = lambda c: [100 * d["aggregate"][f"{meth}:{n}"][c]["mean"] for n in Ns]
        ax.plot(Ns, get("oracle"), "--", color=C["oracle"], label="single expert (oracle routing)")
        ax.plot(Ns, get("merged"), "o-", color=C["merged"], label="merged, free generation")
        ax.plot(Ns, get("merged_constrained"), "s-", color=C["mc"], label="merged + label constraint")
        ax.plot(Ns, get("cash"), "^-", color=C["cash"], label="CASH (0 labels, no constraint)")
        ax.plot(Ns, get("base_constrained"), ":", color=C["base"], label="base + label constraint")
        ax.set_title({"linear": "linear merge", "symmetric_svd": "SVD merge"}[meth], fontsize=8)
        ax.set_xlabel("number of merged experts N")
        ax.set_xticks(Ns)
    axes[0].set_ylabel("accuracy (%)")
    axes[1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Merging collapses the output interface; constraint or CASH restores it (confirm seeds 2–3)", fontsize=9, y=1.04)
    save(fig, "fig1_scaling")


def fig_mech():
    v = json.load(open(IN / "cash_mech.json"))["hypotheses"]["_values"]
    rows = [("linear probe", [v["base_probe"], v["expert_probe"], v["merged_probe"], v["cash_probe"]]),
            ("constrained", [v["base_constrained"], v["expert_constrained"], v["merged_constrained"], v["cash_constrained"]]),
            ("free gen.", [np.nan, np.nan, v["merged_free"], v["cash_free"]])]
    labels, cols = ["base", "own expert", "merged", "CASH"], [C["base"], C["oracle"], C["merged"], C["cash"]]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    x = np.arange(len(rows))
    for j in range(4):
        ax.bar(x + (j - 1.5) * 0.2, [100 * r[1][j] for r in rows], 0.2, color=cols[j], label=labels[j])
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper right", bbox_to_anchor=(1, 1.15))
    ax.set_title("N=10: knowledge is linearly decodable everywhere; merging breaks the readout", fontsize=8, pad=18)
    save(fig, "fig2_mechanism")


def fig_cost():
    d = json.load(open(IN / "cash_latebind.json"))
    t, c = d["table"], d["cost_token_forwards"]
    acc = lambda k: 100 * t[k]["confirm"]["rate"]
    one, sep, shared = c["token_forwards_one_expert"], c["token_forwards_all_10_experts_separately"], c["token_forwards_all_10_experts_shared_cache"]
    pts = [  # (label, cost, acc, colour, needs router?)
        ("oracle routing\n(router given)", one, acc("every:own:free"), C["oracle"], True),
        ("base cache → own expert\n(router given)", one, acc("late:base:k3:free"), C["base"], True),
        ("merged cache → own expert\n(router given)", one, acc("late:avg:k3:free"), C["avg"], True),
        ("merged model + constraint", one, acc("every:avg:cons"), C["mc"], False),
        ("all 10 experts, full prompt each\n(label-mass select)", sep, acc("rf:full:mass"), C["oracle"], False),
        ("all 10 on base cache", shared, acc("rf:base:mass"), C["base"], False),
        ("all 10 on merged cache", shared, acc("rf:avg:mass"), C["avg"], False),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for lab, x, y, col, r in pts:
        ax.scatter(x, y, s=40, color=col, marker="o" if r else "D", zorder=3)
        ax.annotate(lab, (x, y), xytext=(6, -3), textcoords="offset points", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlabel("token forwards per query (log)")
    ax.set_ylabel("accuracy (%)  [confirm, n=800]")
    ax.set_xlim(15, 900)
    ax.set_title("Cost vs accuracy: ● needs a router, ◆ router-free", fontsize=8)
    save(fig, "fig3_cost_accuracy")


def fig_cells():
    d = json.load(open(IN / "cash_latebind.json"))
    conf = [str(s) for s in d["confirm_seeds"]]
    rows = []
    for s in conf:
        F = d["per_seed"][s]["flags"]
        for i, dom in enumerate(d["per_seed"][s]["domains"]):
            m = lambda k: 100 * float(np.mean(F[k][i]))
            rows.append((f"{dom}/s{s}", m("every:own:free"), m("late:base:k3:free"), m("late:avg:k3:free")))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    x = np.arange(len(rows))
    ax.plot(x, [r[1] for r in rows], "k_", ms=10, mew=2, label="own expert (oracle)")
    ax.scatter(x - 0.12, [r[2] for r in rows], s=14, color=C["base"], label="base cache → own")
    ax.scatter(x + 0.12, [r[3] for r in rows], s=14, color=C["avg"], label="merged cache → own")
    ax.axvline(next(i for i, r in enumerate(rows) if r[1] >= 80) - 0.5, color="#bbb", lw=0.8, ls=":")
    ax.set_xticks(x, [r[0] for r in rows], rotation=70, fontsize=6)
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("Per (domain, seed) cell, confirm split; right of the dotted line: own expert >= 80%", fontsize=8)
    save(fig, "fig4_cells")


if __name__ == "__main__":
    for f in (fig_scaling, fig_mech, fig_cost, fig_cells):
        f()
        print("ok", f.__name__)


def fig_encoders():
    """Accuracy by prefix encoder (confirm split), item Wilson CI + (seed,domain) cluster-bootstrap CI."""
    import random
    d = json.load(open(IN / "cash_latebind.json"))
    conf = [str(s) for s in d["confirm_seeds"]]
    keys = [("own (oracle)", "every:own:free", C["oracle"]), ("avg (merged*)", "late:avg:k3:free", C["avg"]),
            ("ssvd (expl.)", "late:ssvd:k3:free", "#58d68d"), ("base", "late:base:k3:free", C["base"]),
            ("wrong expert", "late:wrong:k3:free", C["merged"])]
    rng = random.Random(0)
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for i, (lab, k, col) in enumerate(keys):
        cl = [np.array(dom, float) for s in conf for dom in d["per_seed"][s]["flags"][k]]
        allf = np.concatenate(cl)
        boots = [np.concatenate([cl[rng.randrange(len(cl))] for _ in cl]).mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        w = d["table"][k]["confirm"]["ci95"]
        ax.bar(i, 100 * allf.mean(), color=col, width=0.6)
        ax.errorbar(i - 0.1, 100 * allf.mean(), yerr=[[100 * (allf.mean() - w[0])], [100 * (w[1] - allf.mean())]], color="k", capsize=2, lw=1)
        ax.errorbar(i + 0.1, 100 * allf.mean(), yerr=[[100 * (allf.mean() - lo)], [100 * (hi - allf.mean())]], color="#888", capsize=2, lw=1)
        ax.text(i, 2, f"{100 * allf.mean():.1f}", ha="center", fontsize=7, color="white")
    ax.set_xticks(range(len(keys)), [k[0] for k in keys], fontsize=7)
    ax.set_ylabel("accuracy (%)  [confirm, n=800]")
    ax.set_title("Prefix encoder → own expert reads last k=3 tokens\nblack: item Wilson CI · grey: cluster-bootstrap CI", fontsize=8)
    save(fig, "fig5_encoders")


def fig_domains():
    d = json.load(open(IN / "cash_latebind.json"))
    conf = [str(s) for s in d["confirm_seeds"]]
    enc = [("own", "every:own:free", C["oracle"]), ("base", "late:base:k3:free", C["base"]),
           ("avg", "late:avg:k3:free", C["avg"]), ("ssvd", "late:ssvd:k3:free", "#58d68d")]
    acc = {}
    for s in conf:
        for i, dom in enumerate(d["per_seed"][s]["domains"]):
            for lab, k, _ in enc:
                acc.setdefault(dom, {}).setdefault(lab, []).extend(d["per_seed"][s]["flags"][k][i])
    doms = sorted(acc, key=lambda x: np.mean(acc[x]["own"]) - np.mean(acc[x]["avg"]), reverse=True)
    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    x = np.arange(len(doms))
    for j, (lab, _, col) in enumerate(enc):
        ax.bar(x + (j - 1.5) * 0.2, [100 * np.mean(acc[dm][lab]) for dm in doms], 0.2, color=col, label=lab)
    ax.set_xticks(x, doms, fontsize=7)
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Per domain (confirm seeds pooled), sorted by oracle − merged-cache gap", fontsize=8)
    save(fig, "fig6_domains")


if __name__ == "__main__":
    fig_encoders()
    fig_domains()
    print("ok fig5/fig6")


def fig_ksweep():
    d = json.load(open(IN / "cash_latebind_k.json"))
    ps = d["per_seed"]
    frac = d["fraction_of_prompt_tokens_reread_by_expert"]
    ks = d["ks"]
    fx = [frac[f"k{k}"] for k in ks]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for ax, seeds, title in ((axes[0], ["2", "3"], "confirm seeds 2–3"), (axes[1], ["0", "1", "2", "3"], "all seeds 0–3")):
        m = lambda k: 100 * np.mean(np.concatenate([np.array(x, float) for s in seeds for x in ps[s]["flags"][k]]))
        ax.axhline(m("own"), color=C["oracle"], ls="--", lw=1, label="own expert reads everything")
        for enc, col, mk, lab in (("rm", "#1a5276", "o", "RegMean cache"), ("ssvd", "#58d68d", "^", "SVD-merge cache"),
                                  ("avg", C["avg"], "s", "average-merge cache"), ("base", C["base"], "D", "base-model cache")):
            ax.plot([100 * f for f in fx], [m(f"{enc}:k{k}") for k in ks], "-", marker=mk, color=col, label=lab, ms=3)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("% of prompt tokens re-read by the expert")
    axes[0].set_ylabel("accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("How much of the prompt must the expert re-read? (exploratory k sweep)", fontsize=9, y=1.04)
    save(fig, "fig7_ksweep")
