"""Figures 8-9 (real data and generative experts), from paper/inputs/*.json only.  Writes paper/fig/fig8_*, fig9_*.
Run with any Python that has matplotlib + numpy (the MacBook's ai-problem-generator venv was used on 2026-11-17)."""
import json

import numpy as np

from make_figures import C, IN, plt, save

RM = "#1a5276"


def cells(d, key, seeds=None):
    seeds = [str(s) for s in (seeds or d["seeds"])]
    nd = len(d["per_seed"][seeds[0]]["domains"])
    return [np.array(d["per_seed"][s]["flags"][key][j], float) for s in seeds for j in range(nd)]


def cluster_ci(cl, B=4000, seed=0):
    r = np.random.default_rng(seed)
    m = len(cl)
    bs = [np.concatenate([cl[i] for i in r.integers(0, m, m)]).mean() for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])


def fig_real():
    """Real classification, 8 datasets x 2 seeds x 200, at 0.5B and 1.5B: accuracy by arm with cluster CIs."""
    small = json.load(open(IN / "cash_regmean_real.json"))
    big = json.load(open(IN / "cash_regmean_real_qwen2.5-1.5b-instruct.json"))
    arms = [("expert reads\nwhole prompt", "own", C["oracle"]),
            ("RegMean cache\n→ expert", "rm->own", RM),
            ("RegMean cache,\nno router", "router_free(rm)", "#5dade2"),
            ("avg cache\n→ expert", "avg->own", C["avg"]),
            ("base cache\n→ expert", "base->own", C["base"]),
            ("RegMean model,\ncorrect labels", "rm_everywhere:cons", C["mc"]),
            ("RegMean model,\nfree", "rm_everywhere:free", C["merged"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, d, title in ((axes[0], small, "Qwen2.5-0.5B-Instruct"), (axes[1], big, "Qwen2.5-1.5B-Instruct")):
        for i, (lab, k, col) in enumerate(arms):
            cl = cells(d, k)
            m = np.concatenate(cl).mean()
            lo, hi = cluster_ci(cl)
            ax.bar(i, 100 * m, color=col, width=0.7, label=lab.replace("\n", " "))
            ax.errorbar(i, 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], color="k", capsize=2, lw=0.8)
            ax.text(i, 100 * m + 100 * (hi - m) + 1.2, f"{100 * m:.1f}", ha="center", fontsize=6.5)
        ax.axhline(100 * np.concatenate(cells(d, "own")).mean(), color=C["oracle"], ls=":", lw=0.8)
        ax.set_xticks([])
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("accuracy (%), 3,200 paired items")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Real data (8 datasets, EN+KO): the merged adapter reads well but answers badly\n"
                 "error bars: cluster bootstrap over 16 (seed, dataset) cells", fontsize=8.5, y=1.06)
    save(fig, "fig8_real_data")


def fig_genqa():
    """Generative experts (6 tasks), confirm seeds: STRICT accuracy by arm and task; merged-model content-only overlay."""
    d = json.load(open(IN / "genqa_latebind.json"))
    rea = json.load(open(IN / "genqa_reanalysis.json"))
    tasks, conf = d["gated_tasks"], [str(s) for s in d["confirm"]]
    names = {"squad": "SQuAD", "korquad": "KorQuAD", "klue_mrc": "KLUE-MRC", "conll_org": "CoNLL\nORG",
             "wikiann_per": "WikiANN\nPER", "klue_loc": "KLUE\nLOC"}
    arms = [("expert reads whole prompt", "own", C["oracle"]), ("RegMean cache → expert", "late:rm", RM),
            ("base cache → expert", "late:base", C["base"]), ("RegMean model (no expert)", "every:rm", C["merged"])]
    acc = lambda k, t: 100 * np.mean([r["strict"] for s in conf for r in d["per_seed"][s]["results"][k][tasks.index(t)]])
    pooled = lambda k: 100 * np.mean([r["strict"] for s in conf for x in d["per_seed"][s]["results"][k] for r in x])
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    groups = tasks + ["all"]
    x = np.arange(len(groups))
    w = 0.2
    for j, (lab, k, col) in enumerate(arms):
        ys = [acc(k, t) for t in tasks] + [pooled(k)]
        ax.bar(x + (j - 1.5) * w, ys, w, color=col, label=lab)
    ax.set_xticks(x, [names[t] for t in tasks] + ["all six\n(2,400 items)"], fontsize=7)
    ax.set_ylabel("exact match, own format (%)")
    ax.set_ylim(0, 100)
    agn = rea["sep_agnostic"]["every:rm"] * 100
    ax.plot([x[-1] + 1.5 * w - w / 2, x[-1] + 1.5 * w + w / 2], [agn, agn], color="k", lw=1.2)
    ax.text(x[-1] + 1.5 * w + w / 2 + 0.03, agn, f"{agn:.1f}: same answers,\nformat ignored", fontsize=6, va="center")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Generative experts, no label set (confirm seeds 1–2): a RegMean cache matches the experts;\n"
                 "the RegMean model loses ~6pp to format mixing and ~9pp in content", fontsize=8)
    save(fig, "fig9_generative")


if __name__ == "__main__":
    fig_real()
    fig_genqa()
    print("ok fig8/fig9")
