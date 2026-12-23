"""The seven figures of peerj/main.tex, from inputs/*.json only (2026-12-23).  Writes peerj/fig/fig1..fig7 as PDF.
Colour follows the entity in every figure: expert = ink, RegMean cache = blue, base cache = orange, average cache = aqua,
RegMean model used alone = violet; marker shape repeats the coding for greyscale print.
Run: uv run --with matplotlib --with numpy python make_figures_peerj.py   (after robust_stats.py and reanalyze_ksweep.py)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

H = Path(__file__).resolve().parent
IN, FIG = H / "inputs", H / "peerj" / "fig"
FIG.mkdir(parents=True, exist_ok=True)
INK, SEC, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#c2c2c2"
RM, BASE, AVG, MOD = "#257de0", "#f47230", "#00b894", "#6a4ce2"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS, "axes.labelcolor": SEC,
                     "xtick.color": SEC, "ytick.color": INK, "text.color": INK, "axes.axisbelow": True})
load = lambda n: json.load(open(IN / n))  # noqa: E731
SIZES = (("0.5B", "cash_regmean_real.json"), ("1.5B", "cash_regmean_real_qwen2.5-1.5b-instruct.json"), ("7B", "cash_regmean_real_qwen2.5-7b-instruct.json"))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    plt.close(fig)
    print("ok", name)


def method():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))
    cols = ["#191919", "#6b6b6b", "#a8a8a8"]  # three experts
    x0, w, tail = 0.0, 5.0, 1.0

    def row(ax, y, pre, suf, lab_pre="", share=False):
        ax.add_patch(Rectangle((x0, y), w, 0.62, fc=pre, ec="white", lw=1.2))
        if lab_pre:
            ax.text(x0 + w / 2, y + 0.31, lab_pre, ha="center", va="center", color="white", fontsize=7.6)
        if suf:
            ax.add_patch(Rectangle((x0 + w, y), tail, 0.62, fc=suf, ec="white", lw=1.2))

    ax = axes[0]
    for i, c in enumerate(cols):
        row(ax, 2.4 - 1.1 * i, c, c, f"read by expert {i + 1}")
        ax.text(6.25, 2.71 - 1.1 * i, "answer", va="center", fontsize=7.6)
    ax.set_title("(a) No sharing", loc="left", fontsize=9, fontweight="bold")
    ax.text(0, -0.45, "N prefills, N caches", fontsize=8, color=SEC)
    for ax, c, lab, t, foot in ((axes[1], BASE, "written by the base", "(b) Base-cache reuse", "1 prefill, 1 cache"),
                                (axes[2], RM, "written by the merge", "(c) Merged encoder (this work)", "1 prefill, 1 cache, 1 extra adapter")):
        row(ax, 1.3, c, None, lab)
        for i, e in enumerate(cols):
            y = 2.4 - 1.1 * i
            ax.add_patch(Rectangle((x0 + w + 0.55, y), tail, 0.62, fc=e, ec="white", lw=1.2))
            ax.add_patch(FancyArrowPatch((x0 + w + 0.03, 1.61), (x0 + w + 0.55, y + 0.31), arrowstyle="-", color=AXIS, lw=1))
            ax.text(6.8, y + 0.31, "answer", va="center", fontsize=7.6)
        ax.set_title(t, loc="left", fontsize=9, fontweight="bold")
        ax.text(0, -0.45, foot, fontsize=8, color=SEC)
    axes[2].text(6.05, 3.17, "last $k$ tokens,\nexpert $i$", ha="center", va="bottom", fontsize=7, color=SEC)
    axes[1].text(6.05, 3.17, "last $k$ tokens,\nexpert $i$", ha="center", va="bottom", fontsize=7, color=SEC)
    for ax in axes:
        ax.set_xlim(-0.1, 8.1)
        ax.set_ylim(-0.7, 3.9)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig1_method")


def summary():
    R = load("robust_stats.json")
    rows = []
    for g, fmt, a, b in (("Expert re-reads 3 tokens\n8 classification datasets", "cls {}", "base cache vs own", "HGR.1 RegMean cache vs own"),
                         ("Expert re-reads 3 tokens\n6 open-output tasks", "gen {}", "base cache vs own", "HQ.2 RegMean cache vs own")):
        rows.append((g, [(s, R[fmt.format(s)][a], R[fmt.format(s)][b]) for s in ("0.5B", "1.5B", "7B")]))
    neg = lambda c: {"diff": -c["diff"], "dataset_t_ci": [-c["dataset_t_ci"][1], -c["dataset_t_ci"][0]]}  # noqa: E731
    L = []
    for n, lab in (("0", "gold only"), ("1024", "1,024 tok."), ("2048", "2,048 tok.")):
        v = R[f"long {n}"]
        own_rm = v["RegMean cache vs own (HL.3)"]
        L.append((lab, R[f"long {n}"]["base cache vs own"], own_rm))
    rows.append(("Expert re-reads its question\n3 document-QA tasks, 0.5B", L))
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    y, ticks, labs = 0, [], []
    for g, items in rows:
        ax.text(-21.2, y + 1, g, fontsize=8, va="center", ha="left", fontweight="bold")
        for lab, a, b in items:
            for c, col, mk, dy in ((a, BASE, "D", -0.17), (b, RM, "o", 0.17)):
                lo, hi = c["dataset_t_ci"]
                ax.plot([lo, hi], [y + dy] * 2, color=col, lw=1.6, solid_capstyle="round")
                ax.plot(c["diff"], y + dy, mk, color=col, ms=5.5 if mk == "D" else 6.5, mec="white", mew=0.8)
            ticks.append(y)
            labs.append(lab)
            y += 1
        y += 0.6
    ax.axvline(0, color=INK, lw=0.9)
    ax.axvline(-3, color=SEC, lw=0.9, ls=(0, (4, 3)))
    ax.text(-3.1, -0.72, "registered 3-point margin", fontsize=7, color=SEC, ha="right", va="center")
    ax.text(0.1, -0.72, "expert reads everything", fontsize=7, color=SEC, ha="left", va="center")
    ax.set_yticks(ticks, labs)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -1.0)
    ax.set_xlim(-11.5, 6)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("accuracy minus the expert that reads the whole prompt (points)")
    h = [plt.Line2D([], [], color=RM, marker="o", ms=6.5, mec="white", label="RegMean cache → expert"),
         plt.Line2D([], [], color=BASE, marker="D", ms=5.5, mec="white", label="base-model cache → expert")]
    ax.legend(handles=h, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.3, -0.14), ncol=2)
    save(fig, "fig2_summary")


def scaling():
    d = load("cash_scaling_confirm.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, meth, t in zip(axes, ("linear", "symmetric_svd"), ("Linear merge", "SVD merge")):
        Ns = d["Ns"]
        get = lambda c: [100 * d["aggregate"][f"{meth}:{n}"][c]["mean"] for n in Ns]  # noqa: E731,B023
        for c, st, col, lab in (("oracle", "--", INK, "own expert (perfect routing)"), ("merged", "o-", MOD, "merged model, free generation"),
                                ("merged_constrained", "s-", RM, "merged model, label constraint"), ("cash", "^-", AVG, "merged model after self-training (CASH)"),
                                ("base_constrained", ":", BASE, "base model, label constraint")):
            ax.plot(Ns, get(c), st, color=col, label=lab, lw=1.7, ms=5, mec="white", mew=0.6)
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_xlabel("number of merged experts $N$")
        ax.set_xticks(Ns)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.05))
    save(fig, "fig3_scaling")


def cells(d, key):
    return [np.array(f, float) for s in sorted(d["per_seed"]) for f in d["per_seed"][s]["flags"][key]]


def boot(cl):
    m = np.array([c.mean() for c in cl])
    return np.percentile(m[np.random.default_rng(0).integers(0, len(m), (10000, len(m)))].mean(1), [2.5, 97.5])


def real():
    arms = [("own expert reads everything", "own", INK, "s"), ("RegMean cache → expert", "rm->own", RM, "o"), ("RegMean cache, router-free", "router_free(rm)", RM, "o"),
            ("average cache → expert", "avg->own", AVG, "^"), ("base cache → expert", "base->own", BASE, "D"),
            ("RegMean model, label constraint", "rm_everywhere:cons", MOD, "v"), ("RegMean model, free generation", "rm_everywhere:free", MOD, "v")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True, sharex=True)
    for ax, (size, f) in zip(axes, SIZES):
        d = load(f)
        own = 100 * np.concatenate(cells(d, "own")).mean()
        ax.axvline(own, color=AXIS, lw=0.9)
        for i, (lab, k, col, mk) in enumerate(arms):
            cl = cells(d, k)
            m = 100 * np.concatenate(cl).mean()
            lo, hi = 100 * boot(cl)
            hollow = k in ("router_free(rm)", "rm_everywhere:free")
            ax.plot([lo, hi], [i, i], color=col, lw=1.4)
            ax.plot(m, i, mk, ms=6.2, color="white" if hollow else col, mec=col, mew=1.3)
            ax.text(101.5, i, f"{np.floor(m * 10 + 0.5) / 10:.1f}", fontsize=7.8, va="center", ha="left")
        ax.set_title(f"Qwen2.5-{size}", fontsize=9, loc="left")
        ax.set_xlim(30, 100)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel("accuracy (%)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(arms)), [a[0] for a in arms])
    axes[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.24)
    save(fig, "fig4_real_data")


def merges():
    J = json.load(open(H.parent / "validation" / "results" / "cash_merge_baselines_real.json"))
    acc = lambda d, k: 100 * np.concatenate(cells(d, k)).mean()  # noqa: E731
    base, own = acc(load("cash_latebind_real.json"), "rf:base:mass"), acc(J, "own")
    fig, ax = plt.subplots(figsize=(5.8, 1.95))
    for x, lab, col, ha in ((base, "base cache", BASE, "right"), (own, "own expert", INK, "left")):
        ax.axvline(x, color=col, lw=1.1, ls="--")
        ax.text(x + (-0.4 if ha == "right" else 0.4), -0.62, lab, fontsize=7.6, color=SEC, ha=ha, va="center")
    for i, (m, lab) in enumerate((("rm", "RegMean"), ("ties", "TIES"), ("dare", "DARE"))):
        a, b = acc(J, f"{m}:union_cons"), acc(J, f"router_free({m})")
        ax.plot([a, b], [i, i], color=AXIS, lw=1.6, zorder=1)
        ax.plot(a, i, "v", color=MOD, ms=7, mec="white", label="answers alone, label constraint" if i == 0 else None)
        ax.plot(b, i, "o", color=RM, ms=7, mec="white", label="writes the cache, experts answer" if i == 0 else None)
    ax.set_yticks(range(3), ["RegMean", "TIES", "DARE"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(2.5, -0.9)
    ax.set_xlim(50, 82)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("accuracy (%)")
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.3))
    save(fig, "fig6_merges")


def generative():
    P = load("genqa_public_outcomes.json")
    names = {"squad": "SQuAD", "korquad": "KorQuAD", "klue_mrc": "KLUE-MRC", "conll_org": "CoNLL organisations", "wikiann_per": "WikiANN persons", "klue_loc": "KLUE locations"}
    arms = [("own expert reads everything", "own", INK, "s"), ("RegMean cache → expert", "late:rm", RM, "o"),
            ("base cache → expert", "late:base", BASE, "D"), ("RegMean model alone", "every:rm", MOD, "v")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True, sharex=True)
    for ax, size in zip(axes, P):
        d = P[size]
        T = d["tasks"]
        get = lambda k, t: 100 * np.mean([int(c) for s in ("1", "2") for c in d["strict"][s][k][T.index(t)]])  # noqa: E731,B023
        for i, t in enumerate([*names, "all"]):
            v = [get(k, t) if t != "all" else np.mean([get(k, x) for x in names]) for _, k, _, _ in arms]
            yy = i + (0.35 if t == "all" else 0)
            ax.plot([min(v), max(v)], [yy, yy], color=AXIS, lw=1, zorder=1)
            for (lab, _, col, mk), x, dy in zip(arms, v, (-0.21, -0.07, 0.07, 0.21)):
                ax.plot(x, yy + dy, mk, color=col, ms=5.4, mec="white", mew=0.6, label=lab if i == 0 else None, zorder=3)
        ax.axhline(5.68, color=AXIS, lw=0.8)
        ax.set_title(f"Qwen2.5-{size}", fontsize=9, loc="left")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel("strict exact match (%)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([0, 1, 2, 3, 4, 5, 6.35], [*names.values(), "all six tasks"])
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(wspace=0.1)
    save(fig, "fig7_generative")


def depth():
    R = load("ksweep_reanalysis.json")
    D = ["0.0", "0.25", "0.5", "0.75", "1.0"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.75))
    for g, col, mk, lab, dx in (("rm_vs_own", RM, "o", "RegMean cache", -0.8), ("base_vs_own", BASE, "D", "base-model cache", 0.8)):
        x = [100 * float(d) + dx for d in D]
        y = [R[g][d]["diff"] for d in D]
        ax.plot(x, y, "-", color=col, lw=1.7)
        for a, d in zip(x, D):
            ax.plot([a, a], R[g][d]["item_ci"], color=col, lw=1.3)
        ax.plot(x, y, mk, color=col, ms=5.8, mec="white", mew=0.7)
    ax.axhline(0, color=INK, ls="--", lw=1.1)
    ax.axhline(-3, color=SEC, lw=0.9, ls=(0, (2, 3)))
    ax.text(101, 0.18, "own expert reads everything", fontsize=7.4, ha="right", va="bottom")
    ax.text(101, -3.15, "registered 3-point margin", fontsize=7.4, color=SEC, ha="right", va="top")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-8, 1.2)
    ax.set_xlabel("user's text re-read by the expert (%)")
    ax.set_ylabel("accuracy minus own expert")
    ax.set_title("(a) Real data", loc="left", fontsize=9, fontweight="bold")
    d = load("cash_latebind_k.json")
    ps, ks = d["per_seed"], d["ks"]
    fx = [100 * d["fraction_of_prompt_tokens_reread_by_expert"][f"k{k}"] for k in ks]
    m = lambda k: 100 * np.mean(np.concatenate([np.array(x, float) for s in ("2", "3") for x in ps[s]["flags"][k]]))  # noqa: E731
    bx.axhline(0, color=INK, ls="--", lw=1.1)
    for enc, col, mk, lab in (("rm", RM, "o", "RegMean cache"), ("avg", AVG, "^", "average cache"), ("base", BASE, "D", "base-model cache")):
        bx.plot(fx, [m(f"{enc}:k{k}") - m("own") for k in ks], "-", marker=mk, color=col, label=lab, ms=5.8, lw=1.7, mec="white", mew=0.7)
    bx.set_xlabel("prompt tokens re-read by the expert (%)")
    bx.set_title("(b) Synthetic benchmark", loc="left", fontsize=9, fontweight="bold")
    for a in (ax, bx):
        a.grid(axis="y", color=GRID, lw=0.6)
    h, l = bx.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(wspace=0.2)
    save(fig, "fig5_depth")


if __name__ == "__main__":
    for f in (method, summary, scaling, real, depth, merges, generative):
        f()
