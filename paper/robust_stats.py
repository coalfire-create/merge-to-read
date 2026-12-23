"""Sensitivity of every real-data comparison quoted with a p-value to the choice of statistical unit (added 2026-12-23
after an internal review; post hoc, no new hypothesis).

Why: the training seeds of a suite share ONE fixed test set, so "3,200 paired items" are 1,600 distinct items answered by
two independently trained sets of experts.  The registered exact McNemar test treats the 3,200 as independent, and the
(seed, dataset) cells of the cluster bootstrap are not independent across seeds either.  For each comparison (b minus a):
  mcnemar    the registered test, (seed, item) as the unit
  item       exact sign-flip test, the DISTINCT test item as the unit: D_i = sum over seeds of (b - a), null
             distribution of sum(D_i) under independent sign flips, computed exactly by convolution, two-sided
  dataset    the dataset (task) as the unit, seeds averaged: Student-t 95% interval (df = datasets - 1) and exact
             sign-flip p over the 2^m sign patterns (smallest attainable p: 2/2^m = 0.0078 for 8, 0.031 for 6, 0.25 for 3)
  noninf     does the lower end of the dataset-level t interval stay above -3 points (the registered margin, there judged
             on the point estimate)?
Reads paper/inputs and validation/results; writes paper/inputs/robust_stats.json.  CPU, seconds.  Needs numpy, scipy."""
import json
from itertools import product
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t as T

ROOT = Path(__file__).resolve().parent.parent
IN, RES = ROOT / "paper" / "inputs", ROOT / "validation" / "results"


def mcnemar(d):
    x, y = int((d > 0).sum()), int((d < 0).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def item_flip(D):
    """Exact two-sided sign-flip p for integer per-item sums D."""
    m = np.abs(D[D != 0]).astype(int)
    tot, obs = int(m.sum()), abs(int(D.sum()))
    p = np.zeros(2 * tot + 1)
    p[tot] = 1.0
    for v in m:
        q = np.zeros_like(p)
        q[v:] += p[:len(p) - v] / 2
        q[:len(p) - v] += p[v:] / 2
        p = q
    s = np.arange(-tot, tot + 1)
    return min(1.0, float(p[np.abs(s) >= obs].sum()))


def compare(a, b):
    """a, b: arrays [seed, dataset, item] of 0/1; b minus a."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    d = b - a
    ds = 100 * d.mean((0, 2))
    m = len(ds)
    h = float(T.ppf(0.975, m - 1)) * ds.std(ddof=1) / sqrt(m)
    flips = np.array(list(product((-1, 1), repeat=m))) @ ds
    cell = d.mean(2).ravel()
    bs = cell[np.random.default_rng(0).integers(0, len(cell), (10000, len(cell)))].mean(1)
    return {"a": 100 * a.mean(), "b": 100 * b.mean(), "diff": 100 * d.mean(), "n_pairs": int(d.size), "n_distinct": int(d[0].size),
            "mcnemar_p": mcnemar(d), "cell_boot_ci": [100 * float(q) for q in np.percentile(bs, [2.5, 97.5])],
            "item_p": item_flip(d.sum(0).ravel()), "dataset_t_ci": [ds.mean() - h, ds.mean() + h],
            "dataset_flip_p": float((np.abs(flips) >= abs(ds.sum()) - 1e-9).mean()), "n_datasets": m,
            "datasets_b_ahead": int((ds > 0).sum()), "datasets_b_behind": int((ds < 0).sum()),
            "noninferior_3pt": bool(ds.mean() - h > -3), "per_seed_diff": [100 * float(x) for x in d.mean((1, 2))]}


def flags(path, arm):
    J = json.load(open(path))["per_seed"]
    return [J[s]["flags"][arm] for s in sorted(J)]


PUB = json.load(open(IN / "genqa_public_outcomes.json"))   # written by export_public_outcomes.py
bit = lambda t: [[int(c) for c in x] for x in t]  # noqa: E731


def gen(size, arm, conf=("1", "2")):
    return [bit(PUB[size]["strict"][s][arm]) for s in conf]


def changed(size, arm, conf=("1", "2")):
    return [bit(PUB[size]["changed"][s][arm]) for s in conf]


def lost(size, arm):
    return [[[a & (1 - b) for a, b in zip(x, y)] for x, y in zip(p, q)] for p, q in zip(gen(size, "own"), gen(size, arm))]


out = {}
reg = {"0.5B": IN / "cash_regmean_real.json", "1.5B": IN / "cash_regmean_real_qwen2.5-1.5b-instruct.json",
       "7B": IN / "cash_regmean_real_qwen2.5-7b-instruct.json"}
for size, p in reg.items():
    f = lambda arm: flags(p, arm)  # noqa: E731,B023
    out[f"cls {size}"] = {
        "HGR.1 RegMean cache vs own": compare(f("own"), f("rm->own")),
        "HGR.2 RegMean vs base cache": compare(f("base->own"), f("rm->own")),
        "HGR.3 RegMean vs average cache": compare(f("avg->own"), f("rm->own")),
        "HGR.4 router-free vs own": compare(f("own"), f("router_free(rm)")),
        "HGR.5 router-free vs union-constrained RegMean model": compare(f("rm_everywhere:union_cons"), f("router_free(rm)")),
        "base cache vs own": compare(f("own"), f("base->own"))}
for size, p in (("0.5B", RES / "cash_joint_real.json"), ("1.5B", RES / "cash_joint_real_qwen2.5-1.5b-instruct.json")):
    f = lambda arm: flags(p, arm)  # noqa: E731,B023
    out[f"joint {size}"] = {"HJ.1 joint vs own": compare(f("own"), f("joint:free")),
                            "HJ.2 router-free RegMean vs joint": compare(f("joint:free"), f("router_free(rm)")),
                            "HJ.3 joint vs RegMean cache": compare(f("rm->own"), f("joint->own"))}
for size in PUB:
    g = lambda arm: gen(size, arm)  # noqa: E731,B023
    out[f"gen {size}"] = {"HQ.1 RegMean cache vs RegMean model": compare(g("every:rm"), g("late:rm")),
                          "HQ.2 RegMean cache vs own": compare(g("own"), g("late:rm")),
                          "HQ.3 RegMean vs base cache": compare(g("late:base"), g("late:rm")),
                          "base cache vs own": compare(g("own"), g("late:base"))}
    out[f"answers {size}"] = {"FA.1 changed: base minus RegMean": compare(changed(size, "late:rm"), changed(size, "late:base")),
                              "FA.2 changed: average minus RegMean": compare(changed(size, "late:rm"), changed(size, "late:avg")),
                              "FA.4 lost: base minus RegMean": compare(lost(size, "late:rm"), lost(size, "late:base"))}
L = json.load(open(RES / "cash_long.json"))["per_seed"]
for n in ("0", "1024", "2048"):
    q = lambda arm: [[[r["strict"] for r in L[s]["results"][arm][t][n]] for t in ("squad", "korquad", "klue_mrc")] for s in ("0", "1")]  # noqa: E731,B023
    out[f"long {n}"] = {f"RegMean cache vs {lab}": compare(q(arm), q("late:rm")) for lab, arm in (
        ("own (HL.3)", "own"), ("K/V correction (HL.1)", "kv:base"), ("base cache (HL.2)", "late:base"), ("average cache", "late:avg"),
        ("aLoRA-style", "alora"), ("joint LoRA", "joint"))}
    out[f"long {n}"]["base cache vs own"] = compare(q("own"), q("late:base"))
D = IN / "cash_doccache.json"
out["document cache"] = {"HD.1 base cache vs own": compare(flags(D, "own"), flags(D, "fp_base")),
                         "HD.3 average vs base cache": compare(flags(D, "fp_base"), flags(D, "fp_avg"))}

mb = lambda arm: flags(RES / "cash_merge_baselines_real.json", arm)  # noqa: E731
out["merges 0.5B"] = {"HB.1a RegMean vs TIES cache": compare(mb("ties->own"), mb("rm->own")),
                      "HB.1b RegMean vs DARE cache": compare(mb("dare->own"), mb("rm->own")),
                      "HB.2a router-free RegMean vs TIES model": compare(mb("ties:union_cons"), mb("router_free(rm)")),
                      "HB.2b router-free RegMean vs DARE model": compare(mb("dare:union_cons"), mb("router_free(rm)")),
                      "TIES cache vs TIES model": compare(mb("ties:union_cons"), mb("router_free(ties)")),
                      "DARE cache vs DARE model": compare(mb("dare:union_cons"), mb("router_free(dare)")),
                      "TIES vs base cache": compare(flags(reg["0.5B"], "base->own"), mb("ties->own")), "DARE vs base cache": compare(flags(reg["0.5B"], "base->own"), mb("dare->own")),
                      "TIES vs average cache": compare(flags(reg["0.5B"], "avg->own"), mb("ties->own")), "DARE vs average cache": compare(flags(reg["0.5B"], "avg->own"), mb("dare->own")),
                      "RegMean cache vs own": compare(mb("own"), mb("rm->own")), "TIES cache vs own": compare(mb("own"), mb("ties->own")), "DARE cache vs own": compare(mb("own"), mb("dare->own"))}
U = json.load(open(RES / "universal_reader.json"))["per_seed"]
u = lambda arm: [[U[s]["flags"][arm][d] for d in U["0"]["flags"]["own"]] for s in ("0", "1")]  # noqa: E731
out["stale merge 0.5B"] = {"merge without the reading expert vs base cache": compare(u("base"), u("rm6_ho")),
                           "merge without the reading expert vs full merge": compare(u("rm8"), u("rm6_ho"))}
out["answers 1.5B"]["FA.3 changed: retrained minus RegMean (seed 1)"] = compare(
    changed("1.5B", "late:rm", ("1",)), [bit(PUB["1.5B"]["retrained_changed_seed2_vs_seed1"])])

# smallest true difference the registered long-document test (exact McNemar, 600 pairs) would detect with 80% power, at the
# observed share of discordant pairs
q = lambda arm: np.array([[[r["strict"] for r in L[s]["results"][arm][t]["2048"]] for t in ("squad", "korquad", "klue_mrc")] for s in ("0", "1")], int)  # noqa: E731
disc = float((q("late:rm") != q("late:base")).mean())
rng = np.random.default_rng(0)
power = {}
for delta in np.arange(1.0, 6.01, 0.25):
    x = rng.multinomial(600, [(disc + delta / 100) / 2, (disc - delta / 100) / 2, 1 - disc], 4000) if disc > delta / 100 else None
    if x is not None:
        lim = {}
        power[float(delta)] = float(np.mean([lim.setdefault((a, b), min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))) < 0.05 for a, b, _ in x.tolist()]))
out["power long 2048"] = {"discordant_share": disc, "power_by_true_difference": power,
                          "mde80": next(d for d, v in power.items() if v >= 0.8)}

if __name__ == "__main__":
    json.dump(out, open(IN / "robust_stats.json", "w"), indent=1, default=float)
    for k, v in out.items():
        print(k)
        if k.startswith("power"):
            print("  ", v)
            continue
        for c, r in v.items():
            print(f"   {c:54s} {r['diff']:+6.2f} McN {r['mcnemar_p']:.2g} boot[{r['cell_boot_ci'][0]:+.1f},{r['cell_boot_ci'][1]:+.1f}] | item {r['item_p']:.2g} | "
                  f"ds t[{r['dataset_t_ci'][0]:+.1f},{r['dataset_t_ci'][1]:+.1f}] flip {r['dataset_flip_p']:.3f} {r['datasets_b_ahead']}/{r['datasets_b_behind']} ni={r['noninferior_3pt']}")
