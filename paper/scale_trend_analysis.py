"""PRE-REGISTERED scale-trend analysis (written BEFORE looking at any 0.5B-vs-1.5B comparison).
Inputs (read-only): inputs/cash_regmean_real.json (Qwen2.5-0.5B), inputs/cash_regmean_real_qwen2.5-1.5b-instruct.json (1.5B).
Question: does the benefit of the RegMean cache (rm->own) over alternatives shrink with model scale?

Gaps (accuracy, pooled over 8 datasets x 2 seeds = 16 cells; clusters = cells):
  G1 = rm->own  - base->own            (rm cache vs base cache)
  G2 = rm->own  - rm_everywhere:union_cons   (rm cache + expert vs union/constrained baseline)
  Each computed (a) all 8 datasets, (b) excluding klue_nli.
Hypotheses (decided now, not revised after results):
  H1: G1(1.5B) < G1(0.5B)  — confirmed iff the cell-cluster bootstrap 95% CI of [G1(1.5B)-G1(0.5B)] is entirely < 0
      (bootstrap resamples (seed,dataset) cell indices jointly for both scales; requires identical cell structure/item counts, else
       analysis is run unpaired and flagged).
  H2: same for G2.
  Verdicts: 'shrinks' if CI<0 ; 'grows' if CI>0 ; else 'no detectable change'. Primary = all-datasets version; no-klue_nli is a robustness view
      and a verdict is only called robust if both versions agree.
  'Monotone' with only 2 scales is trivially a 2-point statement; NO claim of monotonicity across 0.5B/1.5B/3B/7B is allowed, and any
  extrapolation to 3B/7B is explicitly speculative (reported as: gap at 1.5B CI, and the naive linear-in-log-params extrapolation
  with a stated 'cannot be validated with 2 points' caveat). Per-dataset gaps are descriptive only.
Criteria are not to be changed after seeing results.
"""
import json, math
from pathlib import Path
import numpy as np
from reanalyze_latebind_real import cboot

HERE = Path(__file__).resolve().parent
S = {"0.5B": "cash_regmean_real.json", "1.5B": "cash_regmean_real_qwen2.5-1.5b-instruct.json"}
D = {k: json.load(open(HERE / "inputs" / v)) for k, v in S.items()}
SEEDS = [str(s) for s in D["0.5B"]["seeds"]]
DOMS = D["0.5B"]["per_seed"][SEEDS[0]]["domains"]
assert D["1.5B"]["per_seed"][SEEDS[0]]["domains"] == DOMS
F = lambda sc, key: [np.array(D[sc]["per_seed"][s]["flags"][key][j], float) for s in SEEDS for j in range(len(DOMS))]
nli = DOMS.index("klue_nli")
paired = all(len(a) == len(b) for k in ["rm->own"] for a, b in zip(F("0.5B", k), F("1.5B", k)))
print("paired item counts identical:", paired)
GAPS = {"G1 rm-base": ("rm->own", "base->own"), "G2 rm-union": ("rm->own", "rm_everywhere:union_cons")}
rng = np.random.default_rng(0)
out = {"paired": paired}

def gap_cells(sc, hi, lo):
    A, B = F(sc, hi), F(sc, lo)
    return A, B

for gname, (hi, lo) in GAPS.items():
    for view, keep in [("all", list(range(16))), ("no_nli", [i for i in range(16) if i % len(DOMS) != nli])]:
        c = {sc: gap_cells(sc, hi, lo) for sc in S}
        def gap(sc, idx): return np.concatenate([c[sc][0][i] for i in idx]).mean() - np.concatenate([c[sc][1][i] for i in idx]).mean()
        g = {sc: gap(sc, keep) for sc in S}
        cis = {sc: list(np.percentile([gap(sc, rng.choice(keep, len(keep))) for _ in range(10000)], [2.5, 97.5])) for sc in S}
        dd = []
        for _ in range(10000):
            idx = rng.choice(keep, len(keep))   # same cells for both scales (paired by cell)
            dd.append(gap("1.5B", idx) - gap("0.5B", idx))
        lo_, hi_ = np.percentile(dd, [2.5, 97.5]); d = g["1.5B"] - g["0.5B"]
        verdict = "shrinks" if hi_ < 0 else "grows" if lo_ > 0 else "no detectable change"
        out[f"{gname}|{view}"] = dict(gap_0p5=g["0.5B"], gap_1p5=g["1.5B"], ci_0p5=cis["0.5B"], ci_1p5=cis["1.5B"], delta=d, delta_ci=[lo_, hi_], verdict=verdict)
        print(f"{gname:12s} {view:7s} 0.5B {g['0.5B']*100:+.2f} [{cis['0.5B'][0]*100:+.1f},{cis['0.5B'][1]*100:+.1f}] | 1.5B {g['1.5B']*100:+.2f} [{cis['1.5B'][0]*100:+.1f},{cis['1.5B'][1]*100:+.1f}] | delta {d*100:+.2f} [{lo_*100:+.1f},{hi_*100:+.1f}] -> {verdict}")

print("\nper-dataset (descriptive): own | base->own | rm->own | union ; G1 , G2   (0.5B -> 1.5B, pct pts)")
out["per_dataset"] = {}
for j, dn in enumerate(DOMS):
    row = {}
    for sc in S:
        m = lambda k: float(np.mean([D[sc]["per_seed"][s]["flags"][k][j] for s in SEEDS])) * 100
        row[sc] = dict(own=m("own"), base=m("base->own"), rm=m("rm->own"), union=m("rm_everywhere:union_cons"))
    out["per_dataset"][dn] = row
    print(f"{dn:11s}", " ".join(f"{sc}: own {r['own']:.1f} base {r['base']:.1f} rm {r['rm']:.1f} un {r['union']:.1f} G1 {r['rm']-r['base']:+.1f} G2 {r['rm']-r['union']:+.1f} |" for sc, r in row.items()))
json.dump(out, open(HERE / "inputs" / "scale_trend_analysis.json", "w"), indent=1, default=float)
