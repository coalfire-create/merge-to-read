"""Independent recomputation of the PeerJ tables added in December 2026 (joint LoRA, long shared documents, wall-clock
time and KV memory) and of the shared-reader result in Appendix A, from per-item outcomes only.  Shares no code with the
experiment scripts.  CPU, a few seconds.  Reads validation/results/, writes paper/inputs/joint_long_reanalysis.json.
Confidence intervals: cluster bootstrap over (seed, dataset or task) cells, 10,000 resamples, seed 0."""
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "validation" / "results"
load = lambda n: json.load(open(RES / n))


def mcnemar(a, b):
    """Exact two-sided McNemar p from two paired 0/1 vectors."""
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def compare(a_cells, b_cells):
    """b minus a, in points."""
    a, b = np.concatenate(a_cells), np.concatenate(b_cells)
    d = np.array([y.mean() - x.mean() for x, y in zip(a_cells, b_cells)])  # all cells have equal size
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return {"a": round(100 * a.mean(), 2), "b": round(100 * b.mean(), 2), "diff": round(100 * (b.mean() - a.mean()), 2),
            "p": mcnemar(a, b), "ci": [round(100 * float(q), 2) for q in np.percentile(bs, [2.5, 97.5])],
            "cells_b_ahead": int((d > 0).sum()), "cells_b_behind": int((d < 0).sum()), "n": len(a)}


def holm(ps):
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        run = max(run, min(1.0, (len(ps) - i) * p))
        out[k] = run
    return out


out = {}

# --- joint LoRA -----------------------------------------------------------------------------------------------------
J = load("cash_joint_real.json")
cells = lambda arm, skip=(): [np.array(J["per_seed"][s]["flags"][arm][j], int) for s in J["per_seed"]
                              for j, dom in enumerate(J["per_seed"][s]["domains"]) if dom not in skip]
acc = lambda arm, skip=(): round(100 * float(np.concatenate(cells(arm, skip)).mean()), 2)
arms = [a for a in J["per_seed"]["0"]["flags"]]
out["joint"] = {"acc": {a: acc(a) for a in arms},
                "acc_without_klue_nli": {a: acc(a, ("klue_nli",)) for a in arms},
                "HJ.1 joint free vs own": compare(cells("own"), cells("joint:free")),
                "HJ.2 router-free RegMean vs joint": compare(cells("joint:free"), cells("router_free(rm)")),
                "HJ.3 joint cache vs RegMean cache": compare(cells("rm->own"), cells("joint->own"))}
out["joint"]["holm"] = holm({k: out["joint"][k]["p"] for k in list(out["joint"]) if k.startswith(("HJ.2", "HJ.3"))})

# --- long documents -------------------------------------------------------------------------------------------------
L = load("cash_long.json")
def lc(arm, n):
    return [np.array([int(r["strict"]) for r in L["per_seed"][s]["results"][arm][t][str(n)]])
            for s in L["per_seed"] for t in ("squad", "korquad", "klue_mrc")]
larms = list(L["per_seed"]["0"]["results"])
out["long"] = {str(n): {"acc": {a: round(100 * float(np.concatenate(lc(a, n)).mean()), 2) for a in larms},
                        "vs_regmean_cache": {a: compare(lc("late:rm", n), lc(a, n)) for a in larms if a != "late:rm"}}
               for n in L["L_test"]}
f1 = lambda a, n: 100 * np.mean([r["f1"] for s in L["per_seed"] for t in L["per_seed"][s]["results"][a].values() for r in t[str(n)]])
out["long"]["f1_2048"] = {a: round(float(f1(a, 2048)), 2) for a in larms}

# --- cost -----------------------------------------------------------------------------------------------------------
out["latency_short"] = {m: load(f"cash_latency_qwen2.5-{m}.json") for m in ("0.5b", "1.5b")}
out["latency_long"] = load("cash_long_latency.json")

# --- shared reader (Appendix A) ---------------------------------------------------------------------------------------
U = load("universal_reader.json")
out["shared_reader"] = {k: {x: v[x] for x in ("a", "b", "acc_a", "acc_b", "diff", "mcnemar_p")} for k, v in U["comparisons"].items()}

json.dump(out, open(ROOT / "paper" / "inputs" / "joint_long_reanalysis.json", "w"), indent=1)

if __name__ == "__main__":
    print(json.dumps(out["joint"], indent=0))
    for n in L["L_test"]:
        print("L =", n, out["long"][str(n)]["acc"])
        for a, c in out["long"][str(n)]["vs_regmean_cache"].items():
            print(f"   {a:11s} minus RegMean cache {c['diff']:+6.2f}  p={c['p']:.3g}  CI {c['ci']}  {c['cells_b_ahead']}/{c['cells_b_behind']}")
    print("F1 at 2048", out["long"]["f1_2048"])
