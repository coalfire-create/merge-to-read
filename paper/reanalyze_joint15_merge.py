"""Independent recomputation of the two runs registered on 2026-12-22: the joint-LoRA baseline at 1.5B
(cash_joint_real_qwen2.5-1.5b-instruct.json) and the TIES/DARE merge baselines at 0.5B (cash_merge_baselines_real.json),
from per-item flags only.  Shares no code with the experiment scripts.  CPU, seconds.
Writes paper/inputs/joint15_merge_reanalysis.json.  Usage: python reanalyze_joint15_merge.py [joint|merge|both]
CIs: cluster bootstrap over the 16 (seed, dataset) cells, 10,000 resamples, seed 0 (as reanalyze_joint_long.py)."""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "validation" / "results"
OUT = ROOT / "paper" / "inputs" / "joint15_merge_reanalysis.json"


def mcnemar(a, b):
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def compare(a_cells, b_cells):
    """b minus a, in points."""
    a, b = np.concatenate(a_cells), np.concatenate(b_cells)
    d = np.array([y.mean() - x.mean() for x, y in zip(a_cells, b_cells)])
    bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return {"a": round(100 * a.mean(), 2), "b": round(100 * b.mean(), 2), "diff": round(100 * (b.mean() - a.mean()), 2),
            "p": mcnemar(a, b), "ci": [round(100 * float(q), 2) for q in np.percentile(bs, [2.5, 97.5])],
            "cells_b_ahead": int((d > 0).sum()), "cells_b_behind": int((d < 0).sum()), "n": len(a)}


def holm(ps):
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        run = max(run, min(1.0, (len(ps) - i) * p))
        out[k] = run
    return out


def loader(name):
    J = json.load(open(RES / name))
    cells = lambda arm, skip=(): [np.array(J["per_seed"][s]["flags"][arm][j], int) for s in J["per_seed"]  # noqa: E731
                                  for j, dom in enumerate(J["per_seed"][s]["domains"]) if dom not in skip]
    acc = lambda arm, skip=(): round(100 * float(np.concatenate(cells(arm, skip)).mean()), 2)  # noqa: E731
    per = lambda arm: {dom: round(100 * float(np.mean([np.mean(J["per_seed"][s]["flags"][arm][j]) for s in J["per_seed"]])), 2)  # noqa: E731
                       for j, dom in enumerate(J["per_seed"]["0"]["domains"])}
    return J, cells, acc, per


out = json.load(open(OUT)) if OUT.exists() else {}
which = sys.argv[1] if len(sys.argv) > 1 else "both"

if which in ("joint", "both") and (RES / "cash_joint_real_qwen2.5-1.5b-instruct.json").exists():
    J, cells, acc, per = loader("cash_joint_real_qwen2.5-1.5b-instruct.json")
    arms = list(J["per_seed"]["0"]["flags"])
    o = {"acc": {a: acc(a) for a in arms}, "acc_without_klue_nli": {a: acc(a, ("klue_nli",)) for a in arms},
         "per_dataset": {a: per(a) for a in arms if not a.endswith("route_ok")},
         "HJ.1 joint free vs own": compare(cells("own"), cells("joint:free")),
         "HJ.2 router-free RegMean vs joint": compare(cells("joint:free"), cells("router_free(rm)")),
         "HJ.3 joint cache vs RegMean cache": compare(cells("rm->own"), cells("joint->own")),
         "expl joint free vs own, without klue_nli": compare(cells("own", ("klue_nli",)), cells("joint:free", ("klue_nli",))),
         "expl rf(rm) vs joint, without klue_nli": compare(cells("joint:free", ("klue_nli",)), cells("router_free(rm)", ("klue_nli",))),
         "expl rf(joint) vs rf(rm)": compare(cells("router_free(rm)"), cells("router_free(joint)"))}
    o["holm"] = holm({k: o[k]["p"] for k in o if k.startswith(("HJ.2", "HJ.3"))})
    o["recorded_hypotheses"] = J["hypotheses"]
    # the 1.5B experts and RegMean merge are the ones of cash_regmean_real_scale.py: own and rm->own must reproduce it
    R = json.load(open(ROOT / "paper" / "inputs" / "cash_regmean_real_qwen2.5-1.5b-instruct.json"))
    o["reproduces_regmean_1.5b"] = {arm: sum(int(x != y) for s in J["per_seed"] for dj, dr in zip(J["per_seed"][s]["flags"][arm], R["per_seed"][s]["flags"][arm])
                                             for x, y in zip(dj, dr)) for arm in ("own", "rm->own", "router_free(rm)")}
    out["joint_1.5b"] = o
    print(json.dumps({k: v for k, v in o.items() if k != "per_dataset"}, indent=0))

if which in ("merge", "both") and (RES / "cash_merge_baselines_real.json").exists():
    J, cells, acc, per = loader("cash_merge_baselines_real.json")
    arms = list(J["per_seed"]["0"]["flags"])
    o = {"acc": {a: acc(a) for a in arms}, "acc_without_klue_nli": {a: acc(a, ("klue_nli",)) for a in arms},
         "per_dataset": {a: per(a) for a in arms if not a.endswith("route_ok")},
         "lam_chosen": J["lam_chosen"], "lam_curves": {s: J["per_seed"][s]["lam_curves"] for s in J["per_seed"]},
         "HB.1a rm cache vs ties cache": compare(cells("ties->own"), cells("rm->own")),
         "HB.1b rm cache vs dare cache": compare(cells("dare->own"), cells("rm->own")),
         "HB.2a rf(rm) vs ties union": compare(cells("ties:union_cons"), cells("router_free(rm)")),
         "HB.2b rf(rm) vs dare union": compare(cells("dare:union_cons"), cells("router_free(rm)"))}
    for m in ("ties", "dare"):
        o[f"expl rf({m}) vs rf(rm)"] = compare(cells("router_free(rm)"), cells(f"router_free({m})"))
        o[f"expl {m}:free vs rm:free"] = compare(cells("rm:free"), cells(f"{m}:free"))
        o[f"expl {m}:union vs rm:union"] = compare(cells("rm:union_cons"), cells(f"{m}:union_cons"))
        o[f"expl {m}->own vs own"] = compare(cells("own"), cells(f"{m}->own"))
    o["holm"] = holm({k: o[k]["p"] for k in o if k.startswith("HB.")})
    o["recorded_hypotheses"] = J["hypotheses"]
    R = json.load(open(ROOT / "paper" / "inputs" / "cash_regmean_real.json"))
    pairs = {"own": "own", "rm->own": "rm->own", "router_free(rm)": "router_free(rm)", "rm:free": "rm_everywhere:free",
             "rm:cons": "rm_everywhere:cons", "rm:union_cons": "rm_everywhere:union_cons"}
    o["reproduces_regmean_0.5b"] = {a: sum(int(x != y) for s in J["per_seed"] for dj, dr in zip(J["per_seed"][s]["flags"][a], R["per_seed"][s]["flags"][b])
                                           for x, y in zip(dj, dr)) for a, b in pairs.items()}
    out["merge_0.5b"] = o
    print(json.dumps({k: v for k, v in o.items() if k not in ("per_dataset", "lam_curves")}, indent=0))

json.dump(out, open(OUT, "w"), indent=1)
