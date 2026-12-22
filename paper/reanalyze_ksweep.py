"""Independent recomputation of KSWEEP-REAL (validation/cash_ksweep_real.py, 2bc1ea3b) from the per-item flags; written before the
result existed; shares no code with the experiment.  Writes inputs/ksweep_reanalysis.json.
Usage: python reanalyze_ksweep.py [result.json]   Needs numpy, scipy."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as T

H = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else H.parent / "validation" / "results" / "cash_ksweep_real.json"
J = json.load(open(SRC))
P = J["per_seed"]
S, DS = sorted(P), P["0"]["domains"]
DEP = ["0.0", "0.25", "0.5", "0.75", "1.0"]
F = lambda k: np.stack([np.array(P[s]["flags"][k], dtype=int) for s in S])  # noqa: E731  [seed, dataset, item]


def signflip(v):
    """Exact two-sided p of |sum| under random signs, by a dictionary of reachable sums."""
    dist = {0: 1.0}
    for a in np.abs(v[v != 0]):
        nxt = {}
        for k, w in dist.items():
            nxt[k + a] = nxt.get(k + a, 0.0) + w / 2
            nxt[k - a] = nxt.get(k - a, 0.0) + w / 2
        dist = nxt
    return min(1.0, sum(w for k, w in dist.items() if abs(k) >= abs(v.sum())))


def summary(D, keep=None):
    if keep is not None:
        D = D[:, keep]
    x = D.mean(0)
    rng = np.random.default_rng(0)
    bs = np.zeros(10000)
    for row in x:
        bs += row[rng.integers(0, len(row), (10000, len(row)))].mean(1) / len(x)
    m = 100 * x.mean(1)
    h = T.ppf(.975, len(m) - 1) * m.std(ddof=1) / math.sqrt(len(m))
    return {"diff": 100 * D.mean(), "p": signflip(D.sum(0).ravel()), "item_ci": list(100 * np.percentile(bs, [2.5, 97.5])), "dataset_ci": [m.mean() - h, m.mean() + h],
            "ahead": int((m > 0).sum()), "behind": int((m < 0).sum()), "fresh": 100 * D[:, :, 200:].mean(), "per_dataset": dict(zip(np.array(DS)[keep] if keep is not None else DS, m))}


own, B, R = F("own"), {d: F(f"base@{d}") for d in DEP}, {d: F(f"rm@{d}") for d in DEP}
no_nli = np.array([d != "klue_nli" for d in DS])
out = {"acc": {"own": 100 * own.mean(), **{f"base@{d}": 100 * B[d].mean() for d in DEP}, **{f"rm@{d}": 100 * R[d].mean() for d in DEP}},
       "n": {"pairs": int(own.size), "items": int(own[0].size), "seeds": S}, "HK.1": summary(B["0.5"] - B["0.0"]), "HK.2": summary((R["0.0"] - B["0.0"]) - (R["0.5"] - B["0.5"])),
       "base_vs_own": {d: summary(B[d] - own) for d in DEP}, "rm_vs_own": {d: summary(R[d] - own) for d in DEP}, "rm_vs_base": {d: summary(R[d] - B[d]) for d in DEP},
       "base_step": {f"{a}->{b}": summary(B[b] - B[a]) for a, b in zip(DEP, DEP[1:])}}
p1, p2 = out["HK.1"]["p"], out["HK.2"]["p"]
out["holm"] = {"HK.1": min(1, 2 * p1) if p1 <= p2 else max(min(1, 2 * p2), p1), "HK.2": min(1, 2 * p2) if p2 < p1 else max(min(1, 2 * p1), p2)}
ok = lambda k: bool(out[k]["diff"] > 0 and out["holm"][k] < .05 and out[k]["fresh"] > 0)  # noqa: E731
out["verdict"] = {"HK.1": ok("HK.1"), "HK.2": ok("HK.2"), "HK.3": bool(out["base_vs_own"]["0.5"]["item_ci"][0] > -3), "HK.4": bool(min(v["item_ci"][0] for v in out["rm_vs_own"].values()) > -3)}
out["without_klue_nli"] = {"HK.1": summary(B["0.5"] - B["0.0"], no_nli), "HK.2": summary((R["0.0"] - B["0.0"]) - (R["0.5"] - B["0.5"]), no_nli),
                           "base_vs_own": {d: summary(B[d] - own, no_nli) for d in DEP}, "rm_vs_own": {d: summary(R[d] - own, no_nli) for d in DEP}}
out["first_depth_base_within_3"] = next((d for d in DEP if out["base_vs_own"][d]["item_ci"][0] > -3), None)
L = np.concatenate([np.array(x) for x in P["0"]["prompt_tokens"]])
k = {d: np.where(float(d) == 0, 3, 5 + np.ceil(float(d) * (L - 8))) for d in DEP}
out["cost"] = {d: {"mean_k": k[d].mean(), "share_of_prompt": k[d].sum() / L.sum(), "shared_over_all_8": (L - k[d] + 8 * k[d]).sum() / (8 * L.sum())} for d in DEP}
out["mean_prompt_tokens"] = L.mean()
out["changed"] = {a: 100 * np.mean([P[s]["changed"][a] for s in S]) for a in P["0"]["changed"]}
old = H / "inputs" / "cash_regmean_real.json"
O = json.load(open(old))["per_seed"]
out["mismatches_vs_november"] = {a: sum(x != y for s in ("0", "1") if s in P for u, v in zip(P[s]["flags"][a], O[s]["flags"][b]) for x, y in zip(u[:200], v)) for a, b in (("own", "own"), ("base@0.0", "base->own"), ("rm@0.0", "rm->own"))}
out["agrees_with_registered_analysis"] = bool(out["verdict"] == J["hypotheses"] and all(abs(out[h]["diff"] - J["contrasts"][h]["diff"]) < 1e-9 and abs(out[h]["p"] - J["contrasts"][h]["item_p"]) < 1e-9 for h in ("HK.1", "HK.2"))
                                             and all(abs(out[g][d]["item_ci"][0] - J["contrasts"][f"{e}@{d} - own"]["item_ci"][0]) < 1e-6 for g, e in (("base_vs_own", "base"), ("rm_vs_own", "rm")) for d in DEP)
                                             and all(abs(out["cost"][d]["shared_over_all_8"] - J["cost"][d]["shared_over_all"]) < 1e-9 for d in DEP))
if __name__ == "__main__":
    dst = H / "inputs" / "ksweep_reanalysis.json" if len(sys.argv) == 1 else Path("/tmp/ksweep_fake_out.json")
    json.dump(out, open(dst, "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("acc", "verdict", "holm", "HK.1", "HK.2", "cost", "changed", "first_depth_base_within_3", "mismatches_vs_november", "agrees_with_registered_analysis")}, indent=1, default=float))
    for g in ("base_vs_own", "rm_vs_own", "rm_vs_base", "base_step"):
        for d, v in out[g].items():
            print(f"{g:12s} {d:10s} {v['diff']:+.2f} p={v['p']:.2g} item[{v['item_ci'][0]:+.2f},{v['item_ci'][1]:+.2f}] ds[{v['dataset_ci'][0]:+.2f},{v['dataset_ci'][1]:+.2f}] {v['ahead']}/{v['behind']} fresh {v['fresh']:+.2f}")
