"""Independent re-analysis of cash_lbe.json (silo ensemble, K=4, 5 tasks, DEV seed 0, CONFIRM seed 1).
Recompute every confirm accuracy and HE.1-5 from per-item flags, check the DEV selection of LBE*, exact McNemar,
per-task cell signs (only 5 cells, so no cluster bootstrap: with one seed a 5-cluster bootstrap is not credible;
item-level paired bootstrap reported instead), plus the prior-corrected variants (secondary, pre-stated)."""
import json
from pathlib import Path
import numpy as np
from reanalyze_latebind_real import mcn

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "inputs" / "cash_lbe.json"))
TASKS = D["tasks"]; DEV, CONF = str(D["dev_seeds"][0]), str(D["confirm_seeds"][0])
fl = lambda seed, k: [np.array(D["per_seed"][seed]["tasks"][t]["flags"][k], float) for t in TASKS]
acc = lambda seed, k: float(np.concatenate(fl(seed, k)).mean())

def best_single(seed, reg):
    out = []
    for ti, t in enumerate(TASKS):
        j = max(range(4), key=lambda j: fl(seed, f"{reg}:single{j}")[ti].mean()); out.append(fl(seed, f"{reg}:single{j}")[ti])
    return out

def pboot(a, b, B=10000, seed=0):
    r = np.random.default_rng(seed); n = len(a); idx = r.integers(0, n, (B, n))
    return np.percentile(b[idx].mean(1) - a[idx].mean(1), [2.5, 97.5])

def cmp(name, ca, cb):
    a, b = np.concatenate(ca), np.concatenate(cb); p, n01, n10 = mcn(a, b); lo, hi = pboot(a, b)
    cells = [round((y.mean() - x.mean()) * 100, 1) for x, y in zip(ca, cb)]
    print(f"  {name:34s} {a.mean()*100:5.1f} -> {b.mean()*100:5.1f} d={(b.mean()-a.mean())*100:+5.1f} p={p:.1e} ({n01} vs {n10}) "
          f"item CI[{lo*100:+.1f},{hi*100:+.1f}] per-task {cells}")
    return dict(acc_a=a.mean(), acc_b=b.mean(), diff=b.mean()-a.mean(), p=p, item_ci=[lo, hi], per_task=cells)

out = {}
print("central", acc(CONF, "central"), "base", acc(CONF, "base"))
for reg in ("shared", "own"):
    star = "lbe_soup" if acc(DEV, f"{reg}:lbe_soup") > acc(DEV, f"{reg}:lbe_base") else "lbe_base"
    print(f"[{reg}] DEV lbe_base {acc(DEV, reg+':lbe_base')*100:.1f} lbe_soup {acc(DEV, reg+':lbe_soup')*100:.1f} -> LBE*={star} (recorded {D['hypotheses'][reg]['LBE_star(selected on DEV)']})")
    singles = [acc(CONF, f"{reg}:single{j}") for j in range(4)]
    r = {"mean_single": float(np.mean(singles)), "best_single": float(np.concatenate(best_single(CONF, reg)).mean())}
    for k in ["ens_full", "soup", "lbe_base", "lbe_soup", "ens_full:prior_corrected", "lbe_base:prior_corrected", "lbe_soup:prior_corrected", "any_expert_correct"]:
        r[k] = acc(CONF, f"{reg}:{k}")
    print("  CONFIRM", {k: round(v * 100, 1) for k, v in r.items()})
    E, S = fl(CONF, f"{reg}:ens_full"), fl(CONF, f"{reg}:{star}")
    r["HE.1a ens - mean single"] = r["ens_full"] - r["mean_single"]
    r["HE.1b ens vs best single"] = cmp("HE.1b best single -> ens_full", best_single(CONF, reg), E)
    r["HE.2"] = cmp(f"HE.2 ens_full -> LBE*({star})", E, S)
    r["HE.3/4"] = cmp(f"HE.3/4 soup -> LBE*", fl(CONF, f"{reg}:soup"), S)
    r["HE.5"] = cmp("HE.5 lbe_base -> lbe_soup", fl(CONF, f"{reg}:lbe_base"), fl(CONF, f"{reg}:lbe_soup"))
    r["expl other LBE vs ens"] = cmp("expl ens_full -> other lbe", E, fl(CONF, f"{reg}:{'lbe_base' if star == 'lbe_soup' else 'lbe_soup'}"))
    r["expl prior-corrected"] = cmp("expl ens_pc -> lbe*_pc", fl(CONF, f"{reg}:ens_full:prior_corrected"), fl(CONF, f"{reg}:{star}:prior_corrected"))
    print(f"  HE.1a ens - mean single = {r['HE.1a ens - mean single']*100:+.1f}pp")
    out[reg] = r
json.dump(out, open(HERE / "inputs" / "lbe_reanalysis.json", "w"), indent=1, default=float)
