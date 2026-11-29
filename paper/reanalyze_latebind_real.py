"""Independent re-analysis of cash_latebind_real.json (real data, 8 datasets, seeds 0+1), written
without reusing cash_latebind_real.py code.  Recompute HRL.1-4 from raw per-item flags, exact McNemar
from scratch, cluster bootstrap over the 16 (seed, dataset) cells, cell sign counts, Holm over the
directional tests, and an exploratory 'informative datasets' view (own >= 0.6 on both seeds).
No verdict is re-judged; this only checks whether the recorded ones survive."""
import json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "inputs" / "cash_latebind_real.json"))
SEEDS = [str(s) for s in D["seeds"]]
DOMS = D["per_seed"][SEEDS[0]]["domains"]
F = lambda key: [np.array(D["per_seed"][s]["flags"][key][j], float) for s in SEEDS for j in range(len(DOMS))]
cat = lambda cl: np.concatenate(cl)

def mcn(a, b):
    n01 = int(((a == 0) & (b == 1)).sum()); n10 = int(((a == 1) & (b == 0)).sum()); n = n01 + n10
    k = min(n01, n10)
    return (min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0), n01, n10

def cboot(ca, cb, B=10000, seed=0):
    r = np.random.default_rng(seed); m = len(ca); out = []
    for _ in range(B):
        idx = r.integers(0, m, m)
        out.append(np.concatenate([cb[i] for i in idx]).mean() - np.concatenate([ca[i] for i in idx]).mean())
    return np.percentile(out, [2.5, 97.5])

def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj

def main():
    T = [("HRL.1 own vs base->own", "late:base:k3:free", "every:own:free"),
         ("HRL.2 avg->own vs base->own", "late:base:k3:free", "late:avg:k3:free"),
         ("HRL.3 rf(base,mass) vs own", "every:own:free", "rf:base:mass"),
         ("HRL.4 rf(base) vs rf(full)", "rf:full:mass", "rf:base:mass"),
         ("expl ta0.4->own vs base->own", "late:base:k3:free", "late:ta0.4:k3:free"),
         ("expl wrong->own vs base->own", "late:base:k3:free", "late:wrong:k3:free"),
         ("expl own vs avg->own", "late:avg:k3:free", "every:own:free")]
    own_cells = F("every:own:free")
    inf = [j for j in range(len(DOMS)) if all(own_cells[si * len(DOMS) + j].mean() >= 0.6 for si in range(len(SEEDS)))]
    out = {"informative_datasets": [DOMS[j] for j in inf], "tests": {}}
    ps = []
    for name, ka, kb in T:
        ca, cb = F(ka), F(kb); a, b = cat(ca), cat(cb)
        p, n01, n10 = mcn(a, b); lo, hi = cboot(ca, cb)
        wins = sum(x.mean() < y.mean() for x, y in zip(ca, cb)); loss = sum(x.mean() > y.mean() for x, y in zip(ca, cb))
        sel = [si * len(DOMS) + j for si in range(len(SEEDS)) for j in inf]
        ia, ib = cat([ca[i] for i in sel]), cat([cb[i] for i in sel])
        rec = D["comparisons"].get(name[:5].strip(), {})
        out["tests"][name] = dict(acc_a=a.mean(), acc_b=b.mean(), diff=b.mean() - a.mean(), p=p, n01=n01, n10=n10,
                                  cluster_ci=[lo, hi], cell_wins=wins, cell_losses=loss,
                                  informative_diff=ib.mean() - ia.mean(), recorded_p=rec.get("mcnemar_p"))
        if name.startswith("HRL"): ps.append(p)
    for (name, *_), h in zip([t for t in T if t[0].startswith("HRL")], holm(ps)):
        out["tests"][name]["holm_p"] = h
    ro = cat(F("rf:base:mass:route_ok")); rof = cat(F("rf:full:mass:route_ok"))
    out["routing"] = {"rf_base_mass": ro.mean(), "rf_full_mass": rof.mean()}
    out["per_dataset"] = {k: {d: D["table"][k]["per_dataset"][d] for d in DOMS} for k in
                          ["every:own:free", "late:base:k3:free", "late:avg:k3:free", "late:wrong:k3:free", "rf:base:mass"]}
    for name, t in out["tests"].items():
        print(f"{name:32s} a={t['acc_a']:.4f} b={t['acc_b']:.4f} d={t['diff']*100:+.2f}pp p={t['p']:.2e} (rec {t['recorded_p']}) "
              f"CI[{t['cluster_ci'][0]*100:+.1f},{t['cluster_ci'][1]*100:+.1f}] cells {t['cell_wins']}W/{t['cell_losses']}L "
              f"inf {t['informative_diff']*100:+.2f} holm {t.get('holm_p','-')}")
    print("routing", out["routing"]); print("informative", out["informative_datasets"])
    json.dump(out, open(HERE / "inputs" / "latebind_real_reanalysis.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
