"""Independent re-analysis of cash_regmean_cache.json (same method as reanalyze_latebind.py).

Checks HG.1-4 + the honesty check from raw per-item flags, adds (seed, domain) cluster bootstrap, per-cell sign counts,
dev-seed and all-seed pooled versions (the CASH session flagged seed dependence), and the learnable-cell subset.
"""
import json
import math
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "inputs" / "cash_regmean_cache.json"))
TESTS = [
    ("HG.1 rm cache vs own (lossless?)", "every:own:free", "late:rm:k3:free"),
    ("HG.2 rm cache vs base cache", "late:base:k3:free", "late:rm:k3:free"),
    ("HG.3 rm cache vs ssvd cache", "late:ssvd:k3:free", "late:rm:k3:free"),
    ("HG.4 router-free mass over rm vs own", "every:own:free", "rf:rm:mass"),
    ("honesty: rm model free vs own", "every:own:free", "every:rm:free"),
    ("rm+constraint vs rm cache", "every:rm:cons", "late:rm:k3:free"),
    ("rm free vs rm cache", "every:rm:free", "late:rm:k3:free"),
]


def clusters(key, seeds):
    return [np.array(dom, float) for s in seeds for dom in D["per_seed"][s]["flags"][key]]


def mcnemar(a, b):
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0


def run(seeds, label, rng):
    own = clusters("every:own:free", seeds)
    learn = [i for i, c in enumerate(own) if c.mean() >= 0.8]
    print(f"\n== {label} seeds {seeds}; learnable cells {len(learn)}/{len(own)}")
    out = []
    for name, ka, kb in TESTS:
        A, B = clusters(ka, seeds), clusters(kb, seeds)
        a, b = np.concatenate(A), np.concatenate(B)
        boot = []
        for _ in range(10000):
            idx = [rng.randrange(len(A)) for _ in A]
            boot.append(np.concatenate([B[i] for i in idx]).mean() - np.concatenate([A[i] for i in idx]).mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        d = [B[i].mean() - A[i].mean() for i in range(len(A))]
        la = np.concatenate([A[i] for i in learn]).mean()
        lb = np.concatenate([B[i] for i in learn]).mean()
        r = dict(test=name, acc_a=a.mean(), acc_b=b.mean(), diff=b.mean() - a.mean(), p=mcnemar(a, b), cluster_ci=[lo, hi],
                 wins=sum(x > 0 for x in d), losses=sum(x < 0 for x in d), learn_a=la, learn_b=lb)
        out.append(r)
        print(f"{name:38s} {100*r['acc_a']:5.1f} -> {100*r['acc_b']:5.1f} ({100*r['diff']:+5.1f}) p={r['p']:.1e} "
              f"cluster[{100*lo:+5.1f},{100*hi:+5.1f}] cells {r['wins']}/{r['losses']} | learnable {100*la:5.1f}->{100*lb:5.1f}")
    return out


def main():
    rng = random.Random(0)
    conf, dev = [str(s) for s in D["confirm_seeds"]], [str(s) for s in D["dev_seeds"]]
    res = {"confirm": run(conf, "CONFIRM", rng), "dev": run(dev, "DEV", rng), "all": run(dev + conf, "ALL", rng)}
    print("\nrecorded confirm:", {k: (round(v["acc_a"], 4), round(v["acc_b"], 4), f"{v['mcnemar_p']:.2e}") for k, v in D["comparisons_confirm"].items()})
    print("k sweep (confirm):", {k: D["table"][f"late:rm:k{k}:free"]["confirm"]["rate"] for k in (1, 3, 5)},
          "(dev):", {k: D["table"][f"late:rm:k{k}:free"]["dev"] for k in (1, 3, 5)})
    print("route_ok confirm:", D["table"]["rf:rm:mass:route_ok"]["confirm"]["rate"])
    (HERE / "inputs" / "regmean_reanalysis.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
