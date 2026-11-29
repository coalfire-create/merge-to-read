"""Independent re-analysis of cash_latebind.json (phase 1), written without reusing cash_latebind.py code.

1. Recompute every confirm-split accuracy in HL.1-HL.6 from the raw per-item flags and check them
   against the recorded numbers.
2. Exact McNemar from scratch (binomial on discordant pairs) -> must match the recorded p.
3. What the original analysis did NOT do (reviewer-facing robustness):
   a. Cluster bootstrap: the 800 items are 20 (seed, domain) clusters of 40.  Items inside a domain
      are not independent, so resample clusters (10,000 draws) and report the CI of the difference.
   b. Per-cluster sign test: in how many of the 20 (seed, domain) cells does b beat a?
   c. Holm-Bonferroni over the 5 directional hypothesis tests.
   d. "Learnable" domains only (own expert >= 80% on that cell), where a lossy cache is visible.
No hypothesis is re-judged here; this only checks whether the recorded verdicts survive.
"""
import json
import math
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "inputs" / "cash_latebind.json"))
CONF = [str(s) for s in D["confirm_seeds"]]
STAR = D["hypotheses"]["merged_star(selected on DEV)"]

# (name, a, b, direction) -- b is the proposed / larger arm in the registered statement
TESTS = [
    ("HL.1 base cache is lossy", "late:base:k3:free", "every:own:free"),
    ("HL.2 merged cache > base cache", "late:base:k3:free", f"late:{STAR}:k3:free"),
    ("HL.3 merged cache vs oracle", "every:own:free", f"late:{STAR}:k3:free"),
    ("HL.4 merged cache > wrong-expert cache", "late:wrong:k3:free", f"late:{STAR}:k3:free"),
    ("HL.5 > merged+constraint", f"every:{STAR}:cons", f"late:{STAR}:k3:free"),
    ("HL.6 router-free (maxlp) vs oracle", "every:own:free", f"rf:{STAR}:maxlp"),
    ("expl. router-free (mass) vs oracle", "every:own:free", f"rf:{STAR}:mass"),
]


def clusters(key):
    """list of 20 arrays (seed, domain) of 0/1 flags, confirm seeds only"""
    return [np.array(dom, dtype=float) for s in CONF for dom in D["per_seed"][s]["flags"][key]]


def mcnemar_exact(a, b):
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, n01, n10


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    rng = random.Random(0)
    own = clusters("every:own:free")
    learn = [i for i, c in enumerate(own) if c.mean() >= 0.8]
    rows, ps = [], []
    for name, ka, kb in TESTS:
        A, B = clusters(ka), clusters(kb)
        a, b = np.concatenate(A), np.concatenate(B)
        p, n01, n10 = mcnemar_exact(a, b)
        diffs = [B[i].mean() - A[i].mean() for i in range(len(A))]
        boot = []
        for _ in range(10000):
            idx = [rng.randrange(len(A)) for _ in range(len(A))]
            boot.append(np.concatenate([B[i] for i in idx]).mean() - np.concatenate([A[i] for i in idx]).mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        la = np.concatenate([A[i] for i in learn]).mean() if learn else float("nan")
        lb = np.concatenate([B[i] for i in learn]).mean() if learn else float("nan")
        rec = D["table"].get(ka, {}).get("confirm", {}).get("rate"), D["table"].get(kb, {}).get("confirm", {}).get("rate")
        rows.append(dict(test=name, a=ka, b=kb, acc_a=a.mean(), acc_b=b.mean(), recorded=rec, diff=b.mean() - a.mean(),
                         mcnemar_p=p, b_only=n01, a_only=n10, cluster_ci95=[lo, hi],
                         cells_b_wins=wins, cells_b_loses=losses, n_cells=len(A),
                         learnable_acc_a=la, learnable_acc_b=lb, n_learnable_cells=len(learn)))
        ps.append(p)
    adj = holm(ps[:5])
    for r, pa in zip(rows, adj + [None] * (len(rows) - 5)):
        r["holm_p(HL.1-5)"] = pa
    out = dict(merged_star=STAR, confirm_seeds=CONF, rows=rows)
    (HERE / "inputs" / "latebind_reanalysis.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"merged* = {STAR}; learnable cells (own >= 80%): {len(learn)}/20")
    print(f"{'test':42s} {'a':>6s} {'b':>6s} {'rec a/b':>13s} {'diff':>6s} {'McN p':>8s} {'Holm p':>8s} {'cluster CI95':>17s} {'cells +/-':>9s} {'learnable a->b':>15s}")
    for r in rows:
        ra, rb = r["recorded"]
        hp = r["holm_p(HL.1-5)"]
        print(f"{r['test']:42s} {100*r['acc_a']:6.1f} {100*r['acc_b']:6.1f} {('%.1f/%.1f' % (100*(ra or 0), 100*(rb or 0))):>13s} "
              f"{100*r['diff']:+6.1f} {r['mcnemar_p']:8.1e} {('%.1e' % hp) if hp is not None else '—':>8s} "
              f"[{100*r['cluster_ci95'][0]:+5.1f},{100*r['cluster_ci95'][1]:+5.1f}] {r['cells_b_wins']:>4d}/{r['cells_b_loses']:<4d} "
              f"{100*r['learnable_acc_a']:6.1f}->{100*r['learnable_acc_b']:5.1f}")


if __name__ == "__main__":
    main()
