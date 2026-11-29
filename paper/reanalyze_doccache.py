"""Independent re-analysis of cash_doccache.json (8 real datasets, document-first prompts, seeds 0+1 pooled).
Recompute HD.1-4 from raw per-item flags: exact McNemar, cluster bootstrap over the 16 (seed, dataset) cells,
cell signs, per-seed, without KLUE-NLI, and the bootstrap probability that the HD.1 loss exceeds the 3pp margin."""
import json
from pathlib import Path
import numpy as np
from reanalyze_latebind_real import mcn, cboot

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "inputs" / "cash_doccache.json"))
SEEDS = [str(s) for s in D["seeds"]]; DOMS = D["per_seed"][SEEDS[0]]["domains"]; nd = len(DOMS)
F = lambda k: [np.array(D["per_seed"][s]["flags"][k][j], float) for s in SEEDS for j in range(nd)]
cat = np.concatenate
T = [("HD.1", "fp_base", "own"), ("HD.2", "int8_base", "fp_base"), ("HD.3", "fp_base", "fp_avg"),
     ("HD.4", "fp_avg", "int8_avg"), ("expl int4", "fp_base", "int4_base")]
nli = DOMS.index("klue_nli"); out = {}
for tag, ka, kb in T:
    ca, cb = F(ka), F(kb); a, b = cat(ca), cat(cb); p, n01, n10 = mcn(a, b); lo, hi = cboot(ca, cb)
    keep = [i for i in range(len(ca)) if i % nd != nli]
    out[tag] = dict(a=ka, b=kb, acc_a=a.mean(), acc_b=b.mean(), diff=b.mean() - a.mean(), p=p, n01=n01, n10=n10,
                    recorded_p=D["comparisons"].get(tag, {}).get("mcnemar_p"), cluster_ci=[lo, hi],
                    cells=[int(sum(x.mean() < y.mean() for x, y in zip(ca, cb))), int(sum(x.mean() > y.mean() for x, y in zip(ca, cb)))],
                    per_seed=[float(cat(cb[i*nd:(i+1)*nd]).mean() - cat(ca[i*nd:(i+1)*nd]).mean()) for i in range(len(SEEDS))],
                    no_nli=float(cat([cb[i] for i in keep]).mean() - cat([ca[i] for i in keep]).mean()))
    v = out[tag]
    print(f"{tag:10s} {ka}->{kb}: {v['acc_a']*100:.2f} -> {v['acc_b']*100:.2f} d={v['diff']*100:+.2f} p={p:.2e} rec={v['recorded_p']} "
          f"({n10} vs {n01}) CI[{lo*100:+.1f},{hi*100:+.1f}] cells {v['cells']} seeds {[round(x*100,2) for x in v['per_seed']]} noNLI {v['no_nli']*100:+.2f}")
# HD.1 margin: bootstrap share of cluster resamples where own - fp_base > 3pp
r = np.random.default_rng(1); ca, cb = F("fp_base"), F("own"); m = len(ca); ds = []
for _ in range(10000):
    idx = r.integers(0, m, m); ds.append(cat([cb[i] for i in idx]).mean() - cat([ca[i] for i in idx]).mean())
out["HD1_P(loss>3pp)_cluster"] = float(np.mean(np.array(ds) > 0.03)); print("HD.1 P(loss > 3pp) over cluster resamples:", out["HD1_P(loss>3pp)_cluster"])
out["handoff_identical"] = bool(all((x == y).all() for x, y in zip(F("fp_base"), F("fp_base_handoff")))); print("mask == hand-off per item:", out["handoff_identical"])
out["per_dataset"] = {k: {d: D["table"][k]["per_dataset"][d] for d in DOMS} for k in ["own", "fp_base", "fp_avg", "int8_base", "int8_avg", "int4_base"]}
for k, v in out["per_dataset"].items(): print(f"{k:10s}", " ".join(f"{x*100:5.1f}" for x in v.values()))
json.dump(out, open(HERE / "inputs" / "doccache_reanalysis.json", "w"), indent=1, default=float)
