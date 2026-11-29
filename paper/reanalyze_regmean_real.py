"""Independent re-analysis of cash_regmean_real.json (real data, 8 datasets, seeds 0+1).  Same method
as reanalyze_latebind_real.py: recompute HGR.1-5 + honesty check from raw per-item flags, exact McNemar,
cluster bootstrap over the 16 (seed, dataset) cells, cell sign counts, Holm over HGR.2/3/5 (the p<.05
tests), per-seed and without-klue_nli views, and a cross-run check against cash_latebind_real.json."""
import json
import sys
from pathlib import Path
import numpy as np
from reanalyze_latebind_real import mcn, cboot, holm

HERE = Path(__file__).resolve().parent
SRC = sys.argv[1] if len(sys.argv) > 1 else "cash_regmean_real.json"   # e.g. cash_regmean_real_qwen2.5-1.5b-instruct.json
D = json.load(open(HERE / "inputs" / SRC))
L = json.load(open(HERE / "inputs" / "cash_latebind_real.json")) if SRC == "cash_regmean_real.json" else None
SEEDS = [str(s) for s in D["seeds"]]
DOMS = D["per_seed"][SEEDS[0]]["domains"]
F = lambda key, src=D: [np.array(src["per_seed"][s]["flags"][key][j], float) for s in SEEDS for j in range(len(DOMS))]
cat = np.concatenate
T = [("HGR.1", "every own", "own", "rm->own"),
     ("HGR.2", "rm vs base cache", "base->own", "rm->own"),
     ("HGR.3", "rm vs avg cache", "avg->own", "rm->own"),
     ("HGR.4", "router-free(rm) vs own", "own", "router_free(rm)"),
     ("HGR.5", "router-free(rm) vs rm union", "rm_everywhere:union_cons", "router_free(rm)"),
     ("honesty", "rm everywhere free vs own", "own", "rm_everywhere:free")]
nli = DOMS.index("klue_nli")
out, ps = {}, []
for tag, name, ka, kb in T:
    ca, cb = F(ka), F(kb); a, b = cat(ca), cat(cb)
    p, n01, n10 = mcn(a, b); lo, hi = cboot(ca, cb)
    keep = [i for i in range(len(ca)) if i % len(DOMS) != nli]
    seedd = {s: float(cat(cb[i*len(DOMS):(i+1)*len(DOMS)]).mean() - cat(ca[i*len(DOMS):(i+1)*len(DOMS)]).mean()) for i, s in enumerate(SEEDS)}
    out[tag] = dict(name=name, acc_a=a.mean(), acc_b=b.mean(), diff=b.mean()-a.mean(), p=p, n01=n01, n10=n10,
                    recorded_p=D["comparisons"].get(tag if tag != "honesty" else "honesty_check", {}).get("mcnemar_p"),
                    cluster_ci=[lo, hi], cells_b_better=int(sum(x.mean() < y.mean() for x, y in zip(ca, cb))),
                    cells_b_worse=int(sum(x.mean() > y.mean() for x, y in zip(ca, cb))),
                    no_nli_diff=cat([cb[i] for i in keep]).mean() - cat([ca[i] for i in keep]).mean(),
                    no_nli_ci=list(cboot([ca[i] for i in keep], [cb[i] for i in keep])), per_seed=seedd)
for tag, h in zip(["HGR.2", "HGR.3", "HGR.5"], holm([out[t]["p"] for t in ["HGR.2", "HGR.3", "HGR.5"]])):
    out[tag]["holm_p"] = h
out["route_ok"] = float(cat(F("router_free(rm):route_ok")).mean())
out["per_dataset"] = {k: {d: float(np.mean([D["per_seed"][s]["flags"][k][j] for s in SEEDS])) for j, d in enumerate(DOMS)}
                      for k in ["own", "base->own", "avg->own", "rm->own", "router_free(rm)", "rm_everywhere:free",
                                "rm_everywhere:cons", "rm_everywhere:union_cons"]}
out["union_equals_own_cons_per_item"] = bool(all((x == y).all() for x, y in zip(F("rm_everywhere:cons"), F("rm_everywhere:union_cons"))))
# cross-run: same experts / same items as cash_latebind_real?
out["cross_run_identical"] = None if L is None else {k: bool(all((x == y).all() for x, y in zip(F(k), F(kl, L))))
                              for k, kl in [("own", "every:own:free"), ("base->own", "late:base:k3:free"), ("avg->own", "late:avg:k3:free")]}
for t, v in out.items():
    if isinstance(v, dict) and "p" in v:
        print(f"{t:8s} {v['name']:30s} {v['acc_a']*100:.1f}->{v['acc_b']*100:.1f} d={v['diff']*100:+.2f} p={v['p']:.2e} rec={v['recorded_p']:.2e} "
              f"CI[{v['cluster_ci'][0]*100:+.1f},{v['cluster_ci'][1]*100:+.1f}] cells {v['cells_b_better']}/{v['cells_b_worse']} "
              f"noNLI {v['no_nli_diff']*100:+.2f} [{v['no_nli_ci'][0]*100:+.1f},{v['no_nli_ci'][1]*100:+.1f}] seeds {[round(x*100,1) for x in v['per_seed'].values()]} holm {v.get('holm_p','-')}")
print("route_ok", out["route_ok"], "| union==own-cons per item", out["union_equals_own_cons_per_item"], "| cross-run", out["cross_run_identical"])
for k, v in out["per_dataset"].items(): print(f"{k:26s}", " ".join(f"{x*100:5.1f}" for x in v.values()))
json.dump(out, open(HERE / "inputs" / SRC.replace("cash_", "").replace(".json", "_reanalysis.json"), "w"), indent=1, default=float)
