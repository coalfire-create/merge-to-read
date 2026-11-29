"""CASH-RC on real data: does the cache-matching merge give one lossless shared cache for 8 real experts?

Real-data counterpart of cash_regmean_cache.py, registered before that script or
cash_latebind_real.py had produced any result (only cash_latebind.py's dev seed 0 and three
rows of dev seed 1 had been seen).  The toy domains have distinct prompt templates, the easy
case for routing by input statistics; here the 8 datasets share languages and text styles
(three Korean, five English; two sentiment tasks, two news-topic tasks), so this is the test
that matters.

Setup: identical to cash_latebind_real.py -- same data/cash_real.json, same experts (cash_real's
cached ones if present, else the ones cash_latebind_real.py trains), first 200 test items per
dataset, k = 3, free greedy generation with 16 new tokens.  The cache-matching merge dW* is
built exactly as in cash_regmean_cache.py (closed form, alpha = 0.9) from each expert reading
the first 64 UNLABELED prompts of its own dataset (labels never used; unlabeled, train and test
splits are disjoint here, so nothing is transductive).
Pre-registered hypotheses, pooled over seeds x 8 datasets x 200 items, exact McNemar:
  HGR.1  Near-lossless shared cache: acc(rm -> own) >= acc(own everywhere) - 3pp.
  HGR.2  Better than a base cache:   acc(rm -> own) > acc(base -> own), p < 0.05.
  HGR.3  Better than the plain average as a cache: acc(rm -> own) > acc(avg -> own), p < 0.05.
  HGR.4  Router-free over the rm cache (largest own-label mass): accuracy >= acc(own) - 5pp.
  Honesty check, stated in advance: "rm everywhere" (RegMean as an ordinary merged model, no
  expert at inference).  If its free accuracy is >= acc(own) - 5pp, a known merge already solves
  the real-data benchmark and the rest of the CASH line is unnecessary on it.
  Amendment (2026-11-14 20:00, before any real-data result of this script or of
  cash_latebind_real.py existed; added after the toy runs showed the need for it):
  HGR.5  The fair no-domain-id competitor: "rm everywhere" decoding under the UNION of all
         datasets' label strings (no expert, no dataset id).  Hypothesis: router-free over the
         rm cache > rm union-constrained, p < 0.05.  On the toy benchmark the two tied
         (78.1 vs 78.6).  Correction made before any result: the real label strings are
         also disjoint and prefixed per dataset (감성:/SENT:/NEWS:/주제: ...), so the union
         constraint again reads the dataset off the label format; only the TASKS overlap
         (two sentiment, two news-topic), not the label strings.  A tie is therefore the
         likely outcome and would be reported as such.
         If HGR.5 fails, the shared cache has no accuracy advantage over a plain RegMean merge
         with union-constrained decoding and only its use for free-form generation remains.
  Reading the outcome: HGR.1 + HGR.2 hold -> a training-free, label-free single cache for
  standard LoRAs on real text (still a 0.5B model and short classification answers).  HGR.1
  fails while the toy HG.1 holds -> the toy result was an artefact of distinct prompt templates.

Env: RCR_SEEDS (default 0,1), RCR_RESULT, SMOKE=1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, argmax, combine, free_gen, label_scores, load_lowrank, logsumexp  # noqa: E402
from cash_latebind_real import expert_dir  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("RCR_SEEDS", "0,1").split(",")]
RESULT = os.environ.get("RCR_RESULT", "cash_regmean_real_smoke.json" if SMOKE else "cash_regmean_real.json")
K, N_TEST, N_GRAM, MAX_NEW = 3, (12 if SMOKE else 200), (8 if SMOKE else 64), 16


def run_seed(seed: int, tok, eos: set[int], domains: list[dict]) -> dict:
    t0 = time.time()
    if SMOKE:
        domains = domains[:3]
    N = len(domains)
    located = [expert_dir(seed, d) for d in domains]
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(p) for p, _ in located]
    gram_specs = [{"unlab": [(f"{d['instruction']}\n{x}", None) for x, _ in d["unlab"][:N_GRAM]]} for d in domains]
    rm, info = cache_matching_merge(model, tok, sw, E, gram_specs)
    pres = {"base": None, "avg": combine([(e, 1.0 / N) for e in E]), "rm": rm}
    print(f"  seed{seed} experts {[src for _, src in located]}; cache-matching merge from {info['gram_tokens']} unlabeled tokens [{time.time() - t0:.0f}s]", flush=True)
    flags: dict[str, list[list[bool]]] = {}
    union = list(dict.fromkeys(lab for d in domains for lab in d["labels"]))

    def put(key: str, d: int, f: list[bool]) -> None:
        flags.setdefault(key, [[] for _ in range(N)])[d] = f

    for di, d in enumerate(domains):
        test, labels = d["test"][:N_TEST], d["labels"]
        prompts, gold = [chat(f"{d['instruction']}\n{x}") for x, _ in test], [y for _, y in test]
        free = lambda k: [first_label(o, labels) == g for o, g in zip(free_gen(model, tok, sw, prompts, k, eos, max_new=MAX_NEW), gold)]  # noqa: E731
        own = E[di]
        sw.set(own, own)
        put("own", di, free(0))
        sw.set(rm, rm)
        put("rm_everywhere:free", di, free(0))
        put("rm_everywhere:cons", di, [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, 0), gold)])
        put("rm_everywhere:union_cons", di, [union[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, union, 0), gold)])
        for name, ad in pres.items():
            sw.set(ad, own)
            put(f"{name}->own", di, free(K))
        best = [(-1e30, -1, "")] * len(prompts)
        for i in range(N):
            sw.set(rm, E[i])
            for p, x in enumerate(label_scores(model, tok, sw, prompts, domains[i]["labels"], K)):
                m = logsumexp(x)
                if m > best[p][0]:
                    best[p] = (m, i, domains[i]["labels"][argmax(x)])
        put("router_free(rm)", di, [b[2] == g for b, g in zip(best, gold)])
        put("router_free(rm):route_ok", di, [b[1] == di for b in best])
        a = lambda key: sum(flags[key][di]) / len(test)  # noqa: E731
        print(f"  seed{seed} {d['name']:<10} own={a('own'):.3f} base->own={a('base->own'):.3f} avg->own={a('avg->own'):.3f} "
              f"rm->own={a('rm->own'):.3f} | rm everywhere free/cons={a('rm_everywhere:free'):.3f}/{a('rm_everywhere:cons'):.3f} | "
              f"router-free(rm)={a('router_free(rm)'):.3f} route_ok={a('router_free(rm):route_ok'):.3f} [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, pres, rm
    release_memory()
    return {"domains": [d["name"] for d in domains], "expert_source": [src for _, src in located], "merge_info": info,
            "flags": flags, "elapsed_s": time.time() - t0}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    domains = json.loads(DATA.read_text())
    print(f"device={DEVICE} seeds={SEEDS}", flush=True)
    runs: dict[int, dict] = {}
    for s in SEEDS:
        runs[s] = run_seed(s, tok, eos, domains)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))
    P = lambda key: [f for s in SEEDS for dom in runs[s]["flags"][key] for f in dom]  # noqa: E731
    a = lambda f: sum(f) / len(f)  # noqa: E731
    comps = {"HGR.1": compare("own", P("own"), "rm->own", P("rm->own")),
             "HGR.2": compare("base->own", P("base->own"), "rm->own", P("rm->own")),
             "HGR.3": compare("avg->own", P("avg->own"), "rm->own", P("rm->own")),
             "HGR.4": compare("own", P("own"), "router-free over rm cache", P("router_free(rm)")),
             "HGR.5": compare("rm everywhere, union-constrained", P("rm_everywhere:union_cons"), "router-free over rm cache", P("router_free(rm)")),
             "honesty_check": compare("own", P("own"), "rm everywhere", P("rm_everywhere:free"))}
    hyp = {"HGR.1_near_lossless_shared_cache(-3pp)": bool(a(P("rm->own")) >= a(P("own")) - 0.03),
           "HGR.2_beats_base_cache(p<.05)": bool(a(P("rm->own")) > a(P("base->own")) and comps["HGR.2"]["mcnemar_p"] < 0.05),
           "HGR.3_beats_avg_cache(p<.05)": bool(a(P("rm->own")) > a(P("avg->own")) and comps["HGR.3"]["mcnemar_p"] < 0.05),
           "HGR.4_router_free(-5pp)": bool(a(P("router_free(rm)")) >= a(P("own")) - 0.05),
           "HGR.5_router_free_beats_union_constrained(p<.05)": bool(a(P("router_free(rm)")) > a(P("rm_everywhere:union_cons")) and comps["HGR.5"]["mcnemar_p"] < 0.05),
           "honesty_check_regmean_alone_solves_benchmark(>=own-5pp)": bool(a(P("rm_everywhere:free")) >= a(P("own")) - 0.05)}
    names = runs[SEEDS[0]]["domains"]
    keys = sorted(runs[SEEDS[0]]["flags"])
    table = {k: {"pooled": prop(P(k)),
                 "per_dataset": {n: a([f for s in SEEDS for f in runs[s]["flags"][k][i]]) for i, n in enumerate(names)}} for k in keys}
    report = {"seeds": SEEDS, "k": K, "hypotheses": hyp, "comparisons": comps, "table": table, "smoke": SMOKE,
              "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<26} {table[k]['pooled']['rate']:.3f}  " + " ".join(f"{n}={v:.2f}" for n, v in table[k]["per_dataset"].items()))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
