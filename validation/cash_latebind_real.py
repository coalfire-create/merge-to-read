"""CASH-LB on real data: one base prompt pass, expert read-outs, no router, no merge.

Real-data replication of cash_latebind.py.  Registered while the toy full run was still
executing: its results were not available; only its 24-item smoke had been seen (3 domains whose
experts are at chance), where a base cache looked sufficient and label-mass picked the right
expert.  Those two impressions shaped the direction of HRL.1 and the choice of selector in HRL.3;
all thresholds below were fixed before any real-data number existed.

Data: data/cash_real.json (read-only) -- 8 public datasets, one expert LoRA per dataset
(200 train items, 3 epochs, r=16, prompt "instruction\\ntext" -> label code; this is cash_real.py's
expert recipe, and its cached experts work/cash_real/seed{S}/expert_<name> are reused read-only
when they exist, otherwise the same recipe is trained into work/cash_latebind_real/).
Test = the first 200 test items per dataset (1600 per seed).  Everything is fixed a priori, so
there is no dev/confirm split: k = 3, merged prefix = exact average of the 8 experts ("avg").
Conditions (free greedy generation, 16 new tokens, first label string found, unless marked):
  own            the dataset's expert reads the whole prompt        (= oracle routing)
  base -> own    prompt prefix under the base model, expert on the last k tokens + answer
  avg  -> own    prompt prefix under the average of the 8 experts
  ta0.4 -> own   prompt prefix under the task-arithmetic sum (lambda 0.4)      [secondary]
  wrong -> own   prompt prefix under the next dataset's expert                 [control]
  own -> base    expert prefix, base read-out                                  [diagnostic]
  base / avg / ta0.4 everywhere, free and label-constrained                    [reference]
  router-free    all 8 experts read out over the SAME base cache; pick the expert whose own label
                 set receives the largest probability mass, answer with its best label.  No task
                 id, no router, no merge.  ("full" = same selector, each expert reading the
                 whole prompt itself; "maxlp" = pick by best single label log-prob.)

Pre-registered hypotheses, pooled over seeds x 8 datasets x 200 items, exact McNemar:
  HRL.1  A base cache is enough: acc(own) - acc(base -> own) <= 3pp.
  HRL.2  A merged prefix is better than a base prefix: acc(avg -> own) > acc(base -> own), p < 0.05.
  HRL.3  No router needed: the mass selector over the base cache picks the right expert on
         >= 95% of items, and its answer accuracy is >= acc(own) - 3pp.
  HRL.4  Sharing the cache does not hurt the selector: router-free(base cache) >=
         router-free(full) - 2pp.
  Reading the outcome, stated in advance:
    - HRL.1 + HRL.3 hold: oracle-routing accuracy from ONE base prompt pass plus 8 three-token
      read-outs, with no router and no merged model.  Then merging/CASH is unnecessary whenever
      the experts are still available (HRL.2 says whether a merged encoder adds anything).
    - HRL.1 fails, HRL.2 holds: the merged adapter earns its place as the shared encoder.
    - HRL.1 and HRL.2 fail: experts must read the prompt themselves on real text; late binding
      does not transfer from the toy setting.
  Reported, not hypotheses: k in {1, 5}; constrained accuracy; per-dataset table; comparison with
  cash_real.py's merged / cash numbers when its results exist (different item counts, unpaired).

Known limitations, stated in advance: 0.5B model, classification with short answers only (no
long-form generation), cost counted in prompt-token forwards rather than wall-clock.

Env: LBR_SEEDS (default 0,1), LBR_RESULT, SMOKE=1.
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
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json, train_lora_lean  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SHARED = HERE / "work" / "cash_real"
SMOKE = os.environ.get("SMOKE") == "1"
WORK = HERE / "work" / ("cash_latebind_real_smoke" if SMOKE else "cash_latebind_real")  # smoke experts are throwaway
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("LBR_SEEDS", "0,1").split(",")]
RESULT = os.environ.get("LBR_RESULT", "cash_latebind_real_smoke.json" if SMOKE else "cash_latebind_real.json")
KS, K_MAIN, N_TEST, MAX_NEW = [1, 3, 5], 3, (12 if SMOKE else 200), 16


def expert_dir(seed: int, d: dict) -> tuple[Path, str]:
    shared = SHARED / f"seed{seed}" / f"expert_{d['name']}"
    if (shared / "adapter_model.safetensors").exists():
        return shared, "cash_real"
    own = WORK / f"seed{seed}" / f"expert_{d['name']}"
    if not (own / "adapter_model.safetensors").exists():
        items = d["train"][:16] if SMOKE else d["train"]
        train_lora_lean([(f"{d['instruction']}\n{x}", y) for x, y in items], own, seed=seed,
                        epochs=1 if SMOKE else 3, lr=3e-4, r=16, micro_batch=2)
    return own, "trained_here"


def run_seed(seed: int, tok, eos: set[int], domains: list[dict]) -> dict:
    t0 = time.time()
    if SMOKE:
        domains = domains[:3]
    N = len(domains)
    located = [expert_dir(seed, d) for d in domains]
    print(f"  seed{seed} experts: {[(d['name'], src) for d, (_, src) in zip(domains, located)]} [{time.time() - t0:.0f}s]", flush=True)
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(p) for p, _ in located]
    pres = {"base": None, "avg": combine([(e, 1.0 / N) for e in E]), "ta0.4": combine([(e, 0.4) for e in E])}
    flags: dict[str, list[list[bool]]] = {}
    ptoks = []

    def put(key: str, d: int, f: list[bool]) -> None:
        flags.setdefault(key, [[] for _ in range(N)])[d] = f

    for di, d in enumerate(domains):
        test = d["test"][:N_TEST]
        labels = d["labels"]
        prompts, gold = [chat(f"{d['instruction']}\n{x}") for x, _ in test], [y for _, y in test]
        ptoks.append(sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts) / len(prompts))

        def free(k: int) -> list[bool]:
            outs = free_gen(model, tok, sw, prompts, k, eos, max_new=MAX_NEW)
            return [first_label(o, labels) == g for o, g in zip(outs, gold)]

        def cons(k: int) -> list[bool]:
            return [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, k), gold)]

        own, wrong = E[di], E[(di + 1) % N]
        for name, ad in [("own", own), *pres.items()]:
            sw.set(ad, ad)
            put(f"every:{name}:free", di, free(0))
            put(f"every:{name}:cons", di, cons(0))
        for name, ad in [("wrong", wrong), *pres.items()]:
            sw.set(ad, own)
            for k in KS:
                put(f"late:{name}:k{k}:free", di, free(k))
            put(f"late:{name}:k{K_MAIN}:cons", di, cons(K_MAIN))
        sw.set(own, None)
        put(f"rev:own->base:k{K_MAIN}:free", di, free(K_MAIN))
        for name in ("base", "full"):
            best = {"mass": [(-1e30, -1, "")] * len(prompts), "maxlp": [(-1e30, -1, "")] * len(prompts)}
            for i in range(N):
                sw.set(E[i] if name == "full" else None, E[i])
                sc = label_scores(model, tok, sw, prompts, domains[i]["labels"], K_MAIN)
                for p, x in enumerate(sc):
                    j = argmax(x)
                    for sel, val in (("mass", logsumexp(x)), ("maxlp", x[j])):
                        if val > best[sel][p][0]:
                            best[sel][p] = (val, i, domains[i]["labels"][j])
            for sel in ("mass", "maxlp"):
                put(f"rf:{name}:{sel}", di, [b[2] == g for b, g in zip(best[sel], gold)])
                put(f"rf:{name}:{sel}:route_ok", di, [b[1] == di for b in best[sel]])
        a = lambda key: sum(flags[key][di]) / len(test)  # noqa: E731
        print(f"  seed{seed} {d['name']:<10} own={a('every:own:free'):.3f} base->own={a('late:base:k3:free'):.3f} "
              f"avg->own={a('late:avg:k3:free'):.3f} wrong->own={a('late:wrong:k3:free'):.3f} own->base={a('rev:own->base:k3:free'):.3f} "
              f"avg_everywhere(free/cons)={a('every:avg:free'):.3f}/{a('every:avg:cons'):.3f} "
              f"rf_base(mass)={a('rf:base:mass'):.3f} route_ok={a('rf:base:mass:route_ok'):.3f} [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, pres
    release_memory()
    return {"domains": [d["name"] for d in domains], "expert_source": [src for _, src in located],
            "flags": flags, "prompt_tokens": ptoks, "elapsed_s": time.time() - t0}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    domains = json.loads(DATA.read_text())
    print(f"device={DEVICE} seeds={SEEDS} datasets={[d['name'] for d in domains]}", flush=True)
    runs: dict[int, dict] = {}
    for s in SEEDS:
        runs[s] = run_seed(s, tok, eos, domains)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))

    P = lambda key: [f for s in SEEDS for dom in runs[s]["flags"][key] for f in dom]  # noqa: E731
    a = lambda f: sum(f) / len(f)  # noqa: E731
    own, base_l, avg_l = P("every:own:free"), P(f"late:base:k{K_MAIN}:free"), P(f"late:avg:k{K_MAIN}:free")
    rf, rf_full, route = P("rf:base:mass"), P("rf:full:mass"), P("rf:base:mass:route_ok")
    comps = {"HRL.1": compare("base->own", base_l, "own", own), "HRL.2": compare("base->own", base_l, "avg->own", avg_l),
             "HRL.3": compare("own", own, "router-free(base cache, mass)", rf),
             "HRL.4": compare("router-free(full, mass)", rf_full, "router-free(base cache, mass)", rf)}
    hyp = {"HRL.1_base_cache_enough(<=3pp)": bool(a(own) - a(base_l) <= 0.03),
           "HRL.2_merged_prefix_better(p<.05)": bool(a(avg_l) > a(base_l) and comps["HRL.2"]["mcnemar_p"] < 0.05),
           "HRL.3_router_free(route>=95%,acc>=own-3pp)": bool(a(route) >= 0.95 and a(rf) >= a(own) - 0.03),
           "HRL.4_shared_cache_selector(-2pp)": bool(a(rf) >= a(rf_full) - 0.02)}
    keys = sorted(runs[SEEDS[0]]["flags"])
    names = runs[SEEDS[0]]["domains"]
    table = {k: {"pooled": prop(P(k)),
                 "per_dataset": {n: a([f for s in SEEDS for f in runs[s]["flags"][k][runs[s]["domains"].index(n)]]) for n in names}}
             for k in keys}
    T = sum(sum(runs[s]["prompt_tokens"]) for s in SEEDS) / sum(len(runs[s]["prompt_tokens"]) for s in SEEDS)
    N = len(names)
    cost = {"mean_prompt_tokens": T, "experts": N, "k": K_MAIN,
            "prompt_token_forwards_one_routed_expert": T, f"prompt_token_forwards_all_{N}_experts_separately": N * T,
            f"prompt_token_forwards_all_{N}_experts_shared_base_cache": (T - K_MAIN) + N * K_MAIN,
            "ratio_shared_over_one_routed_expert": ((T - K_MAIN) + N * K_MAIN) / T}
    ref = {}
    for f in sorted((HERE / "results").glob("cash_real_seed*.json")):
        ref[f.name] = "present (see file; unpaired reference)"
    report = {"seeds": SEEDS, "k_main": K_MAIN, "hypotheses": hyp, "comparisons": comps, "table": table,
              "cost_prompt_token_forwards": cost, "cash_real_results_present": ref, "smoke": SMOKE,
              "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<30} {table[k]['pooled']['rate']:.3f}  " + " ".join(f"{n}={v:.2f}" for n, v in table[k]["per_dataset"].items()))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
