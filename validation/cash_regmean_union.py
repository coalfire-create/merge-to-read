"""CASH-RU (EXPLORATORY): the fair no-domain-id competitor to the shared cache.

Written after cash_regmean_cache.py's confirm result was seen.  There, "rm everywhere +
constraint" (78.6%) restricts decoding to the GOLD domain's label set, i.e. it is told the
domain id, while "router-free over the rm cache" (78.1%) is not.  The like-for-like baseline
is the RegMean-style merged model decoding under the UNION of all 10 domains' labels, with no
expert and no domain id.  This script measures exactly that on the same experts, merge
(cache_matching_merge, alpha = 0.9), seeds and test items, so its per-item flags pair with
results/cash_regmean_cache.json in the same order.

Conditions (rm adapter everywhere, no expert):
  rm:union_cons   argmax of sum log P(label) over the de-duplicated union of all label strings;
                  correct iff the chosen string equals the gold label
  rm:own_cons     the gold domain's label set (re-run of the known 78.6 for pairing/sanity)
Not a hypothesis test: no verdict is pre-registered, numbers are reported as exploratory.
Known bias, same as every constrained condition here: scores are summed token log-probs, so
longer labels are penalised; with a union of unequal-length labels this may hurt the baseline.
A length-normalised variant (mean log-prob per token) is therefore reported too.

Env: RU_SEEDS (default 0,1,2,3), SMOKE=1.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "track1-distillation-merging" / "src"))
from cash_latebind import Switch, argmax, label_scores, load_lowrank  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import domain_specs  # noqa: E402
from common import DEVICE, chat, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402

EXPERTS = HERE / "work" / "cash_scaling"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("RU_SEEDS", "0,1,2,3").split(",")]
RESULT = "cash_regmean_union_smoke.json" if SMOKE else "cash_regmean_union.json"


def run_seed(seed: int, tok) -> dict:
    t0 = time.time()
    specs = domain_specs(seed)
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(EXPERTS / f"seed{seed}" / f"expert_{s['name']}") for s in specs]
    rm, _ = cache_matching_merge(model, tok, sw, E, specs)
    union = list(dict.fromkeys(lab for s in specs for lab in s["labels"]))
    ntok = [len(tok(lab, add_special_tokens=False)["input_ids"]) for lab in union]
    n_dom = 3 if SMOKE else len(specs)
    flags = {k: [[] for _ in range(n_dom)] for k in ("rm:union_cons", "rm:union_cons_lennorm", "rm:own_cons", "rm:union_in_domain")}
    sw.set(rm, rm)
    for d in range(n_dom):
        s = specs[d]
        test = s["test"][:8] if SMOKE else s["test"]
        prompts, gold, labels = [chat(p) for p, _ in test], [g for _, g in test], s["labels"]
        sc = label_scores(model, tok, sw, prompts, union, 0)
        pick = [union[argmax(x)] for x in sc]
        flags["rm:union_cons"][d] = [p == g for p, g in zip(pick, gold)]
        flags["rm:union_in_domain"][d] = [p in labels for p in pick]
        flags["rm:union_cons_lennorm"][d] = [union[argmax([v / n for v, n in zip(x, ntok)])] == g for x, g in zip(sc, gold)]
        flags["rm:own_cons"][d] = [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, 0), gold)]
        print(f"  seed{seed} {s['name']:<10} " + " ".join(f"{k}={sum(v[d]) / len(test):.2f}" for k, v in flags.items()) + f" [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, rm
    release_memory()
    return {"domains": [s["name"] for s in specs[:n_dom]], "union_labels": union, "union_label_tokens": ntok, "flags": flags}


def main() -> None:
    tok = load_tokenizer()
    print(f"device={DEVICE} seeds={SEEDS} (exploratory)", flush=True)
    runs = {s: run_seed(s, tok) for s in SEEDS}
    groups = {"all": SEEDS, "dev(0,1)": [s for s in SEEDS if s in (0, 1)], "confirm(2,3)": [s for s in SEEDS if s in (2, 3)]}
    table = {g: {k: prop([f for s in seeds for dom in runs[s]["flags"][k] for f in dom]) for k in runs[seeds[0]]["flags"]}
             for g, seeds in groups.items() if seeds}
    for g, t in table.items():
        print(g, " ".join(f"{k}={v['rate']:.3f}" for k, v in t.items()))
    print("saved", save_json({"exploratory": True, "seeds": SEEDS, "table": table, "per_seed": {str(s): v for s, v in runs.items()}}, RESULT))


if __name__ == "__main__":
    main()
