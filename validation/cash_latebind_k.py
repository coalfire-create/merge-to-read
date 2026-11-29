"""CASH-LB k-sweep (EXPLORATORY): how many trailing prompt tokens must the expert re-read?

Written after cash_latebind.py's confirm result (seeds 2,3, 800 items): own 78.9%, base cache
60.9%, merged cache (avg) 70.1%, ssvd cache 72.1% at k = 3.  The remaining gap is concentrated
in domains whose decisive token sits at the very end of the prompt (unit: own 1.00, base 0.33,
ssvd 0.65), which k = 3 (the assistant header) never lets the expert re-read.  k = whole prompt
is by construction the expert everywhere, so there is a cost/accuracy curve in between; this
script measures it.

This is exploratory, not confirmatory: it was designed after seeing the confirm seeds, no
hypothesis is tested, and its numbers must be reported as such.  Same experts, domains, test
items and metric as cash_latebind.py (N = 10, free greedy generation, 12 new tokens).
Prefix encoders: base, avg (1/N), ssvd, rm (cache-matching merge from cash_regmean_cache.py).
k in {3, 6, 9, 12, 15}; prompts average ~20 tokens, and k is capped at the prompt length by
construction (left-padded batches: rows shorter than k are simply all-expert).
Output: accuracy per (encoder, k), pooled per seed group, plus the mean fraction of prompt
tokens the expert re-reads, i.e. the compute that is NOT shared.

Env: LBK_SEEDS (default 0,1,2,3), SMOKE=1.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "track1-distillation-merging" / "src"))
from cash_latebind import Switch, combine, free_gen, load_lowrank  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import domain_specs, first_label  # noqa: E402
from common import DEVICE, chat, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402

EXPERTS = HERE / "work" / "cash_scaling"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("LBK_SEEDS", "0,1,2,3").split(",")]
RESULT = "cash_latebind_k_smoke.json" if SMOKE else "cash_latebind_k.json"
KS, N = [3, 6, 9, 12, 15], 10


def run_seed(seed: int, tok, eos: set[int]) -> dict:
    t0 = time.time()
    specs = domain_specs(seed)
    dirs = [EXPERTS / f"seed{seed}" / f"expert_{s['name']}" for s in specs]
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(d) for d in dirs]
    pres = {"base": None, "avg": combine([(e, 1.0 / N) for e in E])}
    ssvd = HERE / "work" / "cash_latebind" / f"seed{seed}" / "merged_ssvd"
    if (ssvd / "adapter_model.safetensors").exists():
        pres["ssvd"] = load_lowrank(ssvd)
    pres["rm"], _ = cache_matching_merge(model, tok, sw, E, specs)
    n_dom = 2 if SMOKE else N
    flags: dict[str, list[list[bool]]] = {}
    plen = []
    for d in range(n_dom):
        s = specs[d]
        test = s["test"][:8] if SMOKE else s["test"]
        prompts, gold, labels = [chat(p) for p, _ in test], [g for _, g in test], s["labels"]
        plen += [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        sw.set(E[d], E[d])
        outs = free_gen(model, tok, sw, prompts, 0, eos)
        flags.setdefault("own", [[] for _ in range(n_dom)])[d] = [first_label(o, labels) == g for o, g in zip(outs, gold)]
        for name, ad in pres.items():
            sw.set(ad, E[d])
            for k in KS:
                outs = free_gen(model, tok, sw, prompts, k, eos)
                flags.setdefault(f"{name}:k{k}", [[] for _ in range(n_dom)])[d] = [first_label(o, labels) == g for o, g in zip(outs, gold)]
        print(f"  seed{seed} {s['name']:<10} own={sum(flags['own'][d]) / len(test):.2f} " + " ".join(
            f"{name}[" + ",".join(f"{sum(flags[f'{name}:k{k}'][d]) / len(test):.2f}" for k in KS) + "]" for name in pres) + f" [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, pres
    release_memory()
    return {"domains": [s["name"] for s in specs[:n_dom]], "flags": flags, "prompt_lengths": plen}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    print(f"device={DEVICE} seeds={SEEDS} ks={KS} (exploratory)", flush=True)
    runs = {s: run_seed(s, tok, eos) for s in SEEDS}
    groups = {"all": SEEDS, "dev(0,1)": [s for s in SEEDS if s in (0, 1)], "confirm(2,3)": [s for s in SEEDS if s in (2, 3)]}
    table = {}
    for g, seeds in groups.items():
        if not seeds:
            continue
        table[g] = {k: prop([f for s in seeds for dom in runs[s]["flags"][k] for f in dom]) for k in sorted(runs[seeds[0]]["flags"])}
    lens = [x for s in SEEDS for x in runs[s]["prompt_lengths"]]
    reread = {f"k{k}": sum(min(k, x) for x in lens) / sum(lens) for k in KS}
    report = {"exploratory": True, "seeds": SEEDS, "ks": KS, "table": table, "fraction_of_prompt_tokens_reread_by_expert": reread,
              "mean_prompt_tokens": sum(lens) / len(lens), "per_seed": {str(s): v for s, v in runs.items()}}
    for g, t in table.items():
        print(g, "own", round(t["own"]["rate"], 3))
        for name in ("base", "avg", "ssvd", "rm"):
            if f"{name}:k3" in t:
                print(f"   {name:<5}", " ".join(f"k{k}={t[f'{name}:k{k}']['rate']:.3f}" for k in KS))
    print("re-read fraction", {k: round(v, 2) for k, v in reread.items()})
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
