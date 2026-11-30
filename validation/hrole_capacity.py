"""H-ROLE: does a merged LoRA adapter lose capacity differently as a READER (prefix encoder) and as an ANSWERER?

Registered 2026-11-30 before any H-ROLE number exists (hash in PREREG_HASHES.txt).  Motivation: merging scaling laws
(Yadav et al. 2024, arXiv 2410.03617; Wang et al. 2025, arXiv 2509.24244) measure only the merged model used as a
model.  If the merge used as a prefix encoder degrades much less with the number of experts N than the merge used as
an answerer, a shared merged cache becomes useful again whenever many experts are merged, even at sizes where the
merged model is good with few experts.

Benchmark: the 10 synthetic domains of cash_scaling.domain_specs (idiosyncratic label strings, held-out entities;
24 train / 24 unlabeled / 40 test items per domain).  Model Qwen2.5-0.5B-Instruct, fp32.  Experts: one LoRA per
domain, exactly the cash_scaling recipe (common.train_lora, epochs 4, r 16, seed = data seed), stored at
work/cash_scaling/seed{s}/expert_{name}; reused if present, else trained (the cached experts of the original runs are
on another machine; retraining with the same recipe is a declared deviation from "no training").
Merge: RegMean on the LoRA updates, cash_regmean_cache.cache_matching_merge, Gram matrices from each merged expert
reading its own UNLABELED prompts (no labels).

Design (balanced so every domain is evaluated at every N): per seed, the 10 domains (in the seed's shuffled order)
form 5 core pairs (0,1),(2,3),...,(8,9).  For core pair c and N in {2,4,6,8,10}, the merge contains the 2 core experts
plus the first N-2 of the remaining 8 domains in the seed's order (distractors).  Each core domain's 40 test items
are evaluated, so every (seed, N) has 10 x 40 = 400 paired items.
Arms (per item):
  own          the domain's expert reads everything, decoding restricted to the domain's own labels (k = 0)
  rm_alone     the merge answers alone, own-label constrained (k = 0)            -- the merge as answerer
  rm_cache     prefix under the merge, the last k = 3 prompt tokens and the label under the own expert,
               own-label constrained                                              -- the merge as reader
  secondary (reported, not hypotheses): the same three arms in free generation (first_label of 12 new tokens).
Seeds: DEV 0,1 (early-stop rule only); CONFIRM 2,3 (all verdicts).  Pooled over the CONFIRM seeds' 800 items per N.
Let D(N) = acc(rm_cache) - acc(rm_alone)  (= [own - rm_alone] - [own - rm_cache]).
PRE-REGISTERED HYPOTHESES (exact McNemar between rm_cache and rm_alone; cluster bootstrap over (seed, domain)
cells reported alongside):
  R1  At N = 10: D >= 5pp and p < 0.05.
  R2  At N = 2:  D <= 2pp.            R1 and R2 together = H-ROLE supported (the gap is made by N).
  R3  At N = 10: acc(rm_cache) >= acc(own) - 3pp.
  R4  (7B, separate run, prediction UNCERTAIN, registered now): with the 7B generative experts (genqa_latebind,
      6 tasks), at the largest N available, STRICT(rm_cache->own) > STRICT(rm alone), p < 0.05; if it fails it is
      reported as "at 7B, N <= 6 (or 14) is below the merge's answering capacity".  Run only after the 7B
      generative suite ends; implemented in a separate script registered before its run.
Reading, stated in advance: R1 fails -> no role asymmetry in capacity; H-ROLE is dropped and reported.
  R1 holds, R2 fails -> the gap exists already at N = 2 (a small-model property, not made by N).
Early stop: if D(10) pooled over the DEV seeds is < 2pp, the CONFIRM seeds are not run and no cloud time is spent.
Known limitations stated in advance: synthetic toy domains whose prompt templates differ per domain (an easy case for a
merged reader); 0.5B only; disjoint label sets; constrained decoding needs an enumerable label set.

Env: HR_SEEDS (default "0,1,2,3"), HR_DEV ("0,1"), HR_CONF ("2,3"), HR_RESULT, SMOKE=1 (1 seed, N in {2,4}, 2 core
pairs, 8 test items, 1-epoch experts in work/hrole_smoke -- code path only).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "track1-distillation-merging" / "src"))
from cash_latebind import Switch, argmax, free_gen, label_scores, load_lowrank  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import domain_specs, first_label  # noqa: E402
from common import DEVICE, chat, compare, load_tokenizer, load_model, release_memory, save_json, train_lora  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
DEV = [0] if SMOKE else [int(x) for x in os.environ.get("HR_DEV", "0,1").split(",")]
CONF = [0] if SMOKE else [int(x) for x in os.environ.get("HR_CONF", "2,3").split(",")]
SEEDS = list(dict.fromkeys([int(x) for x in os.environ.get("HR_SEEDS", "0,1,2,3").split(",")] if not SMOKE else [0]))
NS = [2, 4] if SMOKE else [2, 4, 6, 8, 10]
N_PAIRS = 2 if SMOKE else 5
N_TEST = 8 if SMOKE else 40
K = 3
WORK = HERE / "work" / ("hrole_smoke" if SMOKE else "cash_scaling")
RESULT = os.environ.get("HR_RESULT", "hrole_capacity_smoke.json" if SMOKE else "hrole_capacity.json")
ARMS = ["own", "rm_alone", "rm_cache", "own:free", "rm_alone:free", "rm_cache:free"]


def experts_for(seed: int, specs: list[dict]) -> list[Path]:
    out = []
    for s in specs:
        d = WORK / f"seed{seed}" / f"expert_{s['name']}"
        if not (d / "adapter_model.safetensors").exists():
            train_lora(s["train"], d, seed=seed, epochs=1 if SMOKE else 4, r=16)
        out.append(d)
    return out


def run_seed(seed: int, tok, eos: set[int]) -> dict:
    t0 = time.time()
    specs = domain_specs(seed)
    dirs = experts_for(seed, specs)
    print(f"seed{seed} experts ready {[s['name'] for s in specs]} [{time.time()-t0:.0f}s]", flush=True)
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(d) for d in dirs]
    order = list(range(len(specs)))
    flags: dict = {}   # flags[N][domain][arm] = list[bool]

    def evaluate(di: int, pre, n_key: str):
        s, own = specs[di], E[di]
        test = s["test"][:N_TEST]
        prompts, gold, labels = [chat(p) for p, _ in test], [g for _, g in test], s["labels"]
        cons = lambda k: [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, k), gold)]  # noqa: E731
        free = lambda k: [first_label(o, labels) == g for o, g in zip(free_gen(model, tok, sw, prompts, k, eos, max_new=12), gold)]  # noqa: E731
        f = flags.setdefault(n_key, {}).setdefault(s["name"], {})
        sw.set(own, own); f["own"] = cons(0); f["own:free"] = free(0)
        sw.set(pre, pre); f["rm_alone"] = cons(0); f["rm_alone:free"] = free(0)
        sw.set(pre, own); f["rm_cache"] = cons(K); f["rm_cache:free"] = free(K)

    for c in range(N_PAIRS):
        core = [2 * c, 2 * c + 1]
        rest = [i for i in order if i not in core]
        for n in NS:
            members = core + rest[: n - 2]
            rm, info = cache_matching_merge(model, tok, sw, [E[i] for i in members], [specs[i] for i in members])
            for di in core:
                evaluate(di, rm, str(n))
            a = lambda arm: np.mean([x for di in core for x in flags[str(n)][specs[di]["name"]][arm]])  # noqa: E731
            print(f"seed{seed} core={[specs[i]['name'] for i in core]} N={n:<2} own={a('own'):.3f} rm_alone={a('rm_alone'):.3f} "
                  f"rm_cache={a('rm_cache'):.3f} | free own/alone/cache={a('own:free'):.3f}/{a('rm_alone:free'):.3f}/"
                  f"{a('rm_cache:free'):.3f} [{time.time()-t0:.0f}s]", flush=True)
            del rm
    del model, sw, E
    release_memory()
    return {"domains": [s["name"] for s in specs], "flags": flags, "elapsed_s": time.time() - t0}


def pooled(runs: dict, seeds: list[int], n: int, arm: str) -> list[bool]:
    return [x for s in seeds for d in runs[s]["domains"] if d in runs[s]["flags"][str(n)]
            for x in runs[s]["flags"][str(n)][d][arm]]


def cluster_ci(runs, seeds, n, a_arm, b_arm, reps=10000, rng=np.random.default_rng(0)):
    cells = [(np.array(runs[s]["flags"][str(n)][d][a_arm], float), np.array(runs[s]["flags"][str(n)][d][b_arm], float))
             for s in seeds for d in runs[s]["flags"][str(n)]]
    diffs = []
    for _ in range(reps):
        idx = rng.integers(0, len(cells), len(cells))
        a = np.concatenate([cells[i][0] for i in idx]); b = np.concatenate([cells[i][1] for i in idx])
        diffs.append(b.mean() - a.mean())
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    print(f"device={DEVICE} seeds={SEEDS} dev={DEV} conf={CONF} Ns={NS}", flush=True)
    runs: dict[int, dict] = {}
    for s in DEV:
        runs[s] = run_seed(s, tok, eos)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))
    dev_a, dev_b = pooled(runs, DEV, NS[-1], "rm_alone"), pooled(runs, DEV, NS[-1], "rm_cache")
    dev_D = (sum(dev_b) - sum(dev_a)) / len(dev_a)
    stop = (not SMOKE) and dev_D < 0.02
    print(f"DEV D(N={NS[-1]}) = {100*dev_D:+.1f}pp -> {'EARLY STOP (registered rule)' if stop else 'run CONFIRM'}", flush=True)
    if not stop:
        for s in CONF:
            if s not in runs:
                runs[s] = run_seed(s, tok, eos)
                save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))
    rep: dict = {"dev_D_maxN": dev_D, "early_stop": stop, "Ns": NS, "k": K, "smoke": SMOKE,
                 "per_seed": {str(k): v for k, v in runs.items()}}
    if not stop:
        table = {}
        for n in NS:
            P = {arm: pooled(runs, CONF, n, arm) for arm in ARMS}
            table[str(n)] = {arm: sum(v) / len(v) for arm, v in P.items()}
            table[str(n)]["D"] = table[str(n)]["rm_cache"] - table[str(n)]["rm_alone"]
            table[str(n)]["cmp_cache_vs_alone"] = compare("rm_alone", P["rm_alone"], "rm_cache", P["rm_cache"])
            table[str(n)]["cluster_ci_D"] = cluster_ci(runs, CONF, n, "rm_alone", "rm_cache")
            table[str(n)]["cmp_cache_vs_own"] = compare("own", P["own"], "rm_cache", P["rm_cache"])
            print(f"CONF N={n:<2} own={table[str(n)]['own']:.3f} rm_alone={table[str(n)]['rm_alone']:.3f} "
                  f"rm_cache={table[str(n)]['rm_cache']:.3f} D={100*table[str(n)]['D']:+.1f}pp "
                  f"p={table[str(n)]['cmp_cache_vs_alone']['mcnemar_p']:.2e} CI{[round(100*x,1) for x in table[str(n)]['cluster_ci_D']]}", flush=True)
        hi, lo = table[str(NS[-1])], table[str(NS[0])]
        rep["table"] = table
        rep["hypotheses"] = {
            "R1_D_maxN_ge_5pp_p05": bool(hi["D"] >= 0.05 and hi["cmp_cache_vs_alone"]["mcnemar_p"] < 0.05),
            "R2_D_N2_le_2pp": bool(lo["D"] <= 0.02),
            "R3_cache_within_3pp_of_own_maxN": bool(hi["rm_cache"] >= hi["own"] - 0.03),
        }
        rep["H_ROLE_supported"] = rep["hypotheses"]["R1_D_maxN_ge_5pp_p05"] and rep["hypotheses"]["R2_D_N2_le_2pp"]
        print(json.dumps(rep["hypotheses"]), "H-ROLE supported:", rep["H_ROLE_supported"], flush=True)
    print("saved", save_json(rep, RESULT))


if __name__ == "__main__":
    main()
