"""MERGE-BASELINES: stronger merges (TIES, DARE) in both roles, real classification data, Qwen2.5-0.5B.

Why: the paper uses one merge, RegMean, and states as a limitation that TIES, DARE and similar merges were
not compared.  A reviewer can say the merged MODEL is weak only because RegMean is a weak speaker, and that
a stronger merge would answer well enough on its own.  This script gives TIES and DARE their best fair shot
in both roles on the protocol of cash_regmean_real.py.

Registered 2026-12-22, after the 0.5B RegMean results were seen (own 76.1, rm->own 74.8, avg->own 72.1,
base->own 69.7, router_free(rm) 74.4, RegMean model free 45.8 / correct-dataset labels 59.8 / union 59.8) and before
any TIES or DARE number on this benchmark existed.

Setup: identical to cash_regmean_real.py -- same data/cash_real.json, same cached 0.5B experts
(cash_latebind_real.expert_dir), same first 200 test items, k = 3, greedy free generation (16 new tokens),
seeds 0,1, fp32 on MPS.  The RegMean merge and the own/rm arms are recomputed in the same run so every
comparison is paired; they must reproduce cash_regmean_real.json item by item (implementation check,
reported; a mismatch is reported, not fixed after the fact).
Merges, on the dense updates dW_i = B_i A_i of each adapted map (q/k/v/o, every layer), applied as dense
updates (no re-factorisation, so nothing is lost to rank truncation):
  TIES  (Yadav et al. 2023): per expert keep the top 20% of |dW_i| entries of each map (paper default k=20),
        elect the sign of the sum of the trimmed updates, average the entries that agree with it, times lam.
  DARE  (Yu et al. 2024), DARE + task arithmetic: drop each entry with p = 0.9 (paper default), rescale the
        survivors by 1/(1-p), sum over experts, times lam.  The drop mask is drawn with torch seed = run seed.
  lam is CHOSEN ON LABELED VALIDATION ITEMS, which RegMean never sees: unlab[64:96] of each dataset (32 x 8 =
  256 items, disjoint from the Gram prompts unlab[:64], train and test), by the merged model's accuracy under
  the correct dataset's label set.  Grids fixed now: TIES lam in {0.5, 1.0, 1.5, 2.0}; DARE lam in
  {0.125, 0.25, 0.5, 1.0} (0.125 = 1/8, the plain mean).  Ties broken toward the smaller lam.  This favours
  the baselines (they get labels and a tuned scale), which is the conservative direction for our claim.
Arms (per seed, per dataset), M in {rm, ties, dare}:
  own; M->own (M's cache, own expert reads k=3 and answers); router_free(M) (all experts read out over M's
  cache, largest own-label mass answers); M:free, M:cons (correct-dataset labels), M:union_cons (union of all
  label strings) = M used as an ordinary model.

Pre-registered hypotheses, pooled over 2 seeds x 8 datasets x 200 items = 3,200, exact McNemar, Holm over
HB.1a, HB.1b, HB.2a, HB.2b; a directional hypothesis holds only if the difference has the stated sign and
Holm p < 0.05.
  HB.1a/b  Reader role: acc(rm->own) > acc(ties->own) / acc(dare->own).
           Prediction: both hold (TIES and DARE ignore the activations the experts see; at 0.5B the plain
           average cache is 2.7 points behind the RegMean cache).
  HB.2a/b  Speaker role, the fair no-domain-id competitor: acc(router_free(rm)) > acc(ties:union_cons) /
           acc(dare:union_cons).  Prediction: both hold, by at least 5 points.
Reported, not hypotheses: every arm's accuracy, router-free over TIES/DARE caches, route accuracy, the chosen
lam and validation curves, per-dataset numbers, cluster-bootstrap CIs (computed in the paper's analysis).
Reading fixed in advance:
  - HB.2 fails for a method (no significant lead, or the merged model ahead): a stronger merge closes the
    speaking gap at 0.5B; the sentence "the merged adapter reads better than it answers" is limited to RegMean
    and weaker merges, and the abstract says so.
  - HB.1 fails for a method: RegMean is not the best encoder; the paper's choice of RegMean as the encoder is
    reported as one option among equals (or as beaten, if the other is significantly ahead).
  - Both hold: the RegMean-reader result holds against two stronger, label-tuned merges at 0.5B only.

Env: MB_SEEDS (default 0,1), MB_RESULT, SMOKE=1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, argmax, free_gen, label_scores, load_lowrank, logsumexp  # noqa: E402
from cash_latebind_real import expert_dir  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("MB_SEEDS", "0,1").split(",")]
RESULT = os.environ.get("MB_RESULT", "cash_merge_baselines_real_smoke.json" if SMOKE else "cash_merge_baselines_real.json")
K, N_TEST, N_GRAM, MAX_NEW = 3, (12 if SMOKE else 200), (8 if SMOKE else 64), 16
VAL = slice(64, 72) if SMOKE else slice(64, 96)
TIES_DENSITY, DARE_P = 0.2, 0.9
GRID = {"ties": [0.5, 1.0, 1.5, 2.0], "dare": [0.125, 0.25, 0.5, 1.0]}


def dense(E: list[dict], name: str) -> torch.Tensor:
    return torch.stack([(e[name][1] @ e[name][0]).float().cpu() for e in E])   # [N, out, in], scale folded in B


def ties_unit(E: list[dict]) -> dict[str, torch.Tensor]:
    out = {}
    for n in E[0]:
        T = dense(E, n)
        flat = T.abs().flatten(1)
        kth = flat.shape[1] - max(1, int(round(TIES_DENSITY * flat.shape[1]))) + 1
        thr = flat.kthvalue(kth, dim=1).values.view(-1, 1, 1)       # keep the top 20% by magnitude per expert
        T = torch.where(T.abs() >= thr, T, torch.zeros_like(T))
        sign = torch.sign(T.sum(0))
        agree = (torch.sign(T) == sign) & (T != 0)
        cnt = agree.sum(0).clamp(min=1)
        out[n] = (T * agree).sum(0) / cnt
    return out


def dare_unit(E: list[dict], seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for n in E[0]:
        T = dense(E, n)
        keep = (torch.rand(T.shape, generator=g) >= DARE_P).float()
        out[n] = (T * keep / (1 - DARE_P)).sum(0)
    return out


def as_adapter(unit: dict[str, torch.Tensor], lam: float, eyes: dict) -> dict:
    ad = {}
    for n, w in unit.items():
        if w.shape[0] not in eyes:
            eyes[w.shape[0]] = torch.eye(w.shape[0], device=DEVICE)
        ad[n] = ((w * lam).to(DEVICE), eyes[w.shape[0]])
    return ad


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
    eyes: dict = {}
    units = {"ties": ties_unit(E), "dare": dare_unit(E, seed)}
    print(f"  seed{seed} experts {[src for _, src in located]}; rm from {info['gram_tokens']} tokens; ties/dare built [{time.time() - t0:.0f}s]", flush=True)

    # lam selection on labeled validation items (merged model, correct-dataset labels)
    val = [([chat(f"{d['instruction']}\n{x}") for x, _ in d["unlab"][VAL]], [y for _, y in d["unlab"][VAL]], d["labels"]) for d in domains]
    curves, ads = {}, {"rm": rm}
    for m, grid in GRID.items():
        curves[m] = {}
        for lam in grid:
            ad = as_adapter(units[m], lam, eyes)
            sw.set(ad, ad)
            ok = [lab[argmax(x)] == g for P, G, lab in val for x, g in zip(label_scores(model, tok, sw, P, lab, 0), G)]
            curves[m][str(lam)] = sum(ok) / len(ok)
            del ad
        best = max(grid, key=lambda lam: (curves[m][str(lam)], -lam))
        ads[m] = as_adapter(units[m], best, eyes)
        print(f"  seed{seed} {m} validation {curves[m]} -> lam={best} [{time.time() - t0:.0f}s]", flush=True)
    del units
    chosen = {m: max(GRID[m], key=lambda lam: (curves[m][str(lam)], -lam)) for m in GRID}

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
        for m, ad in ads.items():
            sw.set(ad, ad)
            put(f"{m}:free", di, free(0))
            put(f"{m}:cons", di, [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, 0), gold)])
            put(f"{m}:union_cons", di, [union[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, union, 0), gold)])
            sw.set(ad, own)
            put(f"{m}->own", di, free(K))
            best = [(-1e30, -1, "")] * len(prompts)
            for i in range(N):
                sw.set(ad, E[i])
                for p, x in enumerate(label_scores(model, tok, sw, prompts, domains[i]["labels"], K)):
                    s = logsumexp(x)
                    if s > best[p][0]:
                        best[p] = (s, i, domains[i]["labels"][argmax(x)])
            put(f"router_free({m})", di, [b[2] == g for b, g in zip(best, gold)])
            put(f"router_free({m}):route_ok", di, [b[1] == di for b in best])
        a = lambda key: sum(flags[key][di]) / len(test)  # noqa: E731
        print(f"  seed{seed} {d['name']:<10} own={a('own'):.3f} | " + " | ".join(
            f"{m}: ->own={a(m + '->own'):.3f} rf={a('router_free(' + m + ')'):.3f} free/cons/union={a(m + ':free'):.3f}/{a(m + ':cons'):.3f}/{a(m + ':union_cons'):.3f}"
            for m in ads) + f" [{time.time() - t0:.0f}s]", flush=True)
    sw.set(None, None)
    del model, sw, E, ads, rm
    release_memory()
    return {"domains": [d["name"] for d in domains], "expert_source": [src for _, src in located], "merge_info": info,
            "lam_curves": curves, "lam_chosen": chosen, "flags": flags, "elapsed_s": time.time() - t0}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, ps[k] * (len(ps) - i)))
        out[k] = running
    return out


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
    comps = {"HB.1a": compare("ties->own", P("ties->own"), "rm->own", P("rm->own")),
             "HB.1b": compare("dare->own", P("dare->own"), "rm->own", P("rm->own")),
             "HB.2a": compare("ties union-constrained", P("ties:union_cons"), "router-free over rm cache", P("router_free(rm)")),
             "HB.2b": compare("dare union-constrained", P("dare:union_cons"), "router-free over rm cache", P("router_free(rm)"))}
    adj = holm({k: v["mcnemar_p"] for k, v in comps.items()})
    hyp = {k: {"diff_b_minus_a": v["acc_b"] - v["acc_a"], "holm_p": adj[k],
               "holds": bool(v["acc_b"] > v["acc_a"] and adj[k] < 0.05)} for k, v in comps.items()}
    names = runs[SEEDS[0]]["domains"]
    keys = sorted(runs[SEEDS[0]]["flags"])
    table = {k: {"pooled": prop(P(k)),
                 "per_dataset": {n: a([f for s in SEEDS for f in runs[s]["flags"][k][i]]) for i, n in enumerate(names)}} for k in keys}
    report = {"seeds": SEEDS, "k": K, "hypotheses": hyp, "comparisons": comps, "table": table, "smoke": SMOKE,
              "lam_chosen": {str(s): runs[s]["lam_chosen"] for s in SEEDS}, "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<26} {table[k]['pooled']['rate']:.3f}  " + " ".join(f"{n}={v:.2f}" for n, v in table[k]["per_dataset"].items()))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
