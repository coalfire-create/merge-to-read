"""CASH-RC: a cache-matching merge as the single shared KV cache for many standard LoRAs.

Open problem being attacked.  Can several already-trained, standard LoRA adapters share ONE
prompt KV cache with no retraining and no accuracy loss?  aLoRA (2504.12397) gets there by
retraining the adapters; 2609.17109 reuses a base-model cache under standard LoRAs, reports a
loss it cannot bound ("quality equivalence is not established") and that a learned ridge KV
translator did not help; LRAgent (2602.01053) keeps a per-adapter low-rank cache instead of one
cache.  cash_latebind.py's dev seed 0 (the only data seen when this was registered: 10 domain
rows, no confirm seed) agrees that a base cache is lossy here (unit 1.00 -> 0.78, temp 1.00 ->
0.50, bio 0.85 -> 0.50) and shows a symmetric-SVD merge recovering some domains fully but not
others (bio 0.50).

Idea.  Those merges were built to make a merged model *answer*.  A cache encoder has an easier
job: at prompt positions, every adapted linear map should output what the prompt's own expert
would have output.  That is a per-layer least-squares problem with a closed form (RegMean, Jin
et al. 2023, used here for a different purpose):
    dW* = argmin_dW  sum_i || (dW - dW_i) X_i ||^2  =  (sum_i dW_i G_i) (sum_i G_i)^-1 ,
where X_i are the inputs that linear map sees when expert i reads ITS OWN domain's unlabeled
prompts and G_i = X_i^T X_i (off-diagonals shrunk by alpha = 0.9, RegMean's default).  Because
different domains occupy different input directions, one dW* can imitate each expert on its own
prompts -- routing by input statistics, inside the weights.  No training, no labels: only the
24 unlabeled prompts per domain that CASH already uses.  The prompt is encoded once under dW*
("rm"); the prompt's expert handles the last k=3 tokens and the answer, as in cash_latebind.py.

Setup: identical to cash_latebind.py (same cached experts, domains, test items, N = 10, k = 3,
free greedy generation, 12 new tokens).  Nothing is selected: alpha = 0.9 is fixed, so seeds
0,1 are only a sanity pass and every hypothesis is judged on seeds 2,3 (800 paired items,
exact McNemar).
  HG.1  The cache-matching merge is a near-lossless shared cache: acc(rm -> own) >=
        acc(own everywhere) - 3pp.
  HG.2  It beats a base cache: acc(rm -> own) > acc(base -> own), p < 0.05.
  HG.3  It beats the symmetric-SVD merge as a cache: acc(rm -> own) > acc(ssvd -> own), p < 0.05.
  HG.4  One cache also removes the router: all 10 experts read out over the rm cache, the expert
        whose own labels get the most probability mass answers; accuracy >= acc(own) - 5pp.
  Honesty check, stated in advance (reported, decides how to read everything else): RegMean used
  as an ordinary merged model, with no expert at inference ("rm everywhere").  If its free
  accuracy is >= acc(own) - 5pp, then a known merge already solves this benchmark outright and
  neither CASH nor late binding is needed on it; say so.
  Reading the outcome: HG.1 + HG.2 hold -> on this benchmark the open problem has a training-free
  answer (one cache, standard LoRAs, no retraining), to be re-tested on real data before any
  claim.  HG.1 fails -> cache matching at the linear-map level is not enough; the loss is in
  how errors compound through depth.

Known limitations, stated in advance: toy benchmark (0.5B model, synthetic domains with
distinct prompt templates, which is the easy case for input-statistics routing; several experts
at chance); the Gram matrices come from the unlabeled split, which shares entities with the
test prompts (transductive in entities, never in test prompts or labels, as in cash_scaling.py);
dW* is full-rank (stored dense), not a LoRA.

Env: RC_DEV (default 0,1), RC_CONF (default 2,3), RC_RESULT, SMOKE=1.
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
sys.path.insert(0, str(HERE.parent / "track1-distillation-merging" / "src"))
from cash_latebind import Switch, argmax, free_gen, label_scores, load_lowrank, logsumexp  # noqa: E402
from cash_scaling import domain_specs, first_label  # noqa: E402
from common import DEVICE, DTYPE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402
from peft_merging import merge_peft_adapters  # noqa: E402

EXPERTS = HERE / "work" / "cash_scaling"
SMOKE = os.environ.get("SMOKE") == "1"
WORK = HERE / "work" / ("cash_regmean_smoke" if SMOKE else "cash_regmean")
DEV = [int(x) for x in os.environ.get("RC_DEV", "0,1").split(",")]
CONF = [int(x) for x in os.environ.get("RC_CONF", "2,3").split(",")]
if SMOKE:
    DEV, CONF = [0], [0]
RESULT = os.environ.get("RC_RESULT", "cash_regmean_cache_smoke.json" if SMOKE else "cash_regmean_cache.json")
KS, K_MAIN, ALPHA, N = [1, 3, 5], 3, 0.9, 10


@torch.no_grad()
def cache_matching_merge(model, tok, sw: Switch, E: list[dict], specs: list[dict]) -> tuple[dict, dict]:
    """Closed-form dW* per adapted linear map; Grams from each expert reading its own unlabeled prompts."""
    mods = dict(model.named_modules())
    names = list(E[0])
    state = {"mask": None, "G": None}

    def capture(name):
        def fn(_mod, inp, _out):
            x = inp[0][state["mask"]].float()
            state["G"][name] += (x.T @ x).cpu()   # 7B run: accumulate on CPU (same fp32 sums), not GPU
        return fn

    handles = [mods[n].register_forward_hook(capture(n)) for n in names]
    S_G = {n: torch.zeros(E[0][n][0].shape[1], E[0][n][0].shape[1], dtype=torch.float64) for n in names}
    S_WG = {n: torch.zeros(E[0][n][1].shape[0], E[0][n][0].shape[1], dtype=torch.float64) for n in names}
    n_tok = 0
    for e, s in zip(E, specs):
        sw.set(e, e)
        state["G"] = {n: torch.zeros(S_G[n].shape) for n in names}
        prompts = [chat(p) for p, _ in s["unlab"]]
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True).to(DEVICE)
            state["mask"] = enc["attention_mask"].bool()
            n_tok += int(state["mask"].sum())
            model.model(**enc)
        for n in names:
            g = state["G"][n].cpu().double()
            g = ALPHA * g + (1 - ALPHA) * torch.diag(torch.diag(g))
            a, b = e[n]
            S_G[n] += g
            S_WG[n] += (b @ a).cpu().double() @ g
    for h in handles:
        h.remove()
    enc_ad, resid, eyes = {}, [], {}   # 7B run (2026-11-29): one shared identity per output size --
    for n in names:                    # same values, so identical results; saves ~3 GB on a 24 GB GPU
        g = S_G[n] + 1e-6 * torch.eye(S_G[n].shape[0], dtype=torch.float64) * S_G[n].diagonal().mean()
        dW = torch.linalg.solve(g, S_WG[n].T).T
        if dW.shape[0] not in eyes:
            eyes[dW.shape[0]] = torch.eye(dW.shape[0], device=DEVICE, dtype=DTYPE)
        # Stored directly in the model dtype: identical to the fp32 tensor cast once by Switch.set
        # (no-op at float32), without keeping an fp32 copy on the GPU next to the cast one.
        enc_ad[n] = (dW.float().to(device=DEVICE, dtype=DTYPE), eyes[dW.shape[0]])
        resid.append(float(dW.norm()))
    sw.set(None, None)
    return enc_ad, {"gram_tokens": n_tok, "mean_dW_norm": sum(resid) / len(resid)}


def run_seed(seed: int, tok, eos: set[int]) -> dict:
    t0 = time.time()
    specs = domain_specs(seed)
    dirs = [EXPERTS / f"seed{seed}" / f"expert_{s['name']}" for s in specs]
    ssvd_dir = HERE / "work" / "cash_latebind" / f"seed{seed}" / "merged_ssvd"
    if not (ssvd_dir / "adapter_model.safetensors").exists():
        ssvd_dir = WORK / f"seed{seed}" / "merged_ssvd"
        merge_peft_adapters(dirs, ssvd_dir, method="symmetric_svd", target_rank=32,
                            energy_threshold=0.70, trim_density=0.85, scaling=1.0)
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(d) for d in dirs]
    rm, info = cache_matching_merge(model, tok, sw, E, specs)
    pres = {"base": None, "ssvd": load_lowrank(ssvd_dir), "rm": rm}
    print(f"  seed{seed} cache-matching merge built from {info['gram_tokens']} unlabeled prompt tokens [{time.time() - t0:.0f}s]", flush=True)

    n_dom = 3 if SMOKE else N
    flags: dict[str, list[list[bool]]] = {}

    def put(key: str, d: int, f: list[bool]) -> None:
        flags.setdefault(key, [[] for _ in range(n_dom)])[d] = f

    for d in range(n_dom):
        s = specs[d]
        test = s["test"][:8] if SMOKE else s["test"]
        prompts, gold, labels = [chat(p) for p, _ in test], [g for _, g in test], s["labels"]

        def free(k: int) -> list[bool]:
            return [first_label(o, labels) == g for o, g in zip(free_gen(model, tok, sw, prompts, k, eos), gold)]

        def cons(k: int) -> list[bool]:
            return [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, k), gold)]

        own = E[d]
        sw.set(own, own)
        put("every:own:free", d, free(0))
        sw.set(rm, rm)
        put("every:rm:free", d, free(0))
        put("every:rm:cons", d, cons(0))
        for name, ad in pres.items():
            sw.set(ad, own)
            for k in (KS if name == "rm" else [K_MAIN]):
                put(f"late:{name}:k{k}:free", d, free(k))
        best = [(-1e30, -1, "")] * len(prompts)
        for i in range(N):
            sw.set(rm, E[i])
            for p, x in enumerate(label_scores(model, tok, sw, prompts, specs[i]["labels"], K_MAIN)):
                m = logsumexp(x)
                if m > best[p][0]:
                    best[p] = (m, i, specs[i]["labels"][argmax(x)])
        put("rf:rm:mass", d, [b[2] == g for b, g in zip(best, gold)])
        put("rf:rm:mass:route_ok", d, [b[1] == d for b in best])
        a = lambda key: sum(flags[key][d]) / len(test)  # noqa: E731
        print(f"  seed{seed} {s['name']:<10} own={a('every:own:free'):.2f} base->own={a('late:base:k3:free'):.2f} "
              f"ssvd->own={a('late:ssvd:k3:free'):.2f} rm->own={a('late:rm:k3:free'):.2f} | rm everywhere free/cons="
              f"{a('every:rm:free'):.2f}/{a('every:rm:cons'):.2f} | router-free(rm)={a('rf:rm:mass'):.2f} "
              f"route_ok={a('rf:rm:mass:route_ok'):.2f} [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, pres, rm
    release_memory()
    return {"domains": [s["name"] for s in specs[:n_dom]], "merge_info": info, "flags": flags, "elapsed_s": time.time() - t0}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    print(f"device={DEVICE} dev={DEV} confirm={CONF} alpha={ALPHA}", flush=True)
    runs: dict[int, dict] = {}
    for s in sorted(set(DEV + CONF)):
        runs[s] = run_seed(s, tok, eos)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))

    pooled = lambda seeds, key: [f for s in seeds for dom in runs[s]["flags"][key] for f in dom]  # noqa: E731
    P = lambda key: pooled(CONF, key)  # noqa: E731
    a = lambda f: sum(f) / len(f)  # noqa: E731
    own, rm_l, base_l, ssvd_l = P("every:own:free"), P(f"late:rm:k{K_MAIN}:free"), P(f"late:base:k{K_MAIN}:free"), P(f"late:ssvd:k{K_MAIN}:free")
    rf, rm_every = P("rf:rm:mass"), P("every:rm:free")
    comps = {"HG.1": compare("own", own, "rm->own", rm_l), "HG.2": compare("base->own", base_l, "rm->own", rm_l),
             "HG.3": compare("ssvd->own", ssvd_l, "rm->own", rm_l), "HG.4": compare("own", own, "router-free over rm cache", rf),
             "honesty_check": compare("own", own, "rm everywhere (plain merged model)", rm_every)}
    hyp = {"HG.1_near_lossless_shared_cache(-3pp)": bool(a(rm_l) >= a(own) - 0.03),
           "HG.2_beats_base_cache(p<.05)": bool(a(rm_l) > a(base_l) and comps["HG.2"]["mcnemar_p"] < 0.05),
           "HG.3_beats_ssvd_cache(p<.05)": bool(a(rm_l) > a(ssvd_l) and comps["HG.3"]["mcnemar_p"] < 0.05),
           "HG.4_router_free(-5pp)": bool(a(rf) >= a(own) - 0.05),
           "honesty_check_regmean_alone_solves_benchmark(>=own-5pp)": bool(a(rm_every) >= a(own) - 0.05)}
    keys = sorted(runs[CONF[0]]["flags"])
    learnable = lambda s, d: a(runs[s]["flags"]["every:own:free"][d]) >= 0.8  # noqa: E731
    sub = lambda key: [f for s in CONF for d, dom in enumerate(runs[s]["flags"][key]) if learnable(s, d) for f in dom]  # noqa: E731
    table = {k: {"dev": a(pooled(DEV, k)), "confirm": prop(P(k)), "confirm_learnable_domains": (a(sub(k)) if sub(k) else None)} for k in keys}
    report = {"dev_seeds": DEV, "confirm_seeds": CONF, "alpha": ALPHA, "hypotheses": hyp, "comparisons_confirm": comps,
              "table": table, "smoke": SMOKE, "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<26} dev={table[k]['dev']:.3f} confirm={table[k]['confirm']['rate']:.3f} learnable={table[k]['confirm_learnable_domains']}")
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
