"""JOINT: a multi-task LoRA baseline for the real-data late-binding protocol (Qwen2.5-0.5B).

Registered 2026-12-14, before any number of this script existed, to answer the limitation the
paper states itself ("No multi-task LoRA baseline"): the simplest alternative to merging separately
trained experts is to train ONE LoRA jointly on the pooled training data of all eight datasets.

Setup: identical to cash_regmean_real.py -- same data/cash_real.json, same cached experts, same
first 200 test items per dataset, k = 3, greedy free generation with 16 new tokens, same RegMean
merge (alpha 0.9, 64 unlabeled prompts per dataset).  The joint LoRA uses the experts' recipe
(rank 16 on q/k/v/o, scaling 32, AdamW lr 3e-4, 3 epochs, micro-batch 2, same seed) on the union
of the eight training sets (8 x 200 = 1,600 items, each with its own dataset's instruction), so it
has the parameter count of ONE expert and sees every label string during training.

Arms (per seed, per dataset):
  own                     expert reads the whole prompt (reference)
  rm->own                 RegMean cache, own expert reads the last k=3 tokens and answers
  router_free(rm)         all experts read out over the RegMean cache; largest own-label mass answers
  joint:free              the joint LoRA as an ordinary model, free generation
  joint:cons              the joint LoRA decoded under the correct dataset's labels
  joint:union_cons        the joint LoRA decoded under the union of all label strings
  joint->own              the joint LoRA as the shared prefix encoder, own expert reads k=3
  router_free(joint)      router-free selection over the joint-LoRA cache

Pre-registered hypotheses, pooled over seeds 0,1 x 8 datasets x 200 items, exact McNemar:
  HJ.1  The joint LoRA is a strong competitor: acc(joint:free) >= acc(own) - 3pp.
        (Prediction: holds.  Multi-task LoRA on 8 small classification tasks is usually close
        to single-task experts.)
  HJ.2  Router-free shared cache versus the joint model (two-sided):
        compare acc(router_free(rm)) with acc(joint:free).
        Prediction: the joint model is at least as accurate (router_free(rm) - joint:free <= 0).
        Reading, stated in advance: if the joint model is at least as accurate, late binding has
        no accuracy advantage when the experts can be co-trained, and its use case is limited to
        experts that are trained separately (different owners, data that cannot be pooled,
        experts added over time), where a joint model is not available.  If router_free(rm) is
        significantly ahead, the merged-reader result also holds against the simplest
        co-trained alternative.
  HJ.3  Joint LoRA versus RegMean as the shared encoder (two-sided):
        compare acc(joint->own) with acc(rm->own).  No directional prediction.  A significant
        joint advantage would mean a trained shared encoder beats the training-free merge when
        pooled data is available.
  Holm correction over HJ.2 and HJ.3.  HJ.1 is a margin test with no p-value.

Env: JR_SEEDS (default 0,1), JR_RESULT, SMOKE=1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, argmax, free_gen, label_scores, load_lowrank, logsumexp  # noqa: E402
from cash_latebind_real import expert_dir  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json, train_lora_lean  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("JR_SEEDS", "0,1").split(",")]
RESULT = os.environ.get("JR_RESULT", "cash_joint_real_smoke.json" if SMOKE else "cash_joint_real.json")
WORK = HERE / "work" / ("cash_joint_real_smoke" if SMOKE else "cash_joint_real")
K, N_TEST, N_GRAM, MAX_NEW = 3, (12 if SMOKE else 200), (8 if SMOKE else 64), 16


def joint_dir(seed: int, domains: list[dict]) -> Path:
    out = WORK / f"seed{seed}" / "joint"
    if not (out / "adapter_model.safetensors").exists():
        items = []
        for d in domains:
            rows = d["train"][:16] if SMOKE else d["train"]
            items.extend((f"{d['instruction']}\n{x}", y) for x, y in rows)
        t0 = time.time()
        loss = train_lora_lean(items, out, seed=seed, epochs=1 if SMOKE else 3, lr=3e-4, r=16, micro_batch=2)
        print(f"  seed{seed} joint LoRA trained on {len(items)} items, last loss {loss:.3f} [{time.time() - t0:.0f}s]", flush=True)
    return out


def run_seed(seed: int, tok, eos: set[int], domains: list[dict]) -> dict:
    t0 = time.time()
    if SMOKE:
        domains = domains[:3]
    N = len(domains)
    located = [expert_dir(seed, d) for d in domains]
    jdir = joint_dir(seed, domains)
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(p) for p, _ in located]
    J = load_lowrank(jdir)
    gram_specs = [{"unlab": [(f"{d['instruction']}\n{x}", None) for x, _ in d["unlab"][:N_GRAM]]} for d in domains]
    rm, info = cache_matching_merge(model, tok, sw, E, gram_specs)
    print(f"  seed{seed} experts {[src for _, src in located]}; merge from {info['gram_tokens']} tokens [{time.time() - t0:.0f}s]", flush=True)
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
        sw.set(J, J)
        put("joint:free", di, free(0))
        put("joint:cons", di, [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, 0), gold)])
        put("joint:union_cons", di, [union[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, union, 0), gold)])
        for name, ad in (("rm", rm), ("joint", J)):
            sw.set(ad, own)
            put(f"{name}->own", di, free(K))
            best = [(-1e30, -1, "")] * len(prompts)
            for i in range(N):
                sw.set(ad, E[i])
                for p, x in enumerate(label_scores(model, tok, sw, prompts, domains[i]["labels"], K)):
                    m = logsumexp(x)
                    if m > best[p][0]:
                        best[p] = (m, i, domains[i]["labels"][argmax(x)])
            put(f"router_free({name})", di, [b[2] == g for b, g in zip(best, gold)])
            put(f"router_free({name}):route_ok", di, [b[1] == di for b in best])
        a = lambda key: sum(flags[key][di]) / len(test)  # noqa: E731
        print(f"  seed{seed} {d['name']:<10} own={a('own'):.3f} rm->own={a('rm->own'):.3f} rf(rm)={a('router_free(rm)'):.3f} | "
              f"joint free/cons/union={a('joint:free'):.3f}/{a('joint:cons'):.3f}/{a('joint:union_cons'):.3f} "
              f"joint->own={a('joint->own'):.3f} rf(joint)={a('router_free(joint)'):.3f} [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, J, rm
    release_memory()
    return {"domains": [d["name"] for d in domains], "expert_source": [src for _, src in located], "merge_info": info,
            "flags": flags, "elapsed_s": time.time() - t0}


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
    comps = {"HJ.1": compare("own", P("own"), "joint:free", P("joint:free")),
             "HJ.2": compare("joint:free", P("joint:free"), "router-free over rm cache", P("router_free(rm)")),
             "HJ.3": compare("rm->own", P("rm->own"), "joint->own", P("joint->own"))}
    adj = holm({"HJ.2": comps["HJ.2"]["mcnemar_p"], "HJ.3": comps["HJ.3"]["mcnemar_p"]})
    hyp = {"HJ.1_joint_within_3pp_of_own": bool(a(P("joint:free")) >= a(P("own")) - 0.03),
           "HJ.2_diff_router_free_rm_minus_joint": a(P("router_free(rm)")) - a(P("joint:free")),
           "HJ.2_holm_p": adj["HJ.2"],
           "HJ.2_prediction_joint_at_least_as_accurate": bool(a(P("router_free(rm)")) - a(P("joint:free")) <= 0 or adj["HJ.2"] >= 0.05),
           "HJ.3_diff_joint_minus_rm_encoder": a(P("joint->own")) - a(P("rm->own")),
           "HJ.3_holm_p": adj["HJ.3"]}
    names = runs[SEEDS[0]]["domains"]
    keys = sorted(runs[SEEDS[0]]["flags"])
    table = {k: {"pooled": prop(P(k)),
                 "per_dataset": {n: a([f for s in SEEDS for f in runs[s]["flags"][k][i]]) for i, n in enumerate(names)}} for k in keys}
    report = {"seeds": SEEDS, "k": K, "hypotheses": hyp, "comparisons": comps, "table": table, "smoke": SMOKE,
              "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<28} {table[k]['pooled']['rate']:.3f}  " + " ".join(f"{n}={v:.2f}" for n, v in table[k]["per_dataset"].items()))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
