"""LATENCY: wall-clock time and KV memory of late binding versus per-expert prefill (measurement, no hypotheses on accuracy).

Answers the limitation the paper states itself ("Cost is counted in token forwards ... not wall-clock time ... or memory").
Accuracy of every arm is already measured elsewhere; this script measures only cost, so adapter VALUES do not matter and
rank-16 factors of the experts' shapes are drawn at random (fixed seed).  What is timed, for one prompt of the real
classification suite (batch 1, the serving-latency case) and for batches of 16 (the throughput case):

  all_experts   every one of the N = 8 experts prefills the whole prompt and produces its next-token logits
                (what router-free selection costs without a shared cache)
  shared_cache  ONE prefill of positions < T-k with the prefix encoder, then each expert continues for the last k = 3
                prompt tokens over that cache (the cache is cropped back to T-k between experts)
  one_routed    a single expert prefills the whole prompt (the cost with a perfect router)

The prefix encoder is timed as the base model with no adapter hook: a merged adapter is a fixed dense update, so in
deployment it is folded into the weights (W + dW*) and costs exactly a base-model forward.  Experts run as unmerged
LoRA (x A^T B^T added by forward hooks on q/k/v/o), as in multi-LoRA serving.  Experts' k-token continuations are run
one expert after another (no cross-expert batching), the simplest implementation.

Pre-stated expectations (not hypotheses; reported whatever they are):
  E1 shared_cache wall-clock is well below all_experts (token-forward ratio 18% on this suite), but above one_routed
     (token-forward ratio 1.41); at batch 1 per-call overhead (8 small k-token calls) may dominate and make the
     wall-clock ratio worse than the token ratio.
  E2 KV memory of shared_cache is 1/N of keeping all N per-expert caches.

Protocol: 256 prompts (first 32 test items of each of the 8 datasets), 3 warm-up prompts discarded, each arm timed on
every prompt with torch.mps.synchronize() around it; arms are interleaved per prompt so drift affects all equally.
Reports median and interquartile range per prompt, and the ratio of medians.  Nothing else may run on the GPU.

Env: RESEARCH_MODEL_PATH / RESEARCH_DTYPE (as in common.py), LAT_TAG, LAT_N_PROMPTS, SMOKE=1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import TARGETS, Switch  # noqa: E402
from common import DEVICE, DTYPE, MODEL_PATH, chat, load_model, load_tokenizer, save_json  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
K, N_EXP, RANK = 3, 8, 16
N_PER = 2 if SMOKE else int(os.environ.get("LAT_N_PROMPTS", "32"))
TAG = os.environ.get("LAT_TAG", Path(str(MODEL_PATH)).name)


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


def random_experts(model) -> list[dict]:
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(N_EXP):
        e = {}
        for name, mod in model.named_modules():
            if name.split(".")[-1] in TARGETS and isinstance(mod, torch.nn.Linear):
                a = torch.randn(RANK, mod.in_features, generator=g) * 0.01
                b = torch.randn(mod.out_features, RANK, generator=g) * 0.01
                e[name] = (a.to(DEVICE, DTYPE), b.to(DEVICE, DTYPE))
        out.append(e)
    return out


def kv_bytes(past) -> int:
    total = 0
    for layer in past.layers if hasattr(past, "layers") else []:
        for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if t is not None:
                total += t.numel() * t.element_size()
    if total == 0 and hasattr(past, "key_cache"):
        total = sum(t.numel() * t.element_size() for t in past.key_cache + past.value_cache)
    return total


@torch.no_grad()
def run_arms(model, sw: Switch, E: list[dict], ids: torch.Tensor) -> dict:
    B, T = ids.shape
    res = {}
    # all experts, each over the whole prompt
    sync(); t = time.perf_counter()
    for e in E:
        sw.set(e, e)
        o = model(input_ids=ids, use_cache=True)
        _ = o.logits[:, -1].argmax(-1)
    sync(); res["all_experts"] = time.perf_counter() - t
    res["kv_all_experts"] = kv_bytes(o.past_key_values) * len(E)   # N caches would have to be kept
    del o
    # shared cache: one prefix pass (merged encoder folded into the weights = base cost), N k-token continuations
    sync(); t = time.perf_counter()
    sw.set(None, None)
    o = model(input_ids=ids[:, : T - K], use_cache=True)
    past = o.past_key_values
    for e in E:
        sw.set(e, e)
        o2 = model(input_ids=ids[:, T - K:], past_key_values=past, use_cache=True)
        _ = o2.logits[:, -1].argmax(-1)
        past = o2.past_key_values
        past.crop(-K)  # back to the T-k prefix (this transformers version takes tokens to remove)
    sync(); res["shared_cache"] = time.perf_counter() - t
    res["kv_shared_cache"] = kv_bytes(past)
    del o, o2, past
    # one routed expert
    sync(); t = time.perf_counter()
    sw.set(E[0], E[0])
    o = model(input_ids=ids, use_cache=True)
    _ = o.logits[:, -1].argmax(-1)
    sync(); res["one_routed"] = time.perf_counter() - t
    res["kv_one_routed"] = kv_bytes(o.past_key_values)
    return res


def summarise(rows: list[dict]) -> dict:
    out = {}
    for arm in ("all_experts", "shared_cache", "one_routed"):
        v = np.array([r[arm] for r in rows]) * 1000
        out[arm] = {"median_ms": float(np.median(v)), "q25_ms": float(np.percentile(v, 25)), "q75_ms": float(np.percentile(v, 75)),
                    "mean_ms": float(v.mean()), "kv_bytes_mean": float(np.mean([r["kv_" + arm] for r in rows]))}
    m = lambda a: out[a]["median_ms"]  # noqa: E731
    out["ratio_shared_over_all"] = m("shared_cache") / m("all_experts")
    out["ratio_shared_over_one_routed"] = m("shared_cache") / m("one_routed")
    per = [r["shared_cache"] / r["all_experts"] for r in rows]
    out["per_prompt_ratio_shared_over_all_median"] = float(np.median(per))
    return out


def main() -> None:
    tok = load_tokenizer()
    tok.padding_side = "left"
    domains = json.loads((HERE / "data" / "cash_real.json").read_text())
    prompts = [chat(f"{d['instruction']}\n{x}") for d in domains for x, _ in d["test"][:N_PER]]
    model = load_model()
    sw = Switch(model)
    sw.mask = None
    E = random_experts(model)
    print(f"device={DEVICE} dtype={DTYPE} model={TAG} prompts={len(prompts)}", flush=True)
    report = {"model": TAG, "dtype": str(DTYPE), "device": DEVICE, "k": K, "n_experts": N_EXP, "rank": RANK}
    for bs in (1, 16):
        rows = []
        batches = [prompts[i:i + bs] for i in range(0, len(prompts), bs)]
        warm = min(3, len(batches))
        for wi, chunk in enumerate(batches[:warm] + batches):
            enc = tok(chunk, return_tensors="pt", padding=True)
            r = run_arms(model, sw, E, enc["input_ids"].to(DEVICE))
            if wi >= warm:
                r["T"] = int(enc["input_ids"].shape[1])
                rows.append(r)
        report[f"bs{bs}"] = {"n": len(rows), "mean_T": float(np.mean([r["T"] for r in rows])), **summarise(rows)}
        print(f"bs={bs}", json.dumps(report[f"bs{bs}"], indent=1), flush=True)
    save_json(report, f"cash_latency_{TAG}{'_smoke' if SMOKE else ''}.json")


if __name__ == "__main__":
    main()
