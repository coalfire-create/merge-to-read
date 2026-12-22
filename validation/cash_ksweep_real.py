"""KSWEEP-REAL: does the loss of a shared base cache depend on how much of the user's text the expert re-reads?
Real classification data, Qwen2.5-0.5B.  Registered 2026-12-23, before any number of this script existed.

Why.  The paper finds a large base-cache loss when the expert re-reads the last k = 3 tokens (-6.4 points) and a small one
when experts re-read an instruction or a question, and suggests that the amount re-read explains the difference.  Those
settings also differ in task, layout and expert training.  On real data only k = 1, 3, 5 were run, all closing tokens of the
chat template: no expert ever re-read a word of the user's text.  Rajput (arXiv 2609.17109) moved the same boundary on GSM8K and found
no benefit from re-reading more.  This script changes ONLY the amount re-read: same experts, prompts, items and encoders.

What was known when this was written: the k = 1, 3, 5 results on test items 0-199 for expert seeds 0, 1 (own 76.1; at k = 3 base
69.7, RegMean 74.8); the exploratory synthetic sweep (a base cache needs about 76% of the prompt re-read); the last log lines of the TIES/DARE run
(unrelated arms).  Unknown: anything on real data beyond k = 5, on test items 200-299, or for expert seed 2 of this suite.

Setup: as cash_regmean_real.py -- data/cash_real.json, 8 datasets, prompt "instruction\\ntext", expert recipe and
directories of cash_latebind_real.expert_dir (seeds 0, 1 exist and are reused; seed 2 is trained by the same function), RegMean merge
from the first 64 unlabeled prompts per dataset (alpha 0.9), fp32, greedy free generation, 16 new tokens, scoring cash_scaling.first_label.
Differences: expert seeds 0, 1, 2 and ALL 300 test items per dataset (items 200-299 were never evaluated before).
2,400 distinct items x 3 seeds = 7,200 pairs.  Items 0-199 and 200-299 are generated in separate batches of 16, so
that the old part has the batch composition of the earlier runs.

Depth d = share of the USER TURN (instruction + text) that the expert re-reads, counted from its end.  A prompt of T tokens has
3 opening template tokens, U = T - 8 user tokens and 5 closing template tokens.  The expert re-reads the last k tokens:
  d = 0     k = 3  (the paper's setting, no user token)
  d = 0.25, 0.50, 0.75, 1.00     k = 5 + ceil(d * U), per prompt;   d = 1 leaves only the 3 opening tokens shared.
Encoders of the shared prefix: base (no adapter), rm (RegMean merge of the 8 experts).  Reference: own (the expert reads everything).
Nothing is selected or tuned; no early stop; all three seeds run whatever the numbers are.

PRIMARY DEPTH d = 0.50.  At d = 1 both encoders equal the expert almost by construction, so convergence there is not evidence.
Hypotheses (points of accuracy, pooled over 3 seeds x 8 datasets x 300 items):
  HK.1  Re-reading user text repairs the base cache:  acc(base, 0.50) > acc(base, 0).
  HK.2  The choice of encoder then matters less:  [rm - base](0) - [rm - base](0.50) > 0.
        Test for both: exact two-sided sign-flip test with the DISTINCT TEST ITEM as the unit (each item contributes the sum of
        its paired differences over the 3 seeds), Holm over the two.  Holds if the sign is as stated, Holm p < 0.05, AND the
        estimate on the never-used items 200-299 alone has the same sign.
  HK.3  With half of the user turn re-read, a base cache is enough:  the lower end of the 95% interval of acc(base, 0.50) - acc(own)
        is above -3 points.
  HK.4  The RegMean cache is enough at every depth:  the same criterion for rm at d = 0, 0.25, 0.50, 0.75 and 1.00, all five.
        Interval for both: bootstrap over distinct items, stratified by dataset, 10,000 resamples, seed 0.
Reported with every contrast, not deciding: 95% t interval with the dataset as the unit (8 values, seeds averaged).  If it includes
zero, the paper says "on these items", not "in general".
Predictions: HK.1 holds (+2 to +5 points); HK.2 holds; HK.3 uncertain; HK.4 holds.
Reading fixed in advance:
  HK.1 and HK.2 hold -> the discussion may say that, with everything else fixed, re-reading more of the prompt repairs a base cache on
    short classification prompts; it stays a 0.5B, short-prompt statement and does not contradict GSM8K, which is another task.
  HK.1 fails -> the "how much the expert re-reads" explanation is withdrawn from the paper as unsupported on real data, and
    the agreement with Rajput is reported.
  HK.1 holds, HK.2 fails -> re-reading helps, but not specifically the base cache; the merged encoder's lead is not explained by it.
  HK.3 fails -> the advice to reuse a base cache is NOT extended to classification prompts that are re-read by half.
  HK.4 fails at some depth -> reported with the depth; the abstract's three-point statement stays limited to k = 3.
Exploratory, reported as such: every depth and dataset; the smallest depth at which the base cache meets the HK.3 criterion; any
depth step at which accuracy falls; results without KLUE-NLI (0.5B experts are at chance there); share of answers that differ from the
expert's own; and the token-forward cost at each depth, because re-reading more removes the saving: (T - k + 8k) / 8T.

Implementation checks (seed 0, first dataset, asserted): per-prompt depths in one left-padded batch give the logits of the same prompts run alone
(max |diff| < 0.05, same top token), and equal a real two-pass cache hand-off (same criterion).  Reproduction (reported, not
enforced): own, base and rm at d = 0 on items 0-199, seeds 0, 1 against results/cash_regmean_real.json, flag by flag.

Env: KS_SEEDS (default 0,1,2), KS_RESULT, SMOKE=1 (3 datasets, 12 + 4 items, throwaway smoke experts; numbers not used).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, load_lowrank  # noqa: E402
from cash_latebind_real import expert_dir  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, load_model, load_tokenizer, release_memory, save_json  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("KS_SEEDS", "0,1,2").split(",")]
RESULT = os.environ.get("KS_RESULT", "cash_ksweep_real_smoke.json" if SMOKE else "cash_ksweep_real.json")
DEPTHS, MAIN = [0.0, 0.25, 0.5, 0.75, 1.0], 0.5
PARTS = [(0, 12), (12, 16)] if SMOKE else [(0, 200), (200, 300)]
N_GRAM, MAX_NEW, BS, OPEN, CLOSE = (8 if SMOKE else 64), 16, 16, 3, 5
ENC = ("base", "rm")


def depth_k(T: int, d: float) -> int:
    return 3 if d == 0 else CLOSE + math.ceil(d * (T - OPEN - CLOSE))


@torch.no_grad()
def gen(model, tok, sw: Switch, prompts: list[str], ks: list[int], eos: set[int]) -> list[str]:
    """cash_latebind.free_gen with one k per prompt (identical to it when all ks are equal)."""
    outs = []
    for i in range(0, len(prompts), BS):
        enc = tok(prompts[i:i + BS], return_tensors="pt", padding=True).to(DEVICE)
        B, T = enc["input_ids"].shape
        mask = torch.zeros(B, T, dtype=torch.bool)
        for r, k in enumerate(ks[i:i + BS]):
            if k:
                mask[r, T - k:] = True
        sw.mask = mask.to(DEVICE)
        att = enc["attention_mask"]
        o = model.model(input_ids=enc["input_ids"], attention_mask=att, use_cache=True)
        past = o.past_key_values
        nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
        toks = [nxt]
        done = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        sw.mask = torch.ones(B, 1, dtype=torch.bool, device=DEVICE)
        for _ in range(MAX_NEW - 1):
            for e in eos:
                done |= nxt == e
            if bool(done.all()):
                break
            att = torch.cat([att, att.new_ones(B, 1)], 1)
            o = model.model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
            toks.append(nxt)
        for row in torch.stack(toks, 1).tolist():
            cut = next((j for j, t in enumerate(row) if t in eos), len(row))
            outs.append(tok.decode(row[:cut], skip_special_tokens=True))
        del o, past
    return outs


@torch.no_grad()
def impl_check(model, tok, sw: Switch, prompts: list[str]) -> dict:
    """Batched per-prompt depths vs each prompt alone vs a real two-pass cache hand-off.  sw is already set (PRE != SUF)."""
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    ks = [depth_k(len(x), DEPTHS[1 + j % 4]) for j, x in enumerate(ids)]
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    B, T = enc["input_ids"].shape
    mask = torch.zeros(B, T, dtype=torch.bool)
    for r, k in enumerate(ks):
        mask[r, T - k:] = True
    sw.mask = mask.to(DEVICE)
    batched = model.lm_head(model.model(**enc).last_hidden_state[:, -1]).float().cpu()
    gaps, top = {"alone": 0.0, "two_pass": 0.0}, True
    for r, (x, k) in enumerate(zip(ids, ks)):
        t = torch.tensor([x], device=DEVICE)
        n = len(x)
        assert n == int(enc["attention_mask"][r].sum())
        m = torch.zeros(1, n, dtype=torch.bool, device=DEVICE)
        m[:, n - k:] = True
        sw.mask = m
        alone = model.lm_head(model.model(input_ids=t).last_hidden_state[:, -1])[0].float().cpu()
        sw.mask = torch.zeros(1, n - k, dtype=torch.bool, device=DEVICE)
        past = model.model(input_ids=t[:, :n - k], use_cache=True).past_key_values
        sw.mask = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        two = model.lm_head(model.model(input_ids=t[:, n - k:], past_key_values=past, use_cache=True).last_hidden_state[:, -1])[0].float().cpu()
        for name, v in (("alone", alone), ("two_pass", two)):
            gaps[name] = max(gaps[name], float((v - batched[r]).abs().max()))
            top &= int(v.argmax()) == int(batched[r].argmax())
    return {"max_logit_gap": gaps, "same_top_token": bool(top), "ks": ks}


def run_seed(seed: int, tok, eos: set[int], domains: list[dict]) -> dict:
    t0 = time.time()
    if SMOKE:
        domains = domains[:3]
    located = [expert_dir(seed, d) for d in domains]
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(p) for p, _ in located]
    rm, info = cache_matching_merge(model, tok, sw, E, [{"unlab": [(f"{d['instruction']}\n{x}", None) for x, _ in d["unlab"][:N_GRAM]]} for d in domains])
    pres = {"base": None, "rm": rm}
    print(f"  seed{seed} experts {[src for _, src in located]}; RegMean from {info['gram_tokens']} unlabeled tokens [{time.time() - t0:.0f}s]", flush=True)
    flags: dict[str, list] = {}
    changed: dict[str, list] = {}
    lengths, check = [], None
    for di, d in enumerate(domains):
        labels, own = d["labels"], E[di]
        test = d["test"][:PARTS[-1][1]]
        prompts, gold = [chat(f"{d['instruction']}\n{x}") for x, _ in test], [y for _, y in test]
        L = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        lengths.append(L)
        if check is None and seed == SEEDS[0]:
            sw.set(rm, own)
            check = impl_check(model, tok, sw, prompts[:8])
            print("  implementation check", check, flush=True)
            assert check["same_top_token"] and max(check["max_logit_gap"].values()) < 0.05, check

        def run(ks: list[int]) -> list:
            out = []
            for a, b in PARTS:
                out += [first_label(o, labels) for o in gen(model, tok, sw, prompts[a:b], ks[a:b], eos)]
            return out

        sw.set(own, own)
        ref = run([0] * len(prompts))
        flags.setdefault("own", []).append([p == g for p, g in zip(ref, gold)])
        for enc in ENC:
            for dep in DEPTHS:
                sw.set(pres[enc], own)
                pred = run([depth_k(n, dep) for n in L])
                flags.setdefault(f"{enc}@{dep}", []).append([p == g for p, g in zip(pred, gold)])
                changed.setdefault(f"{enc}@{dep}", []).append([p != q for p, q in zip(pred, ref)])
        a = lambda key: sum(flags[key][di]) / len(test)  # noqa: E731
        print(f"  seed{seed} {d['name']:<10} own={a('own'):.3f} | " + " | ".join(f"{e}: " + " ".join(f"{a(f'{e}@{x}'):.3f}" for x in DEPTHS) for e in ENC)
              + f" [{time.time() - t0:.0f}s]", flush=True)
    sw.set(None, None)
    del model, sw, E, pres, rm
    release_memory()
    return {"domains": [d["name"] for d in domains], "expert_source": [s for _, s in located], "merge_info": info, "impl_check": check,
            "prompt_tokens": lengths, "flags": flags, "changed": changed, "elapsed_s": time.time() - t0}


# ---------------------------------------------------------------- registered analysis

def flip_p(D: np.ndarray) -> float:
    """Exact two-sided sign-flip p for integer per-item sums."""
    m = np.abs(D[D != 0]).astype(int)
    tot, obs = int(m.sum()), abs(int(D.sum()))
    p = np.zeros(2 * tot + 1)
    p[tot] = 1.0
    for v in m:
        q = np.zeros_like(p)
        q[v:] += p[:len(p) - v] / 2
        q[:len(p) - v] += p[v:] / 2
        p = q
    return min(1.0, float(p[np.abs(np.arange(-tot, tot + 1)) >= obs].sum()))


def contrast(D: np.ndarray, fresh_from: int) -> dict:
    """D: [seed, dataset, item] integer paired differences."""
    x = D.mean(0)                                              # [dataset, item], seeds averaged
    rng = np.random.default_rng(0)
    n = x.shape[1]
    bs = np.mean([row[rng.integers(0, n, (10000, n))].mean(1) for row in x], 0)
    ds = 100 * x.mean(1)
    t975 = {2: 4.302653, 7: 2.364624}[len(ds) - 1]
    h = t975 * ds.std(ddof=1) / math.sqrt(len(ds))
    return {"diff": 100 * float(D.mean()), "item_p": flip_p(D.sum(0).ravel()), "item_ci": [100 * float(q) for q in np.percentile(bs, [2.5, 97.5])],
            "dataset_t_ci": [float(ds.mean() - h), float(ds.mean() + h)], "per_dataset": [float(v) for v in ds],
            "fresh_items_diff": 100 * float(D[:, :, fresh_from:].mean()), "per_seed": [100 * float(v) for v in D.mean((1, 2))],
            "n_pairs": int(D.size), "n_items": int(D[0].size)}


def analyse(runs: dict) -> dict:
    S = sorted(runs, key=int)
    F = {k: np.array([runs[s]["flags"][k] for s in S], int) for k in runs[S[0]]["flags"]}
    cut = PARTS[1][0]
    c = {f"{e}@{d} - own": contrast(F[f"{e}@{d}"] - F["own"], cut) for e in ENC for d in DEPTHS}
    c |= {f"rm - base @{d}": contrast(F[f"rm@{d}"] - F[f"base@{d}"], cut) for d in DEPTHS}
    c["HK.1"] = contrast(F[f"base@{MAIN}"] - F["base@0.0"], cut)
    c["HK.2"] = contrast((F["rm@0.0"] - F["base@0.0"]) - (F[f"rm@{MAIN}"] - F[f"base@{MAIN}"]), cut)
    lo, hi = sorted(("HK.1", "HK.2"), key=lambda k: c[k]["item_p"])
    holm = {lo: min(1.0, 2 * c[lo]["item_p"])}
    holm[hi] = max(holm[lo], c[hi]["item_p"])
    hyp = {k: bool(c[k]["diff"] > 0 and holm[k] < 0.05 and c[k]["fresh_items_diff"] > 0) for k in ("HK.1", "HK.2")}
    hyp["HK.3"] = bool(c[f"base@{MAIN} - own"]["item_ci"][0] > -3)
    hyp["HK.4"] = bool(all(c[f"rm@{d} - own"]["item_ci"][0] > -3 for d in DEPTHS))
    T = [n for L in runs[S[0]]["prompt_tokens"] for n in L]
    N = 8
    cost = {str(d): {"mean_k": float(np.mean([depth_k(n, d) for n in T])),
                     "shared_over_all": sum(n - depth_k(n, d) + N * depth_k(n, d) for n in T) / (N * sum(T))} for d in DEPTHS}
    return {"hypotheses": hyp, "holm_p": holm, "contrasts": c, "acc": {k: 100 * float(v.mean()) for k, v in F.items()}, "cost": cost,
            "changed": {k: 100 * float(np.mean([runs[s]["changed"][k] for s in S])) for k in runs[S[0]]["changed"]}}


def reproduction(runs: dict) -> dict:
    p = HERE / "results" / "cash_regmean_real.json"
    if SMOKE or not p.exists():
        return {}
    old = json.loads(p.read_text())["per_seed"]
    pairs = {"own": "own", "base@0.0": "base->own", "rm@0.0": "rm->own"}
    return {a: sum(int(x != y) for s in runs if s in old for u, v in zip(runs[s]["flags"][a], old[s]["flags"][b]) for x, y in zip(u[:200], v)) for a, b in pairs.items()}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    head = tok("<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    tail = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    assert len(head) == OPEN and len(tail) == CLOSE, (head, tail)
    domains = json.loads(DATA.read_text())
    print(f"device={DEVICE} seeds={SEEDS} depths={DEPTHS}", flush=True)
    runs: dict[str, dict] = {}
    for s in SEEDS:
        runs[str(s)] = run_seed(s, tok, eos, domains)
        save_json({"per_seed": runs}, RESULT.replace(".json", "_partial.json"))
    rep = {"seeds": SEEDS, "depths": DEPTHS, "main_depth": MAIN, "smoke": SMOKE, **analyse(runs), "reproduction_mismatches": reproduction(runs), "per_seed": runs}
    print(json.dumps({k: rep[k] for k in ("hypotheses", "holm_p", "acc", "cost", "changed", "reproduction_mismatches")}, indent=1))
    print("saved", save_json(rep, RESULT))


if __name__ == "__main__":
    main()
