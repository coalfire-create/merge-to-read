"""UNIVERSAL READER (UR): one trained prompt-encoder adapter whose KV cache standard LoRA experts can read,
including experts it has never seen.

Registered 2026-11-30, before any UR number exists (hash recorded in PREREG_HASHES.txt before the first full
run; a SMOKE=1 run checks the code path only and its numbers are not used).

Motivation.  Late binding over a RegMean cache (paper v3) needs the merge to be recomputed whenever an expert is
added.  Prior work either retrains every adapter (Activated LoRA), retrains the decoders (PrefillShare), or stores
per-adapter state (PReCache, MobiLoRA).  Question: can ONE reader adapter, trained once by label-free
self-distillation from a set of frozen experts, serve as the shared prompt encoder for NEW standard LoRA experts
with no further work?  In searches to 2026-11-30 we found no study that tests a shared cache on adapters unseen
when the cache encoder was built.

Setup.  Qwen2.5-0.5B-Instruct, fp32 (common.py).  Data data/cash_real.json (8 datasets), the same experts and
prompts as cash_regmean_real.py (cash_latebind_real.expert_dir: reused if present, else trained with the paper's
recipe), first 200 test items per dataset, k = 3, free greedy generation, 16 new tokens, scored with
cash_scaling.first_label (exactly the rm->own metric of cash_regmean_real.py).
Folds (fixed now): the 8 experts are split into 4 held-out pairs
    F0 = (nsmc, ag_news)  F1 = (klue_ynat, sst2)  F2 = (klue_nli, trec)  F3 = (emotion, dbpedia).
For fold f, the reader UR_f is trained with the 6 other experts and their unlabeled prompts only: the held-out
experts AND their datasets' prompts are never seen by UR_f.
Reader: a fresh LoRA (r = 16 on q/k/v/o, A kaiming-uniform, B = 0, so it starts as the base model), trained with
AdamW lr 3e-4, batch 8, 2 epochs over the first 128 UNLABELED prompts of each seen dataset (labels never used).
Target: for seen expert i and prompt p, the expert's own greedy answer y_i(p) (16 tokens max, from reading the
whole prompt itself).  Loss: sum over answer positions of KL(P_i(. | p, y<t; expert reads everything) ||
P_i(. | p, y<t; positions < T-k encoded by UR, the rest by expert i)).  Only UR's parameters receive gradients;
model and experts are frozen.  Nothing is tuned; these settings are fixed now.

Arms (per test item of dataset d, answered by d's own expert):
  own       the expert reads everything
  base      base-model cache -> expert                    (zero maintenance when an expert is added)
  rm8       RegMean cache of all 8 experts -> expert       (the paper's method; recomputed when an expert is added)
  rm6_ho    RegMean cache of the 6 experts of the fold in which d is held out -> d's expert (stale merge)
  ur_ho     UR trained in the fold in which d is held out  -> d's expert (UNSEEN expert and dataset)
  ur_seen, rm6_seen  same, in the 3 folds where d is seen (descriptive only)
Seeds 0 and 1 (expert seeds, as in the paper); the reader of seed s uses seed s's experts.

PRE-REGISTERED HYPOTHESES, pooled over seeds 0,1 x 8 datasets x 200 items (each dataset is held out exactly once
per seed), exact McNemar, cluster bootstrap over the 16 (seed, dataset) cells reported alongside:
  U1  Transfer to unseen experts:  acc(ur_ho) - acc(base) >= 2pp and p < 0.05.
  U2  Better than a stale merge:   acc(ur_ho) > acc(rm6_ho), p < 0.05.
  U3  No recomputation needed:     acc(ur_ho) >= acc(rm8) - 1pp.
Decision rule (fixed now): GO (scale to 1.5B / 7B and write up) iff U1 and U3 hold.
  U1 fails             -> the trained reader does not transfer to unseen adapters; the idea is dropped and reported.
  U1 holds, U3 fails   -> transfer exists but recomputing RegMean is better; reported as a limited result, no GO.
Early stop: if after seed 0 acc(ur_ho) - acc(base) < 0 pooled over its 8 held-out datasets, seed 1 is not run and
the result is reported as U1 failed.
Prediction, stated now: uncertain.  On these data at 0.5B the base cache loses 6.4 points and the RegMean cache
1.3 (paper v3); the held-out datasets share language and task type with seen ones (two sentiment, two news
topic), which favours transfer, but their label formats are unseen.
Known limitations stated in advance: 0.5B only; classification only; 8 experts; one reader recipe; the reader
costs one training run (minutes), unlike RegMean.

Env: UR_SEEDS (default "0,1"), UR_RESULT, SMOKE=1 (seed 0, fold F0 only, 16 unlabeled prompts per expert,
1 epoch, 12 test items, smoke experts).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, free_gen, load_lowrank  # noqa: E402
from cash_latebind_real import expert_dir  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json, set_seed  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("UR_SEEDS", "0,1").split(",")]
RESULT = os.environ.get("UR_RESULT", "universal_reader_smoke.json" if SMOKE else "universal_reader.json")
FOLDS = [("nsmc", "ag_news"), ("klue_ynat", "sst2"), ("klue_nli", "trec"), ("emotion", "dbpedia")]
if SMOKE:
    FOLDS = FOLDS[:1]
K, N_TEST, N_GRAM, MAX_NEW = 3, (12 if SMOKE else 200), (8 if SMOKE else 64), 16
N_TRAIN, EPOCHS, LR, BS, R = (16 if SMOKE else 128), (1 if SMOKE else 2), 3e-4, 8, 16


def new_reader(template: dict) -> dict:
    out = {}
    for name, (a, b) in template.items():
        A = torch.empty(R, a.shape[1], device=DEVICE)
        torch.nn.init.kaiming_uniform_(A, a=5 ** 0.5)
        out[name] = (A.requires_grad_(), torch.zeros(b.shape[0], R, device=DEVICE, requires_grad=True))
    return out


def frozen(reader: dict) -> dict:
    return {n: (a.detach(), b.detach()) for n, (a, b) in reader.items()}


def train_reader(model, tok, sw, eos, E_seen, doms_seen, seed: int) -> dict:
    set_seed(seed)
    rows = []   # (expert index, prompt ids, answer ids)
    for i, d in enumerate(doms_seen):
        prompts = [chat(f"{d['instruction']}\n{x}") for x, _ in d["unlab"][:N_TRAIN]]
        sw.set(E_seen[i], E_seen[i])
        answers = free_gen(model, tok, sw, prompts, 0, eos, max_new=MAX_NEW)
        for p, a in zip(prompts, answers):
            if a.strip():
                rows.append((i, tok(p, add_special_tokens=False)["input_ids"],
                             tok(a + "<|im_end|>", add_special_tokens=False)["input_ids"]))
    reader = new_reader(E_seen[0])
    params = [t for ab in reader.values() for t in ab]
    opt = torch.optim.AdamW(params, lr=LR)
    rng = random.Random(seed)
    by_exp = {i: [r for r in rows if r[0] == i] for i in range(len(E_seen))}
    last = 0.0
    for _ in range(EPOCHS):
        batches = []
        for i, rs in by_exp.items():
            rs = rs[:]
            rng.shuffle(rs)
            batches += [rs[j:j + BS] for j in range(0, len(rs), BS)]
        rng.shuffle(batches)
        for batch in batches:
            i = batch[0][0]
            L = max(len(p) + len(a) for _, p, a in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.bool)
            rr, pp = [], []
            for r, (_, p, a) in enumerate(batch):
                n = len(p) + len(a)
                ids[r, :n] = torch.tensor(p + a)
                att[r, :n] = 1
                mask[r, max(0, len(p) - K):] = True
                for t in range(len(a)):
                    rr.append(r)
                    pp.append(len(p) + t - 1)
            ids, att = ids.to(DEVICE), att.to(DEVICE)
            ri, pi = torch.tensor(rr, device=DEVICE), torch.tensor(pp, device=DEVICE)
            with torch.no_grad():
                sw.set(E_seen[i], E_seen[i])
                h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
                t_logp = torch.log_softmax(model.lm_head(h[ri, pi]).float(), -1)
            sw.set(reader, E_seen[i])
            sw.mask = mask.to(DEVICE)
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            s_logp = torch.log_softmax(model.lm_head(h[ri, pi]).float(), -1)
            loss = (t_logp.exp() * (t_logp - s_logp)).sum() / len(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            last = float(loss.item())
            del h, t_logp, s_logp, loss
    sw.set(None, None)
    return frozen(reader), {"n_rows": len(rows), "final_loss": last}


def run_seed(seed: int, tok, eos: set[int], domains: list[dict]) -> dict:
    t0 = time.time()
    names = [d["name"] for d in domains]
    located = [expert_dir(seed, d) for d in domains]
    model = load_model()
    for prm in model.parameters():
        prm.requires_grad_(False)
    sw = Switch(model)
    E = [load_lowrank(p) for p, _ in located]
    spec = lambda d: {"unlab": [(f"{d['instruction']}\n{x}", None) for x, _ in d["unlab"][:N_GRAM]]}  # noqa: E731

    def evaluate(pre, di: int) -> list[bool]:
        d = domains[di]
        test = d["test"][:N_TEST]
        prompts, gold = [chat(f"{d['instruction']}\n{x}") for x, _ in test], [y for _, y in test]
        sw.set(pre, E[di])
        outs = free_gen(model, tok, sw, prompts, 0 if pre is E[di] else K, eos, max_new=MAX_NEW)
        return [first_label(o, d["labels"]) == g for o, g in zip(outs, gold)]

    flags: dict[str, dict[str, list[bool]]] = {k: {} for k in ("own", "base", "rm8", "rm6_ho", "ur_ho")}
    seen: dict[str, dict[str, list[list[bool]]]] = {"ur_seen": {}, "rm6_seen": {}}
    eval_names = sorted({n for f in FOLDS for n in f}) if SMOKE else names
    rm8, info8 = cache_matching_merge(model, tok, sw, E, [spec(d) for d in domains])
    for n in eval_names:
        di = names.index(n)
        flags["own"][n] = evaluate(E[di], di)
        flags["base"][n] = evaluate(None, di)
        flags["rm8"][n] = evaluate(rm8, di)
    print(f"  seed{seed} own/base/rm8 done: " + " ".join(f"{n}={sum(flags['own'][n])/len(flags['own'][n]):.2f}/"
          f"{sum(flags['base'][n])/len(flags['base'][n]):.2f}/{sum(flags['rm8'][n])/len(flags['rm8'][n]):.2f}" for n in eval_names)
          + f" [{time.time() - t0:.0f}s]", flush=True)
    folds_info = []
    for fi, ho in enumerate(FOLDS):
        seen_idx = [i for i, n in enumerate(names) if n not in ho]
        E_seen, doms_seen = [E[i] for i in seen_idx], [domains[i] for i in seen_idx]
        rm6, _ = cache_matching_merge(model, tok, sw, E_seen, [spec(d) for d in doms_seen])
        ur, tinfo = train_reader(model, tok, sw, eos, E_seen, doms_seen, seed * 100 + fi)
        for n in ho:
            di = names.index(n)
            flags["rm6_ho"][n] = evaluate(rm6, di)
            flags["ur_ho"][n] = evaluate(ur, di)
        for i in ([] if SMOKE else seen_idx):
            n = names[i]
            seen["ur_seen"].setdefault(n, []).append(evaluate(ur, i))
            seen["rm6_seen"].setdefault(n, []).append(evaluate(rm6, i))
        acc = lambda f: sum(f) / len(f)  # noqa: E731
        print(f"  seed{seed} fold{fi} held-out {ho}: " + " ".join(
            f"{n} base={acc(flags['base'][n]):.3f} rm6={acc(flags['rm6_ho'][n]):.3f} rm8={acc(flags['rm8'][n]):.3f} "
            f"ur={acc(flags['ur_ho'][n]):.3f} own={acc(flags['own'][n]):.3f}" for n in ho)
            + f" | reader rows={tinfo['n_rows']} loss={tinfo['final_loss']:.3f} [{time.time() - t0:.0f}s]", flush=True)
        folds_info.append({"held_out": list(ho), **tinfo})
        del rm6, ur
        release_memory()
    del model, sw, E, rm8
    release_memory()
    return {"datasets": eval_names, "expert_source": [src for _, src in located], "merge_info": info8,
            "flags": flags, "seen": seen, "folds": folds_info, "elapsed_s": time.time() - t0}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    domains = json.loads(DATA.read_text())
    print(f"device={DEVICE} seeds={SEEDS} folds={FOLDS}", flush=True)
    runs: dict[int, dict] = {}
    early_stop = False
    for s in SEEDS:
        runs[s] = run_seed(s, tok, eos, domains)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))
        f = runs[s]["flags"]
        ho = [n for fold in FOLDS for n in fold]
        gain = (sum(sum(f["ur_ho"][n]) for n in ho) - sum(sum(f["base"][n]) for n in ho)) / sum(len(f["base"][n]) for n in ho)
        if s == SEEDS[0] and len(SEEDS) > 1 and gain < 0 and not SMOKE:
            print(f"EARLY STOP: seed {s} ur_ho - base = {100 * gain:+.1f}pp < 0 (registered rule)", flush=True)
            early_stop = True
            break
    done = list(runs)
    ho = [n for fold in FOLDS for n in fold]
    P = lambda key: [x for s in done for n in ho for x in runs[s]["flags"][key][n]]  # noqa: E731
    a = lambda v: sum(v) / len(v)  # noqa: E731
    comps = {"U1": compare("base", P("base"), "ur_ho", P("ur_ho")),
             "U2": compare("rm6_ho", P("rm6_ho"), "ur_ho", P("ur_ho")),
             "U3": compare("rm8", P("rm8"), "ur_ho", P("ur_ho")),
             "own_vs_ur_ho": compare("own", P("own"), "ur_ho", P("ur_ho")),
             "own_vs_rm8": compare("own", P("own"), "rm8", P("rm8"))}
    hyp = {"U1_transfer(+2pp,p<.05)": bool(not early_stop and a(P("ur_ho")) - a(P("base")) >= 0.02 and comps["U1"]["mcnemar_p"] < 0.05),
           "U2_beats_stale_merge(p<.05)": bool(not early_stop and a(P("ur_ho")) > a(P("rm6_ho")) and comps["U2"]["mcnemar_p"] < 0.05),
           "U3_matches_recomputed_merge(-1pp)": bool(not early_stop and a(P("ur_ho")) >= a(P("rm8")) - 0.01)}
    hyp["GO"] = hyp["U1_transfer(+2pp,p<.05)"] and hyp["U3_matches_recomputed_merge(-1pp)"]
    table = {k: {"pooled": prop(P(k)), "per_dataset": {n: a([x for s in done for x in runs[s]["flags"][k][n]]) for n in ho}}
             for k in ("own", "base", "rm8", "rm6_ho", "ur_ho")}
    seen_tab = {k: {n: a([x for s in done for rep in runs[s]["seen"][k].get(n, []) for x in rep]) for n in ho
                    if any(runs[s]["seen"][k].get(n) for s in done)} for k in ("ur_seen", "rm6_seen")}
    report = {"seeds_run": done, "early_stop": early_stop, "folds": FOLDS, "k": K, "hypotheses": hyp, "comparisons": comps,
              "table": table, "seen_descriptive": seen_tab, "smoke": SMOKE, "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1))
    for k, v in table.items():
        print(f"  {k:<8} {v['pooled']['rate']:.3f}  " + " ".join(f"{n}={x:.2f}" for n, x in v["per_dataset"].items()))
    for k, v in seen_tab.items():
        print(f"  {k:<8} (seen, descriptive) " + " ".join(f"{n}={x:.2f}" for n, x in v.items()))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
