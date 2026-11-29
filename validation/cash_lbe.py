"""CASH-LBE: late-bound ensemble of silo experts over one shared prompt cache (real data).

Registered while cash_latebind.py (phase 1, toy domains) was still queued and before any of
its results existed, so nothing here is tuned on phase 1.

Why this setting.  On the toy benchmark a router over the experts beats every merge, because
each prompt belongs to exactly one expert.  That stops being true when K institutions each
fine-tune the same model on their own label-skewed slice of ONE task: no single expert knows
the task, a router cannot tell which silo has seen an item, and the two standard answers both
cost something -- an ensemble of K experts reads the prompt K times; averaging the adapters
(the "soup", one-shot FedAvg) is one pass but loses accuracy, and breaks outright when each
institution reports labels in its own code book (the interface collapse seen in CASH).
Late binding offers a third option: encode the prompt ONCE (base model, or the soup as a
shared encoder), then let each silo's expert read out only the last k=3 prompt tokens + its
own label codes, and average the K read-outs.  Ensemble accuracy at ~one prompt pass.

Data: data/cash_real.json (built by cash_real_data.py, read-only here).  5 multi-class tasks:
klue_ynat(7), ag_news(4), trec(6), emotion(6), dbpedia(6).  Per task the 200 train items are
split into K=4 silos by a per-class Dirichlet(alpha=0.5) draw (label skew; every silo >= 10
items).  Test = the first 200 test items.  Two regimes:
  shared  every silo uses the dataset's label strings
  own     silo j uses its own code book (0: dataset strings, 1: "C01".., 2: "<A>".., 3:
          "코드-N" reversed); the class <-> code table is assumed known at inference (metadata,
          no labelled examples), as it would be between institutions that publish code books.
Experts: LoRA r=16 on q/k/v/o, 6 epochs on the silo (common.train_lora_lean, micro_batch=2 --
the memory-safe trainer cash_real.py uses on this data; same objective as train_lora);
"central" = one LoRA on all 200 items, 3 epochs (what pooling the data would give).
Classification = argmax over classes of sum log P(code string | prompt).  Conditions:
  base        zero-shot base model, dataset label strings
  single      each silo expert alone (mean over the 4; best-per-task chosen with hindsight)
  ens_full    mixture (mean of class-normalised probabilities) of the 4 experts, each reading
              the whole prompt -- 4 prompt passes
  soup        exact average of the 4 LoRA updates, one pass; in `own` it is scored on every
              silo's codes and the best-case sum over code books is taken
  lbe_base    prompt prefix under the base model, 4 expert read-outs (k=3), mixture
  lbe_soup    prompt prefix under the soup, 4 expert read-outs (k=3), mixture
  central     reference

Pre-registered hypotheses.  DEV seed 0 is used only to pick, per regime, LBE* in
{lbe_base, lbe_soup}.  Everything below is judged on the CONFIRM seed(s) only, pooled over
5 tasks x 200 items per seed, exact McNemar, separately per regime unless noted:
  HE.1  Silos need each other: ens_full >= mean single + 5pp, and ens_full >= the hindsight
        best single expert per task (so no router that picks one silo can match it).
  HE.2  Late binding keeps the ensemble: LBE* >= ens_full - 2pp.
  HE.3  (own codes) LBE* beats averaging: LBE* - soup >= 5pp, p < 0.05.
  HE.4  (shared codes) LBE* is not worse than averaging: LBE* >= soup - 2pp.
  HE.5  A merged prompt encoder beats the base one: lbe_soup > lbe_base, p < 0.05.
  Reading the outcome, stated in advance:
    - HE.1 fails: label-skewed silos do not make ensembles worthwhile here; the setting
      gives no advantage over picking one expert, and the idea has no foothold.
    - HE.1 holds, HE.2 fails: experts must read the prompt themselves; sharing the prompt
      pass costs the ensemble gain.
    - HE.1 + HE.2 hold: K-expert ensemble accuracy for ~1 prompt pass.  With HE.3 it also
      does what weight averaging cannot (heterogeneous code books); with HE.5 the merge has
      a role as the shared encoder, otherwise a plain base cache suffices and merging is
      unnecessary.
  Secondary (reported, not hypotheses): prior-corrected mixture (each read-out divided by its
  silo's smoothed class histogram), per-task tables, oracle "any expert correct".

Known limitations, stated in advance: 0.5B model, 200 training items per task, K=4, one
Dirichlet draw per (task, seed); cost is counted in prompt-token forwards, not wall-clock;
the soup is uniform (no tuned coefficients, no TIES/AdaMerging baseline).

Env: LBE_DEV (default 0), LBE_CONF (default 1), LBE_RESULT, SMOKE=1.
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
from cash_latebind import Switch, combine, label_scores, load_lowrank  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json, train_lora_lean  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
WORK = HERE / "work" / ("cash_lbe_smoke" if SMOKE else "cash_lbe")  # smoke experts (1 epoch) are throwaway
DEV = [int(x) for x in os.environ.get("LBE_DEV", "0").split(",")]
CONF = [int(x) for x in os.environ.get("LBE_CONF", "1").split(",")]
if SMOKE:
    DEV, CONF = [0], [0]
RESULT = os.environ.get("LBE_RESULT", "cash_lbe_smoke.json" if SMOKE else "cash_lbe.json")
TASKS = ["trec"] if SMOKE else ["klue_ynat", "ag_news", "trec", "emotion", "dbpedia"]
K, K_SUF, ALPHA, N_TEST = 4, 3, 0.5, (16 if SMOKE else 200)
SILO_EPOCHS, CENTRAL_EPOCHS = (1, 1) if SMOKE else (6, 3)
REGIMES = ["shared", "own"]
LBES = ["lbe_base", "lbe_soup"]


def codebook(j: int, labels: list[str], regime: str) -> list[str]:
    C = len(labels)
    if regime == "shared" or j == 0:
        return list(labels)
    if j == 1:
        return [f"C{c + 1:02d}" for c in range(C)]
    if j == 2:
        return [f"<{'ABCDEFGHIJ'[c]}>" for c in range(C)]
    return [f"코드-{C - c}" for c in range(C)]


def silo_split(ys: list[int], C: int, seed: int) -> list[list[int]]:
    """Per-class Dirichlet(ALPHA) assignment of item indices to K silos; every silo >= 10 items."""
    rng = np.random.default_rng(seed)
    while True:
        silos: list[list[int]] = [[] for _ in range(K)]
        for c in range(C):
            p = rng.dirichlet([ALPHA] * K)
            for i in [i for i, y in enumerate(ys) if y == c]:
                silos[int(rng.choice(K, p=p))].append(i)
        if min(len(s) for s in silos) >= 10:
            return silos


def log_softmax(rows: list[list[float]]) -> torch.Tensor:
    return torch.log_softmax(torch.tensor(rows, dtype=torch.float64), -1)


def run_seed(seed: int, tok, domains: dict) -> dict:
    t0 = time.time()
    out: dict = {"tasks": {}}
    for ti, name in enumerate(TASKS):
        d = domains[name]
        labels, C = d["labels"], len(d["labels"])
        lab_idx = {l: c for c, l in enumerate(labels)}
        user = lambda x: f"{d['instruction']}\n{x}"  # noqa: E731
        train = [(user(x), lab_idx[y]) for x, y in d["train"]]
        test = d["test"][:N_TEST]
        prompts, gold = [chat(user(x)) for x, _ in test], [lab_idx[y] for _, y in test]
        silos = silo_split([y for _, y in train], C, seed * 1000 + ti)
        hist = [[sum(train[i][1] == c for i in s) for c in range(C)] for s in silos]
        wd = WORK / f"seed{seed}" / name

        def fit(tag: str, samples: list[tuple[str, str]], epochs: int) -> Path:
            p = wd / tag
            if not (p / "adapter_model.safetensors").exists():
                train_lora_lean(samples, p, seed=seed, epochs=epochs, r=16, micro_batch=2)
            return p

        central = fit("central", [(p, labels[y]) for p, y in train], CENTRAL_EPOCHS)
        dirs: dict[str, list[Path]] = {}
        for regime in REGIMES:
            dirs[regime] = []
            for j, s in enumerate(silos):
                cb = codebook(j, labels, regime)
                tag = f"silo{j}_{'shared' if (regime == 'shared' or j == 0) else 'own'}"
                dirs[regime].append(fit(tag, [(train[i][0], cb[train[i][1]]) for i in s], SILO_EPOCHS))
        print(f"  seed{seed} {name}: experts ready, silo class histograms {hist} [{time.time() - t0:.0f}s]", flush=True)

        model = load_model()
        sw = Switch(model)
        score = lambda pre, suf, labs, k: label_scores(model, tok, sw.set(pre, suf) or sw, prompts, labs, k)  # noqa: E731
        res: dict = {"C": C, "silo_hist": hist, "flags": {}, "pred": {}}
        ptoks = sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts) / len(prompts)
        res["mean_prompt_tokens"] = ptoks

        def put(key: str, pred: list[int]) -> None:
            res["pred"][key] = pred
            res["flags"][key] = [p == g for p, g in zip(pred, gold)]

        put("base", log_softmax(score(None, None, labels, 0)).argmax(-1).tolist())
        ce = load_lowrank(central)
        put("central", log_softmax(score(ce, ce, labels, 0)).argmax(-1).tolist())
        del ce
        prior = torch.tensor([[(h[c] + 1.0 / C) / (sum(h) + 1.0) for c in range(C)] for h in hist], dtype=torch.float64).log()
        for regime in REGIMES:
            E = [load_lowrank(p) for p in dirs[regime]]
            cbs = [codebook(j, labels, regime) for j in range(K)]
            soup = combine([(e, 1.0 / K) for e in E])
            full = torch.stack([log_softmax(score(E[j], E[j], cbs[j], 0)) for j in range(K)])        # [K, n, C]
            for j in range(K):
                put(f"{regime}:single{j}", full[j].argmax(-1).tolist())
            stacks = {"ens_full": full,
                      "lbe_base": torch.stack([log_softmax(score(None, E[j], cbs[j], K_SUF)) for j in range(K)]),
                      "lbe_soup": torch.stack([log_softmax(score(soup, E[j], cbs[j], K_SUF)) for j in range(K)])}
            for key, st in stacks.items():
                put(f"{regime}:{key}", torch.logsumexp(st, 0).argmax(-1).tolist())
                adj = torch.log_softmax(st - prior[:, None, :], -1)
                put(f"{regime}:{key}:prior_corrected", torch.logsumexp(adj, 0).argmax(-1).tolist())
            if regime == "shared":
                put("shared:soup", log_softmax(score(soup, soup, labels, 0)).argmax(-1).tolist())
            else:  # best case for the soup: sum its probability over every silo's code for the class
                raw = torch.stack([torch.tensor(score(soup, soup, cbs[j], 0), dtype=torch.float64) for j in range(K)])
                put("own:soup", torch.logsumexp(raw, 0).argmax(-1).tolist())
            res["flags"][f"{regime}:any_expert_correct"] = [any(res["flags"][f"{regime}:single{j}"][i] for j in range(K))
                                                           for i in range(len(gold))]
            del E, soup, full, stacks
        del model, sw
        release_memory()
        a = lambda k: sum(res["flags"][k]) / len(gold)  # noqa: E731
        for regime in REGIMES:
            singles = [a(f"{regime}:single{j}") for j in range(K)]
            print(f"  seed{seed} {name:<10} {regime:<6} base={a('base'):.2f} single(mean/best)={sum(singles) / K:.2f}/{max(singles):.2f} "
                  f"ens_full={a(regime + ':ens_full'):.2f} soup={a(regime + ':soup'):.2f} lbe_base={a(regime + ':lbe_base'):.2f} "
                  f"lbe_soup={a(regime + ':lbe_soup'):.2f} central={a('central'):.2f} [{time.time() - t0:.0f}s]", flush=True)
        out["tasks"][name] = res
    out["elapsed_s"] = time.time() - t0
    return out


def main() -> None:
    tok = load_tokenizer()
    domains = {d["name"]: d for d in json.loads(DATA.read_text())}
    print(f"device={DEVICE} dev={DEV} confirm={CONF} tasks={TASKS}", flush=True)
    runs: dict[int, dict] = {}
    for s in sorted(set(DEV + CONF)):
        runs[s] = run_seed(s, tok, domains)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))

    def pooled(seeds: list[int], key: str) -> list[bool]:
        return [f for s in seeds for t in TASKS for f in runs[s]["tasks"][t]["flags"][key]]

    a = lambda f: sum(f) / len(f)  # noqa: E731
    hyp, comps, table = {}, {}, {}
    for regime in REGIMES:
        star = max(LBES, key=lambda m: a(pooled(DEV, f"{regime}:{m}")))
        P = lambda key: pooled(CONF, f"{regime}:{key}")  # noqa: E731
        ens, lbe, soup = P("ens_full"), P(star), P("soup")
        mean_single = sum(a(P(f"single{j}")) for j in range(K)) / K
        best_single = [f for s in CONF for t in TASKS for f in
                       runs[s]["tasks"][t]["flags"][max((f"{regime}:single{j}" for j in range(K)),
                                                        key=lambda k: a(runs[s]["tasks"][t]["flags"][k]))]]
        c = {"ens_vs_best_single": compare("best single (hindsight per task)", best_single, "ens_full", ens),
             "lbe_vs_ens": compare("ens_full", ens, star, lbe),
             "lbe_vs_soup": compare("soup", soup, star, lbe),
             "lbe_soup_vs_lbe_base": compare("lbe_base", P("lbe_base"), "lbe_soup", P("lbe_soup"))}
        comps[regime] = c
        hyp[regime] = {
            "LBE_star(selected on DEV)": star,
            "HE.1_silos_need_each_other": bool(a(ens) >= mean_single + 0.05 and a(ens) >= a(best_single)),
            "HE.2_late_binding_keeps_ensemble(-2pp)": bool(a(lbe) >= a(ens) - 0.02),
            ("HE.3_beats_soup(+5pp,p<.05)" if regime == "own" else "HE.4_not_worse_than_soup(-2pp)"):
                bool(a(lbe) - a(soup) >= 0.05 and c["lbe_vs_soup"]["mcnemar_p"] < 0.05) if regime == "own"
                else bool(a(lbe) >= a(soup) - 0.02),
            "HE.5_soup_prefix_beats_base_prefix(p<.05)": bool(a(P("lbe_soup")) > a(P("lbe_base"))
                                                             and c["lbe_soup_vs_lbe_base"]["mcnemar_p"] < 0.05),
        }
        keys = ["ens_full", "soup", "lbe_base", "lbe_soup", "ens_full:prior_corrected", "lbe_base:prior_corrected",
                "lbe_soup:prior_corrected", "any_expert_correct", *[f"single{j}" for j in range(K)]]
        table[regime] = {k: {"dev": a(pooled(DEV, f"{regime}:{k}")), "confirm": prop(P(k))} for k in keys}
        table[regime]["mean_single"] = {"confirm": mean_single}
        table[regime]["best_single_hindsight"] = {"confirm": a(best_single)}
    for k in ("base", "central"):
        table[k] = {"dev": a(pooled(DEV, k)), "confirm": prop(pooled(CONF, k))}
    T = sum(runs[s]["tasks"][t]["mean_prompt_tokens"] for s in CONF for t in TASKS) / (len(CONF) * len(TASKS))
    cost = {"mean_prompt_tokens": T, "K": K, "k": K_SUF, "prompt_token_forwards_full_ensemble": K * T,
            "prompt_token_forwards_late_bound": (T - K_SUF) + K * K_SUF,
            "ratio_late_over_full": ((T - K_SUF) + K * K_SUF) / (K * T), "ratio_late_over_single_pass": ((T - K_SUF) + K * K_SUF) / T}
    report = {"dev_seeds": DEV, "confirm_seeds": CONF, "tasks": TASKS, "hypotheses": hyp, "comparisons_confirm": comps,
              "table": table, "cost_prompt_token_forwards": cost, "smoke": SMOKE,
              "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for regime in REGIMES:
        print(regime, {k: round(v["confirm"]["rate"] if isinstance(v["confirm"], dict) else v["confirm"], 3)
                       for k, v in table[regime].items()})
    print("base/central", round(table["base"]["confirm"]["rate"], 3), round(table["central"]["confirm"]["rate"], 3))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
