"""CASH on real public data: 8 classification datasets, 4 standard merge methods, 3 seeds.

Data (cash_real_data.py, fixed data seed 1234): NSMC, KLUE-YNAT, KLUE-NLI (Korean); AG News,
SST-2, TREC, emotion, DBpedia-6 (English). Per domain: 200 train (experts only), 200 unlabeled
(disjoint; labels never used by CASH), 300 test. Labels are domain-specific code strings.
Model: Qwen2.5-0.5B-Instruct; one LoRA expert (r=16) per domain per seed.

Merge methods (settings fixed a priori, never tuned on test):
  linear (mean) | task_arithmetic (lambda=0.4) | ties (density=0.2, lambda=1) |
  symmetric_svd (energy=0.70, trim=0.85, as in cash_scaling). All factorised to rank 32.
For each seed, domain order is shuffled; N in {2, 4, 8} merges the first N experts.

Conditions (all evaluated UNCONSTRAINED on the test sets unless marked):
  merged                  merged adapter
  merged+constrained      merged adapter, inference-time argmax over the domain's label set
                          [reference: what the constraint gives without any training]
  merged+labellist        merged adapter, prompt lists the allowed labels (cheapest alternative)
  cash                    merged adapter self-trained on its constrained pseudo-labels of the
                          unlabeled prompts (2 epochs, lr 1e-4)
  gated_cash              cash if free_valid_rate(unlabeled) < 0.90 else merged (tau registered
                          in cash_scaling, unchanged)
  selfdistill             merged adapter self-trained on its own valid free outputs
  sup_k8 / sup_k32        merged adapter fine-tuned on k gold-labelled train examples per domain
  base / base+constrained / base+labellist / base_cash (fresh LoRA on base's constrained
                          pseudo-labels, no experts)
  oracle                  each domain's own expert on its own test set (= a perfect prefix router,
                          since every domain has a distinct instruction)
  expert_pl               SyMerge-lite reference: the unlabeled prompts are pseudo-labelled by each
                          domain's own expert (constrained), then the merged adapter is trained with
                          the CASH recipe. Gap to cash = cost of not having the experts. Reported,
                          not a hypothesis. (AdaMerging is not run: it needs a separate coefficient
                          learner; noted as a limitation.)

Pre-registered hypotheses (registered before the first full run; "pooled" = test items
concatenated over N in {2,4,8} and seeds 0-2; exact McNemar on paired items):
  HR.1  gated_cash - merged >= +15pp pooled with McNemar p < 0.01, in >= 3 of 4 merge methods.
  HR.2  gated_cash is never more than 1pp below merged at any (method, N, seed).
  HR.3  cash >= merged+labellist + 5pp (mean over all method, N, seed cells).
  HR.4  cash >= sup_k8 - 3pp (mean over all cells).
  HR.5  cash > base_cash pooled over all methods, N, seeds, McNemar p < 0.05.
  HR.6  At N = 8, cash recovers >= 80% of oracle accuracy (mean over methods and seeds).
Secondary (registered by claude-70; addresses whether amortisation adds anything beyond the
inference-time constraint, which was ~0 on synthetic data):
  HR.7  cash - merged+constrained >= +2pp (mean over all cells).
  HR.8  Label-free merge-health diagnostic (registered before the real run, from an exploratory
        finding on the synthetic cash_scaling cells: Spearman(free_valid, merged acc) = 0.93,
        n = 40): across the 24 (method, N, seed) cells, Spearman(free_valid_rate on the unlabeled
        prompts, merged accuracy) >= 0.70 and Spearman(free_valid_rate, cash - merged) <= -0.50.
        Interpretation caveat (added before any real run, criteria unchanged): on the synthetic
        cells the correlation is largely mechanical, because invalid outputs are scored wrong;
        accuracy among valid outputs is uncorrelated with validity (Spearman 0.07). HR.8 therefore
        tests a label-free estimate of how much accuracy a format repair can recover, not a
        detector of knowledge loss. Report merged/free_valid and merged+constrained/oracle with it.
Every per-item prediction and correct flag is saved per (condition, method, N, seed, domain) so any
comparison can be recomputed (e.g. seed-cluster bootstrap). Macro-F1 per domain and the majority-
label baseline are recorded as secondary metrics; verdicts use accuracy.

Run-size decisions (registered before the first full run, per claude-e2's budget rule):
  - N = 4 was removed before the run for time (measured smoke extrapolation: full {2,4,8} grid
    ~18 h). N in {2, 8}; every hypothesis, threshold and the 300-item test sets are unchanged, so
    "pooled" in HR.1/HR.5 now means N in {2, 8} x seeds 0-2.
  - sup_k32 and expert_pl run only at N = 8.
  - Execution is chunked: per seed one "prep" chunk (experts, oracle, expert pseudo-labels, base
    conditions) plus one chunk per merge method, each its own gpu_run.sh lock acquisition
    (cash_real_queue.sh), order seed 0 -> 1 -> 2. results/cash_real_seed{S}.json holds the state
    and the list of finished chunks; finished chunks are skipped on rerun.
  - Stopping rule, fixed in advance: all 3 seeds run to completion regardless of results. A run is
    stopped only for infrastructure reasons (memory, disk, crash) and the reason is reported.
  - kept adapters: work/cash_real/seed{S}/expert_<domain>/ (8), merged_<method>_8/ and
    cash_<method>_8/ (4 methods each); every other intermediate adapter is deleted.

Known limitation (trainer): all training uses common.train_lora_lean with micro_batch=2 instead
of common.train_lora, because train_lora projects every position through the 152k-vocab head and
peaked at 16.6 GB at these prompt lengths. Same objective, data order and optimiser. Checked on CPU
(8 samples, batch 4, 1 epoch): with micro_batch = batch size the adapter is bitwise identical to
train_lora; with micro_batch 2 the final loss matches to 6 decimals (2.0985942 vs 2.0985906) and
max |dW| = 6.4e-5 against max |W| = 0.034 (summation-order rounding). Earlier synthetic CASH runs
used train_lora, so cross-experiment numbers differ by trainer rounding as well as by data.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "track1-distillation-merging" / "src"))
from common import (DEVICE, RESULTS_DIR, batch_generate, chat, compare, load_model, load_tokenizer,
                    save_json, seed_summary, train_lora_lean)
from peft_merging import merge_peft_adapters


def train_lora(*args, **kwargs):
    """All cash_real training goes through train_lora_lean with 2-row micro-batches (peak memory)."""
    return train_lora_lean(*args, micro_batch=2, **kwargs)

SMOKE = os.environ.get("SMOKE") == "1"
DATA = Path(__file__).resolve().parent / "data" / "cash_real.json"
WORK = Path(__file__).resolve().parent / "work" / ("cash_real_smoke" if SMOKE else "cash_real")
SEEDS = [0] if SMOKE else [0, 1, 2]
NS = [2] if SMOKE else [2, 8]
METHODS = ["linear", "symmetric_svd"] if SMOKE else ["linear", "task_arithmetic", "ties", "symmetric_svd"]
SUP_KS = [8] if SMOKE else [8, 32]
TAU = 0.90
MERGE_CFG = {
    "linear": dict(method="linear", scaling=1.0),
    "task_arithmetic": dict(method="task_arithmetic", scaling=0.4),
    "ties": dict(method="ties", trim_density=0.2, scaling=1.0),
    "symmetric_svd": dict(method="symmetric_svd", energy_threshold=0.70, trim_density=0.85, scaling=1.0),
}


def load_domains() -> list[dict]:
    domains = json.loads(DATA.read_text())
    if SMOKE:
        domains = domains[:2]
        for d in domains:
            d["train"], d["unlab"], d["test"] = d["train"][:40], d["unlab"][:20], d["test"][:30]
    return domains


def prompt_text(d: dict, x: str, with_labels: bool = False) -> str:
    p = f"{d['instruction']}\n{x}"
    if with_labels:
        p += "\n답은 다음 중 하나로만: " + ", ".join(d["labels"])
    return p


def first_label(text: str, labels: list[str]) -> str | None:
    hits = [(text.find(l), -len(l), l) for l in labels if l in text]
    return min(hits)[2] if hits else None


def eval_free(model, tok, domains, with_labels=False) -> dict[str, list[int]]:
    """Predicted label index per test item per domain (-1 = no valid label in the output)."""
    preds = {}
    for d in domains:
        outs = batch_generate(model, tok, [chat(prompt_text(d, x, with_labels)) for x, _ in d["test"]],
                              max_new_tokens=12, batch_size=64)
        preds[d["name"]] = [d["labels"].index(fl) if (fl := first_label(o, d["labels"])) else -1 for o in outs]
    return preds


@torch.no_grad()
def constrained_labels(model, tok, d: dict, xs: list[str], rows_per_batch: int = 48) -> list[str]:
    """argmax over the domain's label strings of log P(label | prompt).

    Scored on the label tokens alone, exactly like cash_scaling.constrained_label (the protocol that
    was pre-registered and confirmed); appending <|im_end|> changes ~40% of decisions (claude-13)."""
    cand_ids = [tok(l, add_special_tokens=False)["input_ids"] for l in d["labels"]]
    decoder = model.get_base_model().get_decoder() if hasattr(model, "get_base_model") else model.get_decoder()
    head = model.get_output_embeddings()
    jobs = []  # (item index, label index, prompt ids)
    for i, x in enumerate(xs):
        p_ids = tok(chat(prompt_text(d, x)), add_special_tokens=False)["input_ids"]
        jobs += [(i, j, p_ids) for j in range(len(d["labels"]))]
    scores = torch.full((len(xs), len(d["labels"])), float("-inf"))
    for s in range(0, len(jobs), rows_per_batch):
        chunk = jobs[s : s + rows_per_batch]
        rows = [p + cand_ids[j] for _, j, p in chunk]
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for k, r in enumerate(rows):
            ids[k, : len(r)] = torch.tensor(r)
            att[k, : len(r)] = 1
        h = decoder(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).last_hidden_state
        for k, (i, j, p) in enumerate(chunk):
            c = cand_ids[j]
            pos = torch.arange(len(p) - 1, len(p) - 1 + len(c), device=h.device)
            lp = torch.log_softmax(head(h[k, pos]).float(), -1)
            scores[i, j] = float(lp[torch.arange(len(c)), torch.tensor(c, device=lp.device)].sum())
        del h
    return [d["labels"][int(scores[i].argmax())] for i in range(len(xs))]


def eval_constrained(model, tok, domains) -> dict[str, list[int]]:
    preds = {}
    for d in domains:
        labs = constrained_labels(model, tok, d, [x for x, _ in d["test"]])
        preds[d["name"]] = [d["labels"].index(l) for l in labs]
    return preds


def flags_of(d: dict, pred: list[int]) -> list[bool]:
    return [p >= 0 and d["labels"][p] == y for p, (_, y) in zip(pred, d["test"])]


def macro_f1(d: dict, pred: list[int]) -> float:
    gold = [d["labels"].index(y) for _, y in d["test"]]
    f1s = []
    for c in range(len(d["labels"])):
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def acc(f: list[bool]) -> float:
    return sum(f) / len(f) if f else 0.0


def unpack(s: str) -> list[bool]:
    return [c == "1" for c in s]


def state_path(seed: int) -> Path:
    return RESULTS_DIR / f"cash_real_seed{seed}{'_smoke' if SMOKE else ''}.json"


def seed_domains(seed: int, domains_all: list[dict]) -> list[dict]:
    order = list(range(len(domains_all)))
    random.Random(seed).shuffle(order)
    return [domains_all[i] for i in order]


def load_state(seed: int, domains: list[dict]) -> dict:
    p = state_path(seed)
    if p.exists():
        return json.loads(p.read_text())
    return {"seed": seed, "order": [d["name"] for d in domains], "chunks_done": [], "preds": {}, "flags": {},
            "acc": {}, "macro_f1": {}, "free_valid": {}, "pseudo_label_acc": {}, "timing": {},
            "expert_pseudo": {}, "peak_note": "",
            "majority_baseline": {d["name"]: max(sum(1 for _, y in d["test"] if y == l) for l in d["labels"]) / len(d["test"])
                                  for d in domains}}


def save_state(st: dict) -> None:
    p = state_path(st["seed"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False))
    tmp.replace(p)  # atomic: a crash never leaves a half-written state file


def make_rec(st: dict, domains: list[dict], t0: float):
    by_name = {d["name"]: d for d in domains}
    seed = st["seed"]

    def rec(key, preds: dict[str, list[int]]):
        """Store per-domain predictions, per-item correct flags, accuracy and macro-F1."""
        flat = []
        st["preds"][key], st["flags"][key], st["macro_f1"][key] = {}, {}, {}
        for name, pred in preds.items():
            f = flags_of(by_name[name], pred)
            flat += f
            st["preds"][key][name] = pred
            st["flags"][key][name] = "".join("1" if x else "0" for x in f)
            st["macro_f1"][key][name] = macro_f1(by_name[name], pred)
        st["acc"][key] = acc(flat)
        print(f"  s{seed} {key:<40} {acc(flat):.3f}  ({time.time()-t0:.0f}s)", flush=True)
        return preds

    return rec


def expert_dirs(seed: int, domains: list[dict]) -> list[Path]:
    return [WORK / f"seed{seed}" / f"expert_{d['name']}" for d in domains]


def chunk_prep(seed: int, tok, st: dict, domains: list[dict]) -> None:
    """Experts, oracle, expert pseudo-labels, and all method-independent base conditions."""
    t0 = time.time()
    rec = make_rec(st, domains, t0)
    wd = WORK / f"seed{seed}"
    experts = expert_dirs(seed, domains)
    for d, ed in zip(domains, experts):
        if not (ed / "adapter_model.safetensors").exists():
            train_lora([(prompt_text(d, x), y) for x, y in d["train"]], ed, seed=seed, epochs=3, lr=3e-4,
                       r=16, batch_size=16)
    st["timing"]["experts"] = time.time() - t0
    for d, ed in zip(domains, experts):
        m = load_model(ed)
        rec(f"oracle:{d['name']}", eval_free(m, tok, [d]))
        xs = [x for x, _ in d["unlab"]]
        st["expert_pseudo"][d["name"]] = [[x, lab] for x, lab in zip(xs, constrained_labels(m, tok, d, xs))]
        del m
    for n in NS:
        sub = domains[:n]
        base = load_model()
        rec(f"N{n}:base", eval_free(base, tok, sub))
        rec(f"N{n}:base+labellist", eval_free(base, tok, sub, with_labels=True))
        rec(f"N{n}:base+constrained", eval_constrained(base, tok, sub))
        base_pseudo = [(prompt_text(d, x), lab) for d in sub
                       for x, lab in zip([x for x, _ in d["unlab"]], constrained_labels(base, tok, d, [x for x, _ in d["unlab"]]))]
        del base
        bc = wd / f"base_cash_N{n}"
        train_lora(base_pseudo, bc, seed=seed, epochs=2, lr=3e-4, r=16, batch_size=16)
        m = load_model(bc)
        rec(f"N{n}:base_cash", eval_free(m, tok, sub))
        del m
        shutil.rmtree(bc, ignore_errors=True)
    st["timing"]["prep"] = time.time() - t0


def chunk_method(seed: int, method: str, tok, st: dict, domains: list[dict]) -> None:
    """All conditions of one merge method for every N (one lock acquisition)."""
    t0 = time.time()
    rec = make_rec(st, domains, t0)
    out = st
    wd = WORK / f"seed{seed}"
    experts = expert_dirs(seed, domains)
    expert_pseudo = {k: [tuple(r) for r in v] for k, v in st["expert_pseudo"].items()}
    for n in NS:
        sub = domains[:n]
        ts = time.time()
        key = f"N{n}:{method}"
        merged = wd / f"merged_{method}_{n}"
        merge_peft_adapters(experts[:n], merged, target_rank=32, **MERGE_CFG[method])
        m = load_model(merged)
        p_merged = rec(f"{key}:merged", eval_free(m, tok, sub))
        rec(f"{key}:merged+labellist", eval_free(m, tok, sub, with_labels=True))
        rec(f"{key}:merged+constrained", eval_constrained(m, tok, sub))
        pseudo, selfd, n_valid, n_unl, n_pl_ok = [], [], 0, 0, 0
        for d in sub:
            xs = [x for x, _ in d["unlab"]]
            for (x, gold), lab in zip(d["unlab"], constrained_labels(m, tok, d, xs)):
                pseudo.append((prompt_text(d, x), lab))
                n_pl_ok += int(lab == gold)  # diagnostic only; gold never enters training
            frees = batch_generate(m, tok, [chat(prompt_text(d, x)) for x in xs], max_new_tokens=16, batch_size=32)
            for x, o in zip(xs, frees):
                fl = first_label(o, d["labels"])
                n_unl += 1
                if fl is not None:
                    n_valid += 1
                    selfd.append((prompt_text(d, x), fl))
        del m
        fv = n_valid / n_unl
        out["free_valid"][key] = fv
        out["pseudo_label_acc"][key] = n_pl_ok / n_unl

        healed = wd / f"cash_{method}_{n}"
        train_lora(pseudo, healed, seed=seed, epochs=2, lr=1e-4, batch_size=16, init_adapter=merged)
        m = load_model(healed)
        p_cash = rec(f"{key}:cash", eval_free(m, tok, sub))
        del m
        keep = n == max(NS)  # N=max merged + CASH adapters are kept for claude-13's probes
        if not keep:
            shutil.rmtree(healed, ignore_errors=True)
        rec(f"{key}:gated_cash", p_cash if fv < TAU else p_merged)

        if n == max(NS):
            epl = wd / f"expertpl_{method}_{n}"
            train_lora([(prompt_text(d, x), lab) for d in sub for x, lab in expert_pseudo[d["name"]]], epl,
                       seed=seed, epochs=2, lr=1e-4, batch_size=16, init_adapter=merged)
            m = load_model(epl)
            rec(f"{key}:expert_pl", eval_free(m, tok, sub))
            del m
            shutil.rmtree(epl, ignore_errors=True)

        if selfd:
            sd = wd / f"selfd_{method}_{n}"
            train_lora(selfd, sd, seed=seed, epochs=2, lr=1e-4, batch_size=16, init_adapter=merged)
            m = load_model(sd)
            rec(f"{key}:selfdistill", eval_free(m, tok, sub))
            del m
            shutil.rmtree(sd, ignore_errors=True)
        else:
            rec(f"{key}:selfdistill", p_merged)

        for k in (SUP_KS if n == max(NS) else SUP_KS[:1]):
            sup = [(prompt_text(d, x), y) for d in sub for x, y in d["train"][:k]]
            sd = wd / f"sup{k}_{method}_{n}"
            train_lora(sup, sd, seed=seed, epochs=5 if k <= 8 else 3, lr=1e-4, batch_size=16,
                       init_adapter=merged)
            m = load_model(sd)
            rec(f"{key}:sup_k{k}", eval_free(m, tok, sub))
            del m
            shutil.rmtree(sd, ignore_errors=True)
        if not keep:
            shutil.rmtree(merged, ignore_errors=True)
        out["timing"][key] = time.time() - ts
        print(f"  s{seed} {key} free_valid={fv:.2f} cell_time={time.time()-ts:.0f}s", flush=True)
    st["timing"][f"chunk:{method}"] = time.time() - t0


CHUNKS = ["prep"] + METHODS


def run_chunk(seed: int, chunk: str, tok, domains_all: list[dict]) -> None:
    domains = seed_domains(seed, domains_all)
    st = load_state(seed, domains)
    if chunk in st["chunks_done"]:
        print(f"[cash_real] seed{seed} chunk {chunk} already done, skipping", flush=True)
        return
    if chunk != "prep" and "prep" not in st["chunks_done"]:
        raise RuntimeError(f"seed{seed}: run the prep chunk before {chunk}")
    print(f"[cash_real] seed{seed} chunk {chunk} start", flush=True)
    (chunk_prep(seed, tok, st, domains) if chunk == "prep" else chunk_method(seed, chunk, tok, st, domains))
    st["chunks_done"].append(chunk)
    save_state(st)
    print(f"[cash_real] seed{seed} chunk {chunk} done", flush=True)


def aggregate(runs: dict[int, dict]) -> dict:
    """Tables, pooled tests and hypothesis verdicts over whichever seeds have finished."""
    seeds = sorted(runs)
    # only merge methods whose chunk has finished in every included seed enter the tables
    methods = [m for m in METHODS if all(m in runs[s]["chunks_done"] for s in seeds)]
    if not methods:
        return {"seeds_with_prep": seeds, "methods_completed": [], "note": "no merge-method chunk finished yet"}
    n_max = max(NS)
    conds = ["merged", "merged+labellist", "merged+constrained", "cash", "gated_cash", "selfdistill", "sup_k8"]
    conds_nmax = ["expert_pl"] + [f"sup_k{k}" for k in SUP_KS[1:]]
    cells = [(m, n, s) for m in methods for n in NS for s in seeds]

    def flat(s, key):
        return sum((unpack(runs[s]["flags"][key][name]) for name in runs[s]["order"] if name in runs[s]["flags"][key]), [])

    def cell_acc(m, n, s, c):
        return runs[s]["acc"][f"N{n}:{m}:{c}"]

    def oracle_mean(n, s):
        names = runs[s]["order"][:n]
        return sum(runs[s]["acc"][f"oracle:{x}"] for x in names) / n

    table = {}
    for m in methods:
        for n in NS:
            cs = conds + (conds_nmax if n == n_max else [])
            table[f"{m}:N{n}"] = {c: seed_summary([cell_acc(m, n, s, c) for s in seeds]) for c in cs}
    for n in NS:
        table[f"base:N{n}"] = {c: seed_summary([runs[s]["acc"][f"N{n}:{c}"] for s in seeds])
                               for c in ("base", "base+labellist", "base+constrained", "base_cash")}
        table[f"oracle(=prefix router):N{n}"] = seed_summary([oracle_mean(n, s) for s in seeds])

    def pooled(m, c):
        return sum((flat(s, f"N{n}:{m}:{c}") for n in NS for s in seeds), [])

    comps = {}
    for m in methods:
        comps[f"{m}:gated_vs_merged"] = compare("merged", pooled(m, "merged"), "gated_cash", pooled(m, "gated_cash"))
        comps[f"{m}:cash_vs_merged+constrained"] = compare("merged+constrained", pooled(m, "merged+constrained"),
                                                           "cash", pooled(m, "cash"))
        comps[f"{m}:cash_vs_labellist"] = compare("merged+labellist", pooled(m, "merged+labellist"),
                                                  "cash", pooled(m, "cash"))
        comps[f"{m}:N{n_max}:cash_vs_expert_pl"] = compare(
            "expert_pl", sum((flat(s, f"N{n_max}:{m}:expert_pl") for s in seeds), []),
            "cash", sum((flat(s, f"N{n_max}:{m}:cash") for s in seeds), []))
    all_cash = sum((pooled(m, "cash") for m in methods), [])
    all_base_cash = sum((flat(s, f"N{n}:base_cash") for m in methods for n in NS for s in seeds), [])
    comps["cash_vs_base_cash"] = compare("base_cash", all_base_cash, "cash", all_cash)

    def mean_cells(c):
        return sum(cell_acc(m, n, s, c) for m, n, s in cells) / len(cells)

    hr1_ok = [m for m in methods if comps[f"{m}:gated_vs_merged"]["diff"] >= 0.15
              and comps[f"{m}:gated_vs_merged"]["mcnemar_p"] < 0.01]
    worst = min(cell_acc(m, n, s, "gated_cash") - cell_acc(m, n, s, "merged") for m, n, s in cells)
    rec_nmax = [cell_acc(m, n_max, s, "cash") / oracle_mean(n_max, s) for m in methods for s in seeds]
    h = {
        "HR.1_gated_minus_merged>=15pp_p<0.01_in>=3_methods": len(hr1_ok) >= min(3, len(methods)),
        "HR.1_methods_passing": hr1_ok,
        "HR.2_gated_never_worse_than_merged_by>1pp": worst >= -0.01,
        "HR.2_worst_cell_diff": worst,
        "HR.3_cash>=labellist+5pp": mean_cells("cash") >= mean_cells("merged+labellist") + 0.05,
        "HR.4_cash>=sup_k8-3pp": mean_cells("cash") >= mean_cells("sup_k8") - 0.03,
        "HR.5_cash>base_cash_p<0.05": comps["cash_vs_base_cash"]["diff"] > 0 and comps["cash_vs_base_cash"]["mcnemar_p"] < 0.05,
        f"HR.6_cash_N{n_max}_recovers>=80pct_oracle": sum(rec_nmax) / len(rec_nmax) >= 0.80,
        f"HR.6_recovery_ratio_N{n_max}": sum(rec_nmax) / len(rec_nmax),
        "HR.7_cash>=merged+constrained+2pp": mean_cells("cash") >= mean_cells("merged+constrained") + 0.02,
        "means_over_cells": {c: mean_cells(c) for c in conds},
    }
    return {"smoke": SMOKE, "seeds_completed": seeds, "seeds_planned": SEEDS, "Ns": NS, "methods_completed": methods, "methods_planned": METHODS,
            "merge_cfg": MERGE_CFG, "tau": TAU, "hypotheses": h, "table": table, "comparisons_pooled": comps,
            "majority_baseline": runs[seeds[0]]["majority_baseline"],
            "free_valid": {s: runs[s]["free_valid"] for s in seeds},
            "pseudo_label_acc": {s: runs[s]["pseudo_label_acc"] for s in seeds},
            "timing": {s: runs[s]["timing"] for s in seeds}}


def main() -> None:
    tok = load_tokenizer()
    domains_all = load_domains()
    name = "cash_real_smoke.json" if SMOKE else "cash_real.json"
    if os.environ.get("CASH_CHUNK"):
        # queue mode: one (seed, chunk) per lock acquisition, see cash_real_queue.sh
        run_chunk(int(os.environ["CASH_SEED"]), os.environ["CASH_CHUNK"], tok, domains_all)
    else:
        for seed in SEEDS:
            for chunk in CHUNKS:
                run_chunk(seed, chunk, tok, domains_all)
    started = {}
    for seed in SEEDS:
        p = state_path(seed)
        if p.exists():
            st = json.loads(p.read_text())
            if "prep" in st["chunks_done"]:
                started[seed] = st
    # fully finished seeds give the table; until one exists, report the partial seed(s)
    complete = {s: st for s, st in started.items() if all(c in st["chunks_done"] for c in CHUNKS)}
    runs = complete or started
    if runs:
        report = aggregate(runs)  # table over every finished chunk
        print(json.dumps(report.get("hypotheses", report), indent=1, ensure_ascii=False), flush=True)
        print("saved", save_json(report, name), flush=True)


if __name__ == "__main__":
    main()
