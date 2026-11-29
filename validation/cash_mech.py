"""CASH mechanism test: does LoRA merging break the *output interface* or the *knowledge*?

CASH's headline claim (validated in cash_scaling_confirm.json) is behavioural: a merged model
that scores ~0 unconstrained recovers most of the single-expert accuracy when it is decoded
under a label constraint, and that recovery can be amortized back into the weights with zero
labels.  The *explanation* offered so far -- "merging damages the output interface (which label
string to emit, in which format), not the task knowledge" -- rests only on the indirect fact
that merged+constrained >> merged.  This script measures the two sides directly.

Setup reuses cash_scaling.py unchanged: the same 10 synthetic domains with idiosyncratic label
vocabularies, the same cached experts (work/cash_scaling/seed{S}/expert_*), the same merge
parameters, and the same healing recipe (constrained pseudo-labels on the 24 unlabeled prompts
per domain, 2 epochs, lr 1e-4, init from the merged adapter).

Three measurements per (seed, merge method, N):
 (a) Linear probe.  Features = hidden state at the last prompt token (chat template, so the
     position that produces the first answer token), at layers 25/50/75/100% of depth.  An
     L2 multinomial logistic regression is trained on the 24 *unlabeled-split* prompts of a
     domain (gold labels are used here purely diagnostically -- the probe is an analysis tool,
     not part of CASH) and evaluated on the 40 held-out test prompts.  Layer and lambda are
     chosen by 4-fold CV *on the training split only*.  Probed models: base, that domain's own
     expert, merged, CASH.  A secondary probe trained on the 24 train-split prompts (whose
     entities are disjoint from the test entities) is reported as a robustness check, because
     the unlabeled split is drawn from both entity pools and so shares entities with test.
 (b) Output side.  At the same position, for the merged model (and CASH/base/expert for
     contrast): rank and probability of the gold label's first token, and the total probability
     mass on the first tokens of the domain's valid labels.  Domains whose labels do not have
     distinct first tokens are flagged and reported separately.
 (c) Error decomposition.  Free greedy generation (12 tokens) on the test prompts, split into
     correct / "valid but wrong label" / "format invalid" (no label string of that domain
     occurs in the output at all).

Pre-registered hypotheses (frozen before the first run; not to be changed afterwards).
"N=10" means the 10-domain merge; "mean" means the mean over the 2 merge methods and 3 seeds
of the per-(method, seed) domain-averaged value, using the primary (unlabeled-split) probe:
  HM.1  Knowledge survives merging: mean merged probe accuracy >= mean expert probe
        accuracy - 10pp.
  HM.2  Interface gap: mean merged probe accuracy - mean merged free-generation accuracy
        >= +20pp.
  HM.3  Errors are format errors: mean fraction of merged test errors that are format-invalid
        >= 60%.
  HM.4  The decoded knowledge comes from the experts, not from the probe: for *each* merge
        method, merged probe accuracy > base probe accuracy on the pooled test items
        (3 seeds x 10 domains x 40 = 1200 paired items) with exact McNemar p < 0.05.
  HM.5  (additive, registered at the same time) CASH repairs the interface rather than the
        representation: at N=10, mean CASH probe accuracy - mean merged probe accuracy <= +10pp
        while mean CASH free-generation accuracy - mean merged free-generation accuracy
        >= +20pp.
  HM.6  The model's *own* readout, not just a fitted probe, carries the surviving knowledge:
        for each merge method, merged accuracy under label-constrained decoding > base accuracy
        under the same constraint, pooled exact McNemar p < 0.05 at N=10.  HM.6 is the
        ceiling-free counterpart of HM.4 (the smoke run showed the free linear probe already
        reaches ~0.94 on the base model, so HM.4 may have no headroom on these synthetic
        domains; HM.6 is bounded by the model's unembedding instead and the comparable
        cash_scaling numbers are 0.52 base vs 0.55/0.68 merged, i.e. not saturated).
        Registered expectation: HM.6 passes for symmetric_svd and may well fail for linear at
        N=10, where cash_scaling_confirm already showed the knowledge is largely gone.

Secondary analysis, also registered in advance (reported separately, never as a pass/fail of the
above): HM.1 and HM.4 restricted to the non-saturated cells, i.e. the (seed, domain) pairs whose
base probe accuracy is <= 0.90.  If fewer than 20% of cells are non-saturated, the probe-based
hypotheses are reported as untestable on these domains rather than as passed.

Known limitations, stated in advance:
  - A probe with d=896 features and 24 training points can separate almost anything, so the
    base model is the control: if base probe ~= merged probe, HM.1 is uninformative and HM.4
    fails, and that is the honest reading.
  - Entity overlap between the unlabeled split (used by CASH and by the primary probe) and the
    test split was checked rather than assumed: it is zero in 8 of the 10 domains, and non-zero
    only in `unit` and `sentiment`, whose prompt templates inject a random extra token so the
    same entity can yield a prompt that is not literally a test prompt.  CASH is therefore not
    transductive in the entities except in those two domains.  (This corrects an earlier
    assumption in this docstring; see the per-domain counts printed by spec_hash.py.)

Two further secondary analyses, added at claude-e2's request before the first run:
  - Control-task probe (Hewitt & Liang, EMNLP 2019): each *entity* is given a fixed random label
    (sha256 of domain|entity, so it is stable across runs and splits), and the identical probe
    pipeline is trained on it.  selectivity = real probe accuracy - control probe accuracy.
    It costs no extra forward passes, reusing the hidden states already computed.  What it can
    settle: whether the probe is exploiting train/test leakage or memorizing entities.  What it
    cannot settle: whether a base-model probe accuracy of ~0.94 means the base representation
    encodes the label or merely that 24 points in 896 dimensions are separable -- with disjoint
    entities in 8/10 domains the control task is unlearnable by construction, so it should sit
    near chance there, and selectivity will then be little more than (accuracy - chance).
    HM.6 is the measurement that actually avoids the ceiling.
  - Item-level flags are stored in the result JSON for every (model, domain): probe and
    control-probe per-item correctness, constrained-decoding per-item correctness, and a free
    generation class per item (0 correct / 1 valid-but-wrong label / 2 format invalid), so a
    seed-clustered bootstrap can be recomputed afterwards without rerunning anything.

Execution environment: registered as MPS (Mac mini) but actually run on CUDA (an NVIDIA L4
on the shared research-gpu VM) because the Mac mini lock queue is first-come and this job
could not get a slot for over four hours.  Changed before the first run, hypotheses
untouched.  The cached expert adapters were trained on MPS and are uploaded and reused
as-is, so the link to the existing cash_scaling results is preserved; check_cons.py is
re-run on CUDA and must still show zero item-level disagreements before anything else
starts.  venv differs from the Mac mini only in torch (2.13.0+cu129 vs 2.15.0);
transformers 5.22.2, peft 0.21.2 and numpy 2.5.4 are identical.

Env: MECH_SEEDS (default 0,1,2), MECH_NS (default 2,6,10), MECH_RESULT, SMOKE=1.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEVICE, batch_generate, chat, empty_cache, load_model, load_tokenizer,
                    mcnemar_exact, save_json, train_lora)
from cash_scaling import constrained_label, domain_specs, first_label
from peft_merging import merge_peft_adapters

SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [int(x) for x in os.environ.get("MECH_SEEDS", "0,1,2").split(",")]
NS = [int(x) for x in os.environ.get("MECH_NS", "2,6,10").split(",")]
METHODS = ["linear", "symmetric_svd"]
LAMBDAS = [1e-2, 1e-1, 1.0, 10.0]
N_FOLDS = 4
MAX_N = 10
SCALE_WORK = Path(__file__).resolve().parent / "work" / "cash_scaling"
WORK = Path(__file__).resolve().parent / "work" / "cash_mech"

if SMOKE:
    SEEDS, NS, METHODS = [0], [2], ["linear"]


# --------------------------------------------------------------------------- features

def probe_layers(model) -> list[int]:
    cfg = model.config if hasattr(model, "config") else model.base_model.config
    L = int(getattr(cfg, "num_hidden_layers"))
    return sorted({max(1, round(f * L)) for f in (0.25, 0.5, 0.75, 1.0)})


@torch.no_grad()
def last_token_states(model, tok, prompts: list[str], layers: list[int], batch_size: int = 8,
                      want_probs: bool = False):
    """Hidden state at the final (real) prompt token for each requested layer.

    The tokenizer pads on the left (common.load_tokenizer), so index -1 is the last real token
    for every row in the batch -- i.e. the position whose logits produce the first answer token.
    With want_probs, the next-token distribution at that same position is returned as well, so
    the probe features and the output-side statistics come from a single forward pass.
    """
    out: dict[int, list[np.ndarray]] = {l: [] for l in layers}
    probs: list[np.ndarray] = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(DEVICE)
        # logits_to_keep=1 restricts the lm_head to the last position.  Without it the model
        # builds a (batch, seq_len, 151936) float32 tensor -- 1.3GB for batch 16 at 136 tokens,
        # and the softmax below doubles it -- which is what made the first real-data smoke run
        # take 9.3GB.  Only the last position is ever read here.
        res = model(**enc, output_hidden_states=True, logits_to_keep=1)
        for l in layers:
            out[l].append(res.hidden_states[l][:, -1, :].float().cpu().numpy())
        if want_probs:
            probs.append(torch.softmax(res.logits[:, -1, :].float(), -1).cpu().numpy())
        del res, enc
        empty_cache()
    states = {l: np.concatenate(v, 0) for l, v in out.items()}
    return (states, np.concatenate(probs, 0)) if want_probs else states


def label_first_tokens(tok, prompt: str, labels: list[str]) -> tuple[dict[str, int], bool]:
    """First token id each label contributes when appended after the chat prefix."""
    pre = tok(chat(prompt), add_special_tokens=False)["input_ids"]
    ids, clean = {}, True
    for lab in labels:
        full = tok(chat(prompt, lab), add_special_tokens=False)["input_ids"]
        if full[: len(pre)] == pre and len(full) > len(pre):
            ids[lab] = full[len(pre)]
        else:  # tokenizer merged across the boundary; fall back to the standalone first token
            clean = False
            ids[lab] = tok(lab, add_special_tokens=False)["input_ids"][0]
    return ids, clean


@torch.no_grad()
def constrained_eval(model, tok, spec: dict, batch_size: int = 4) -> dict:
    """Accuracy of full-sequence label-constrained decoding on the test split, batched.

    Same decision rule as cash_scaling.constrained_label (argmax of summed log P(label|prompt)
    over the domain's label set), but all (prompt, label) rows of a domain are scored together.
    Only the last few positions of the logits are needed, so they are sliced before the softmax.
    """
    labels = spec["labels"]
    rows, meta = [], []
    for j, (p, gold) in enumerate(spec["test"]):
        pre = tok(chat(p), add_special_tokens=False)["input_ids"]
        for lab in labels:
            # Standalone tokenization, exactly the candidate rows cash_scaling's seq_logprobs
            # builds.  chat(p, lab) would also append <|im_end|>, whose log-probability is not
            # part of the reference score -- including it changed ~40% of the decisions.
            # (tokdiag check: for all 21 labels of all 10 domains the standalone token ids equal
            # the in-context ones, so this is the same string, just without the EOS.)
            lab_ids = tok(lab, add_special_tokens=False)["input_ids"]
            rows.append(pre + lab_ids)
            meta.append((j, lab, len(lab_ids)))
    scores = np.zeros((len(spec["test"]), len(labels)))
    lab_ix = {l: i for i, l in enumerate(labels)}
    for i in range(0, len(rows), batch_size):
        chunk, mc = rows[i : i + batch_size], meta[i : i + batch_size]
        L = max(len(r) for r in chunk)
        span = max(m[2] for m in mc)
        ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, r in enumerate(chunk):  # left padding, so the label sits at the end
            ids[k, L - len(r):] = torch.tensor(r)
            att[k, L - len(r):] = 1
        # Only the final span+1 positions are scored, so the lm_head is restricted to them.
        logits = model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE),
                       logits_to_keep=span + 1).logits
        tail = logits[:, :-1, :].float()                       # predicts the last `span` tokens
        tgt = ids[:, L - span :].to(DEVICE)
        lp = tail.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - tail.logsumexp(-1)
        for k, (j, lab, n_lab) in enumerate(mc):
            scores[j, lab_ix[lab]] = float(lp[k, span - n_lab :].sum())
        del logits, tail, lp
        empty_cache()
    pred = scores.argmax(1)
    gold = np.array([lab_ix[g] for _, g in spec["test"]])
    return {"acc": float((pred == gold).mean()), "correct": (pred == gold).astype(int).tolist()}


def control_task_labels(spec: dict, k: int) -> dict[str, int]:
    """A fixed random label per *entity* (Hewitt & Liang control task), stable across runs.

    Keyed on the entity rather than the prompt: a prompt-keyed control would be unlearnable by
    construction (the splits share no prompt), whereas an entity-keyed one is learnable exactly
    to the extent that the probe can memorize entities it saw in training.
    """
    out = {}
    for prompt, ent in spec["entity_of"].items():
        h = hashlib.sha256(f"{spec['name']}|{ent}".encode()).digest()
        out[prompt] = int.from_bytes(h[:4], "big") % k
    return out


# --------------------------------------------------------------------------- probe

def _fit_eval(Xtr_raw: np.ndarray, y_tr: np.ndarray, Xte_raw: np.ndarray, k: int,
              lam: float) -> np.ndarray:
    """L2 multinomial logistic regression, fit on train, predicted classes for test.

    Features are standardized with the training statistics.  Because the L2 penalty forces the
    optimum to lie in the row space of the (standardized) training matrix, the problem is solved
    exactly in an orthonormal basis of that row space -- 24 dimensions instead of 896, with
    identical predictions, since x.W = (x.Q)(Q'.W) for W in span(Q).
    """
    mu, sd = Xtr_raw.mean(0, keepdims=True), Xtr_raw.std(0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xtr = torch.tensor((Xtr_raw - mu) / sd, dtype=torch.float64)
    Xte = torch.tensor((Xte_raw - mu) / sd, dtype=torch.float64)
    Q, _ = torch.linalg.qr(Xtr.T)                      # (d, r), r = rank <= n_train
    Ztr, Zte = Xtr @ Q, Xte @ Q
    W = torch.zeros(Ztr.shape[1], k, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(y_tr, dtype=torch.long)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Ztr @ W + b, y) + lam * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Zte @ W + b).argmax(1).numpy()


def _folds(y: np.ndarray, n_folds: int) -> list[np.ndarray]:
    """Deal the indices of each class round-robin into folds (deterministic, class-balanced)."""
    assign = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        assign[idx] = np.arange(len(idx)) % n_folds
    return [np.where(assign == f)[0] for f in range(n_folds) if (assign == f).any()]


def probe(states_tr: dict[int, np.ndarray], y_tr: np.ndarray,
          states_te: dict[int, np.ndarray], y_te: np.ndarray, k: int) -> dict:
    """Pick (layer, lambda) by k-fold CV on the train split only, then evaluate once on test."""
    n_folds = min(N_FOLDS, int(np.bincount(y_tr, minlength=k).min()))
    folds = _folds(y_tr, max(2, n_folds))
    grid, best = {}, None
    for layer in sorted(states_tr):
        for lam in LAMBDAS:
            hits = tot = 0
            for f in folds:
                mask = np.ones(len(y_tr), bool)
                mask[f] = False
                if len(np.unique(y_tr[mask])) < k:
                    continue
                pred = _fit_eval(states_tr[layer][mask], y_tr[mask], states_tr[layer][f], k, lam)
                hits += int((pred == y_tr[f]).sum())
                tot += len(f)
            cv = hits / tot if tot else 0.0
            grid[f"L{layer}:lam{lam:g}"] = cv
            key = (cv, lam, -layer)  # tie-break: stronger regularization, then shallower layer
            if best is None or key > best[0]:
                best = (key, layer, lam, cv)
    _, layer, lam, cv = best
    pred = _fit_eval(states_tr[layer], y_tr, states_te[layer], k, lam)
    return {"test_acc": float((pred == y_te).mean()), "layer": layer, "lam": lam, "cv_acc": cv,
            "correct": (pred == y_te).astype(int).tolist(), "cv_grid": grid}


# --------------------------------------------------------------------------- per-model measurement

def measure(model, tok, spec: dict, layers: list[int], splits=("unlab", "train"),
            batch_size: int = 16) -> dict:
    """Probe accuracy + output-side statistics + free-generation error split for one domain."""
    labels = spec["labels"]
    lab_ix = {l: i for i, l in enumerate(labels)}
    te_prompts = [chat(p) for p, _ in spec["test"]]
    y_te = np.array([lab_ix[g] for _, g in spec["test"]])
    st_te, P = last_token_states(model, tok, te_prompts, layers, batch_size, want_probs=True)
    res: dict = {}

    ctrl = control_task_labels(spec, len(labels))
    y_te_ctrl = np.array([ctrl[p] for p, _ in spec["test"]])
    for split in splits:
        rows = spec[split]
        st_tr = last_token_states(model, tok, [chat(p) for p, _ in rows], layers, batch_size)
        y_tr = np.array([lab_ix[g] for _, g in rows])
        tag = "probe" if split == "unlab" else "probe_trainsplit"
        res[tag] = probe(st_tr, y_tr, st_te, y_te, len(labels))
        if split == "unlab":  # control task: same states, same pipeline, random per-entity labels
            y_tr_ctrl = np.array([ctrl[p] for p, _ in rows])
            res["probe_control"] = probe(st_tr, y_tr_ctrl, st_te, y_te_ctrl, len(labels))
            res["probe_control"]["chance"] = float(
                max(np.bincount(y_te_ctrl, minlength=len(labels))) / len(y_te_ctrl))
            res["probe_selectivity"] = res["probe"]["test_acc"] - res["probe_control"]["test_acc"]

    first_ids, clean = label_first_tokens(tok, spec["test"][0][0], labels)
    valid_ids = sorted(set(first_ids.values()))
    gold_ids = np.array([first_ids[g] for _, g in spec["test"]])
    gold_p = P[np.arange(len(gold_ids)), gold_ids]
    ranks = (P > gold_p[:, None]).sum(1) + 1
    res["output"] = {"labels_distinct_first_token": bool(clean and len(valid_ids) == len(labels)),
                     "gold_first_tok_prob": float(gold_p.mean()),
                     "gold_first_tok_rank_median": float(np.median(ranks)),
                     "gold_first_tok_rank_mean": float(ranks.mean()),
                     "gold_first_tok_top1_rate": float((ranks == 1).mean()),
                     "valid_label_mass": float(P[:, valid_ids].sum(1).mean()),
                     "top1_tokens": sorted({tok.decode([int(i)]) for i in P.argmax(1)})[:6],
                     "first_tok_constrained_acc": float(
                         (np.array(valid_ids)[P[:, valid_ids].argmax(1)] == gold_ids).mean())}
    res["constrained"] = constrained_eval(model, tok, spec)

    outs = batch_generate(model, tok, te_prompts, max_new_tokens=12)
    got = [first_label(o, labels) for o in outs]
    n = len(got)
    correct = [g == gold for g, (_, gold) in zip(got, spec["test"])]
    invalid = [g is None for g in got]
    n_err = n - sum(correct)
    res["free"] = {"acc": sum(correct) / n,
                   "format_invalid_rate": sum(invalid) / n,
                   "valid_wrong_rate": sum(1 for c, i in zip(correct, invalid) if not c and not i) / n,
                   "err_format_invalid_frac": (sum(invalid) / n_err) if n_err else 0.0,
                   "n_errors": n_err,
                   # per item: 0 correct, 1 valid but wrong label, 2 format invalid
                   "item_class": [0 if c else (2 if i else 1) for c, i in zip(correct, invalid)],
                   "gold_index": [lab_ix[g] for _, g in spec["test"]],
                   "sample_outputs": [o.strip()[:40] for o in outs[:3]]}
    return res


def pseudo_labels(model, tok, specs: list[dict]) -> list[tuple[str, str]]:
    return [(p, constrained_label(model, tok, p, s["labels"])) for s in specs for p, _ in s["unlab"]]


# --------------------------------------------------------------------------- driver

def run_seed(seed: int, tok) -> dict:
    specs = domain_specs(seed)
    if SMOKE:
        specs = specs[:2]
        for s in specs:
            s["test"], s["unlab"], s["train"] = s["test"][:8], s["unlab"][:8], s["train"][:8]
    names = [s["name"] for s in specs]
    wd = WORK / f"seed{seed}"
    experts = []
    for s in specs:
        out = SCALE_WORK / f"seed{seed}" / f"expert_{s['name']}"
        if not (out / "adapter_model.safetensors").exists():
            print(f"  seed{seed} training expert {s['name']} (not cached)", flush=True)
            train_lora(s["train"], out, seed=seed, epochs=4, r=16)
        experts.append(out)

    res: dict = {"domains": names, "base": {}, "expert": {}, "by_N": {}}
    m = load_model()
    layers = probe_layers(m)
    res["layers"] = layers
    for s in specs:
        res["base"][s["name"]] = measure(m, tok, s, layers)
        print(f"  seed{seed} base {s['name']:<10} probe={res['base'][s['name']]['probe']['test_acc']:.3f} "
              f"free={res['base'][s['name']]['free']['acc']:.3f}", flush=True)
    del m
    for e, s in zip(experts, specs):
        m = load_model(e)
        res["expert"][s["name"]] = measure(m, tok, s, layers)
        print(f"  seed{seed} expert {s['name']:<10} probe={res['expert'][s['name']]['probe']['test_acc']:.3f} "
              f"free={res['expert'][s['name']]['free']['acc']:.3f}", flush=True)
        del m

    for method in METHODS:
        for n in NS:
            t0 = time.time()
            sub = specs[:n]
            merged = wd / f"merged_{method}_{n}"
            merge_peft_adapters(experts[:n], merged, method=method, target_rank=32,
                                energy_threshold=0.70, trim_density=0.85, scaling=1.0)
            m = load_model(merged)
            cell = {"merged": {s["name"]: measure(m, tok, s, layers) for s in sub}}
            pseudo = pseudo_labels(m, tok, sub)
            del m
            healed = wd / f"cash_{method}_{n}"
            train_lora(pseudo, healed, seed=seed, epochs=2, lr=1e-4, init_adapter=merged)
            m = load_model(healed)
            cell["cash"] = {s["name"]: measure(m, tok, s, layers, splits=("unlab",)) for s in sub}
            del m
            shutil.rmtree(healed, ignore_errors=True)
            shutil.rmtree(merged, ignore_errors=True)
            avg = lambda tag, *path: float(np.mean([_dig(cell[tag][s["name"]], path) for s in sub]))  # noqa: E731
            cell["summary"] = {
                "merged_probe": avg("merged", "probe", "test_acc"),
                "cash_probe": avg("cash", "probe", "test_acc"),
                "merged_probe_trainsplit": avg("merged", "probe_trainsplit", "test_acc"),
                "merged_probe_control": avg("merged", "probe_control", "test_acc"),
                "cash_probe_control": avg("cash", "probe_control", "test_acc"),
                "merged_constrained": avg("merged", "constrained", "acc"),
                "cash_constrained": avg("cash", "constrained", "acc"),
                "merged_free": avg("merged", "free", "acc"),
                "cash_free": avg("cash", "free", "acc"),
                "merged_err_format_frac": avg("merged", "free", "err_format_invalid_frac"),
                "merged_valid_label_mass": avg("merged", "output", "valid_label_mass"),
                "merged_gold_top1_rate": avg("merged", "output", "gold_first_tok_top1_rate"),
                "expert_probe": float(np.mean([res["expert"][s["name"]]["probe"]["test_acc"] for s in sub])),
                "base_probe": float(np.mean([res["base"][s["name"]]["probe"]["test_acc"] for s in sub])),
                "base_probe_control": float(np.mean([res["base"][s["name"]]["probe_control"]["test_acc"] for s in sub])),
                "expert_probe_control": float(np.mean([res["expert"][s["name"]]["probe_control"]["test_acc"] for s in sub])),
                "base_constrained": float(np.mean([res["base"][s["name"]]["constrained"]["acc"] for s in sub])),
                "expert_constrained": float(np.mean([res["expert"][s["name"]]["constrained"]["acc"] for s in sub])),
                "minutes": (time.time() - t0) / 60,
            }
            res["by_N"][f"{method}:{n}"] = cell
            sm = cell["summary"]
            print(f"  seed{seed} {method:<14} N={n:<2} probe[base={sm['base_probe']:.3f} "
                  f"merged={sm['merged_probe']:.3f} cash={sm['cash_probe']:.3f} expert={sm['expert_probe']:.3f}] "
                  f"free[merged={sm['merged_free']:.3f} cash={sm['cash_free']:.3f}] "
                  f"fmt_err={sm['merged_err_format_frac']:.3f} mass={sm['merged_valid_label_mass']:.3f} "
                  f"({sm['minutes']:.1f}m)", flush=True)
    return res


def _dig(d: dict, path):
    for k in path:
        d = d[k]
    return d


def _pooled(runs: dict, top: int, method: str, left, right) -> dict:
    """Pool per-item correctness over seeds and domains and run an exact McNemar test.

    `left`/`right` take (seed_result, cell, domain_name) and return a list of 0/1 per test item.
    """
    a, b = [], []
    for sd in SEEDS:
        cell = runs[sd]["by_N"].get(f"{method}:{top}")
        if not cell:
            continue
        for name in runs[sd]["domains"][:top]:
            a += [bool(x) for x in left(runs[sd], cell, name)]
            b += [bool(x) for x in right(runs[sd], cell, name)]
    r = mcnemar_exact(a, b)
    return {"n_items": len(a), "acc_a": sum(a) / len(a), "acc_b": sum(b) / len(b),
            "p": r["p"], "b_only": r["b_wins"], "a_only": r["a_wins"]}


def hypotheses(runs: dict) -> dict:
    top = max(NS)
    cells = {m: [runs[s]["by_N"][f"{m}:{top}"]["summary"] for s in SEEDS
                 if f"{m}:{top}" in runs[s]["by_N"]] for m in METHODS}
    flat = [c for m in METHODS for c in cells[m]]
    mean = lambda f: float(np.mean([c[f] for c in flat]))  # noqa: E731

    probe_mc = {m: _pooled(runs, top, m,
                           lambda r, c, n: r["base"][n]["probe"]["correct"],
                           lambda r, c, n: c["merged"][n]["probe"]["correct"]) for m in METHODS}
    cons_mc = {m: _pooled(runs, top, m,
                          lambda r, c, n: r["base"][n]["constrained"]["correct"],
                          lambda r, c, n: c["merged"][n]["constrained"]["correct"]) for m in METHODS}

    # registered secondary cut: cells whose base probe leaves headroom
    cuts = []
    for m in METHODS:
        for sd in SEEDS:
            cell = runs[sd]["by_N"].get(f"{m}:{top}")
            if not cell:
                continue
            for name in runs[sd]["domains"][:top]:
                bp = runs[sd]["base"][name]["probe"]["test_acc"]
                cuts.append({"method": m, "seed": sd, "domain": name, "base_probe": bp,
                             "merged_probe": cell["merged"][name]["probe"]["test_acc"],
                             "expert_probe": runs[sd]["expert"][name]["probe"]["test_acc"],
                             "base_control": runs[sd]["base"][name]["probe_control"]["test_acc"],
                             "merged_control": cell["merged"][name]["probe_control"]["test_acc"],
                             "chance": runs[sd]["base"][name]["probe_control"]["chance"],
                             "saturated": bp > 0.90})
    ns = [c for c in cuts if not c["saturated"]]
    frac_ns = len(ns) / len(cuts) if cuts else 0.0
    sel = {f"{k}_selectivity": float(np.mean([c[f"{k}_probe"] - c[f"{k}_control"] for c in cuts]))
           for k in ("base", "merged")} if cuts else {}
    sel["mean_control_acc"] = float(np.mean([c["merged_control"] for c in cuts])) if cuts else 0.0
    sel["mean_control_chance"] = float(np.mean([c["chance"] for c in cuts])) if cuts else 0.0
    sel["note"] = ("control task is entity-keyed and 8/10 domains share no entity between the "
                   "unlabeled and test splits, so a control accuracy near chance is expected and "
                   "only rules out leakage/memorization; it does not settle probe saturation")
    secondary = {"non_saturated_frac": frac_ns, "n_cells": len(cuts), "n_non_saturated": len(ns),
                 "testable(>=20pct)": frac_ns >= 0.20, "selectivity": sel}
    if ns:
        secondary.update({
            "base_probe": float(np.mean([c["base_probe"] for c in ns])),
            "merged_probe": float(np.mean([c["merged_probe"] for c in ns])),
            "expert_probe": float(np.mean([c["expert_probe"] for c in ns])),
            "HM.1_like_merged>=expert-10pp": float(np.mean([c["merged_probe"] for c in ns]))
                >= float(np.mean([c["expert_probe"] for c in ns])) - 0.10,
            "HM.4_like_merged>base": float(np.mean([c["merged_probe"] for c in ns]))
                > float(np.mean([c["base_probe"] for c in ns])),
        })

    return {
        f"HM.1_merged_probe>=expert_probe-10pp@N{top}": mean("merged_probe") >= mean("expert_probe") - 0.10,
        f"HM.2_probe-free_gap>=20pp@N{top}": mean("merged_probe") - mean("merged_free") >= 0.20,
        f"HM.3_format_invalid_frac_of_errors>=60pct@N{top}": mean("merged_err_format_frac") >= 0.60,
        f"HM.4_merged_probe>base_probe_p<0.05@N{top}":
            all(probe_mc[m]["acc_b"] > probe_mc[m]["acc_a"] and probe_mc[m]["p"] < 0.05 for m in METHODS),
        f"HM.5_cash_fixes_interface_not_representation@N{top}":
            (mean("cash_probe") - mean("merged_probe") <= 0.10)
            and (mean("cash_free") - mean("merged_free") >= 0.20),
        f"HM.6_merged_constrained>base_constrained_p<0.05@N{top}":
            all(cons_mc[m]["acc_b"] > cons_mc[m]["acc_a"] and cons_mc[m]["p"] < 0.05 for m in METHODS),
        f"HM.6_per_method@N{top}":
            {m: bool(cons_mc[m]["acc_b"] > cons_mc[m]["acc_a"] and cons_mc[m]["p"] < 0.05) for m in METHODS},
        "_values": {f: mean(f) for f in ("base_probe", "merged_probe", "cash_probe", "expert_probe",
                                         "base_probe_control", "merged_probe_control",
                                         "cash_probe_control", "expert_probe_control",
                                         "merged_probe_trainsplit", "merged_free", "cash_free",
                                         "base_constrained", "merged_constrained", "cash_constrained",
                                         "expert_constrained", "merged_err_format_frac",
                                         "merged_valid_label_mass", "merged_gold_top1_rate")},
        "_mcnemar_base_vs_merged_probe": probe_mc,
        "_mcnemar_base_vs_merged_constrained": cons_mc,
        "_secondary_non_saturated_cells": secondary,
        "_per_method_summary": {m: {k: float(np.mean([c[k] for c in cells[m]]))
                                    for k in cells[m][0]} for m in METHODS if cells[m]},
    }


def main() -> None:
    tok = load_tokenizer()
    runs = {}
    for s in SEEDS:
        runs[s] = run_seed(s, tok)
        save_json({"seeds_done": list(runs), "per_seed": {str(k): v for k, v in runs.items()}},
                  "cash_mech_partial.json")
    h = hypotheses(runs)
    print(json.dumps({k: v for k, v in h.items() if not k.startswith("_")}, indent=1))
    print(json.dumps(h["_values"], indent=1))
    for k in ("_mcnemar_base_vs_merged_probe", "_mcnemar_base_vs_merged_constrained",
              "_secondary_non_saturated_cells", "_per_method_summary"):
        print(k, json.dumps(h[k], indent=1))
    report = {"seeds": SEEDS, "Ns": NS, "methods": METHODS, "hypotheses": h,
              "per_seed": {str(k): v for k, v in runs.items()}}
    print("saved", save_json(report, os.environ.get("MECH_RESULT", "cash_mech.json")))


if __name__ == "__main__":
    main()
