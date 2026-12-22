"""CASH-LONG: several LoRA experts read one LONG shared document -- the merged-adapter cache against the
training-free alternatives that the related work proposes, at document lengths where caching matters.

Why (written 2026-12-15, before any run of this script).  Every real-data result so far uses short prompts
(mean 51 tokens; documents of 27--226 characters), where re-encoding is cheap and per-call overhead
dominates wall-clock time; and the closest competitors (PReCache, LRAgent, ForkKV: a base-model cache
plus a small per-adapter K/V cache; shared-prefix reuse of a base cache) were compared with ours only on
the synthetic benchmark.  Their setting -- several adapters answering over the same long context -- is
the one in which a shared cache is worth having.  This script measures that setting on real data.

Data: data/genqa.json (read-only).  Long-document versions of the three extractive-QA tasks (squad en,
korquad ko, klue_mrc ko).  For an item, the document is its own (gold) passage plus distractor passages of
the SAME task, appended in a random order until the document reaches L tokens; the gold passage is put at
a uniformly random position.  Distractors never equal the gold passage and never contain a gold answer
string.  Test documents draw distractors only from test passages, training / unlabeled documents only
from training + unlabeled passages (no test text is ever trained on).  L in {0 (gold passage only), 1024,
2048} tokens for test; training and unlabeled documents draw L from {0, 512, 1024, 2048} (data seed
20261215, fixed; independent of training seeds).
Prompt layout (one user turn): "<doc label>\\n<document>\\n\\n" is the shared PREFIX;
"<instruction>\\n<question label>: <question>" + end of turn + assistant header is the expert's SUFFIX;
prefix and suffix are tokenised separately and concatenated (training and test alike).
Experts (6, as in genqa_latebind): the 3 QA experts are trained on this long layout (own trainer, same
recipe: r=16 on q/k/v/o, 3 epochs, lr 3e-4, batch 8, answer-token loss; sequences up to 2,600 tokens;
gradient checkpointing, which changes memory only);
the 3 entity-listing experts (conll_org, wikiann_per, klue_loc) are trained in their original short format
with common.train_lora_lean and take part only in the merges (they make merging as hard as with six
tasks).  A JOINT LoRA is trained on the pooled training data of all six (same recipe and layouts).
Merges: avg = exact average of the 6 updates; rm = RegMean (cash_regmean_cache.cache_matching_merge, copied
with the Gram batch lowered from 16 to 2 for memory; same alpha 0.9) with Grams from each expert reading its own unlabeled prompts (long layout for QA).

Arms (every answer is generated greedily, 32 new tokens; scored with genqa_latebind.score, STRICT primary):
  own        the task's expert reads prefix + suffix                       (no sharing; upper reference)
  late:rm    prefix encoded with RegMean, expert reads the suffix          (ours)
  late:base  prefix encoded by the base model, expert reads the suffix     (shared-prefix reuse, Rajput 2026 / Zuo 2026)
  kv:base    base-model prefix cache + the expert's own k/v update on the base hidden states, not propagated
             (cash_precache.patch_cache, unchanged: the PReCache / LRAgent mechanism, our re-implementation)
  late:avg   prefix encoded with the plain average                         (descriptive)
  every:rm   the RegMean model reads everything and answers                (merging alone)
  joint      the jointly trained LoRA reads everything and answers         (co-training alone)
  every:base the base model reads everything                               (informativeness guard)
  alora      an Activated-LoRA-style expert (same recipe, but trained with its update applied only from the suffix
             on, i.e. RETRAINED to read a base cache) reads the suffix over a base-model prefix cache
             (Greenewald et al. 2025; our re-implementation, not IBM's code)
All arms use the same token layout (prefix left-padded, suffix left-padded, concatenated); a late or kv
arm differs from `own` only in which adapter writes the prefix's cache.

PRE-REGISTERED (pooled over 3 tasks x training seeds {0, 1} x the first 100 test items = 600 paired items
per length; exact McNemar, two-sided; CI = cluster bootstrap over the 6 (seed, task) cells, 10,000 draws):
  Guard: the experiment is informative only if STRICT(own) - STRICT(every:base) >= 10pp at L = 2048.
  HL.1  Against the closest training-free competitor: at L = 2048, STRICT(late:rm) > STRICT(kv:base), p < .05.
                                                                         Prediction: holds (synthetic: 70.1 vs 62.4).
  HL.2  Against base-cache reuse: at L = 2048, STRICT(late:rm) > STRICT(late:base), p < .05.   Prediction: holds.
  HL.3  Near-lossless at length: at L = 2048, STRICT(late:rm) >= STRICT(own) - 3pp.             Prediction: uncertain.
  HL.4  The loss does not grow with length: [own - late:rm](2048) - [own - late:rm](0) <= 3pp.   Prediction: uncertain.
  Honesty lines (registered, reported with the hypotheses):
  HJ    Co-training is as good: STRICT(joint) >= STRICT(late:rm) - 1pp at L = 2048 -> where the experts can be
        co-trained, a single joint LoRA is the simpler choice and the paper must say so.
  HA    Retraining for a base cache is as good: STRICT(alora) >= STRICT(late:rm) - 1pp at L = 2048 -> where experts
        can be retrained, aLoRA needs no merge and the paper must say so; the merged cache is then only for experts
        that already exist and cannot be retrained.
  HM    Merging alone is enough: STRICT(every:rm) >= STRICT(own) - 3pp at L = 2048 -> the cache adds nothing.
  Reading fixed in advance: HL.1 fails with kv:base ahead -> on accuracy our method is dominated by a
  PReCache-style correction; its remaining argument is zero per-expert storage, said plainly.  HL.2 fails ->
  at long lengths a base cache is enough and the merged encoder has no role.  Reported, not hypotheses:
  LENIENT, F1, per task, per length, L = 1024.
Implementation checks (asserted on the first batch, max |logit| gap, fp32): the one-pass mask path equals the
two-pass cache hand-off with the same layout; patching an expert's own cache with its own update is exact.
Cost (CASH_LONG_LAT=1, separate timing run, nothing else on the GPU): N = 6 experts each answer their own
question over ONE shared document (batch 1, L in {512, 1024, 2048, 4096}, 24 documents each, 2 warm-ups):
time to the first answer token of all six (a) separately, (b) with one merged prefix (folded = base cost)
and six suffix reads, (c) kv:base (one base prefill, six cache copies + k/v updates, six suffix reads);
KV memory of each.  Expectation (not a hypothesis): (b)/(a) approaches 1/6 as L grows.

Env: LONG_SEEDS (default 0,1), LONG_N_TEST (default 100), SMOKE=1 (1 seed, 16 train items, 1 epoch,
6 test items, L in {0, 1024}), CASH_LONG_LAT=1 (timing only).
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, combine, load_lowrank  # noqa: E402
from cash_precache import Capture, patch_cache  # noqa: E402
from cash_regmean_cache import ALPHA  # noqa: E402
from common import (DEVICE, DTYPE, MODEL_PATH, chat, compare, load_model, load_tokenizer, release_memory,  # noqa: E402
                    save_json, set_seed, train_lora_lean)
from genqa_latebind import score  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
LAT = os.environ.get("CASH_LONG_LAT") == "1"
DATA = HERE / "data" / "genqa.json"
WORK = HERE / "work" / ("cash_long_smoke" if SMOKE else "cash_long")
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("LONG_SEEDS", "0,1").split(",")]
N_TEST = 6 if SMOKE else int(os.environ.get("LONG_N_TEST", "100"))
L_TEST = [0, 1024] if SMOKE else [0, 1024, 2048]
L_TRAIN = [0, 512, 1024, 2048]
QA = ["squad", "korquad", "klue_mrc"]
LBL = {"squad": ("Documents:", "Question"), "korquad": ("문서:", "질문"), "klue_mrc": ("문서:", "질문")}
MAX_NEW, MAX_LEN, DATA_SEED = 32, 2600, 20261215
RESULT = "cash_long_smoke.json" if SMOKE else os.environ.get("LONG_RESULT", "cash_long.json")


# ----------------------------------------------------------------------------- data
def split_x(x: str) -> tuple[str, str]:
    m = re.match(r"^(?:Passage|지문): (.*)\n(?:Question|질문): (.*)$", x, re.S)
    return m.group(1), m.group(2)


def build_doc(tok, gold_p: str, gold: list[str], pool: list[str], L: int, rng: random.Random) -> str:
    if L == 0:
        return gold_p
    cand = [p for p in pool if p != gold_p and not any(g in p for g in gold)]
    rng.shuffle(cand)
    parts, n = [], len(tok(gold_p, add_special_tokens=False)["input_ids"])
    for p in cand:
        if n >= L:
            break
        parts.append(p)
        n += len(tok(p, add_special_tokens=False)["input_ids"]) + 1
    parts.insert(rng.randint(0, len(parts)), gold_p)
    return "\n\n".join(parts)


def qa_item(tok, d: dict, r: dict, pool: list[str], L: int, rng: random.Random) -> dict:
    p, q = split_x(r["x"])
    dl, ql = LBL[d["name"]]
    doc = build_doc(tok, p, r["content"], pool, L, rng)
    pre = tok(f"<|im_start|>user\n{dl}\n{doc}\n\n", add_special_tokens=False)["input_ids"]
    suf = tok(f"{d['instruction']}\n{ql}: {q}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    return {"pre": pre, "suf": suf, "y": r["y"], "content": r["content"], "L": L,
            "user": f"{dl}\n{doc}\n\n{d['instruction']}\n{ql}: {q}"}


def build_data(tok, tasks: list[dict]) -> dict:
    rng = random.Random(DATA_SEED)
    out = {}
    for d in tasks:
        if d["name"] not in QA:
            continue
        trpool = sorted({split_x(r["x"])[0] for r in d["train"] + d["unlab"]})
        tepool = sorted({split_x(r["x"])[0] for r in d["test"]})
        train = [qa_item(tok, d, r, trpool, rng.choice(L_TRAIN), rng) for r in d["train"]]
        unlab = [qa_item(tok, d, r, trpool, rng.choice(L_TRAIN), rng) for r in d["unlab"]]
        test = {L: [qa_item(tok, d, r, tepool, L, rng) for r in d["test"][:N_TEST]] for L in L_TEST}
        out[d["name"]] = {"train": train, "unlab": unlab, "test": test}
    return out


# ----------------------------------------------------------------------------- training
def train_rows(rows: list[tuple[list[int], list[int]]], out_dir: Path, seed: int, epochs: int, lr=3e-4, r=16,
               batch_size=8, micro_batch=1) -> None:
    """common.train_lora_lean on pre-tokenised rows, without its 256-token cap (same objective/optimiser)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    set_seed(seed)
    release_memory()
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=DTYPE)
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")).to(DEVICE)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    decoder, head = model.get_base_model().get_decoder(), model.get_output_embeddings()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            n_tok = sum(sum(1 for t in rows[j][1][1:] if t != -100) for j in idx)
            opt.zero_grad()
            for s0 in range(0, len(idx), micro_batch):
                mb = idx[s0:s0 + micro_batch]
                Lm = max(len(rows[j][0]) for j in mb)
                ids = torch.full((len(mb), Lm), tok.pad_token_id, dtype=torch.long)
                lab = torch.full((len(mb), Lm), -100, dtype=torch.long)
                att = torch.zeros((len(mb), Lm), dtype=torch.long)
                for k, j in enumerate(mb):
                    x, y = rows[j]
                    ids[k, :len(x)] = torch.tensor(x); lab[k, :len(y)] = torch.tensor(y); att[k, :len(x)] = 1
                h = decoder(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).last_hidden_state
                target = lab[:, 1:].to(DEVICE)
                keep = target != -100
                logits = head(h[:, :-1][keep]).float()
                loss = torch.nn.functional.cross_entropy(logits, target[keep], reduction="sum") / max(n_tok, 1)
                loss.backward()
                del h, logits, loss
            opt.step()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    del model, opt
    release_memory()


def train_alora(items: list[dict], tok, out: Path, seed: int, epochs: int, lr=3e-4, r=16, batch_size=8) -> None:
    """Activated-LoRA-style expert (Greenewald et al. 2025, our re-implementation): the same recipe as train_rows, but the
    LoRA update is applied only from the first suffix token on, so the expert learns to read a BASE-model prefix cache.
    Init as in peft (A ~ kaiming-uniform(a=sqrt 5), B = 0, scale alpha/r = 2).  Saved as {name: (A, B*scale)}."""
    import math
    from transformers import AutoModelForCausalLM
    set_seed(seed)
    release_memory()
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=DTYPE).to(DEVICE)
    for prm in model.parameters():
        prm.requires_grad_(False)
    params, state, hooks = {}, {"mask": None}, []
    for name, mod in model.named_modules():
        if name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(mod, torch.nn.Linear):
            a = torch.empty(r, mod.in_features, device=DEVICE)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            params[name] = (torch.nn.Parameter(a), torch.nn.Parameter(torch.zeros(mod.out_features, r, device=DEVICE)))

            def fn(_m, inp, outp, name=name):
                A, Bm = params[name]
                return outp + ((inp[0] @ A.T) @ Bm.T) * 2.0 * state["mask"].unsqueeze(-1)
            hooks.append(mod.register_forward_hook(fn))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    decoder, head = model.get_decoder(), model.get_output_embeddings()
    opt = torch.optim.AdamW([x for ab in params.values() for x in ab], lr=lr)
    rows = [(qa_row(tok, it), len(it["pre"])) for it in items]
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            n_tok = sum(sum(1 for t in rows[j][0][1][1:] if t != -100) for j in idx)
            opt.zero_grad()
            for j in idx:
                (x, y), npre = rows[j]
                ids = torch.tensor([x], device=DEVICE)
                state["mask"] = (torch.arange(len(x), device=DEVICE) >= npre)[None, :].to(DTYPE)
                h = decoder(input_ids=ids).last_hidden_state
                target = torch.tensor([y[1:]], device=DEVICE)
                keep = target != -100
                loss = torch.nn.functional.cross_entropy(head(h[:, :-1][keep]).float(), target[keep], reduction="sum") / max(n_tok, 1)
                loss.backward()
                del h, loss
            opt.step()
    for hk in hooks:
        hk.remove()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({n: (a.detach().float().cpu(), (b.detach().float() * 2.0).cpu()) for n, (a, b) in params.items()}, out / "alora.pt")
    del model, opt, params
    release_memory()


def qa_row(tok, it: dict) -> tuple[list[int], list[int]]:
    ans = tok(f"{it['y']}<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (it["pre"] + it["suf"] + ans)[:MAX_LEN]
    lab = ([-100] * (len(it["pre"]) + len(it["suf"])) + ans)[:MAX_LEN]
    return ids, lab


def short_row(tok, d: dict, r: dict) -> tuple[list[int], list[int]]:
    p = tok(chat(f"{d['instruction']}\n{r['x']}"), add_special_tokens=False)["input_ids"]
    full = tok(chat(f"{d['instruction']}\n{r['x']}", r["y"]), add_special_tokens=False)["input_ids"][:256]
    return full, ([-100] * len(p) + full[len(p):])[:len(full)]


def adapters(seed: int, tok, tasks: list[dict], data: dict) -> tuple[list[Path], Path]:
    root = WORK / f"seed{seed}"
    epochs = 1 if SMOKE else 3
    dirs = []
    for d in tasks:
        p = root / f"expert_{d['name']}"
        if not (p / "adapter_model.safetensors").exists():
            t0 = time.time()
            if d["name"] in QA:
                items = data[d["name"]]["train"][:16] if SMOKE else data[d["name"]]["train"]
                train_rows([qa_row(tok, it) for it in items], p, seed, epochs)
            else:
                items = d["train"][:16] if SMOKE else d["train"]
                train_lora_lean([(f"{d['instruction']}\n{r['x']}", r["y"]) for r in items], p, seed=seed, epochs=epochs,
                                lr=3e-4, r=16, micro_batch=2)
            print(f"  seed{seed} trained {d['name']} [{time.time() - t0:.0f}s]", flush=True)
        dirs.append(p)
    for d in tasks:
        if d["name"] in QA:
            ap = root / f"alora_{d['name']}"
            if not (ap / "alora.pt").exists():
                t0 = time.time()
                items = data[d["name"]]["train"][:16] if SMOKE else data[d["name"]]["train"]
                train_alora(items, tok, ap, seed, epochs)
                print(f"  seed{seed} trained alora {d['name']} [{time.time() - t0:.0f}s]", flush=True)
    jp = root / "joint"
    if not (jp / "adapter_model.safetensors").exists():
        t0 = time.time()
        rows = []
        for d in tasks:
            if d["name"] in QA:
                items = data[d["name"]]["train"][:16] if SMOKE else data[d["name"]]["train"]
                rows += [qa_row(tok, it) for it in items]
            else:
                rows += [short_row(tok, d, r) for r in (d["train"][:16] if SMOKE else d["train"])]
        train_rows(rows, jp, seed, epochs)
        print(f"  seed{seed} trained joint [{time.time() - t0:.0f}s]", flush=True)
    return dirs, jp


@torch.no_grad()
def regmean(model, tok, sw: Switch, E: list[dict], specs: list[dict], bs: int = 2) -> tuple[dict, dict]:
    """cash_regmean_cache.cache_matching_merge line for line, except the unlabeled prompts are read in batches
    of `bs` instead of 16 (long documents would not fit in memory).  Padding is masked out of the Grams, so the
    sums are the same up to float summation order."""
    mods = dict(model.named_modules())
    names = list(E[0])
    state = {"mask": None, "G": None}

    def capture(name):
        def fn(_mod, inp, _out):
            x = inp[0][state["mask"]].float()
            state["G"][name] += (x.T @ x).cpu()
        return fn

    handles = [mods[n].register_forward_hook(capture(n)) for n in names]
    S_G = {n: torch.zeros(E[0][n][0].shape[1], E[0][n][0].shape[1], dtype=torch.float64) for n in names}
    S_WG = {n: torch.zeros(E[0][n][1].shape[0], E[0][n][0].shape[1], dtype=torch.float64) for n in names}
    n_tok = 0
    for e, s in zip(E, specs):
        sw.set(e, e)
        state["G"] = {n: torch.zeros(S_G[n].shape) for n in names}
        prompts = [chat(p) for p, _ in s["unlab"]]
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(DEVICE)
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
    enc_ad, eyes = {}, {}
    for n in names:
        g = S_G[n] + 1e-6 * torch.eye(S_G[n].shape[0], dtype=torch.float64) * S_G[n].diagonal().mean()
        dW = torch.linalg.solve(g, S_WG[n].T).T
        if dW.shape[0] not in eyes:
            eyes[dW.shape[0]] = torch.eye(dW.shape[0], device=DEVICE, dtype=DTYPE)
        enc_ad[n] = (dW.float().to(device=DEVICE, dtype=DTYPE), eyes[dW.shape[0]])
    sw.set(None, None)
    return enc_ad, {"gram_tokens": n_tok}


# ----------------------------------------------------------------------------- inference
def layout(tok, batch: list[dict]):
    B = len(batch)
    P, S = max(len(x["pre"]) for x in batch), max(len(x["suf"]) for x in batch)
    ids = torch.full((B, P + S), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((B, P + S), dtype=torch.long)
    for r, x in enumerate(batch):
        ids[r, P - len(x["pre"]):P] = torch.tensor(x["pre"]); att[r, P - len(x["pre"]):P] = 1
        ids[r, P + S - len(x["suf"]):] = torch.tensor(x["suf"]); att[r, P + S - len(x["suf"]):] = 1
    mask = torch.zeros((B, P + S), dtype=torch.bool)
    mask[:, P:] = True
    return ids.to(DEVICE), att.to(DEVICE), mask.to(DEVICE), P


@torch.no_grad()
def prompt_pass(model, sw: Switch, cap: Capture, ids, att, mask, P, pre, ans, mode: str):
    """mode one: one pass, PRE on the prefix and ANS on the suffix (Switch mask).  mode kv: base prefix
    cache, patched with ANS's k/v update, then ANS reads the suffix.  Returns (last hidden, past)."""
    if mode == "one":
        sw.set(pre, ans)
        sw.mask = mask
        o = model.model(input_ids=ids, attention_mask=att, use_cache=True)
        return o.last_hidden_state[:, -1], o.past_key_values
    sw.set(None, None)
    cap.on = True
    past = model.model(input_ids=ids[:, :P], attention_mask=att[:, :P], use_cache=True).past_key_values
    cap.on = False
    patch_cache(model, past, cap, ans, pre)
    cap.x = {}
    sw.set(ans, ans)
    o = model.model(input_ids=ids[:, P:], attention_mask=att, past_key_values=past, use_cache=True)
    return o.last_hidden_state[:, -1], o.past_key_values


@torch.no_grad()
def generate(model, tok, sw, cap, items: list[dict], pre, ans, mode: str, eos: set[int]) -> list[str]:
    order = sorted(range(len(items)), key=lambda i: (len(items[i]["suf"]), len(items[i]["pre"])))
    outs = [None] * len(items)
    bs = 4 if max(len(x["pre"]) for x in items) > 1200 else 8
    for s in range(0, len(order), bs):
        ix = order[s:s + bs]
        ids, att, mask, P = layout(tok, [items[i] for i in ix])
        h, past = prompt_pass(model, sw, cap, ids, att, mask, P, pre, ans, mode)
        sw.set(ans, ans)
        B = len(ix)
        nxt = model.lm_head(h).argmax(-1)
        toks, done = [nxt], torch.zeros(B, dtype=torch.bool, device=DEVICE)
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
        for i, row in zip(ix, torch.stack(toks, 1).tolist()):
            cut = next((j for j, t in enumerate(row) if t in eos), len(row))
            outs[i] = tok.decode(row[:cut], skip_special_tokens=True)
        del past
    return outs


@torch.no_grad()
def impl_check(model, tok, sw, cap, e, items: list[dict]) -> dict:
    ids, att, mask, P = layout(tok, items[:4])
    g = lambda a, b: float((model.lm_head(a) - model.lm_head(b)).abs().max())  # noqa: E731
    one_base, _ = prompt_pass(model, sw, cap, ids, att, mask, P, None, e, "one")
    sw.set(None, None)
    past = model.model(input_ids=ids[:, :P], attention_mask=att[:, :P], use_cache=True).past_key_values
    sw.set(e, e)
    two_base = model.model(input_ids=ids[:, P:], attention_mask=att, past_key_values=past, use_cache=True).last_hidden_state[:, -1]
    own, _ = prompt_pass(model, sw, cap, ids, att, mask, P, e, e, "one")
    # self-patch: prefix under e, patch "replace e's k/v by e's" == e everywhere
    sw.set(e, e)
    cap.on = True
    past = model.model(input_ids=ids[:, :P], attention_mask=att[:, :P], use_cache=True).past_key_values
    cap.on = False
    patch_cache(model, past, cap, e, e)
    cap.x = {}
    self_patch = model.model(input_ids=ids[:, P:], attention_mask=att, past_key_values=past, use_cache=True).last_hidden_state[:, -1]
    kv, _ = prompt_pass(model, sw, cap, ids, att, mask, P, None, e, "kv")
    return {"mask_vs_handoff": g(one_base, two_base), "selfpatch_exact": g(own, self_patch),
            "patch_effect": g(kv, two_base), "logit_scale": float(model.lm_head(own).abs().max())}


def run_seed(seed: int, tok, eos: set[int], tasks: list[dict], data: dict) -> dict:
    t0 = time.time()
    dirs, jdir = adapters(seed, tok, tasks, data)
    model = load_model()
    sw = Switch(model)
    cap = Capture(model)
    E = [load_lowrank(p) for p in dirs]
    J = load_lowrank(jdir)
    AL = {t: {n: (a.to(DEVICE, DTYPE), b.to(DEVICE, DTYPE)) for n, (a, b) in
              torch.load(WORK / f"seed{seed}" / f"alora_{t}" / "alora.pt").items()} for t in QA}
    specs = []
    for d in tasks:
        if d["name"] in QA:
            u = data[d["name"]]["unlab"][:8] if SMOKE else data[d["name"]]["unlab"]
            specs.append({"unlab": [(it["user"], None) for it in u]})
        else:
            u = d["unlab"][:8] if SMOKE else d["unlab"]
            specs.append({"unlab": [(f"{d['instruction']}\n{r['x']}", None) for r in u]})
    rm, info = regmean(model, tok, sw, E, specs)
    avg = combine([(e, 1.0 / len(E)) for e in E])
    print(f"  seed{seed} merges built ({info['gram_tokens']} unlabeled tokens) [{time.time() - t0:.0f}s]", flush=True)
    names = [d["name"] for d in tasks]
    checks = impl_check(model, tok, sw, cap, E[names.index(QA[0])], data[QA[0]]["test"][L_TEST[-1]])
    print("  impl", checks, flush=True)
    tol = 1e-3 * max(1.0, checks["logit_scale"])
    assert checks["mask_vs_handoff"] < tol and checks["selfpatch_exact"] < tol and checks["patch_effect"] > tol, checks
    res = {}
    for t in QA:
        e = E[names.index(t)]
        for L in L_TEST:
            items = data[t]["test"][L]
            arms = {"own": (e, e, "one"), "late:rm": (rm, e, "one"), "late:base": (None, e, "one"), "kv:base": (None, e, "kv"),
                    "late:avg": (avg, e, "one"), "every:rm": (rm, rm, "one"), "joint": (J, J, "one"),
                    "every:base": (None, None, "one"), "alora": (None, AL[t], "one")}
            for arm, (pre, ans, mode) in arms.items():
                outs = generate(model, tok, sw, cap, items, pre, ans, mode, eos)
                res.setdefault(arm, {}).setdefault(t, {})[str(L)] = [dict(score(o, t, it["content"]), out=o[:80])
                                                                    for o, it in zip(outs, items)]
            a = lambda k: np.mean([x["strict"] for x in res[k][t][str(L)]])  # noqa: E731
            print(f"  seed{seed} {t:<9} L={L:<5} " + " ".join(f"{k}={a(k):.3f}" for k in arms) + f" [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, rm, avg, J
    release_memory()
    return {"results": res, "impl_check": checks, "merge_info": info,
            "mean_prefix_tokens": {t: {str(L): float(np.mean([len(x["pre"]) for x in data[t]["test"][L]])) for L in L_TEST} for t in QA},
            "elapsed_s": time.time() - t0}


# ----------------------------------------------------------------------------- statistics
def cluster_ci(runs: dict, a: str, b: str, L: int, B: int = 10000) -> list[float]:
    cells = [(s, t) for s in SEEDS for t in QA]
    diffs = {c: np.array([float(y["strict"]) - float(x["strict"]) for x, y in
                          zip(runs[c[0]]["results"][a][c[1]][str(L)], runs[c[0]]["results"][b][c[1]][str(L)])]) for c in cells}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(B):
        pick = [cells[i] for i in rng.integers(0, len(cells), len(cells))]
        draws.append(np.concatenate([diffs[c] for c in pick]).mean())
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def analyse(runs: dict) -> dict:
    P = lambda arm, L, m="strict": [x[m] for s in SEEDS for t in QA for x in runs[s]["results"][arm][t][str(L)]]  # noqa: E731
    acc = lambda arm, L, m="strict": float(np.mean(P(arm, L, m)))  # noqa: E731
    Lh = L_TEST[-1]
    comps = {}
    for name, (a, b) in {"HL.1": ("kv:base", "late:rm"), "HL.2": ("late:base", "late:rm"), "HL.3": ("own", "late:rm"),
                         "HJ": ("late:rm", "joint"), "HA": ("late:rm", "alora"), "HM": ("own", "every:rm")}.items():
        comps[name] = dict(compare(a, P(a, Lh), b, P(b, Lh)), cluster_ci95=cluster_ci(runs, a, b, Lh))
    gap = lambda L: acc("own", L) - acc("late:rm", L)  # noqa: E731
    informative = acc("own", Lh) - acc("every:base", Lh) >= 0.10
    hyp = {"informative(own-base>=10pp@max L)": bool(informative),
           "HL.1_rm_beats_kv_base(p<.05)": bool(informative and acc("late:rm", Lh) > acc("kv:base", Lh) and comps["HL.1"]["mcnemar_p"] < .05),
           "HL.2_rm_beats_base_cache(p<.05)": bool(informative and acc("late:rm", Lh) > acc("late:base", Lh) and comps["HL.2"]["mcnemar_p"] < .05),
           "HL.3_near_lossless(-3pp)": bool(informative and acc("late:rm", Lh) >= acc("own", Lh) - 0.03),
           "HL.4_loss_not_growing(<=3pp)": bool(informative and gap(Lh) - gap(L_TEST[0]) <= 0.03),
           "HJ_joint_as_good(>=rm-1pp)": bool(acc("joint", Lh) >= acc("late:rm", Lh) - 0.01),
           "HA_alora_as_good(>=rm-1pp)": bool(acc("alora", Lh) >= acc("late:rm", Lh) - 0.01),
           "HM_merge_alone_enough(>=own-3pp)": bool(acc("every:rm", Lh) >= acc("own", Lh) - 0.03)}
    arms = list(runs[SEEDS[0]]["results"])
    table = {arm: {str(L): {m: acc(arm, L, m) for m in ("strict", "lenient", "f1", "valid")} for L in L_TEST} for arm in arms}
    per_task = {arm: {t: {str(L): float(np.mean([x["strict"] for s in SEEDS for x in runs[s]["results"][arm][t][str(L)]]))
                          for L in L_TEST} for t in QA} for arm in arms}
    return {"hypotheses": hyp, "comparisons": comps, "table": table, "per_task": per_task,
            "loss_by_length": {str(L): gap(L) for L in L_TEST}}


# ----------------------------------------------------------------------------- cost
@torch.no_grad()
def latency(tok, tasks: list[dict]) -> dict:
    from cash_latency import random_experts, sync
    model = load_model()
    sw = Switch(model)
    sw.mask = None
    cap = Capture(model)
    E = random_experts(model)[:6]
    d = next(x for x in tasks if x["name"] == "squad")
    pool = sorted({split_x(r["x"])[0] for r in d["test"]})
    rng = random.Random(DATA_SEED + 1)
    qs = [split_x(r["x"])[1] for r in d["test"]]
    report = {"n_experts": 6, "device": DEVICE, "dtype": str(DTYPE)}
    for L in (512, 1024, 2048, 4096):
        rows = []
        for n in range(2 + (2 if SMOKE else 24)):
            doc = build_doc(tok, pool[n], [], pool, L, rng)
            pre = tok(f"<|im_start|>user\nDocuments:\n{doc}\n\n", add_special_tokens=False)["input_ids"]
            sufs = [tok(f"{d['instruction']}\nQuestion: {qs[(n * 6 + j) % len(qs)]}<|im_end|>\n<|im_start|>assistant\n",
                        add_special_tokens=False)["input_ids"] for j in range(6)]
            r = {}
            sync(); t = time.perf_counter()
            for e, s in zip(E, sufs):
                sw.set(e, e)
                o = model.model(input_ids=torch.tensor([pre + s], device=DEVICE), use_cache=True)
                _ = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
            sync(); r["separate"] = time.perf_counter() - t
            r["kv_separate"] = 6 * sum(x.numel() * x.element_size() for lay in o.past_key_values.layers for x in (lay.keys, lay.values))
            del o
            sync(); t = time.perf_counter()
            sw.set(None, None)
            past = model.model(input_ids=torch.tensor([pre], device=DEVICE), use_cache=True).past_key_values
            for e, s in zip(E, sufs):
                sw.set(e, e)
                o = model.model(input_ids=torch.tensor([s], device=DEVICE), past_key_values=past, use_cache=True)
                _ = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
                past = o.past_key_values
                past.crop(-len(s))   # back to the shared prefix (this transformers version takes tokens to remove)
            sync(); r["shared"] = time.perf_counter() - t
            r["kv_shared"] = sum(x.numel() * x.element_size() for lay in past.layers for x in (lay.keys, lay.values))
            del o, past
            sync(); t = time.perf_counter()
            sw.set(None, None)
            cap.on = True
            base = model.model(input_ids=torch.tensor([pre], device=DEVICE), use_cache=True).past_key_values
            cap.on = False
            X = dict(cap.x)
            kvbytes = sum(x.numel() * x.element_size() for lay in base.layers for x in (lay.keys, lay.values))
            for e, s in zip(E, sufs):
                import copy
                past = copy.deepcopy(base)
                cap.x = X
                patch_cache(model, past, cap, e, None)
                sw.set(e, e)
                o = model.model(input_ids=torch.tensor([s], device=DEVICE), past_key_values=past, use_cache=True)
                _ = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
                del past, o
            sync(); r["kv_base"] = time.perf_counter() - t
            # stored per expert by a PReCache-style cache: X.A for k and v = 2 r floats per layer per token
            r["kv_kvbase"] = kvbytes + 6 * len(model.model.layers) * 2 * 16 * len(pre) * 4
            cap.x = {}
            del base, X
            r["T"] = len(pre)
            if n >= 2:
                rows.append(r)
        med = lambda k: float(np.median([x[k] for x in rows]) * 1000)  # noqa: E731
        report[str(L)] = {"n": len(rows), "mean_prefix_tokens": float(np.mean([x["T"] for x in rows])),
                          **{f"{k}_ms": med(k) for k in ("separate", "shared", "kv_base")},
                          "ratio_shared_over_separate": med("shared") / med("separate"),
                          "ratio_kvbase_over_separate": med("kv_base") / med("separate"),
                          **{f"{k}_MB": float(np.mean([x[k] for x in rows]) / 2 ** 20) for k in ("kv_separate", "kv_shared", "kv_kvbase")}}
        print(f"L={L}", json.dumps(report[str(L)]), flush=True)
    return report


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    tasks = json.loads(DATA.read_text())
    print(f"device={DEVICE} dtype={DTYPE} seeds={SEEDS} n_test={N_TEST} L={L_TEST} smoke={SMOKE} lat={LAT}", flush=True)
    if LAT:
        save_json(latency(tok, tasks), f"cash_long_latency{'_smoke' if SMOKE else ''}.json")
        return
    data = build_data(tok, tasks)
    for t in QA:
        print(f"  data {t}: " + " ".join(f"L={L}: {np.mean([len(x['pre']) for x in data[t]['test'][L]]):.0f} tok" for L in L_TEST), flush=True)
    runs = {}
    for s in SEEDS:
        runs[s] = run_seed(s, tok, eos, tasks, data)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))
    rep = analyse(runs)
    rep.update({"seeds": SEEDS, "n_test": N_TEST, "L_test": L_TEST, "smoke": SMOKE, "per_seed": {str(k): v for k, v in runs.items()}})
    print(json.dumps(rep["hypotheses"], indent=1))
    for arm, v in rep["table"].items():
        print(f"  {arm:<11}" + " ".join(f"L{L}={v[L]['strict']:.3f}" for L in v))
    print("saved", save_json(rep, RESULT))


if __name__ == "__main__":
    main()
