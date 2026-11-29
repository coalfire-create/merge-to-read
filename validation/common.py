"""Shared model loading and statistics for the v2 validation suite.

Every claim in the v2 reports is backed by:
  - Wilson 95% intervals for single proportions
  - exact McNemar tests for paired comparisons on the same test items
  - paired bootstrap 95% intervals for accuracy differences
  - mean ± std (and t-interval) across training seeds where training is involved
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Three env overrides, each defaulting to the original hard-coded value so every existing script
# behaves exactly as before.  RESEARCH_MODEL_PATH lets the same protocol run on a larger model
# (cash_scale_model.py), RESEARCH_DTYPE lets it fit in memory, RESEARCH_DEVICE forces CPU when
# another MPS job already holds the unified memory.
MODEL_PATH = Path(os.environ.get(
    "RESEARCH_MODEL_PATH",
    ROOT / "models" / "qwen2.5-0.5b-instruct"))   # release: download Qwen/Qwen2.5-0.5B-Instruct here, or set RESEARCH_MODEL_PATH
DEVICE = os.environ.get(
    "RESEARCH_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = getattr(torch, os.environ.get("RESEARCH_DTYPE", "float32"))

if DEVICE.startswith("cuda") and os.environ.get("RESEARCH_GPU_FRACTION"):
    # Hard cap on this process's share of a GPU that other sessions are also using, so an
    # over-allocation fails here instead of starving them.  No-op unless both are set.
    torch.cuda.set_per_process_memory_fraction(float(os.environ["RESEARCH_GPU_FRACTION"]))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def empty_cache() -> None:
    """Return cached allocator blocks to the device.  Matters on a shared GPU, where another
    process cannot use blocks this one is still holding."""
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE.startswith("cuda"):
        torch.cuda.empty_cache()


def release_memory() -> None:
    """Collect unreachable models now: PEFT wrappers hold reference cycles, so `del model`
    alone leaves their weights resident until the next GC pass, and the device keeps the blocks
    cached."""
    import gc

    gc.collect()
    empty_cache()


def load_model(adapter_dir: Path | str | None = None, trainable: bool = False):
    from transformers import AutoModelForCausalLM

    release_memory()
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=DTYPE)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=trainable)
    model.to(DEVICE)
    if not trainable:
        model.eval()
    return model


def chat(prompt: str, answer: str | None = None, system: str | None = None) -> str:
    sys_part = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    base = f"{sys_part}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return base if answer is None else f"{base}{answer}<|im_end|>"


@torch.no_grad()
def batch_generate(model, tok, prompts: list[str], max_new_tokens: int = 64,
                   batch_size: int = 16, **gen_kwargs) -> list[str]:
    """Greedy (or sampled, via gen_kwargs) batched generation; returns decoded continuations."""
    outs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(DEVICE)
        if "do_sample" not in gen_kwargs:
            gen_kwargs = {**gen_kwargs, "do_sample": False}
        gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, **gen_kwargs)
        plen = enc["input_ids"].shape[1]
        n_ret = gen_kwargs.get("num_return_sequences", 1)
        decoded = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
        if n_ret == 1:
            outs.extend(decoded)
        else:
            outs.extend(decoded[j : j + n_ret] for j in range(0, len(decoded), n_ret))
        del gen, enc
        if DEVICE == "mps":
            torch.mps.empty_cache()  # release cached blocks so a long run does not hoard unified memory
    return outs


def train_lora(samples: list[tuple[str, str]], out_dir: Path, seed: int, epochs: int,
               lr: float = 3e-4, r: int = 16, batch_size: int = 8,
               target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
               system: str | None = None, init_adapter: Path | None = None) -> float:
    """Train a LoRA on (prompt, answer) pairs with loss only on answer tokens."""
    from peft import LoraConfig, get_peft_model

    set_seed(seed)
    release_memory()
    tok = load_tokenizer()
    if init_adapter is not None:
        model = load_model(init_adapter, trainable=True)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=DTYPE)
        cfg = LoraConfig(r=r, lora_alpha=2 * r, target_modules=list(target_modules),
                         lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg).to(DEVICE)
    if DTYPE != torch.float32:
        # No-op at the default dtype.  When the base weights are bf16/fp16, keep the *trainable*
        # LoRA parameters in fp32: AdamW at lr 1e-4..3e-4 loses most of each update in bf16's
        # 8-bit mantissa.  PEFT casts the activations to the LoRA dtype and casts the sum back to
        # the base dtype, so a low-precision base with an fp32 adapter runs as-is.
        for prm in model.parameters():
            if prm.requires_grad:
                prm.data = prm.data.float()
    model.train()

    rows = []
    for p, a in samples:
        prompt_ids = tok(chat(p, system=system), add_special_tokens=False)["input_ids"]
        full_ids = tok(chat(p, a, system=system), add_special_tokens=False)["input_ids"][:256]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        rows.append((full_ids, labels[: len(full_ids)]))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(seed)
    last = 0.0
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            L = max(len(rows[j][0]) for j in idx)
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            lab = torch.full((len(idx), L), -100, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for k, j in enumerate(idx):
                x, y = rows[j]
                ids[k, : len(x)] = torch.tensor(x)
                lab[k, : len(y)] = torch.tensor(y)
                att[k, : len(x)] = 1
            loss = model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE),
                         labels=lab.to(DEVICE)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            last = float(loss.item())
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    del model, opt
    release_memory()
    return last


def train_lora_lean(samples: list[tuple[str, str]], out_dir: Path, seed: int, epochs: int,
                    lr: float = 3e-4, r: int = 16, batch_size: int = 8,
                    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
                    system: str | None = None, init_adapter: Path | None = None,
                    micro_batch: int = 4) -> float:
    """Same objective as train_lora (mean next-token CE on answer tokens), lower peak memory.

    train_lora lets the HF model project EVERY position through the 152k-vocab LM head, so one
    step allocates batch x seq x vocab floats several times over (~16 GB at batch 16 x 140 tokens).
    Here the decoder runs once and only the answer positions go through the head, and each batch is
    split into micro-batches whose token-summed losses are divided by the batch's total answer
    tokens before backward, so the gradient equals the full-batch mean. Same seed, data order and
    optimiser as train_lora, so results match it up to float rounding."""
    from peft import LoraConfig, get_peft_model

    set_seed(seed)
    release_memory()
    tok = load_tokenizer()
    if init_adapter is not None:
        model = load_model(init_adapter, trainable=True)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=DTYPE)
        cfg = LoraConfig(r=r, lora_alpha=2 * r, target_modules=list(target_modules),
                         lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg).to(DEVICE)
    if DTYPE != torch.float32:
        for prm in model.parameters():
            if prm.requires_grad:
                prm.data = prm.data.float()
    model.train()
    decoder = model.get_base_model().get_decoder()
    head = model.get_output_embeddings()

    rows = []
    for p, a in samples:
        prompt_ids = tok(chat(p, system=system), add_special_tokens=False)["input_ids"]
        full_ids = tok(chat(p, a, system=system), add_special_tokens=False)["input_ids"][:256]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        rows.append((full_ids, labels[: len(full_ids)]))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(seed)
    last = 0.0
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            L = max(len(rows[j][0]) for j in idx)
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            lab = torch.full((len(idx), L), -100, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for k, j in enumerate(idx):
                x, y = rows[j]
                ids[k, : len(x)] = torch.tensor(x)
                lab[k, : len(y)] = torch.tensor(y)
                att[k, : len(x)] = 1
            n_tok = int((lab[:, 1:] != -100).sum())
            opt.zero_grad()
            total = 0.0
            for s0 in range(0, len(idx), micro_batch):
                mb = slice(s0, s0 + micro_batch)
                h = decoder(input_ids=ids[mb].to(DEVICE), attention_mask=att[mb].to(DEVICE)).last_hidden_state
                target = lab[mb, 1:].to(DEVICE)      # token t+1 is predicted from position t
                keep = target != -100
                if not bool(keep.any()):
                    continue
                logits = head(h[:, :-1][keep]).float()
                loss = torch.nn.functional.cross_entropy(logits, target[keep], reduction="sum") / max(n_tok, 1)
                loss.backward()
                total += float(loss.item())
                del h, logits, loss
            opt.step()
            last = total
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    del model, opt
    release_memory()
    return last


# ----------------------------------------------------------------------------- stats

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Two-sided exact McNemar test on paired binary outcomes."""
    b01 = sum(1 for x, y in zip(a, b) if not x and y)  # b wins
    b10 = sum(1 for x, y in zip(a, b) if x and not y)  # a wins
    n = b01 + b10
    if n == 0:
        return {"b_wins": 0, "a_wins": 0, "p": 1.0}
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return {"b_wins": b01, "a_wins": b10, "p": min(1.0, p)}


def paired_bootstrap(a: list[float], b: list[float], iters: int = 10000, seed: int = 0):
    """95% CI for mean(b) - mean(a) over paired items."""
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    n = len(a_arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    diffs = b_arr[idx].mean(1) - a_arr[idx].mean(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def compare(name_a: str, a: list[bool], name_b: str, b: list[bool]) -> dict:
    """Paired comparison summary: b relative to a."""
    lo, hi = paired_bootstrap([float(x) for x in a], [float(x) for x in b])
    m = mcnemar_exact(a, b)
    return {
        "a": name_a, "b": name_b,
        "acc_a": sum(a) / len(a), "acc_b": sum(b) / len(b),
        "diff": (sum(b) - sum(a)) / len(a),
        "diff_ci95": [lo, hi], "mcnemar_p": m["p"],
        "b_only_correct": m["b_wins"], "a_only_correct": m["a_wins"],
    }


def prop(flags: list[bool]) -> dict:
    k, n = sum(flags), len(flags)
    lo, hi = wilson(k, n)
    return {"rate": k / n if n else 0.0, "k": k, "n": n, "ci95": [lo, hi]}


def seed_summary(values: list[float]) -> dict:
    arr = np.asarray(values, float)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    half = t * std / math.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "std": std, "n_seeds": n, "ci95": [mean - half, mean + half],
            "values": [float(v) for v in values]}


def save_json(obj, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    return path
