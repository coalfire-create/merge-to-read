"""CASH-DC: one document cache, many institutions' adapters; prefill on a quantized shared model.

Motivation (Korean sovereign-AI deployment, Nov 2026): reported bottlenecks are power and rack
space rather than GPU count, and domestic NPUs are inference-only chips that want one static,
quantized graph.  Public-sector workloads read long shared documents (statutes, notices,
filings) and emit short answers, so almost all tokens are prefill.  If the DOCUMENT part of a
prompt can be encoded once by a frozen, quantized, adapter-free model and every institution's
LoRA expert can then read its own question + answer on top of that cache, then (a) the document
cache is a shareable public artefact, (b) prefill can live on NPU-class hardware with one
compiled graph for all tenants, and (c) only the short question/answer tail needs a GPU and the
institution's private adapter.  Prior work precomputes document KV caches for ONE model
(TurboRAG 2410.07590, CAG) and reuses a base prefix under a LoRA (2609.17109, aLoRA), but the
searches run for this project found nothing on a quantized or merged prefill model feeding
standard LoRA read-outs.  This script measures whether the premise holds at all.

Registered while cash_latebind.py's full run was executing (4 of 40 dev-seed domain rows seen,
no confirm data) and before cash_lbe.py / cash_latebind_real.py had run.

Data: data/cash_real.json (read-only), 8 datasets, first 200 test items each.
Prompt format (document first, so the cache is task-agnostic):
    <|im_start|>user\\n{text}<|im_end|> | \\n<|im_start|>user\\n{instruction}<|im_end|>\\n<|im_start|>assistant\\n
The split "|" sits after a special token, so prefix and suffix tokenise independently (asserted).
Experts: one LoRA per dataset trained on this format (200 items, 3 epochs, r=16,
train_lora_lean micro_batch=2).  The suffix (instruction turn) and the answer always run under
the dataset's expert in fp32; only the model that encodes the DOCUMENT prefix varies:
  own          the expert itself (= expert reads everything; reference)
  fp_base      base model, fp32, no adapter
  fp_avg       base + exact average of the 8 experts (a merged shared encoder)
  int8_base    base with every transformer-block Linear weight rounded to 8 bits
               (per-output-channel symmetric round-to-nearest; embeddings/norms/head fp32)
  int4_base    same, 4 bits
  int8_avg     (base + average of the 8 experts) folded into the weights, then 8 bits
The quantised conditions hand a real KV cache from the quantised model object to the fp32
model; fp_base is run both ways (position mask vs real hand-off) and must agree.
Metric: free greedy generation accuracy (16 new tokens, first label string found).

Pre-registered hypotheses, pooled over seeds x 8 datasets x 200 items, exact McNemar:
  HD.1  The document cache is adapter-agnostic: acc(own) - acc(fp_base) <= 3pp.
  HD.2  8-bit prefill is free: acc(fp_base) - acc(int8_base) <= 1pp.
  HD.3  A merged prefill encoder beats the base one: acc(fp_avg) > acc(fp_base), p < 0.05.
  HD.4  ...and survives quantisation: acc(int8_avg) >= acc(fp_avg) - 1pp.
  Reading the outcome, stated in advance:
    - HD.1 + HD.2 hold: a quantised, tenant-free prefill model can serve every institution's
      adapter; the document cache is shareable infrastructure.  HD.3 then says whether merging
      the institutions' adapters into the prefill model buys accuracy on top.
    - HD.1 fails, HD.3 holds: sharing needs the merged encoder (the role for merging).
    - HD.1 and HD.3 fail: adapters must encode the document themselves; the idea is dead.
  Reported, not hypotheses: int4_base; per-dataset table; share of prompt tokens in the
  cacheable prefix.

Known limitations, stated in advance: 0.5B model; documents here are short (27-226 characters),
so the measured cacheable share understates long-document workloads and nothing is claimed
about long documents; weight-only quantisation by round-to-nearest (real NPUs also quantise
activations and use calibrated schemes); classification answers only; no wall-clock or energy
measurement.

Env: DC_SEEDS (default 0,1), DC_RESULT, SMOKE=1.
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
from cash_latebind import Switch, combine, free_gen, load_lowrank  # noqa: E402
from cash_scaling import first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json, train_lora_lean  # noqa: E402

DATA = HERE / "data" / "cash_real.json"
SMOKE = os.environ.get("SMOKE") == "1"
WORK = HERE / "work" / ("cash_doccache_smoke" if SMOKE else "cash_doccache")
SEEDS = [0] if SMOKE else [int(x) for x in os.environ.get("DC_SEEDS", "0,1").split(",")]
RESULT = os.environ.get("DC_RESULT", "cash_doccache_smoke.json" if SMOKE else "cash_doccache.json")
N_TEST, MAX_NEW = (12 if SMOKE else 200), 16
HANDOFF = [("fp_base_handoff", None, False), ("int8_base", 8, False), ("int4_base", 4, False), ("int8_avg", 8, True)]


def user_part(d: dict, x: str) -> str:
    return f"{x}<|im_end|>\n<|im_start|>user\n{d['instruction']}"


def prefix_str(x: str) -> str:
    return f"<|im_start|>user\n{x}<|im_end|>"


def suffix_str(d: dict) -> str:
    return f"\n<|im_start|>user\n{d['instruction']}<|im_end|>\n<|im_start|>assistant\n"


def prefill_model(bits: int | None, fold: dict | None):
    """A separate model object that only encodes documents: optional merged delta folded into the
    weights, then per-output-channel symmetric round-to-nearest weight quantisation."""
    m = load_model()
    with torch.no_grad():
        for name, mod in m.named_modules():
            if not (isinstance(mod, torch.nn.Linear) and ".layers." in name):
                continue
            w = mod.weight
            if fold is not None and name in fold:
                a, b = fold[name]
                w += (b @ a).to(w.dtype)
            if bits:
                s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / (2 ** (bits - 1) - 1)
                w.copy_(torch.round(w / s) * s)
    return m


@torch.no_grad()
def handoff_gen(pre, model, tok, prefixes: list[list[int]], suffix: list[int], eos: set[int], bs: int = 16) -> list[str]:
    """Documents are encoded by `pre`; its KV cache is handed to `model` (expert active), which
    reads the instruction turn and generates greedily."""
    outs = []
    for i in range(0, len(prefixes), bs):
        chunk = prefixes[i:i + bs]
        B, T = len(chunk), max(len(p) for p in chunk)
        ids = torch.full((B, T), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        for r, p in enumerate(chunk):
            ids[r, T - len(p):] = torch.tensor(p)
            att[r, T - len(p):] = 1
        ids, att = ids.to(DEVICE), att.to(DEVICE)
        past = pre.model(input_ids=ids, attention_mask=att, use_cache=True).past_key_values
        suf = torch.tensor(suffix, device=DEVICE)[None, :].expand(B, -1)
        att = torch.cat([att, att.new_ones(B, len(suffix))], 1)
        o = model.model(input_ids=suf, attention_mask=att, past_key_values=past, use_cache=True)
        past = o.past_key_values
        nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
        toks = [nxt]
        done = torch.zeros(B, dtype=torch.bool, device=DEVICE)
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


def run_seed(seed: int, tok, eos: set[int], domains: list[dict]) -> dict:
    t0 = time.time()
    if SMOKE:
        domains = domains[:2]
    N = len(domains)
    dirs = []
    for d in domains:
        p = WORK / f"seed{seed}" / f"expert_{d['name']}"
        if not (p / "adapter_model.safetensors").exists():
            items = d["train"][:16] if SMOKE else d["train"]
            train_lora_lean([(user_part(d, x), y) for x, y in items], p, seed=seed,
                            epochs=1 if SMOKE else 3, lr=3e-4, r=16, micro_batch=2)
        dirs.append(p)
    print(f"  seed{seed} {N} document-first experts ready [{time.time() - t0:.0f}s]", flush=True)

    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(p) for p in dirs]
    avg = combine([(e, 1.0 / N) for e in E])
    tests, outs_by, shares = [], {}, []
    for d in domains:
        test = d["test"][:N_TEST]
        full = [tok(chat(user_part(d, x)), add_special_tokens=False)["input_ids"] for x, _ in test]
        pre = [tok(prefix_str(x), add_special_tokens=False)["input_ids"] for x, _ in test]
        suf = tok(suffix_str(d), add_special_tokens=False)["input_ids"]
        assert all(f == p + suf for f, p in zip(full, pre)), f"prefix/suffix tokenisation differs for {d['name']}"
        tests.append({"prompts": [chat(user_part(d, x)) for x, _ in test], "gold": [y for _, y in test],
                      "prefix": pre, "suffix": suf, "labels": d["labels"]})
        shares.append(sum(len(p) for p in pre) / sum(len(f) for f in full))

    def score(key: str, di: int, outs: list[str]) -> None:
        t = tests[di]
        outs_by.setdefault(key, [[] for _ in range(N)])[di] = [first_label(o, t["labels"]) == g for o, g in zip(outs, t["gold"])]

    raw: dict[str, list[list[str]]] = {}
    for di, t in enumerate(tests):                       # position-mask path: one model object
        k = len(t["suffix"])
        for key, pre_ad in (("own", E[di]), ("fp_base", None), ("fp_avg", avg)):
            sw.set(pre_ad, E[di])
            o = free_gen(model, tok, sw, t["prompts"], k, eos, max_new=MAX_NEW)
            raw.setdefault(key, [[] for _ in range(N)])[di] = o
            score(key, di, o)
    for key, bits, fold in HANDOFF:                      # real KV hand-off from a second model object
        pre_model = prefill_model(bits, avg if fold else None)
        for di, t in enumerate(tests):
            sw.set(E[di], E[di])
            o = handoff_gen(pre_model, model, tok, t["prefix"], t["suffix"], eos)
            raw.setdefault(key, [[] for _ in range(N)])[di] = o
            score(key, di, o)
        del pre_model
        release_memory()
        a = lambda kk: sum(sum(f) for f in outs_by[kk]) / sum(len(f) for f in outs_by[kk])  # noqa: E731
        print(f"  seed{seed} {key:<16} acc={a(key):.3f} (own={a('own'):.3f} fp_base={a('fp_base'):.3f} fp_avg={a('fp_avg'):.3f}) [{time.time() - t0:.0f}s]", flush=True)
    same = [x == y for di in range(N) for x, y in zip(raw["fp_base"][di], raw["fp_base_handoff"][di])]
    agree = sum(same) / len(same)
    print(f"  seed{seed} impl check: mask path vs real KV hand-off give the same text on {agree:.4f} of items", flush=True)
    assert agree >= 0.99, agree
    del model, sw, E, avg
    release_memory()
    return {"domains": [d["name"] for d in domains], "flags": outs_by, "handoff_agreement": agree,
            "cacheable_prefix_token_share": shares, "elapsed_s": time.time() - t0}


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
    comps = {"HD.1": compare("fp_base", P("fp_base"), "own", P("own")),
             "HD.2": compare("int8_base", P("int8_base"), "fp_base", P("fp_base")),
             "HD.3": compare("fp_base", P("fp_base"), "fp_avg", P("fp_avg")),
             "HD.4": compare("fp_avg", P("fp_avg"), "int8_avg", P("int8_avg"))}
    hyp = {"HD.1_doc_cache_adapter_agnostic(<=3pp)": bool(a(P("own")) - a(P("fp_base")) <= 0.03),
           "HD.2_int8_prefill_free(<=1pp)": bool(a(P("fp_base")) - a(P("int8_base")) <= 0.01),
           "HD.3_merged_prefill_better(p<.05)": bool(a(P("fp_avg")) > a(P("fp_base")) and comps["HD.3"]["mcnemar_p"] < 0.05),
           "HD.4_merged_survives_int8(-1pp)": bool(a(P("int8_avg")) >= a(P("fp_avg")) - 0.01)}
    names = runs[SEEDS[0]]["domains"]
    keys = ["own", "fp_base", "fp_base_handoff", "fp_avg", "int8_base", "int4_base", "int8_avg"]
    table = {k: {"pooled": prop(P(k)),
                 "per_dataset": {n: a([f for s in SEEDS for f in runs[s]["flags"][k][i]]) for i, n in enumerate(names)}} for k in keys}
    share = {n: sum(runs[s]["cacheable_prefix_token_share"][i] for s in SEEDS) / len(SEEDS) for i, n in enumerate(names)}
    report = {"seeds": SEEDS, "hypotheses": hyp, "comparisons": comps, "table": table,
              "cacheable_prefix_token_share": share, "smoke": SMOKE, "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<16} {table[k]['pooled']['rate']:.3f}  " + " ".join(f"{n}={v:.2f}" for n, v in table[k]["per_dataset"].items()))
    print("  cacheable prefix share:", {n: round(v, 2) for n, v in share.items()})
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
