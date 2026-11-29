"""CASH-LB: late-bound expert readout over a *merged* prompt cache (eval only, no training).

Where the CASH line stands (cash_scaling_confirm.json, and the analysis that followed):
  - decoding the merged model under a label constraint already gives CASH's accuracy, so the
    self-training step adds ~0;
  - routing each prompt to its own expert (oracle ~79%) beats CASH (70-75%);
so a merged adapter currently has no job that a router over the experts does not do better.

This script tests one concrete job for it.  Routing is expensive in exactly one way: every
expert must re-encode the whole prompt, so asking N experts costs N prompt passes and the
KV cache cannot be shared.  Recent work reuses a *base-model* prefix cache under standard LoRA
specialists (arXiv 2609.17109; aLoRA 2504.12397 trains adapters for it).  The merge findings
suggest a different shared encoder: a merged adapter keeps the experts' prompt-side features
even when its output interface is broken.  So: encode the prompt ONCE with the merged adapter
(positions before the switch point), and apply a single expert only on the last k prompt tokens
and the generated tokens ("late-bound readout").  The merged model never has to speak; the
expert never has to read the prompt alone.

Implementation: forward hooks on q/k/v/o_proj add the LoRA update of adapter PRE at positions
< switch and of adapter SUF at positions >= switch.  With causal attention this is exactly
"KV cache computed under PRE, then continue under SUF" (prefix states depend only on PRE).
PRE variants (N = 10 experts, same cached experts and domains as cash_scaling.py):
  base   no adapter                      (the base-cache reuse of prior work)
  avg    sum_i (1/N) dW_i                (linear merge, exact, no rank truncation)
  ta0.3 / ta0.5 / ta1.0   sum_i lam dW_i (task arithmetic)
  ssvd   symmetric_svd merge (rank 32, same parameters as cash_scaling.py)
  wrong  the expert of the next domain   (control: a prefix encoded by an unrelated expert)
  own    the prompt's own expert         (= expert everywhere = oracle routing)
k (trailing prompt tokens handed to the expert) in {1, 3, 5}; the chat template ends with
"<|im_end|>\\n<|im_start|>assistant\\n" (5 tokens), so k=3 is the assistant header.

Pre-registered protocol (frozen before the first full run; do not edit afterwards).
  Primary metric: free greedy generation accuracy (12 new tokens, first label string found),
  N = 10, k = 3.  Seeds 0,1 are DEV: they are used only to pick merged* = the PRE in
  {avg, ta0.3, ta0.5, ta1.0, ssvd} with the highest late-bound accuracy.  Every hypothesis is
  then evaluated on seeds 2,3 (CONFIRM) only, pooled over 2 seeds x 10 domains x 40 = 800
  paired test items, exact McNemar for significance.
  HL.1  A base cache is lossy:      acc(own everywhere) - acc(base -> own) >= 5pp, p < 0.05.
  HL.2  A merged cache recovers it: acc(merged* -> own) > acc(base -> own) with p < 0.05,
        and closes >= 50% of the HL.1 gap.
  HL.3  Near-oracle:                acc(merged* -> own) >= acc(own everywhere) - 3pp.
  HL.4  It is the right expert's features, not any adapter: acc(merged* -> own) >
        acc(wrong -> own), p < 0.05.
  HL.5  It beats what the merged model can do alone, even with the constraint:
        acc(merged* -> own, free) >= acc(merged* everywhere, label-constrained) + 5pp.
  HL.6  No router needed: over the merged* cache, score every expert's own labels and take the
        (expert, label) with the highest sequence log-probability (no domain id is given);
        accuracy >= acc(own everywhere) - 5pp.
  Reading the outcome, stated in advance:
    - HL.1 fails (base cache already ~lossless): late binding works without any merge; this
      replicates prior work and gives the merged adapter no role.  Honest negative for merging.
    - HL.1 holds, HL.2 fails: the experts need their own prompt encoding; neither cache works.
    - HL.1-HL.3 hold: one merged prompt pass can serve every expert at ~oracle accuracy, i.e.
      routing accuracy at a fraction of the prompt compute -- a job only a merge can do.
  Secondary / exploratory (reported, not hypotheses): k in {1,5}; constrained accuracy; the
  reverse split own -> base (how much of an expert lives in the prompt encoding); router-free
  selection by label probability mass; the subset of domains whose expert is >= 80% accurate.

Known limitations, stated in advance: same toy benchmark as cash_scaling.py (0.5B model,
synthetic domains, several experts at chance on held-out entities); accuracy can at best match
oracle routing, the claimed benefit is compute (shared prompt pass) and not needing a router;
no wall-clock measurement here -- cost is reported as token-forward counts.

Env: LB_DEV (default 0,1), LB_CONF (default 2,3), LB_RESULT, SMOKE=1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "track1-distillation-merging" / "src"))
from cash_scaling import domain_specs, first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402
from peft_merging import merge_peft_adapters  # noqa: E402

EXPERTS = HERE / "work" / "cash_scaling"
WORK = HERE / "work" / "cash_latebind"
SMOKE = os.environ.get("SMOKE") == "1"
DEV = [int(x) for x in os.environ.get("LB_DEV", "0,1").split(",")]
CONF = [int(x) for x in os.environ.get("LB_CONF", "2,3").split(",")]
if SMOKE:
    DEV, CONF = [0], [0]
RESULT = os.environ.get("LB_RESULT", "cash_latebind_smoke.json" if SMOKE else "cash_latebind.json")
KS, K_MAIN = [1, 3, 5], 3
MERGED = ["avg", "ta0.3", "ta0.5", "ta1.0", "ssvd"]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
N = 10

LowRank = dict  # module name -> (A [r, d_in], B*scale [d_out, r])


def load_lowrank(adapter_dir: Path) -> LowRank:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert not cfg.get("use_rslora") and not cfg.get("use_dora"), adapter_dir
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    out = {}
    for key, a in sd.items():
        if ".lora_A." not in key:
            continue
        b = sd[key.replace(".lora_A.", ".lora_B.")]
        name = key.split(".lora_A.")[0].removeprefix("base_model.model.")
        out[name] = (a.float().to(DEVICE), (b.float() * scale).to(DEVICE))
    return out


def combine(parts: list[tuple[LowRank, float]]) -> LowRank:
    """Exact weighted sum of LoRA updates, kept low-rank by concatenating the factors."""
    return {name: (torch.cat([p[name][0] for p, _ in parts], 0),
                   torch.cat([p[name][1] * w for p, w in parts], 1)) for name in parts[0][0]}


class Switch:
    """Adds PRE's LoRA update where mask is False and SUF's where mask is True ([B, T] bool)."""

    def __init__(self, model):
        self.pre: LowRank | None = None
        self.suf: LowRank | None = None
        self.mask: torch.Tensor | None = None
        self.n_hooks = 0
        for name, mod in model.named_modules():
            if name.split(".")[-1] in TARGETS and isinstance(mod, torch.nn.Linear):
                mod.register_forward_hook(self._hook(name))
                self.n_hooks += 1

    def set(self, pre: LowRank | None, suf: LowRank | None) -> None:
        self.pre, self.suf = pre, suf

    def _hook(self, name: str):
        def fn(_mod, inp, out):
            if self.pre is None and self.suf is None:
                return out
            x = inp[0]
            if self.pre is self.suf:
                a, b = self.pre[name]
                return out + (x @ a.T) @ b.T
            m = self.mask.unsqueeze(-1)
            if self.suf is not None:
                a, b = self.suf[name]
                out = out + ((x @ a.T) @ b.T) * m
            if self.pre is not None:
                a, b = self.pre[name]
                out = out + ((x @ a.T) @ b.T) * (~m)
            return out
        return fn


@torch.no_grad()
def free_gen(model, tok, sw: Switch, prompts: list[str], k: int, eos: set[int],
             max_new: int = 12, bs: int = 16) -> list[str]:
    """Greedy decode with a KV cache; the last k prompt tokens and all new tokens use SUF."""
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(DEVICE)
        B, T = enc["input_ids"].shape
        mask = torch.zeros(B, T, dtype=torch.bool, device=DEVICE)
        if k:
            mask[:, T - k:] = True
        sw.mask = mask
        att = enc["attention_mask"]
        o = model.model(input_ids=enc["input_ids"], attention_mask=att, use_cache=True)
        past = o.past_key_values
        nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
        toks = [nxt]
        done = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        sw.mask = torch.ones(B, 1, dtype=torch.bool, device=DEVICE)
        for _ in range(max_new - 1):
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
def label_scores(model, tok, sw: Switch, prompts: list[str], labels: list[str], k: int,
                 bs: int = 64) -> list[list[float]]:
    """scores[p][l] = sum log P(label l | prompt p); SUF covers the last k prompt tokens + label."""
    lab_ids = [tok(l, add_special_tokens=False)["input_ids"] for l in labels]
    rows = []
    for pi, p in enumerate(prompts):
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        rows.extend((pi, li, p_ids, l) for li, l in enumerate(lab_ids))
    scores = [[0.0] * len(labels) for _ in prompts]
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        L = max(len(p) + len(l) for _, _, p, l in chunk)
        ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.bool)
        rr, pp, tt = [], [], []
        for r, (_, _, p, l) in enumerate(chunk):
            n = len(p) + len(l)
            ids[r, :n] = torch.tensor(p + l)
            att[r, :n] = 1
            mask[r, max(0, len(p) - k):] = True
            for t, target in enumerate(l):
                rr.append(r)
                pp.append(len(p) + t - 1)
                tt.append(target)
        sw.mask = mask.to(DEVICE)
        h = model.model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).last_hidden_state
        ri, pi_, ti = (torch.tensor(v, device=DEVICE) for v in (rr, pp, tt))
        lp = torch.log_softmax(model.lm_head(h[ri, pi_]).float(), -1)
        vals = lp[torch.arange(len(tt), device=DEVICE), ti].cpu().tolist()
        for r, v in zip(rr, vals):
            pi, li, _, _ = chunk[r]
            scores[pi][li] += v
        del h, lp
    return scores


def argmax(xs: list[float]) -> int:
    return max(range(len(xs)), key=xs.__getitem__)


def logsumexp(xs: list[float]) -> float:
    return float(torch.logsumexp(torch.tensor(xs), 0))


def impl_check(tok, expert_dir: Path, prompts: list[str]) -> dict[str, float]:
    """Max |logit| gaps at the answer position; all three must be ~0 for the results to mean anything.
    peft_vs_hooks: PEFT expert vs the hook path (expert everywhere).
    mask_vs_shortcut: the masked two-adapter path with PRE == SUF vs the single-adapter path.
    cached_vs_recomputed: late-bound decoding with a KV cache vs recomputing the whole sequence
    with the same position mask (i.e. the mask really is "cache under PRE, continue under SUF")."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        m = load_model(expert_dir)
        ref = m(**enc).logits[:, -1].float().cpu()
        del m
        release_memory()
        base = load_model()
        sw = Switch(base)
        e = load_lowrank(expert_dir)
        head = lambda h: base.lm_head(h).float().cpu()  # noqa: E731
        sw.set(e, e)
        short = head(base.model(**enc).last_hidden_state[:, -1])
        B, T = enc["input_ids"].shape
        sw.set(e, dict(e))
        sw.mask = (torch.arange(T, device=DEVICE)[None, :] % 2 == 0).expand(B, T)
        masked = head(base.model(**enc).last_hidden_state[:, -1])

        ids = tok(prompts[0], return_tensors="pt")["input_ids"].to(DEVICE)
        T0 = ids.shape[1]
        sw.set(None, e)
        mask = torch.zeros(1, T0, dtype=torch.bool, device=DEVICE)
        mask[:, T0 - K_MAIN:] = True
        sw.mask = mask
        o = base.model(input_ids=ids, use_cache=True)
        past, cached, seq = o.past_key_values, [head(o.last_hidden_state[:, -1])], ids
        for _ in range(3):
            nxt = cached[-1].argmax(-1).to(DEVICE)
            seq = torch.cat([seq, nxt[:, None]], 1)
            sw.mask = torch.ones(1, 1, dtype=torch.bool, device=DEVICE)
            o = base.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past = o.past_key_values
            cached.append(head(o.last_hidden_state[:, -1]))
        full = torch.zeros(1, seq.shape[1], dtype=torch.bool, device=DEVICE)
        full[:, T0 - K_MAIN:] = True
        sw.mask = full
        h = base.model(input_ids=seq).last_hidden_state
        recomputed = [head(h[:, T0 - 1 + j]) for j in range(4)]
        out = {"peft_vs_hooks": float((ref - short).abs().max()),
               "mask_vs_shortcut": float((short - masked).abs().max()),
               "cached_vs_recomputed": max(float((a - b).abs().max()) for a, b in zip(cached, recomputed)),
               "logit_scale": float(ref.abs().max())}
        del base, sw, e, o, past, h
        release_memory()
    return out


def run_seed(seed: int, tok, eos: set[int]) -> dict:
    t0 = time.time()
    specs = domain_specs(seed)
    dirs = [EXPERTS / f"seed{seed}" / f"expert_{s['name']}" for s in specs]
    for d in dirs:
        assert (d / "adapter_model.safetensors").exists(), f"missing cached expert {d}"
    merged_dir = WORK / f"seed{seed}" / "merged_ssvd"
    if not (merged_dir / "adapter_model.safetensors").exists():
        merge_peft_adapters(dirs, merged_dir, method="symmetric_svd", target_rank=32,
                            energy_threshold=0.70, trim_density=0.85, scaling=1.0)
    gap = impl_check(tok, dirs[0], [chat(p) for p, _ in specs[0]["test"][:4]])
    print(f"  seed{seed} impl check (max |logit diff|): {gap}", flush=True)
    assert max(gap["peft_vs_hooks"], gap["mask_vs_shortcut"], gap["cached_vs_recomputed"]) < 5e-2, gap

    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(d) for d in dirs]
    pres: dict[str, LowRank | None] = {"base": None, "avg": combine([(e, 1.0 / N) for e in E]),
                                       "ssvd": load_lowrank(merged_dir)}
    for lam in (0.3, 0.5, 1.0):
        pres[f"ta{lam}"] = combine([(e, lam) for e in E])

    n_dom = 3 if SMOKE else N
    flags: dict[str, list[list[bool]]] = {}
    extra: dict[str, list] = {"prompt_tokens": [], "label_tokens": []}

    def put(key: str, d: int, f: list[bool]) -> None:
        flags.setdefault(key, [[] for _ in range(n_dom)])[d] = f

    for d in range(n_dom):
        s = specs[d]
        test = s["test"][:8] if SMOKE else s["test"]
        prompts, gold, labels = [chat(p) for p, _ in test], [g for _, g in test], s["labels"]
        extra["prompt_tokens"].append(sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts) / len(prompts))
        extra["label_tokens"].append(sum(len(tok(l, add_special_tokens=False)["input_ids"]) for l in labels) / len(labels))

        def free(k: int) -> list[bool]:
            outs = free_gen(model, tok, sw, prompts, k, eos)
            return [first_label(o, labels) == g for o, g in zip(outs, gold)]

        def cons(k: int) -> list[bool]:
            sc = label_scores(model, tok, sw, prompts, labels, k)
            return [labels[argmax(x)] == g for x, g in zip(sc, gold)]

        own, wrong = E[d], E[(d + 1) % N]
        for name, ad in [("own", own), *pres.items()]:           # one adapter everywhere
            sw.set(ad, ad)
            put(f"every:{name}:free", d, free(0))
            put(f"every:{name}:cons", d, cons(0))
        for name, ad in [("wrong", wrong), *pres.items()]:        # PRE cache -> own expert readout
            sw.set(ad, own)
            for k in KS:
                put(f"late:{name}:k{k}:free", d, free(k))
            put(f"late:{name}:k{K_MAIN}:cons", d, cons(K_MAIN))
        sw.set(own, None)                                         # reverse: expert cache, base readout
        put(f"rev:own->base:k{K_MAIN}:free", d, free(K_MAIN))
        put(f"rev:own->base:k{K_MAIN}:cons", d, cons(K_MAIN))

        # router-free: every expert scores its own labels over the shared cache; no domain id used
        for name, ad in [("full", "full"), *pres.items()]:
            best_lp = [(-1e30, -1, "")] * len(prompts)
            best_mass = [(-1e30, -1, "")] * len(prompts)
            for i in range(N):
                sw.set(E[i] if ad == "full" else ad, E[i])
                sc = label_scores(model, tok, sw, prompts, specs[i]["labels"], K_MAIN)
                for p, x in enumerate(sc):
                    j = argmax(x)
                    lab = specs[i]["labels"][j]
                    if x[j] > best_lp[p][0]:
                        best_lp[p] = (x[j], i, lab)
                    mass = logsumexp(x)
                    if mass > best_mass[p][0]:
                        best_mass[p] = (mass, i, lab)
            put(f"rf:{name}:maxlp", d, [b[2] == g for b, g in zip(best_lp, gold)])
            put(f"rf:{name}:maxlp:route_ok", d, [b[1] == d for b in best_lp])
            put(f"rf:{name}:mass", d, [b[2] == g for b, g in zip(best_mass, gold)])
            put(f"rf:{name}:mass:route_ok", d, [b[1] == d for b in best_mass])
        acc = lambda key: sum(flags[key][d]) / len(test)  # noqa: E731
        print(f"  seed{seed} {s['name']:<10} own={acc('every:own:free'):.2f} base->own={acc('late:base:k3:free'):.2f} "
              f"ssvd->own={acc('late:ssvd:k3:free'):.2f} ta0.3->own={acc('late:ta0.3:k3:free'):.2f} "
              f"ta1.0->own={acc('late:ta1.0:k3:free'):.2f} wrong->own={acc('late:wrong:k3:free'):.2f} "
              f"own->base={acc('rev:own->base:k3:free'):.2f} rf(ssvd)={acc('rf:ssvd:maxlp'):.2f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    del model, sw, E, pres
    release_memory()
    return {"domains": [s["name"] for s in specs[:n_dom]], "impl_check": gap,
            "flags": flags, **extra, "elapsed_s": time.time() - t0}


def pooled(runs: dict, seeds: list[int], key: str, keep=None) -> list[bool]:
    out = []
    for s in seeds:
        for d, f in enumerate(runs[s]["flags"][key]):
            if keep is None or keep(s, d):
                out.extend(f)
    return out


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    tail = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    print(f"device={DEVICE} dev={DEV} confirm={CONF} chat tail tokens={len(tail)} {tok.convert_ids_to_tokens(tail)}", flush=True)
    runs: dict[int, dict] = {}
    for s in sorted(set(DEV + CONF)):
        runs[s] = run_seed(s, tok, eos)
        save_json({"partial_seeds": sorted(runs), "per_seed": {str(k): v for k, v in runs.items()}},
                  RESULT.replace(".json", "_partial.json"))

    acc = lambda seeds, key, keep=None: (lambda f: sum(f) / len(f) if f else float("nan"))(pooled(runs, seeds, key, keep))  # noqa: E731
    dev_scores = {m: acc(DEV, f"late:{m}:k{K_MAIN}:free") for m in MERGED}
    star = max(dev_scores, key=dev_scores.get)

    P = lambda key: pooled(runs, CONF, key)  # noqa: E731
    own, base_l = P("every:own:free"), P(f"late:base:k{K_MAIN}:free")
    star_l, wrong_l = P(f"late:{star}:k{K_MAIN}:free"), P(f"late:wrong:k{K_MAIN}:free")
    star_c, rf = P(f"every:{star}:cons"), P(f"rf:{star}:maxlp")
    a = lambda f: sum(f) / len(f)  # noqa: E731
    c1, c2, c4 = compare("base->own", base_l, "own", own), compare("base->own", base_l, f"{star}->own", star_l), \
        compare("wrong->own", wrong_l, f"{star}->own", star_l)
    gap = a(own) - a(base_l)
    hyp = {
        "merged_star(selected on DEV)": star, "dev_selection_scores": dev_scores,
        "HL.1_base_cache_lossy(>=5pp,p<.05)": bool(gap >= 0.05 and c1["mcnemar_p"] < 0.05),
        "HL.2_merged_cache_recovers(p<.05,>=50%gap)": bool(a(star_l) > a(base_l) and c2["mcnemar_p"] < 0.05
                                                         and gap > 0 and (a(star_l) - a(base_l)) >= 0.5 * gap),
        "HL.3_near_oracle(-3pp)": bool(a(star_l) >= a(own) - 0.03),
        "HL.4_specific_vs_wrong_expert(p<.05)": bool(a(star_l) > a(wrong_l) and c4["mcnemar_p"] < 0.05),
        "HL.5_beats_merged_constrained(+5pp)": bool(a(star_l) >= a(star_c) + 0.05),
        "HL.6_router_free(-5pp)": bool(a(rf) >= a(own) - 0.05),
    }
    comparisons = {"HL.1": c1, "HL.2": c2, "HL.4": c4,
                   "HL.3": compare("own", own, f"{star}->own", star_l),
                   "HL.5": compare(f"{star} everywhere+constraint", star_c, f"{star}->own", star_l),
                   "HL.6": compare("own", own, f"router-free over {star}", rf)}

    keys = sorted(runs[CONF[0]]["flags"])
    learnable = lambda s, d: a(runs[s]["flags"]["every:own:free"][d]) >= 0.8  # noqa: E731
    table = {k: {"dev": acc(DEV, k), "confirm": prop(pooled(runs, CONF, k)),
                 "confirm_learnable_domains": acc(CONF, k, learnable)} for k in keys}

    T = sum(sum(runs[s]["prompt_tokens"]) for s in CONF) / sum(len(runs[s]["prompt_tokens"]) for s in CONF)
    g = 1 + sum(sum(runs[s]["label_tokens"]) for s in CONF) / sum(len(runs[s]["label_tokens"]) for s in CONF)
    cost = {"mean_prompt_tokens": T, "mean_answer_tokens(label+eos)": g, "k": K_MAIN,
            "token_forwards_one_expert": T + g,
            f"token_forwards_all_{N}_experts_separately": N * (T + g),
            f"token_forwards_all_{N}_experts_shared_cache": (T - K_MAIN) + N * (K_MAIN + g),
            "ratio_shared_over_separate": ((T - K_MAIN) + N * (K_MAIN + g)) / (N * (T + g))}

    ref = {}
    for name in ("cash_scaling.json", "cash_scaling_confirm.json"):
        p = HERE / "results" / name
        if p.exists():
            d = json.loads(p.read_text())
            for s, r in d["per_seed"].items():
                row = r["by_N"]["symmetric_svd:10"]
                ref[s] = {k: row[k] for k in ("merged", "merged_constrained", "cash", "oracle")}

    report = {"dev_seeds": DEV, "confirm_seeds": CONF, "k_main": K_MAIN, "hypotheses": hyp,
              "comparisons_confirm": comparisons, "table": table, "cost_token_forwards": cost,
              "reference_cash_scaling_ssvd_N10": ref, "smoke": SMOKE,
              "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        if k.endswith(":free") or k.startswith("rf:"):
            print(f"  {k:<32} dev={table[k]['dev']:.3f} confirm={table[k]['confirm']['rate']:.3f} "
                  f"learnable={table[k]['confirm_learnable_domains']:.3f}")
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
