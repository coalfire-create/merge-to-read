"""CASH-PC: merged-adapter cache vs a PReCache-style per-expert low-rank K/V correction.

Why: PReCache (arXiv 2609.34054) shares a base (adapter-free) KV cache across LoRA agents and
adds a compact per-agent low-rank cache X.A_i, training-free, reporting ~-1.1 points on 8B
models.  It is the closest competitor to "use a merged adapter as the shared cache encoder"
(cash_latebind.py), so the two must be compared in the same setting.  This is OUR
re-implementation of the idea from the paper's description, not the authors' code: their
adapters are on q/v with r = 8; ours are on q/k/v/o with r = 16, so the correction is applied
to both K and V.

Setting: identical to cash_latebind.py (same cached experts, N = 10 toy domains, same test
items, k = 3 trailing prompt tokens re-read by the expert, free greedy generation, 12 tokens).
Conditions (answer always produced by the task's own expert E_d):
  own               expert everywhere (upper reference)
  base->own         base cache, nothing per expert                    [phase-1 mask path]
  base->own:handoff same thing through the two-pass cache path        [implementation check]
  kv(base)->own     base hidden states X; cached K, V replaced by X(W_k + dW_k^d), X(W_v + dW_v^d).
                    The prefix residual stream stays base (the correction is not propagated).
                    This is the PReCache-style baseline.  Per expert it stores X.A for k and v:
                    2 * r floats per layer per token (768 here) vs 6144 for a full KV cache.
  avg->own          merged (1/N average) adapter encodes the prefix, nothing per expert
  kv(avg)->own      hybrid: prefix stream under the merged adapter, then cached K, V get the
                    expert's own k/v update instead of the merged one (same per-expert storage
                    as kv(base))
  ssvd->own, kv(ssvd)->own   same two with the symmetric_svd merge (exploratory, as in phase 1)

Pre-registered before any run of this script.  What was already known when it was written:
phase-1 confirm results for own / base->own / avg->own / ssvd->own (78.9 / 60.9 / 70.1 / 72.1)
and a few dev lines of cash_regmean_cache.py; nothing about any kv(.) condition.  Verdicts on
confirm seeds 2, 3 (800 paired items), exact McNemar; k is fixed, no setting is tuned on dev.
  HP.1  The low-rank K/V correction helps here: acc(kv(base)->own) > acc(base->own), p < 0.05.
  HP.2  Zero per-expert storage costs no accuracy: acc(avg->own) >= acc(kv(base)->own) - 3pp.
  HP.3  The two are complementary: acc(kv(avg)->own) > acc(avg->own) AND > acc(kv(base)->own),
        both p < 0.05.
  HP.4  The hybrid is near-lossless: acc(kv(avg)->own) >= acc(own) - 3pp.
  Reading, fixed in advance: HP.2 fails with kv(base) ahead -> on accuracy the merged cache is
  dominated by a PReCache-style correction and its only remaining argument is storage; that
  must be said plainly.  HP.1 fails -> the K/V correction does not transfer to this setting
  (small model, decisive tokens at the prompt end, adapters on q/k/v/o), which then needs to be
  explained rather than claimed as a win.

Implementation checks (asserted, max |logit| gap at the answer position):
  lastlayer_exact  an adapter that only has last-layer k/v updates: base cache + patch must
                   equal running that adapter everywhere (exact identity; tests projection,
                   head reshape, RoPE on the key delta and cache injection)
  selfpatch_exact  prefix under E, patch "replace E's k/v by E's" must equal E everywhere
  handoff_vs_mask  two-pass cache path with no patch must equal the phase-1 mask path
  patch_effect     gap between patched and unpatched (reported; must be clearly non-zero)

Env: PC_DEV (default 0,1), PC_CONF (default 2,3), PC_RESULT, SMOKE=1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "track1-distillation-merging" / "src"))
from cash_latebind import Switch, combine, free_gen, load_lowrank  # noqa: E402
from cash_scaling import domain_specs, first_label  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json  # noqa: E402

EXPERTS = HERE / "work" / "cash_scaling"
SMOKE = os.environ.get("SMOKE") == "1"
DEV = [int(x) for x in os.environ.get("PC_DEV", "0,1").split(",")]
CONF = [int(x) for x in os.environ.get("PC_CONF", "2,3").split(",")]
if SMOKE:
    DEV, CONF = [0], [0]
RESULT = os.environ.get("PC_RESULT", "cash_precache_smoke.json" if SMOKE else "cash_precache.json")
K, N, MAX_NEW = 3, 10, 12


class Capture:
    """Records the input of every k_proj / v_proj (the layer's normalised hidden states)."""

    def __init__(self, model):
        self.on, self.x = False, {}
        for name, mod in model.named_modules():
            if name.split(".")[-1] in ("k_proj", "v_proj") and isinstance(mod, torch.nn.Linear):
                mod.register_forward_hook(self._hook(name))

    def _hook(self, name: str):
        def fn(_mod, inp, _out):
            if self.on:
                self.x[name] = inp[0]
        return fn


def _layer_kv(past, layer: int):
    if hasattr(past, "layers"):
        lay = past.layers[layer]
        return lay, "keys", "values"
    return None, past.key_cache, past.value_cache


@torch.no_grad()
def patch_cache(model, past, cap: Capture, new: dict, old: dict | None) -> None:
    """cached K, V += X (dW_new - dW_old) for k_proj and v_proj, X = captured prefix hidden states.
    The residual stream that produced X is left untouched (no propagation)."""
    hd = model.config.hidden_size // model.config.num_attention_heads
    for layer in range(len(model.model.layers)):
        out = {}
        for mod in ("k_proj", "v_proj"):
            name = f"model.layers.{layer}.self_attn.{mod}"
            x = cap.x[name]
            a, b = new[name]
            d = (x @ a.T) @ b.T
            if old is not None:
                a, b = old[name]
                d = d - (x @ a.T) @ b.T
            B, T, _ = d.shape
            out[mod] = d.view(B, T, -1, hd).transpose(1, 2)
        pos = torch.arange(out["k_proj"].shape[2], device=DEVICE)[None, :]
        cos, sin = model.model.rotary_emb(out["k_proj"], pos)
        dk, _ = apply_rotary_pos_emb(out["k_proj"], out["k_proj"], cos, sin)
        lay, kk, vv = _layer_kv(past, layer)
        if lay is not None:
            lay.keys = lay.keys + dk.to(lay.keys.dtype)
            lay.values = lay.values + out["v_proj"].to(lay.values.dtype)
        else:
            kk[layer] = kk[layer] + dk.to(kk[layer].dtype)
            vv[layer] = vv[layer] + out["v_proj"].to(vv[layer].dtype)


@torch.no_grad()
def prefill(model, sw: Switch, cap: Capture, ids, att, k: int, pre, suf, patch: bool):
    """Encode all but the last k prompt tokens under PRE; optionally give the cache SUF's k/v update."""
    T = ids.shape[1]
    sw.set(pre, pre)
    cap.on = True
    past = model.model(input_ids=ids[:, :T - k], attention_mask=att[:, :T - k], use_cache=True).past_key_values
    cap.on = False
    if patch:
        patch_cache(model, past, cap, suf, pre)
    cap.x = {}
    return past


@torch.no_grad()
def cache_gen(model, tok, sw: Switch, cap: Capture, prompts: list[str], k: int, pre, suf, patch: bool,
              eos: set[int], bs: int = 16) -> list[str]:
    """Two-pass decoding: prefix cache from `prefill`, then SUF reads the last k prompt tokens and
    generates greedily."""
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(DEVICE)
        ids, att = enc["input_ids"], enc["attention_mask"]
        B, T = ids.shape
        past = prefill(model, sw, cap, ids, att, k, pre, suf, patch)
        sw.set(suf, suf)
        o = model.model(input_ids=ids[:, T - k:], attention_mask=att, past_key_values=past, use_cache=True)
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


@torch.no_grad()
def impl_check(model, tok, sw: Switch, cap: Capture, e: dict, prompts: list[str]) -> dict[str, float]:
    last = len(model.model.layers) - 1
    keep = {f"model.layers.{last}.self_attn.k_proj", f"model.layers.{last}.self_attn.v_proj"}
    lastkv = {n: (a, b if n in keep else torch.zeros_like(b)) for n, (a, b) in e.items()}
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    ids, att = enc["input_ids"], enc["attention_mask"]
    B, T = ids.shape
    head = lambda h: model.lm_head(h[:, -1]).float().cpu()  # noqa: E731

    def full(ad):
        sw.set(ad, ad)
        return head(model.model(input_ids=ids, attention_mask=att).last_hidden_state)

    def via_cache(pre, suf, patch):
        past = prefill(model, sw, cap, ids, att, K, pre, suf, patch)
        sw.set(suf, suf)
        return head(model.model(input_ids=ids[:, T - K:], attention_mask=att, past_key_values=past, use_cache=True).last_hidden_state)

    ref_last, ref_own = full(lastkv), full(e)
    sw.set(None, e)
    mask = torch.zeros(B, T, dtype=torch.bool, device=DEVICE)
    mask[:, T - K:] = True
    sw.mask = mask
    ref_mask = head(model.model(input_ids=ids, attention_mask=att).last_hidden_state)
    gap = lambda x, y: float((x - y).abs().max())  # noqa: E731
    return {"lastlayer_exact": gap(ref_last, via_cache(None, lastkv, True)),
            "selfpatch_exact": gap(ref_own, via_cache(e, e, True)),
            "handoff_vs_mask": gap(ref_mask, via_cache(None, e, False)),
            "patch_effect_lastlayer": gap(ref_last, via_cache(None, lastkv, False)),
            "patch_effect_expert": gap(via_cache(None, e, True), via_cache(None, e, False)),
            "logit_scale": float(ref_own.abs().max())}


def run_seed(seed: int, tok, eos: set[int]) -> dict:
    t0 = time.time()
    specs = domain_specs(seed)
    dirs = [EXPERTS / f"seed{seed}" / f"expert_{s['name']}" for s in specs]
    for d in dirs:
        assert (d / "adapter_model.safetensors").exists(), f"missing cached expert {d}"
    model = load_model()
    sw, cap = Switch(model), Capture(model)
    E = [load_lowrank(d) for d in dirs]
    pres = {"base": None, "avg": combine([(e, 1.0 / N) for e in E])}
    ssvd = HERE / "work" / "cash_latebind" / f"seed{seed}" / "merged_ssvd"
    if (ssvd / "adapter_model.safetensors").exists():
        pres["ssvd"] = load_lowrank(ssvd)
    check = impl_check(model, tok, sw, cap, E[0], [chat(p) for p, _ in specs[0]["test"][:4]])
    print(f"  seed{seed} impl check {json.dumps({k: round(v, 5) for k, v in check.items()})}", flush=True)
    for key in ("lastlayer_exact", "selfpatch_exact", "handoff_vs_mask"):
        assert check[key] < 5e-2, f"implementation check failed: {key} = {check[key]}"
    assert check["patch_effect_expert"] > 10 * max(check["lastlayer_exact"], 1e-4), "the K/V patch has no effect"
    n_dom = 3 if SMOKE else N
    flags: dict[str, list[list[bool]]] = {}
    agree = []
    for d in range(n_dom):
        s = specs[d]
        test = s["test"][:8] if SMOKE else s["test"]
        prompts, gold, labels = [chat(p) for p, _ in test], [g for _, g in test], s["labels"]
        ok = lambda outs: [first_label(o, labels) == g for o, g in zip(outs, gold)]  # noqa: E731

        def put(key: str, f: list[bool]) -> None:
            flags.setdefault(key, [[] for _ in range(n_dom)])[d] = f

        sw.set(E[d], E[d])
        put("own", ok(free_gen(model, tok, sw, prompts, 0, eos, max_new=MAX_NEW)))
        sw.set(None, E[d])
        mask_out = free_gen(model, tok, sw, prompts, K, eos, max_new=MAX_NEW)
        put("base->own", ok(mask_out))
        hand_out = cache_gen(model, tok, sw, cap, prompts, K, None, E[d], False, eos)
        put("base->own:handoff", ok(hand_out))
        agree += [a == b for a, b in zip(mask_out, hand_out)]
        for name, ad in pres.items():
            if ad is not None:
                sw.set(ad, E[d])
                put(f"{name}->own", ok(free_gen(model, tok, sw, prompts, K, eos, max_new=MAX_NEW)))
            put(f"kv({name})->own", ok(cache_gen(model, tok, sw, cap, prompts, K, ad, E[d], True, eos)))
        a = lambda key: sum(flags[key][d]) / len(test)  # noqa: E731
        print(f"  seed{seed} {s['name']:<10} " + " ".join(f"{k}={a(k):.2f}" for k in flags) + f" [{time.time() - t0:.0f}s]", flush=True)
    agreement = sum(agree) / len(agree)
    assert agreement >= 0.99, f"cache path disagrees with mask path: {agreement:.3f}"
    del model, sw, cap, E, pres
    release_memory()
    return {"domains": [s["name"] for s in specs[:n_dom]], "impl_check": check, "handoff_mask_text_agreement": agreement,
            "flags": flags, "elapsed_s": time.time() - t0}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    print(f"device={DEVICE} dev={DEV} confirm={CONF} k={K}", flush=True)
    runs: dict[int, dict] = {}
    for s in sorted(set(DEV + CONF)):
        runs[s] = run_seed(s, tok, eos)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))

    pooled = lambda seeds, key: [f for s in seeds for dom in runs[s]["flags"][key] for f in dom]  # noqa: E731
    P = lambda key: pooled(CONF, key)  # noqa: E731
    a = lambda f: sum(f) / len(f)  # noqa: E731
    own, base, avg, kvb, kva = P("own"), P("base->own"), P("avg->own"), P("kv(base)->own"), P("kv(avg)->own")
    comps = {"HP.1": compare("base->own", base, "kv(base)->own", kvb),
             "HP.2": compare("kv(base)->own", kvb, "avg->own", avg),
             "HP.3a": compare("avg->own", avg, "kv(avg)->own", kva),
             "HP.3b": compare("kv(base)->own", kvb, "kv(avg)->own", kva),
             "HP.4": compare("own", own, "kv(avg)->own", kva),
             "own_vs_kv(base)": compare("own", own, "kv(base)->own", kvb)}
    hyp = {"HP.1_kv_correction_beats_base_cache(p<.05)": bool(a(kvb) > a(base) and comps["HP.1"]["mcnemar_p"] < 0.05),
           "HP.2_merged_cache_noninferior_to_kv_correction(-3pp)": bool(a(avg) >= a(kvb) - 0.03),
           "HP.3_hybrid_beats_both(p<.05)": bool(a(kva) > a(avg) and a(kva) > a(kvb)
                                                  and comps["HP.3a"]["mcnemar_p"] < 0.05 and comps["HP.3b"]["mcnemar_p"] < 0.05),
           "HP.4_hybrid_near_lossless(-3pp)": bool(a(kva) >= a(own) - 0.03)}
    keys = list(runs[CONF[0]]["flags"])
    learnable = lambda s, d: a(runs[s]["flags"]["own"][d]) >= 0.8  # noqa: E731
    sub = lambda key: [f for s in CONF for d, dom in enumerate(runs[s]["flags"][key]) if learnable(s, d) for f in dom]  # noqa: E731
    table = {k: {"dev": a(pooled(DEV, k)), "confirm": prop(P(k)), "confirm_learnable_domains": (a(sub(k)) if sub(k) else None)} for k in keys}
    r = 16
    layers = 24
    storage = {"kv_patch_floats_per_token_per_expert": 2 * r * layers, "full_kv_cache_floats_per_token": 2 * 128 * layers,
               "merged_cache_floats_per_token_per_expert": 0}
    report = {"dev_seeds": DEV, "confirm_seeds": CONF, "k": K, "hypotheses": hyp, "comparisons_confirm": comps, "table": table,
              "storage": storage, "smoke": SMOKE, "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1, ensure_ascii=False))
    for k in keys:
        print(f"  {k:<20} dev={table[k]['dev']:.3f} confirm={table[k]['confirm']['rate']:.3f} learnable={table[k]['confirm_learnable_domains']}")
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
