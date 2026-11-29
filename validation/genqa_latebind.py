"""GENQA-LB: does a shared merged prompt cache beat the merged model when there is NO label set?

Owned by the paper-support session; requested by the user ("Add it", 2026-11-14) after
cash_regmean_union.json showed that on classification a RegMean merge decoded under the union of all
label sets ties the shared cache (78.6 vs 78.1) -- a label constraint routes for free there.  The
paper's remaining claim for the shared cache is "no enumerable label set needed", which no earlier
experiment tests.  This one does: six generative tasks whose answers are open spans / entity lists.

Data: data/genqa.json (genqa_data.py; read-only here).  squad, korquad, klue_mrc (extractive QA),
conll_org, wikiann_per, klue_loc (entity listing); each with its own output format
("ANS: x", "정답 → x", "[[x]]", "ORG=a|b", "PER: a; b", "장소{a, b}").  Per task: train 200,
unlab 100 (labels never used), test 200.  Prompts <= 250 tokens.
Experts: one LoRA per task, r=16 on q/k/v/o, 3 epochs, lr 3e-4, common.train_lora_lean
(micro_batch 2) -- the cash_real expert recipe.  Expert training seeds 0, 1, 2 (data fixed).
Merges (all built from the experts' weights only, no labels):
  avg   exact average of the 6 LoRA updates
  rm    RegMean on the LoRA updates, alpha 0.9, Gram matrices from each expert reading its own
        UNLABELED prompts (cash_regmean_cache.cache_matching_merge, imported unchanged)
Late binding: cash_latebind.Switch / free_gen imported unchanged; prefix under PRE, the last k=3
prompt tokens (the assistant header) and all generated tokens under the task's own expert.
Greedy decoding, 48 new tokens, generation batch 8.
Prompt order: instruction, then passage/sentence, then the question (QA).  With k=3 the expert reads
only the assistant header, so the question itself is inside the cached prefix encoded by PRE -- the
hard and honest case for a shared-document cache.  train / unlab / test are disjoint (genqa_data.py).

Scoring (fixed before any run).  Normalise = lower-case, drop punctuation, drop English articles,
collapse whitespace; Korean particles are NOT stripped (a span with an extra particle is wrong).
List tasks use order-insensitive set equality of normalised items.
STRICT (primary): the first output line fully matches the task's own format regex AND the parsed content equals gold (QA: normalised span equal; lists: equal sets of
normalised items).  LENIENT: content parsed with the task's format if it matches, else with any of
the six formats, else the whole first line (split on , ; | for list tasks); same equality.
F1: token-level F1 between normalised predicted content and gold content (SQuAD style).
FORMAT-VALID: first line matches the task's own format.

Conditions per task (free generation):
  own              the task's expert reads everything                (= oracle routing)
  base/avg/rm      that model everywhere (no expert)                 (the merged model alone)
  base/avg/rm->own prefix under PRE, own expert on the last 3 tokens + answer
  wrong->own       prefix under the next task's expert               (control)

Seeds: 0 = DEV (used only for the task gate below), 1 and 2 = CONFIRM (all verdicts).
TASK GATE (vacuous-expert guard, decided on DEV seed 0 only): a task enters the confirmatory pool
only if LENIENT(own) - LENIENT(base everywhere) >= 10pp (content knowledge the expert adds beyond the
base model, ignoring format).  If fewer than 3 of 6 tasks pass, the experiment is declared
uninformative and no HQ verdict is reported as a result.
PRE-REGISTERED HYPOTHESES (v2, revised after peer review before any non-smoke run; v1's smoke was
stopped unread.  Pooled over CONFIRM seeds 1,2 x gated tasks x 200 paired items; exact McNemar on
STRICT; EM-type metrics registered, F1 descriptive):
  HQ.1  The shared cache beats the merged model where no label constraint exists:
        STRICT(rm->own) > STRICT(rm everywhere), p < 0.05.
  HQ.2  Near-lossless: STRICT(rm->own) >= STRICT(own) - 3pp.
  HQ.3  A merged encoder beats a base cache: STRICT(rm->own) > STRICT(base->own), p < 0.05.
  HQ.4  The same holds for a plain average: STRICT(avg->own) > STRICT(avg everywhere), p < 0.05.
  Honesty lines (registered, reported alongside):
  H0.a  RegMean alone solves it: STRICT(rm everywhere) >= STRICT(own) - 3pp  -> the cache adds nothing.
  H0.b  The benchmark does not need adapters: LENIENT(base everywhere) >= LENIENT(own) - 3pp.
  Reading the outcome, stated in advance:
    - HQ.1 holds: the "no enumerable label set needed" claim is supported; this becomes the paper's
      accuracy argument for the shared cache over the best merge.
    - HQ.1 fails with rm everywhere within 3pp of own: RegMean alone is enough for these tasks; the
      shared cache has no accuracy role over a good merge, and the paper must say so.
    - rm->own beats rm everywhere on STRICT but not on LENIENT: the merge's loss is format only;
      report it as interface damage (consistent with cash_mech), not as lost content.
  Reported, not hypotheses: LENIENT, F1, FORMAT-VALID, per-task tables, base everywhere, the
  wrong-expert control, cost in prompt-token forwards.
Known limitations stated in advance: 0.5B model; short clipped contexts (<= 250 tokens); entity
tasks share source corpora with public pretraining data; no router-free selector here (no label
mass exists to select by -- a generative selector is future work); experts are weak on some tasks.

Env: GQ_DEV (default 0), GQ_CONF (default 1,2), GQ_RESULT, SMOKE=1 (3 tasks, 16 train items, 1 epoch,
12 test items, seed 0 used as both DEV and CONFIRM -- code-path test only).
"""

from __future__ import annotations

import json
import os
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cash_latebind import Switch, combine, free_gen, load_lowrank  # noqa: E402
from cash_regmean_cache import cache_matching_merge  # noqa: E402
from common import DEVICE, chat, compare, load_model, load_tokenizer, prop, release_memory, save_json, train_lora_lean  # noqa: E402

DATA = HERE / "data" / "genqa.json"
SMOKE = os.environ.get("SMOKE") == "1"
WORK = HERE / "work" / ("genqa_smoke" if SMOKE else "genqa")
DEV = [0] if SMOKE else [int(x) for x in os.environ.get("GQ_DEV", "0").split(",")]
CONF = [0] if SMOKE else [int(x) for x in os.environ.get("GQ_CONF", "1,2").split(",")]
SEEDS = list(dict.fromkeys(DEV + CONF))
RESULT = os.environ.get("GQ_RESULT", "genqa_latebind_smoke.json" if SMOKE else "genqa_latebind.json")
K, MAX_NEW = 3, 48
N_TEST = 12 if SMOKE else 200

FMT = {  # task -> (regex on the stripped first line, list separator or None)
    "squad": (r"ANS:\s*(.+)", None),
    "korquad": (r"정답\s*→\s*(.+)", None),
    "klue_mrc": (r"\[\[(.+)\]\]", None),
    "conll_org": (r"ORG=(.+)", r"\|"),
    "wikiann_per": (r"PER:\s*(.+)", r";"),
    "klue_loc": (r"장소\{(.+)\}", r","),
}
PUNCT = set(string.punctuation) | set("·…“”‘’「」『』")


def norm(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def parse(line: str, task: str):
    rx, sep = FMT[task]
    m = re.fullmatch(rx, line.strip())
    if not m:
        return None
    body = m.group(1).strip()
    return [norm(x) for x in re.split(sep, body) if norm(x)] if sep else [norm(body)]


def score(out: str, task: str, gold: list[str]) -> dict:
    line = out.strip().split("\n")[0] if out.strip() else ""
    g = sorted({norm(x) for x in gold})
    own = parse(line, task)
    strict = own is not None and sorted(set(own)) == g
    pred = own
    if pred is None:
        for t in FMT:
            pred = parse(line, t)
            if pred is not None:
                break
    if pred is None:
        pred = [norm(x) for x in re.split(r"[,;|]", line) if norm(x)] if FMT[task][1] else [norm(line)]
    lenient = sorted(set(pred)) == g
    pt, gt = " ".join(pred).split(), " ".join(g).split()
    common = sum((Counter(pt) & Counter(gt)).values())
    f1 = 0.0 if not common else 2 * common / (len(pt) + len(gt))
    return {"strict": strict, "lenient": lenient, "f1": f1, "valid": own is not None}


def expert_dir(seed: int, d: dict) -> Path:
    p = WORK / f"seed{seed}" / f"expert_{d['name']}"
    if not (p / "adapter_model.safetensors").exists():
        items = d["train"][:16] if SMOKE else d["train"]
        train_lora_lean([(f"{d['instruction']}\n{r['x']}", r["y"]) for r in items], p, seed=seed,
                        epochs=1 if SMOKE else 3, lr=3e-4, r=16, micro_batch=2)
    return p


def run_seed(seed: int, tok, eos: set[int], tasks: list[dict]) -> dict:
    t0 = time.time()
    dirs = [expert_dir(seed, d) for d in tasks]
    print(f"  seed{seed} experts ready [{time.time() - t0:.0f}s]", flush=True)
    model = load_model()
    sw = Switch(model)
    E = [load_lowrank(p) for p in dirs]
    specs = [{"unlab": [(f"{d['instruction']}\n{r['x']}", None) for r in (d["unlab"][:8] if SMOKE else d["unlab"])]} for d in tasks]
    rm, info = cache_matching_merge(model, tok, sw, E, specs)
    print(f"  seed{seed} RegMean built from {info['gram_tokens']} unlabeled prompt tokens [{time.time() - t0:.0f}s]", flush=True)
    pres = {"base": None, "avg": combine([(e, 1.0 / len(E)) for e in E]), "rm": rm}
    res: dict[str, list[list[dict]]] = {}
    ptoks = []

    def put(key, di, outs, d, test):
        res.setdefault(key, [[] for _ in tasks])[di] = [dict(score(o, d["name"], r["content"]), out=o[:120]) for o, r in zip(outs, test)]

    for di, d in enumerate(tasks):
        test = d["test"][:N_TEST]
        prompts = [chat(f"{d['instruction']}\n{r['x']}") for r in test]
        ptoks.append(sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts) / len(prompts))
        own, wrong = E[di], E[(di + 1) % len(E)]
        def gen(pre, suf, k):
            sw.set(pre, suf)
            return free_gen(model, tok, sw, prompts, k, eos, max_new=MAX_NEW, bs=8)

        put("own", di, gen(own, own, 0), d, test)
        for name, ad in pres.items():
            put(f"every:{name}", di, gen(ad, ad, 0), d, test)
            put(f"late:{name}", di, gen(ad, own, K), d, test)
        put("late:wrong", di, gen(wrong, own, K), d, test)
        a = lambda key: sum(x["strict"] for x in res[key][di]) / len(test)  # noqa: E731
        print(f"  seed{seed} {d['name']:<12} STRICT own={a('own'):.3f} rm={a('every:rm'):.3f} rm->own={a('late:rm'):.3f} "
              f"avg={a('every:avg'):.3f} avg->own={a('late:avg'):.3f} base->own={a('late:base'):.3f} wrong->own={a('late:wrong'):.3f} "
              f"| ex own={res['own'][di][0]['out']!r} rm={res['every:rm'][di][0]['out']!r} [{time.time() - t0:.0f}s]", flush=True)
    del model, sw, E, pres, rm
    release_memory()
    return {"tasks": [d["name"] for d in tasks], "results": res, "prompt_tokens": ptoks, "merge_info": info,
            "elapsed_s": time.time() - t0}


def main() -> None:
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    tasks = json.loads(DATA.read_text())
    if SMOKE:
        tasks = [tasks[0], tasks[2], tasks[4]]
    print(f"device={DEVICE} seeds={SEEDS} tasks={[d['name'] for d in tasks]}", flush=True)
    runs = {}
    for s in SEEDS:
        runs[s] = run_seed(s, tok, eos, tasks)
        save_json({"per_seed": {str(k): v for k, v in runs.items()}}, RESULT.replace(".json", "_partial.json"))

    names = runs[SEEDS[0]]["tasks"]
    acc = lambda f: sum(f) / len(f) if f else float("nan")  # noqa: E731
    T_ = lambda key, m, seeds, ti: [x[m] for s in seeds for x in runs[s]["results"][key][ti]]  # noqa: E731
    gate = {n: acc(T_("own", "lenient", DEV, i)) - acc(T_("every:base", "lenient", DEV, i)) for i, n in enumerate(names)}
    gated = [i for i, n in enumerate(names) if gate[n] >= 0.10]
    informative = len(gated) >= 3
    pool = gated if informative else list(range(len(names)))  # uninformative: comparisons are descriptive only, all HQ false
    P = lambda key, m="strict", seeds=CONF, idx=None: [x for i in (pool if idx is None else idx) for x in T_(key, m, seeds, i)]  # noqa: E731
    comps = {"HQ.1": compare("rm everywhere", P("every:rm"), "rm->own", P("late:rm")),
             "HQ.2": compare("own", P("own"), "rm->own", P("late:rm")),
             "HQ.3": compare("base->own", P("late:base"), "rm->own", P("late:rm")),
             "HQ.4": compare("avg everywhere", P("every:avg"), "avg->own", P("late:avg")),
             "lenient_rm->own_vs_rm": compare("rm everywhere", P("every:rm", "lenient"), "rm->own", P("late:rm", "lenient")),
             "all_tasks_HQ.1(descriptive)": compare("rm everywhere", P("every:rm", idx=range(len(names))), "rm->own", P("late:rm", idx=range(len(names))))}
    hyp = {"informative(>=3 gated tasks)": informative,
           "HQ.1_shared_cache_beats_merged_model(p<.05)": bool(informative and acc(P("late:rm")) > acc(P("every:rm")) and comps["HQ.1"]["mcnemar_p"] < 0.05),
           "HQ.2_near_lossless(-3pp)": bool(informative and acc(P("late:rm")) >= acc(P("own")) - 0.03),
           "HQ.3_merged_encoder_beats_base_cache(p<.05)": bool(informative and acc(P("late:rm")) > acc(P("late:base")) and comps["HQ.3"]["mcnemar_p"] < 0.05),
           "HQ.4_avg_cache_beats_avg_model(p<.05)": bool(informative and acc(P("late:avg")) > acc(P("every:avg")) and comps["HQ.4"]["mcnemar_p"] < 0.05),
           "H0.a_regmean_alone_solves(rm>=own-3pp)": bool(acc(P("every:rm")) >= acc(P("own")) - 0.03),
           "H0.b_no_adapters_needed(base_lenient>=own-3pp)": bool(acc(P("every:base", "lenient")) >= acc(P("own", "lenient")) - 0.03)}
    keys = sorted(runs[SEEDS[0]]["results"])
    table = {k: {m: {"confirm_gated": acc(P(k, m)),
                     "per_task_confirm": {n: acc(T_(k, m, CONF, i)) for i, n in enumerate(names)},
                     "per_task_dev": {n: acc(T_(k, m, DEV, i)) for i, n in enumerate(names)}}
                 for m in ("strict", "lenient", "f1", "valid")} for k in keys}
    Tm = sum(sum(runs[s]["prompt_tokens"]) for s in SEEDS) / sum(len(runs[s]["prompt_tokens"]) for s in SEEDS)
    report = {"dev": DEV, "confirm": CONF, "k": K, "gate": gate, "gated_tasks": [names[i] for i in gated],
              "hypotheses": hyp, "comparisons": comps, "table": table,
              "cost": {"mean_prompt_tokens": Tm, "shared_cache_all_experts": (Tm - K) + len(names) * K, "separate_all_experts": len(names) * Tm},
              "smoke": SMOKE, "per_seed": {str(k): v for k, v in runs.items()}}
    print(json.dumps(hyp, indent=1))
    print("gate (DEV lenient own - base):", {n: round(v, 3) for n, v in gate.items()}, "-> gated", report["gated_tasks"])
    for k in keys:
        print(f"  {k:<12} " + " ".join(f"{m}={table[k][m]['confirm_gated']:.3f}" for m in ("strict", "lenient", "f1", "valid")))
    print("saved", save_json(report, RESULT))


if __name__ == "__main__":
    main()
