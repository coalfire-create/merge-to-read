"""FIDELITY-1.5B: how often does a shared prompt cache change the expert's own answer?

Origin (stated openly): on 2026-12-22 the stored outputs of the 0.5B and 7B generative suites were
re-read for a quantity never registered there -- the share of items whose ANSWER TEXT differs from the
expert that read everything itself.  EXPLORATORY numbers (confirm seeds 1,2, six tasks, 2,400 pairs):
  0.5B  RegMean cache 17.1  average cache 22.8  base cache 25.7  expert retrained with another seed 21-24
  7B    RegMean cache  5.4  average cache 11.8  base cache 15.2  expert retrained with another seed 14-16
while the STRICT accuracies of the three caches differ by at most 3 points (0.5B 66.3/64.7/63.4; 7B 76.6/75.5/74.9).  This script fixes the test of that
observation on a model whose generative suite has never been run: Qwen2.5-1.5B-Instruct (bf16).

Data generation: genqa_latebind_scale.py, UNCHANGED (hash a973835c...), i.e. the registered generative
suite: 6 tasks, 3 expert seeds (0 dev, 1 and 2 confirm), 200 test items, greedy, k = 3.
Definitions (fixed): answer = first output line, lower-cased, whitespace collapsed (outputs stored to 120
characters).  CHANGED(arm) = answer(arm) != answer(own), paired by item.  LOST(arm) = own STRICT-correct
and arm STRICT-wrong.  Pool = all six tasks x seeds 1,2 = 2,400 pairs; no task gate, as in the exploration.
Tests: exact McNemar on the paired flags; percentile bootstrap (10,000, rng 0) over the 12 seed x task cells.
A hypothesis HOLDS only if its Holm-corrected McNemar p < 0.05 (family FA.1-FA.4) AND its cluster 95% CI
excludes 0 in the stated direction.
  FA.1  CHANGED(late:rm) < CHANGED(late:base)
  FA.2  CHANGED(late:rm) < CHANGED(late:avg)
  FA.3  CHANGED(late:rm) < CHANGED(retrain), retrain = own(seed 2) against own(seed 1); the RegMean cache
        rate is paired as seed 1's flags against the same items' retrain flags (6 cells, 1,200 pairs)
  FA.4  LOST(late:rm) < LOST(late:base)
Reading fixed in advance: FA.1 fails -> the exploratory observation does not replicate and is reported as such,
not as a finding.  FA.1 holds but FA.4 fails -> the changes are neutral rewordings; say so.
Reported, not hypotheses: STRICT of every arm, CHANGED of every arm, per-task rates, GAINED, and the
NUMERICAL FLOOR (FLOOR=1): own re-generated with the test items in reverse order (same batch size, other batch
composition and padding), seeds 1,2; and own computed through the split path (prefix own, suffix own, k = 3).
A cache whose CHANGED rate is near the floor is indistinguishable from re-running the expert.

Usage: FLOOR=1 python fidelity_confirm.py   (model run, after the suite)   |   python fidelity_confirm.py  (analysis)
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TAG = os.environ.get("FID_TAG", "qwen2.5-1.5b-instruct")
SMOKE = os.environ.get("SMOKE") == "1"
RES = HERE / "results"
SRC = RES / f"genqa_latebind_{TAG}{'_smoke' if SMOKE else ''}.json"
FLOOR_F = RES / f"fidelity_floor_{TAG}{'_smoke' if SMOKE else ''}.json"
CONF = ["0"] if SMOKE else ["1", "2"]


def ans(s: str) -> str:
    return re.sub(r"\s+", " ", s[:120].strip().split("\n")[0].lower()).strip()


def floor() -> None:
    os.environ["RESEARCH_DTYPE"] = os.environ.get("RESEARCH_DTYPE", "bfloat16")
    import genqa_latebind_scale as S  # patches Switch.set exactly as in the suite
    GQ = S.GQ
    from common import chat, load_model, load_tokenizer, release_memory
    tok = load_tokenizer()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    tasks = json.loads(GQ.DATA.read_text())
    if SMOKE:
        tasks = [tasks[0], tasks[2], tasks[4]]
    out = {}
    for s in CONF:
        E = [GQ.load_lowrank(GQ.WORK / f"seed{s}" / f"expert_{d['name']}") for d in tasks]
        model = load_model()
        sw = GQ.Switch(model)
        out[s] = {"reverse": [], "split": []}
        for e, d in zip(E, tasks):
            P = [chat(f"{d['instruction']}\n{r['x']}") for r in d["test"][:GQ.N_TEST]]
            sw.set(e, e)
            rev = GQ.free_gen(model, tok, sw, P[::-1], 0, eos, max_new=GQ.MAX_NEW, bs=8)[::-1]
            sw.set(e, e)
            spl = GQ.free_gen(model, tok, sw, P, GQ.K, eos, max_new=GQ.MAX_NEW, bs=8)
            out[s]["reverse"].append([o[:120] for o in rev])
            out[s]["split"].append([o[:120] for o in spl])
            print("floor seed", s, d["name"], flush=True)
        del model, sw, E
        release_memory()
        FLOOR_F.write_text(json.dumps(out, ensure_ascii=False))


def analyse() -> dict:
    from scipy.stats import binomtest
    d = json.loads(SRC.read_text())["per_seed"]
    names = d[CONF[0]]["tasks"]
    nt = range(len(names))
    R = lambda s, a, i: d[s]["results"][a][i]  # noqa: E731
    chg = lambda a, S=CONF: [np.array([ans(x["out"]) != ans(y["out"]) for x, y in zip(R(s, "own", i), R(s, a, i))]) for s in S for i in nt]  # noqa: E731
    lost = lambda a, S=CONF: [np.array([x["strict"] and not y["strict"] for x, y in zip(R(s, "own", i), R(s, a, i))]) for s in S for i in nt]  # noqa: E731

    def test(A, B):  # A expected lower
        a, b = np.concatenate(A), np.concatenate(B)
        x, y = int((a & ~b).sum()), int((~a & b).sum())
        diff = np.array([q.mean() - p.mean() for p, q in zip(A, B)])
        bs = diff[np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))].mean(1)
        return {"a": float(a.mean()), "b": float(b.mean()), "b_minus_a": float(b.mean() - a.mean()),
                "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "only_a": x, "only_b": y,
                "p": 1.0 if x + y == 0 else float(binomtest(min(x, y), x + y).pvalue), "n": len(a),
                "cells_lower": int((diff > 0).sum()), "cells": len(diff)}

    arms = [a for a in d[CONF[0]]["results"] if a != "own"]
    T = {"FA.1": test(chg("late:rm"), chg("late:base")), "FA.2": test(chg("late:rm"), chg("late:avg")),
         "FA.4": test(lost("late:rm"), lost("late:base"))}
    if len(CONF) == 2:
        re_ = [np.array([ans(x["out"]) != ans(y["out"]) for x, y in zip(R("1", "own", i), R("2", "own", i))]) for i in nt]
        T["FA.3"] = test(chg("late:rm", ["1"]), re_)
    prev = 0.0
    for r, k in enumerate(sorted(T, key=lambda k: T[k]["p"])):
        prev = max(prev, min(1.0, (len(T) - r) * T[k]["p"]))
        T[k]["p_holm"] = prev
        T[k]["holds"] = bool(prev < 0.05 and T[k]["ci"][0] > 0)
    m = lambda F: float(np.concatenate(F).mean())  # noqa: E731
    rep = {"tests": T, "changed": {a: m(chg(a)) for a in arms}, "lost": {a: m(lost(a)) for a in arms},
           "strict": {a: float(np.mean([x["strict"] for s in CONF for i in nt for x in R(s, a, i)])) for a in ["own", *arms]},
           "changed_per_task": {a: {n: float(np.mean([chg(a)[j * len(names) + i].mean() for j in range(len(CONF))])) for i, n in enumerate(names)} for a in arms}}
    if FLOOR_F.exists():
        f = json.loads(FLOOR_F.read_text())
        rep["floor"] = {k: float(np.mean([ans(x["out"]) != ans(o) for s in CONF for i in nt for x, o in zip(R(s, "own", i), f[s][k][i])])) for k in ("reverse", "split")}
    return rep


if __name__ == "__main__":
    if os.environ.get("FLOOR") == "1":
        floor()
    else:
        rep = analyse()
        (RES / f"fidelity_{TAG}{'_smoke' if SMOKE else ''}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
