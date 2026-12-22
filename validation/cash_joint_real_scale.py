"""JOINT-1.5B: the multi-task LoRA baseline (cash_joint_real.py, UNCHANGED, hash c1dfa358) on Qwen2.5-1.5B.

Why: the paper's limitation 8 -- a jointly trained LoRA was compared at 0.5B only.  At 1.5B the RegMean
cache equals the experts (83.3 vs 83.3, cash_regmean_real_scale.py), so the question a reviewer asks first is
whether one LoRA trained on the pooled data of all eight datasets is as accurate or better there.

Registered 2026-12-22, after the 0.5B joint result was seen (own 76.1, rm->own 74.8, router_free(rm) 74.4,
joint free 73.5, joint->own 73.8; HJ.1 held, HJ.2 and HJ.3 no significant difference) and the 1.5B RegMean
result was seen (own 83.3, rm->own 83.3, router_free(rm) 82.7), and before any 1.5B joint number existed.

Implementation: this file only (1) points the expert cache at the 1.5B work directory of
cash_regmean_real_scale.py, so the SAME 1.5B experts (seeds 0,1, already trained) are reused and nothing is
retrained, (2) gives the joint LoRA its own model-specific work directory, (3) casts adapters to the model
dtype inside Switch.set (the identical _cast/_set patch of cash_regmean_real_scale.py and
genqa_latebind_scale.py), (4) names the result after the model, then calls cash_joint_real.main().
Same data, test items, k = 3, decoding, merge (alpha 0.9, 64 unlabeled prompts per dataset), joint recipe
(rank 16 on q/k/v/o, scaling 32, AdamW lr 3e-4, 3 epochs, micro-batch 2, 1,600 pooled items), seeds 0,1.
bf16 weights, fp32 LoRA parameters during training (as for the 1.5B experts).

Hypotheses: HJ.1-HJ.3 of cash_joint_real.py, verbatim, same thresholds, Holm over HJ.2 and HJ.3:
  HJ.1  acc(joint:free) >= acc(own) - 3pp.
  HJ.2  router_free(rm) vs joint:free, two-sided exact McNemar.
  HJ.3  joint->own vs rm->own, two-sided exact McNemar.
Predictions for 1.5B, written before the run:
  P1  HJ.1 holds; joint:free within about 1-2 points of own (0.5B: -2.6; the larger model learns eight short
      label formats more easily).
  P2  HJ.2: no significant difference, point estimate between -1.5 and +1.0 (router_free(rm) - joint).  If the
      joint model is significantly ahead, late binding has no accuracy case at 1.5B when data can be pooled;
      that is reported as a boundary, not hidden.
  P3  HJ.3: no significant difference (|diff| <= 1 point): with the expert re-reading k = 3 tokens, a trained
      and a training-free encoder should be close once both are near the expert.
  P4  KLUE-NLI, reported separately as before: the joint LoRA is not worse there than the expert by more than
      5 points (0.5B experts were at chance; the 1.5B expert is at 76.5).
Reading fixed in advance: P2 failing in the joint model's favour (joint significantly ahead) strengthens the
paper's existing boundary sentence ("for experts that cannot be co-trained") and is added to the abstract.
P2 failing in the cache's favour would be reported as a 1.5B-only observation, not as a general advantage.

Env: RESEARCH_MODEL_PATH (required, the 1.5B model), RESEARCH_DTYPE (default bfloat16), JR_SEEDS, SMOKE=1.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("RESEARCH_DTYPE", "bfloat16")
MODEL = os.environ.get("RESEARCH_MODEL_PATH", "")
assert MODEL and "0.5b" not in MODEL.lower(), "set RESEARCH_MODEL_PATH to the larger model"
TAG = Path(MODEL).name
SMOKE = os.environ.get("SMOKE") == "1"
os.environ["JR_RESULT"] = f"cash_joint_real_{TAG}{'_smoke' if SMOKE else ''}.json"

import cash_latebind as LB  # noqa: E402
import cash_latebind_real as LR  # noqa: E402
import cash_joint_real as JR  # noqa: E402
from common import DTYPE, MODEL_PATH  # noqa: E402

LR.SHARED = HERE / "work" / "__no_shared_experts_for_this_model__"
LR.WORK = HERE / "work" / f"cash_real_scale_{TAG}{'_smoke' if SMOKE else ''}"
JR.WORK = HERE / "work" / f"cash_joint_real_scale_{TAG}{'_smoke' if SMOKE else ''}"


def _cast(self, ad):
    if ad is None:
        return None
    cache = self.__dict__.setdefault("_cast_cache", {})
    if id(ad) not in cache:                      # keep `ad` alive so its id is never reused
        cache[id(ad)] = (ad, {n: (a.to(DTYPE), b.to(DTYPE)) for n, (a, b) in ad.items()})
    return cache[id(ad)][1]


def _set(self, pre, suf) -> None:
    self.pre, self.suf = _cast(self, pre), _cast(self, suf)   # same object in -> same object out


LB.Switch.set = _set

if __name__ == "__main__":
    assert (LR.WORK / "seed0").exists() or SMOKE, f"1.5B experts not found in {LR.WORK}"
    print(f"model={MODEL_PATH} dtype={DTYPE} experts->{LR.WORK} joint->{JR.WORK} result={os.environ['JR_RESULT']}", flush=True)
    JR.main()
