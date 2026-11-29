"""CASH-RC on real data, larger model: does the shared cache-matching cache survive at 1.5B?

Every late-binding result so far (cash_latebind*, cash_regmean*, genqa_latebind, cash_doccache,
cash_lbe) was obtained on ONE model, Qwen2.5-0.5B-Instruct.  This script re-runs the real-data
protocol of cash_regmean_real.py -- that module's run_seed/main, untouched -- on
Qwen2.5-1.5B-Instruct.  Same data/cash_real.json, same 8 datasets, same first 200 test items,
same expert recipe (cash_latebind_real.expert_dir: 200 items, 3 epochs, r=16, lr=3e-4), same
k = 3, same alpha = 0.9 closed-form merge from 64 unlabeled prompts per dataset, same seeds 0,1.
Nothing is re-tuned for the larger model.

Registered 2026-11-15 after the 0.5B real-data result was seen (own 76.1, rm->own 74.8,
avg->own 72.1, base->own 69.7, router-free 74.4, rm union-constrained 59.8) and before any
1.5B late-binding number existed.

Pre-registered hypotheses: HGR.1-HGR.5 and the honesty check of cash_regmean_real.py, reused
verbatim with the same thresholds, pooled over seeds x 8 datasets x 200 items, exact McNemar:
  HGR.1  acc(rm -> own) >= acc(own) - 3pp
  HGR.2  acc(rm -> own) > acc(base -> own), p < 0.05
  HGR.3  acc(rm -> own) > acc(avg -> own), p < 0.05
  HGR.4  router-free over the rm cache >= acc(own) - 5pp
  HGR.5  router-free over the rm cache > rm everywhere union-constrained, p < 0.05
  honesty check: rm everywhere (free) >= acc(own) - 5pp would mean RegMean alone suffices.
Reading the outcome, stated in advance:
  - HGR.1 + HGR.2 hold: the shared-cache result is not a 0.5B artefact (two model sizes, same
    family; still nothing about other families or > 1.5B).
  - HGR.1 holds, HGR.2 fails: at 1.5B a base cache is already good enough, so the merge is
    unnecessary at this size -- reported as such; it would mean the effect shrinks with scale.
  - HGR.1 fails: the 0.5B result does not transfer; the paper's claim is limited to 0.5B.
  A dataset whose own-expert accuracy is at chance (klue_nli at 0.5B) is reported, and the
  pooled comparison is also given without it, as a secondary number.

Registered limitations: bfloat16 weights (1.5B in float32 does not fit comfortably next to
activations on the 16GB machine) with fp32 LoRA parameters during training (common.py), so
dtype is confounded with size ACROSS models; every hypothesis here is a WITHIN-model paired
comparison, which that confound does not touch.  LoRA updates are applied in the model dtype
at inference (cast once per adapter; the 0.5B/float32 path is unchanged by construction).
Two seeds; one model family; short classification answers.

Implementation: this file only (1) points the expert cache at a model-specific work directory
so 0.5B and 1.5B adapters can never be mixed, (2) casts adapters to the model dtype inside
Switch.set, (3) names the result after the model, then calls cash_regmean_real.main().

Env: RESEARCH_MODEL_PATH (required, must not be the 0.5B default), RESEARCH_DTYPE (default
bfloat16), RCR_SEEDS (default 0,1), SMOKE=1.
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
os.environ["RCR_RESULT"] = f"cash_regmean_real_{TAG}{'_smoke' if SMOKE else ''}.json"

import cash_latebind as LB  # noqa: E402
import cash_latebind_real as LR  # noqa: E402
import cash_regmean_real as RR  # noqa: E402
from common import DTYPE, MODEL_PATH  # noqa: E402

LR.SHARED = HERE / "work" / "__no_shared_experts_for_this_model__"
LR.WORK = HERE / "work" / f"cash_real_scale_{TAG}{'_smoke' if SMOKE else ''}"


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
    print(f"model={MODEL_PATH} dtype={DTYPE} experts->{LR.WORK} result={os.environ['RCR_RESULT']}", flush=True)
    RR.main()
