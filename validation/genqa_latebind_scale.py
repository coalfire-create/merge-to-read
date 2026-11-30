"""Run the registered generative suite (genqa_latebind.py, UNCHANGED) on a larger model in bf16.

Same thin-wrapper approach as cash_regmean_real_scale.py: the hook path multiplies bf16 activations by
LoRA factors that load_lowrank returns in fp32, so Switch.set casts each adapter to the model dtype once
(the identical _cast/_set patch used for the 1.5B and 7B classification runs).  Nothing else changes:
same data, tasks, expert recipe, merges, k, decoding, scoring, hypotheses and seeds.
Result file: genqa_latebind_<model dir name>.json (GQ_RESULT is set before the registered script reads it).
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
os.environ["GQ_RESULT"] = f"genqa_latebind_{TAG}{'_smoke' if SMOKE else ''}.json"

import cash_latebind as LB  # noqa: E402
from common import DTYPE, MODEL_PATH  # noqa: E402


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

import genqa_latebind as GQ  # noqa: E402

if __name__ == "__main__":
    print(f"model={MODEL_PATH} dtype={DTYPE} result={os.environ['GQ_RESULT']}", flush=True)
    GQ.main()
