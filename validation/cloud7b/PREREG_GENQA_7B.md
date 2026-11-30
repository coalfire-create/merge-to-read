# 7B generative suite — registration (written 2026-11-30, before any 7B generative number exists)

Script: ../genqa_latebind.py, UNCHANGED (sha256 fd1dfa26..., recorded in PREREG_HASHES.txt on 2026-11-14).
Data: ../data/genqa.json, UNCHANGED (sha256 7586397b..., recorded 2026-11-14).
Model: Qwen/Qwen2.5-7B-Instruct, bfloat16 weights, fp32 LoRA parameters during training (common.py),
one NVIDIA L4 (CUDA). Env: RESEARCH_MODEL_PATH=<7B path>, RESEARCH_DTYPE=bfloat16, RESEARCH_DEVICE=cuda,
GQ_DEV=0, GQ_CONF=1,2 (the script defaults), GQ_RESULT=genqa_latebind_Qwen2.5-7B-Instruct.json.
Same six tasks, same expert recipe (200 items, 3 epochs, r=16, lr=3e-4), k=3, alpha=0.9, greedy, 48 new
tokens. Nothing re-tuned.

Imported module deviation (declared in advance): cash_regmean_cache.py carries the memory-only changes made
for the 7B classification run (Gram accumulation on CPU, merged deltas stored in the run dtype, shared
identity matrices). The values are those the original code produces after its own cast; the module has no
recorded hash.

Hypotheses: the task gate, HQ.1-HQ.4 and the honesty lines H0.a/H0.b of genqa_latebind.py, verbatim, same
thresholds, gate on DEV seed 0, verdicts on CONFIRM seeds 1,2.

Predictions (stated now, judged on pooled STRICT over gated tasks x confirm seeds):
  G1  HQ.2 (rm->own within 3pp of own) holds.                              Prediction: holds.
  G2  HQ.1 (rm->own > rm everywhere, p<0.05). At 0.5B the margin was +15.0. At 7B on classification the
      RegMean model in free generation was only 2.9 points behind the experts.
      Prediction: uncertain; margin much smaller than 0.5B. If HQ.1 fails, or holds with H0.a also true
      (rm everywhere within 3pp of own), the paper states that at 7B a merge alone is enough for these
      generative tasks and the shared cache has no accuracy role over it.
  G3  If rm->own beats rm everywhere on STRICT but not on LENIENT, the remaining loss of the merge is format
      only (interface damage), reported as such.
Decision rule for the paper: every outcome above is reported in the next revision, including failures.
A SMOKE=1 run (code path only, 3 tasks, 12 test items) precedes the full run; its numbers are not used.

Addendum (2026-11-30, before any 7B generative number exists, after an independent review of the run plan):
- Runner deviation: the registered script cannot run in bf16 as is (hook path multiplies bf16 activations by
  fp32 LoRA factors). It is run through genqa_latebind_scale.py, a thin wrapper with the identical Switch.set
  dtype cast used by cash_regmean_real_scale.py for the 1.5B and 7B classification runs, which also sets
  GQ_RESULT. genqa_latebind.py and cash_latebind.py are not modified.
- Before the full run: (1) cash_latebind.impl_check on the 7B model / CUDA (impl_check_scale.py, using a smoke
  expert), gaps reported as measured; (2) a numerical check that the memory-only edit of cash_regmean_cache.py
  leaves the merge unchanged (check_merge_equiv.py, 0.5B fp32, pre-7B version vs current; max |diff| reported).
- Timing note: the G2 prediction above was written after the 7B classification results were known (a
  different experiment); it is not a blind prediction about classification.
