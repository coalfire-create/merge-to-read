# 7B scale run — registration (written 2026-11-29, before any 7B number exists)

Script: ../cash_regmean_real_scale.py, UNCHANGED (sha256 recorded in PREREG_HASHES.txt on 2026-11-15).
Model: Qwen/Qwen2.5-7B-Instruct, bfloat16 weights, fp32 LoRA parameters during training (common.py).
Env: RESEARCH_MODEL_PATH=<local path to Qwen2.5-7B-Instruct>, RESEARCH_DTYPE=bfloat16, RCR_SEEDS=0,1,
     RESEARCH_DEVICE=cuda.  Same data/cash_real.json, 8 datasets, first 200 test items, same expert recipe
     (200 items, 3 epochs, r=16, lr=3e-4), k=3, alpha=0.9, 64 unlabeled prompts per dataset.  Nothing re-tuned.

Hypotheses: HGR.1-HGR.5 and the honesty check of cash_regmean_real.py, verbatim, same thresholds.

Scale-trend predictions (stated now; judged on pooled 3,200 paired items):
  S1  HGR.1 holds at 7B (rm->own >= own - 3pp).                       Prediction: holds.
  S2  HGR.2 (rm->own > base->own, p<0.05).                             Prediction: uncertain; at 1.5B the
      base-cache gap shrank, so failure at 7B is plausible and would be reported as "a base cache is
      enough at 7B on short classification prompts".
  S3  HGR.5 margin (router-free minus union-constrained RegMean model): 0.5B +14.6, 1.5B +3.7.
      Prediction: margin <= +3.7 at 7B; a margin that is not significant is reported as the end of the
      advantage over a constrained merged model at this scale.
Decision rule for the paper: every outcome above is reported in the revision, including failures.
Hardware/dtype differ from the 0.5B (fp32, MPS) and 1.5B (bf16, MPS) runs; every hypothesis is a
within-model paired comparison, which that confound does not touch.  CUDA kernels may differ
numerically from MPS; the exactness check of late binding (cached vs recomputed logits) is re-run first.
