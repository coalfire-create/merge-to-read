# R0 — is the 7B classification benchmark saturated? (written 2026-11-30, before the number exists; exploratory)

Question: the 7B classification run has no "adapter needed" gate (the generative suite has one). If the base model
alone, decoded under each dataset's own label set, is already close to the experts, the 7B "reversal" (constrained
RegMean model ahead of router-free selection) may be a ceiling effect of the benchmark rather than a property of merging.
Script: r0_base_saturation.py (new; registered scripts unchanged). Model: Qwen2.5-7B-Instruct bf16, CUDA, no adapter.
Data: data/cash_real.json, same 8 datasets, same first 200 test items, same prompts and label sets (label_scores, k=0).
Comparison: per dataset, base constrained accuracy vs the own-expert accuracy averaged over seeds 0 and 1 of
cash_regmean_real_Qwen2.5-7B-Instruct.json (per_dataset of the registered run).
Reading rule (fixed now): a dataset is "saturated" if base-constrained >= own - 3pp.
  >= 6 of 8 saturated  -> the paper states that the 7B classification benchmark is near saturation and the reversal
                          must be read as (at least partly) a ceiling effect, not as a property of merging.
  <= 5 of 8            -> the benchmark still needs the adapters at 7B; the reversal stands as reported.
Exploratory: not part of any registered hypothesis; reported as such.
