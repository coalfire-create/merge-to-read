# Merge to Read, Route to Speak — code and analysis

Merged LoRA adapters as a shared prompt encoder: encode the prompt once with a merged (RegMean-style, cache-matching) adapter, then let only the last *k* prompt tokens and the generation run through the task expert — no training, no router.

**Jeonghan Lee** (이정한) · Myongji University · ORCID [0009-0002-3455-4776](https://orcid.org/0009-0002-3455-4776)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24654686.svg)](https://doi.org/10.5281/zenodo.24654686)

- Paper (PDF, v3): [`paper/LeeJeonghan_MergeToRead_v3.pdf`](paper/LeeJeonghan_MergeToRead_v3.pdf) · LaTeX source: [`paper/arxiv/`](paper/arxiv/)
- Archived on Zenodo: [10.5281/zenodo.24654686](https://doi.org/10.5281/zenodo.24654686) (all versions; v3 = 10.5281/zenodo.24671796, v2 = 10.5281/zenodo.24654815)
- arXiv (cs.CL): pending
- Scale-up to Qwen2.5-7B-Instruct (v3): pre-registered (`validation/cloud7b/PREREG_7B.md`, `PREREG_GENQA_7B.md`) and run on one NVIDIA L4; results below.

### Results at a glance (Qwen2.5 0.5B / 1.5B / 7B, 8 English + Korean classification sets, 3,200 items, pre-registered)

| Prompt cache read by the expert | gap to expert's own read: 0.5B | 1.5B | 7B |
|---|---|---|---|
| base-model cache | −6.4 | −4.0 | −1.7 |
| **RegMean merged cache (ours)** | **−1.3** | **0.0** | **−0.7** |

| Shared cache vs. the merged model used as a model | 0.5B | 1.5B | 7B |
|---|---|---|---|
| classification, merged model decoded under the label set | +14.6 | +3.7 | **−2.7** (merged model ahead) |
| 6 generative tasks, no label set | +15.0 | — | +2.7 (mostly one task) |

Router-free expert selection picks the right expert 99.6% of the time at 18% of the prompt compute of running all experts. The cache stays near-lossless at every size, but **the accuracy advantage over simply merging is a small-model effect**: it shrinks with scale and reverses on 7B classification (not a ceiling effect: the 7B base model is 4.5–44.2 points below the experts on all 8 sets). At 7B what remains is the cost argument against running every expert. A pre-registered test of whether the merge tolerates more experts as a reader than as an answerer (`validation/hrole_capacity.py`) stopped at its early-stop rule (failed).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # torch 2.15.0, transformers 5.22.2, peft 0.21.2 (versions of the reported runs)
# models are NOT included
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/qwen2.5-0.5b-instruct
export RESEARCH_MODEL_PATH=$PWD/models/qwen2.5-0.5b-instruct     # optional: this is the default location
# 1.5B run: RESEARCH_MODEL_PATH=<1.5B dir> RESEARCH_DTYPE=bfloat16
# 7B run (CUDA, 24 GB): see validation/cloud7b/ (setup.sh, run_7b.sh, run_genqa_7b.sh)
```
Reported runs used Apple-silicon MPS (fp32 for 0.5B, bf16 for 1.5B). `RESEARCH_DEVICE=cpu` forces CPU (slow). Other env vars: `RESEARCH_DTYPE`, `RESEARCH_DEVICE`.

## Quick check (CPU, seconds)

```bash
python validation/api_check.py       # contract check on a tiny random model (needs only the model config)
python verify_prereg.py              # pre-registration hash check, see below
python paper/scale_trend_analysis.py # re-analysis from shipped result files, no model needed
```

## Reproduction order

All commands run from `validation/` (scripts resolve data/results relative to their own location).

1. Data: `python cash_real_data.py` → `data/cash_real.json` (8 classification sets; needs `datasets`, network). `python genqa_data.py` → `data/genqa.json`.
2. Real classification suite: `cash_real.py` (trains the 8 experts, caches them in `work/`), then `cash_latebind_real.py`, `cash_regmean_real.py`; 1.5B: `cash_regmean_real_scale.py` (requires `RESEARCH_MODEL_PATH`).
3. Generative experts: `genqa_latebind.py`. Document cache: `cash_doccache.py`. Silo ensembles: `cash_lbe.py`.
4. Synthetic benchmark: `cash_latebind.py`, `cash_regmean_cache.py`, `cash_precache.py`, `cash_regmean_union.py`, `cash_latebind_k.py`, `cash_mech.py`, `cash_scaling.py`, `track7_cash.py` (CASH).
5. Independent re-analyses (CPU; read `paper/inputs/`): `paper/reanalyze_*.py`, `paper/scale_trend_analysis.py`; tables/figures: `paper/make_tables.py`, `make_figures.py`, `make_figures_real.py`.

Result files from the original runs are in `validation/results/`, `validation/cloud7b/` and `paper/inputs/` (the generative-suite files `genqa_latebind*.json` are withheld; their independent re-analyses `paper/inputs/genqa_reanalysis*.json` are shipped; see `DATA_MODEL_LICENSES.md`, so `reanalyze_genqa.py` and its tables need a re-run of `genqa_latebind.py`). Experiments are 2 seeds (3 for some), several GPU-hours each on a laptop-class machine.

## Pre-registration hashes

`validation/PREREG_HASHES.txt` lists SHA-256 digests of the experiment scripts recorded *before* each script's first full run (paper Appendix A). Verify:

```bash
python verify_prereg.py     # OK / MISMATCH / SKIPPED per file; a file passes if it matches any recorded (superseded or final) digest
shasum -a 256 validation/cash_regmean_real.py     # manual
```
All shipped scripts listed there are byte-identical to the hashed versions. The 7B runs used thin wrappers declared before the run (`genqa_latebind_scale.py`; memory-only edits of `cash_regmean_cache.py`, checked equal to the pre-edit version `cash_regmean_cache_pre7b.py` by `check_merge_equiv.py`, max |diff| 0.0). `data/genqa.json` is listed but not shipped (SKIPPED); rebuild it and compare. The hashes are self-recorded timestamps-by-convention, not an external registry — they show the scripts were not edited after recording, not *when* they were recorded. The synthetic experiments have no recorded hashes. Files changed for this release: `validation/common.py` (default model path) and `validation/api_check.py` (path → env var); neither is hashed.

## Honest limitations (from paper §8)

- Three sizes of one model family (Qwen2.5 0.5B/1.5B/7B), one run per size; generative suite at 0.5B and 7B, document-cache and silo experiments at 0.5B only; fp32 (0.5B) vs bf16 (1.5B, 7B) and MPS vs CUDA differ across sizes (all hypotheses are within-model). At 7B bf16 the hook implementation differs from PEFT by up to 0.52 logits (top-1 identical on all checked prompts; `validation/cloud7b/checks_7b/`).
- Short outputs only (labels, spans, short entity lists, ≤ 48 new tokens).
- The shared cache is **not lossless** at 0.5B (−1.3 points on real classification; −2.5 pooled over synthetic seeds).
- Router-free selection is defined for classification only; label sets are disjoint across experts; cost is counted in token forwards, not wall-clock/energy.
- No multi-task-LoRA baseline and no stronger merges (TIES, DARE, Expert Merging); the PReCache-style baseline is our re-implementation.
- Against a perfect router, the shared cache costs 1.41× (the 18% saving is vs. running all experts).
- Few seeds; cluster CIs are wide. Scale trend: the advantage over a constrained merged model is +14.6 / +3.7 / −2.7 points at 0.5B / 1.5B / 7B; at 7B the merged model alone is within 3 points of the experts on generative tasks too (registered honesty check triggered).
- Several pre-registered hypotheses failed; see Appendix A. "CASH" self-training adds no accuracy over constrained decoding (Appendix B).

## Citation

```bibtex
@misc{lee2026mergetoread,
  title     = {Merge to Read, Route to Speak: Merged LoRA Adapters as Shared Prompt Encoders for Expert Read-out},
  author    = {Lee, Jeonghan},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24654686},
  url       = {https://doi.org/10.5281/zenodo.24654686}
}
```

## Licence
Code: Apache-2.0 (`LICENSE`, copyright in `NOTICE`). Paper PDF and LaTeX source: CC BY 4.0. Models/datasets keep their own licences: `DATA_MODEL_LICENSES.md`.
