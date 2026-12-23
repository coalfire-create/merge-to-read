# Merge to Read, Route to Speak — code, registered experiments and analysis

Can several separately trained LoRA experts share **one** prompt cache? This repository compares the ways to do it on the same models, data and items: reuse the
base model's cache, patch it per expert, retrain the experts, co-train one LoRA, or let a **merge of the experts** write the cache while each expert reads only the end of the prompt.

**Jeonghan Lee** (이정한) · Myongji University · ORCID [0009-0002-3455-4776](https://orcid.org/0009-0002-3455-4776)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24654686.svg)](https://doi.org/10.5281/zenodo.24654686)

- **Paper:** preprint v3, [`paper/LeeJeonghan_MergeToRead_v3.pdf`](paper/LeeJeonghan_MergeToRead_v3.pdf) (LaTeX in [`paper/arxiv/`](paper/arxiv/)). A revised manuscript with the December experiments is in preparation; where it differs from v3, the numbers below are the newer ones.
- **Reproduce:** [`REPRODUCE.md`](REPRODUCE.md) — tables from stored outcomes in under a minute on a CPU, or full re-runs on a GPU.
- **Pre-registration:** hypotheses are in each script's docstring; hashes in [`validation/PREREG_HASHES.txt`](validation/PREREG_HASHES.txt).
- **Archive:** [10.5281/zenodo.24654686](https://doi.org/10.5281/zenodo.24654686) always resolves to the latest version.

## Results

Qwen2.5-Instruct, English and Korean. Differences in accuracy points.

**The expert re-reads only the last 3 prompt tokens.** Loss against the expert reading everything:

| Who writes the shared cache | 8 classification sets: 0.5B / 1.5B / 7B | 6 open-output tasks: 0.5B / 1.5B / 7B |
|---|---|---|
| base model | −6.4 / −4.0 / −1.7 | −3.5 / −3.9 / −1.7 |
| **RegMean merge of the experts** | **−1.3 / 0.0 / −0.7** | **−0.6 / −0.6 / +0.1** |

At 0.5B a TIES merge as the writer loses 2.8 and a DARE merge 5.8. The DARE cache is no better than the base cache, so the gain is about RegMean, not about merging as such. In a test registered at 1.5B, the merged cache changed 10.7% of the expert's own answers, a base cache 19.3%, and retraining the expert with another seed 18.8%.

**Each expert reads its own question after a shared document of about 2,000 tokens** (0.5B, 600 pairs):

| | accuracy |
|---|---|
| each expert reads everything (no sharing) | 45.7 |
| RegMean cache | 46.3 |
| base-model cache | 44.0 |
| PReCache-style K/V correction (our re-implementation) | 44.3 |
| aLoRA-style retrained experts (our re-implementation) | 44.2 |
| one LoRA co-trained on all tasks | 44.2 |

The registered tests of RegMean against the base cache (p = 0.054) and the K/V correction (p = 0.081) **failed**. Sharing takes 19–32% of the time of separate prefills and one sixth of the KV memory.

**When not to use the merged cache**

- Each expert re-reads its whole question after a shared context: reuse the base cache. It is simpler, and we could not show that it is less accurate.
- The expert is not in the merge: such a cache is no better than the base cache (70.2 vs 69.7). Adding or changing an expert means merging again.
- Memory is tight: the merged encoder needs as much adapter memory as all experts together.
- 7B with a fixed label set: one constrained merged model is 2.7 points *ahead* of router-free selection over the shared cache.
- The training data can be pooled: one co-trained LoRA is not significantly less accurate (p = 0.29 at 0.5B and at 1.5B).

**How much of the prompt the expert re-reads** (0.5B, 8 classification sets, 7,200 pairs; script public before it ran). Loss against the expert reading everything:

| share of the user's text re-read | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| base-model cache | −6.2 | −3.5 | −2.2 | −1.4 | −0.6 |
| RegMean cache | −1.5 | −1.0 | −0.8 | −0.6 | −0.4 |
| prompt tokens processed, against 8 separate prefills | 18% | 40% | 58% | 77% | 95% |

Re-reading repairs a base cache and shrinks the merged cache's lead. One registered hypothesis failed: at 50% the base cache is not reliably within 3 points (lower end −3.1).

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

## Reproduce

See [`REPRODUCE.md`](REPRODUCE.md). Shortest path:

```bash
python paper/robust_stats.py            # every main comparison under three statistical units
python paper/make_figures_peerj.py      # the seven figures
```

Withheld: `genqa_latebind*.json`, the generative suites' raw results, because they contain model outputs that quote dataset text. The per-item flags are in `paper/inputs/genqa_public_outcomes.json`; `validation/results/cash_long.json` ships without outputs. See [`DATA_MODEL_LICENSES.md`](DATA_MODEL_LICENSES.md).

## Pre-registration hashes

`validation/PREREG_HASHES.txt` lists SHA-256 digests of the experiment scripts recorded *before* each script's first full run (paper Appendix A). Verify:

```bash
python verify_prereg.py     # OK / MISMATCH / SKIPPED per file; a file passes if it matches any recorded (superseded or final) digest
shasum -a 256 validation/cash_regmean_real.py     # manual
```
All shipped scripts listed there are byte-identical to the hashed versions. The 7B runs used thin wrappers declared before the run (`genqa_latebind_scale.py`; memory-only edits of `cash_regmean_cache.py`, checked equal to the pre-edit version `cash_regmean_cache_pre7b.py` by `check_merge_equiv.py`, max |diff| 0.0). `data/genqa.json` is listed but not shipped (SKIPPED); rebuild it and compare. The hashes are self-recorded timestamps-by-convention, not an external registry — they show the scripts were not edited after recording, not *when* they were recorded (one exception: `cash_ksweep_real.py` was pushed here before it ran). The synthetic experiments have no recorded hashes. Files changed for this release: `validation/common.py` (default model path) and `validation/api_check.py` (path → env var); neither is hashed.

## Limitations

- One model family (0.5B, 1.5B, 7B), one run per size, 200 training items per expert; long documents, TIES/DARE and the silo ensembles at 0.5B only.
- Both training seeds answer the **same** test items: 3,200 pairs are 1,600 distinct items. `paper/robust_stats.py` repeats the main comparisons with the item and with the dataset as the unit; several leads are not established at the dataset level.
- Short outputs only (labels, spans, entity lists, ≤ 48 new tokens). Label sets are disjoint across experts.
- Time and memory were measured on one consumer GPU without a serving engine. Against a perfect router, the shared cache costs 1.41× the token forwards.
- PReCache-style and aLoRA-style are our re-implementations, not the authors' code. No arm was tuned, except the scale of TIES and DARE.
- Several registered hypotheses failed; they are reported in the paper's pre-registration table.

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
