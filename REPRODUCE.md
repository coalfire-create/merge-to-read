# Reproducing the results

Table, figure and section numbers refer to the revised manuscript (in preparation, not in this repository). The v3 preprint in `paper/`
uses other numbers; its scripts are listed at the end.

Three levels, from seconds to days. Commands run from the repository root. Software of the reported runs: Python 3.12 or later,
torch 2.15.0, transformers 5.22.2, peft 0.21.2 (`requirements.txt`).

## 1. Recompute every table and test from stored per-item outcomes (CPU, under a minute, no model)

```bash
pip install numpy scipy matplotlib
python paper/reanalyze_joint_long.py            # Tables 4 (0.5B), 13, 14
python paper/reanalyze_joint15_merge.py both    # Table 4 (1.5B), Table 5 (TIES, DARE)
python paper/reanalyze_ksweep.py                # Table 3
python paper/encoder_cost.py                    # weight cost of the merged encoder, KV memory in Table 14
python paper/robust_stats.py                    # Table 15, Fig. 2, power, the merge without the reading expert (4.3)
python paper/make_figures_peerj.py              # Figs. 1-7
```

`reanalyze_regmean_real.py`, `reanalyze_latebind_real.py`, `reanalyze_doccache.py`, `reanalyze_lbe.py`, `reanalyze_latebind.py` and
`reanalyze_regmean.py` do the same for the remaining tables (map: Appendix D of the paper).

Not recomputable from the shared files: the generative scores themselves (`reanalyze_genqa*.py`, `fidelity_scale.py`). They need the
model outputs, which contain dataset text we may not redistribute. `genqa_public_outcomes.json` holds the resulting per-item flags
(correct; answer changed), written by `export_public_outcomes.py`. Re-running level 3 regenerates the outputs.

## 2. Check that the experiment scripts are the registered ones

```bash
python verify_prereg.py      # SHA-256 of each script against validation/PREREG_HASHES.txt
```

The log is our own, not an external registry: it shows that a script was not edited after its hash was recorded, not when it was recorded.

## 3. Re-run the experiments (GPU)

From `validation/`; every script resolves its paths itself. `SMOKE=1` runs a few items to test the code path.

| Paper | Command | Reported hardware, time |
|---|---|---|
| data | `python cash_real_data.py; python genqa_data.py` | CPU, network |
| Table 2 | `python cash_latebind_real.py; python cash_regmean_real.py` | 16 GB Apple silicon |
| Table 6, 1.5B | `RESEARCH_MODEL_PATH=<1.5B> RESEARCH_DTYPE=bfloat16 python cash_regmean_real_scale.py` | same, about 6 h |
| Table 6, 7B | `bash cloud7b/run_7b.sh` | one NVIDIA L4, 24 GB |
| Table 4 | `python cash_joint_real.py`; 1.5B: `cash_joint_real_scale.py` with the variables above | same as Table 2; 1.5B about 9 h |
| 4.3 | `python universal_reader.py` | same as Table 2 |
| Tables 7, 8 | `python genqa_latebind.py`; 1.5B/7B: `genqa_latebind_scale.py`; then `FLOOR=1 python fidelity_confirm.py; python fidelity_confirm.py` | 1.5B suite and floor about 4 h |
| Tables 13, 14 | `python cash_long.py`; timing: `CASH_LONG_LAT=1 python cash_long.py` | nothing else on the GPU for timing |
| Table 12 | `python cash_latency.py` | nothing else on the GPU |
| Table 3 | `python cash_ksweep_real.py` | same as Table 2, about 2 h with the GPU shared |
| Table 5 | `python cash_merge_baselines_real.py` | same as Table 2, about 6 h |

Run one GPU job at a time on a 16 GB machine. Greedy decoding is deterministic on one machine: the joint-LoRA runs reproduced the
RegMean runs item by item (0 of 9,600 flags differ at each size), the re-reading experiment did the same on its shared items, and re-ordering the batches changed 0 of 2,400 answers at 1.5B. Another device or
precision can change individual items.

## Reading the files

- `per_seed[seed].flags[arm][dataset][item]`: 1 = correct. The item order is the same for every arm and for both seeds: the two seeds
  answer the **same** test items, so 3,200 pairs are 1,600 distinct items.
- Tables quote cluster-bootstrap intervals over (seed, dataset) cells. The `diff_ci95` fields inside the result files are item-level and differ.
- `cash_long_latency.json` stores KV memory in MiB although the keys end in `_MB`; the paper prints 10^6 bytes.

## The v3 preprint

`python paper/make_tables.py`, `make_figures.py`, `make_figures_real.py`, `scale_trend_analysis.py` and the `reanalyze_*.py` scripts of November 2026.
The two generative figures and tables need the withheld model outputs (level 3).
