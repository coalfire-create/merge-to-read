# Merge to Read, Route to Speak: Merged LoRA Adapters as Shared Prompt Encoders for Expert Read-out

*Anonymous authors — manuscript under preparation (version of 2026-11-17)*

## Abstract

Serving many task-specific LoRA experts on one backbone forces a choice: re-encode every prompt once per expert, reuse a
base-model prompt cache under adapters that were never trained to read it, or merge the experts into a single adapter.
We find that merging damages the experts' *output interface* far more than what the merged adapter computes over the prompt,
and we use the merge only where it works. The prompt is encoded once with the merged adapter; the appropriate expert then
processes only the last k = 3 prompt tokens (the assistant header) and its answer. The method needs no training, works with
standard LoRA experts, and keeps no per-expert cache state.
On 8 public classification datasets in English and Korean (3,200 paired test items, hypotheses pre-registered with recorded script hashes), reusing a
base-model cache costs −6.4 points of accuracy against an expert that reads the whole prompt (76.1% → 69.7%); a cache from the
plain average of the adapters costs −4.0; a cache from a RegMean merge of the LoRA updates, with Gram matrices from unlabeled
prompts, costs −1.3 (74.8%; cluster-bootstrap 95% CI [−2.7, −0.1]) — small but significant. Re-run unchanged on Qwen2.5-1.5B,
the RegMean cache's pooled accuracy equals the experts' (83.3% vs 83.3%, CI [−1.2, +1.1]; individual datasets differ by up to 3.5 points). No router is needed: all experts read out over
the one cache and the one whose labels receive the most probability mass answers (99.6% correct selection). This costs 18% of
the prompt computation of running all eight experts separately, but 1.41 times that of running one expert chosen by a perfect
router.
The same RegMean merge used as an ordinary model is far behind: 45.8% in free generation and 59.8% even when decoded under the
correct dataset's label set. That is 14.6 points below the router-free shared encoder (CI [+10.5, +18.6]) and 15.0 points below
the shared encoder with the correct expert answering. At 1.5B the router-free margin shrinks to +3.7 (CI [+0.8, +6.7]; +4.3
with the correct expert) because the constrained merged model becomes stronger; the 0.5B-to-1.5B shrinkage is itself
significant, so the advantage is concentrated in small models and larger ones were not tested. Where no constrained decoder exists — six
generative extractive-QA and entity-listing tasks with task-specific output formats — the RegMean cache is statistically indistinguishable from the experts
(66.3% vs 66.9% exact match, p = 0.33) and is 15.0 points ahead of the RegMean model, about 9 of them in answer content.
A controlled synthetic benchmark locates the loss of base-cache reuse in the prefix residual stream: a per-expert K/V
correction does not recover it, a merged encoder does. We report every pre-registered hypothesis, including the ones that
failed: a base cache is not enough on real data, and late binding does not preserve the gain of an ensemble of label-skewed
silo experts (−7.6 points). Pre-registration with recorded script hashes covers the real-data, generative, document-cache
and silo experiments; the synthetic experiments have no recorded hashes (§5).

## 1. Introduction

Multi-LoRA serving systems such as S-LoRA [Sheng et al., 2023] and Punica [Chen et al., 2023] share the backbone weights across
adapters but not the prompt. Under standard LoRA every adapter changes every key and value, so a prompt that N experts might
answer is prefilled N times and cached N times. Three families of answers exist. (i) Train adapters to read a base-model cache:
Activated LoRA [Greenewald et al., 2025], ICaRus [Woo et al., 2026] and PrefillShare [Woo et al., 2026]. (ii) Reuse a base cache
under standard adapters anyway and accept a loss — −0.8 to −4.6 exact match on GSM8K [Rajput, 2026] — or patch it with a small
per-expert cache (PReCache [arXiv:2609.34054]; ForkKV [arXiv:2604.06370]; LRAgent [Jeon et al., 2026]). (iii) Merge the experts
into one adapter [Ilharco et al., 2023; Yadav et al., 2023; Jin et al., 2023] and serve a single model, which degrades as the
number of experts grows.

We start from an observation about (iii). When merging fails, it fails mostly at the *output interface*: the merged model stops
emitting valid answers, yet under a label constraint its read-out still carries expert knowledge, and repairing the interface
by label-free self-training buys nothing beyond the constraint itself (§4). The merged adapter is a usable *reader* and a poor
*speaker*. This suggests a fourth answer: use the merge only as the shared prompt encoder, and let each expert speak. With
causal attention, prefilling positions before T − k under the merged adapter and continuing under the expert is exact, so one
cache serves every expert (§3).

Contributions:

- **C1. Late binding over a merged prefix cache** for standard LoRA experts, with a cache-matching merge (RegMean on the LoRA
  updates) as the encoder and a router-free selector (§3). No training, no per-expert cache state.
- **C2. Real-data evidence** on 8 datasets in two languages and two model sizes: the RegMean cache is within 1.3 points of
  the experts at 0.5B and equals them in pooled accuracy at 1.5B, while a base cache loses 6.4 / 4.0 points (§6.1–6.2).
- **C3. The merged adapter reads better than it answers:** the same merge used as a model, even with the correct label set, is
  14.6 points behind the router-free shared encoder (15.0 behind the shared encoder with the correct expert answering) on real
  classification, and 15.0 points behind on generative tasks with no label set (§6.1, §6.3).
- **C4. Locating the loss:** a per-expert K/V correction on a base cache does not recover the base-cache loss; a merged encoder
  does, so the loss lies in the prefix residual stream (§6.4).
- **C5. A pre-registered protocol** — for the real-data, generative, document-cache and silo experiments, hypotheses and
  decision rules frozen in code with recorded hashes before each run (the synthetic experiments have no recorded hashes),
  failures reported, every result re-computed by an independent analysis — and three negative or boundary results: base-cache
  reuse is not enough on real data, the margin over a constrained merged model shrinks with scale, and late binding fails for
  ensembles of label-skewed silo experts (§6.6).

## 2. Related work

**Cache sharing across adapters and models.** Activated LoRA [Greenewald et al., 2025] trains adapters that apply only after an
invocation point so that the prefix cache is the base model's; Li et al. [2025] serve such adapters in vLLM. ICaRus and
PrefillShare [Woo et al., 2026a; 2026b] freeze a prefill module and fine-tune decoders. These need training. Training-free
work reuses a base cache under standard LoRA: Rajput [2026] measures −0.8 to −4.6 exact match on GSM8K with Qwen3-1.7B and
reports that quality equivalence is not established; arXiv:2606.05698 prefills documents with the base model and enables LoRA
only at decoding. PReCache [arXiv:2609.34054], ForkKV [arXiv:2604.06370] and LRAgent [Jeon et al., 2026] keep a base cache plus a
small per-adapter cache (PReCache reports about −1.1 on 8B models); DroidSpeak [arXiv:2411.02820] recomputes selected layers
across fine-tuned variants. In our searches (abstracts, plus PReCache in full) no prior work uses a *merged* adapter as the
shared encoder, and none runs router-free selection or an ensemble over one shared cache.

**Model merging and its repair.** Task arithmetic [Ilharco et al., 2023], TIES [Yadav et al., 2023], SVD-based merges and
RegMean [Jin et al., 2023] combine fine-tuned weights; AdaMerging [Yang et al., 2024a], Representation Surgery [Yang et al., 2024b],
ProDistill [Xu et al., 2025] and SyMerge [Jung et al., 2026] repair merged models, mostly with unlabeled data and often with the
experts as teachers. Representation-side work argues that merging biases representations. Our claim is narrower and measured:
what survives merging is enough to *read* with. We use RegMean unchanged; the new element is using it as a cache encoder whose
Gram matrices come from each expert reading its own unlabeled prompts.

**Routing among adapters.** Arrow [Ostapenko et al., 2024], LoGo [arXiv:2511.07129] and LoRAuter [arXiv:2601.21795] select or
mix adapters per input from weights, projections or task representations. Our selector uses only each expert's output
distribution over its own label set, read off one shared cache.

## 3. Method

**Late binding.** For a prompt of length T and switch point s = T − k, positions < s are computed with adapter PRE (the merged
adapter, or none) and positions ≥ s plus all generated tokens with adapter SUF (the prompt's expert). Because attention is
causal, this equals prefilling positions < s under PRE, storing the KV cache, and continuing under SUF; one cache therefore
serves every expert. We implement it with forward hooks on the q/k/v/o projections that add each adapter's LoRA update by
position, verified against PEFT (2e-5), mask versus cache shortcut (0) and cached versus recomputed (≤ 6e-5 maximum logit error).
We use k = 3, the assistant header of the chat template, so the expert re-reads none of the user's tokens.

**Cache-matching merge.** For each adapted linear map, expert i's LoRA update ΔW_i = B_i A_i is combined in closed form,
ΔW* = (Σ_i ΔW_i G_i)(Σ_i G_i)^-1, with G_i = X_i^T X_i the Gram matrix of that map's inputs when expert i reads its own unlabeled
prompts (off-diagonals shrunk by α = 0.9). This is RegMean [Jin et al., 2023] applied to LoRA updates: each layer of the merged
encoder reproduces, in least squares, what each expert would compute on its own inputs. It needs unlabeled prompts and no labels.

**Router-free selection (classification).** All experts read out over the shared cache (k tokens plus their label strings);
the expert whose own label set receives the largest total probability mass answers with its best label. No task id and no
trained router are used.

**Cost.** We count prompt-token forwards. On the real classification suite (mean prompt 51 tokens, 8 experts) running every
expert separately costs 410.9 forwards per prompt; one shared cache plus 8 read-outs of k = 3 tokens costs 72.4 (18% of that).
The 18% is relative to running all eight experts; a deployment with a perfect router would run one expert on the full prompt
(51.4 forwards), and the shared cache costs 1.41 times that. The saving therefore applies when no router is available or its
errors matter. On the generative suite (mean prompt 112 tokens, 6 experts) the figures are 672 versus 127 (19%, again against
all experts). Per-expert cache storage is 0,
against 6,144 floats per token for a full KV cache of our backbone and 768 for a PReCache-style K/V correction. We do not report
wall-clock time or serving-engine memory.

## 4. Why use the merge only as a reader

On a controlled benchmark of 10 synthetic domains with idiosyncratic label vocabularies (~20-token prompts; Qwen2.5-0.5B-Instruct;
LoRA r = 16 on q/k/v/o; 40 test prompts per domain; dev seeds 0–1, confirm seeds 2–3):

- **Merging collapses free generation** as the number of merged experts grows: at N = 10 a linear merge answers 1.2% correctly
  (SVD merge 43.0%) while oracle routing to the right expert stays at 78.9% (Fig. 1).
- **The read-out still carries expert knowledge.** 71.5% of the merged model's errors are not even a valid label. Under a label
  constraint the merged model beats the base model under the same constraint (linear 52.2 → 59.0, p = 1e-6; SVD 52.2 → 68.4,
  p = 4e-19). A linear probe cannot show this: the base model's probe is already at 91.8% on these domains (Fig. 2).
- **Repairing the interface does not add accuracy.** Self-training the merged model on its own constrained outputs, with no
  labels (Appendix B), restores free generation (22.5% → 64.4%) but never exceeds constrained decoding of the unrepaired merge
  (SVD, N = 10: 69.6 vs 68.4). RegMean, with no training, reaches 73.3% in free generation on the same seeds.

![Figure 1](fig/fig1_scaling.png)

*Figure 1. Synthetic benchmark, confirm seeds: free generation of a merged model collapses as more experts are merged, while
the same merge under a label constraint, or after label-free self-training (CASH, Appendix B), recovers much of the gap.*

![Figure 2](fig/fig2_mechanism.png)

*Figure 2. N = 10 experts: a linear probe on the last prompt token decodes the answer from every model, base included (saturated, so uninformative); constrained
decoding shows the merged adapter still beats the base model; free generation fails.*

The remaining accuracy is therefore not in making the merged model speak. Late binding keeps the experts as speakers and uses
the merge only to read.

## 5. Experimental protocol

**Models.** Qwen2.5-0.5B-Instruct (fp32) unless stated; Qwen2.5-1.5B-Instruct (bf16) for the scale replication. Experts are LoRA
r = 16 on q/k/v/o (α = 32), AdamW, lr 3e-4, trained on 200 items for 3 epochs. Decoding is greedy.

**Benchmarks.** *Real classification:* NSMC, KLUE-YNAT and KLUE-NLI (Korean); AG News, SST-2, TREC, Emotion and DBpedia
(English); one expert per dataset; label strings are prefixed per dataset (e.g. `SENT:positive`, `감성:긍정`); 200 test items per
dataset and seed. *Generative:* SQuAD, KorQuAD and KLUE-MRC (extractive QA) and CoNLL-2003 organisations, WikiANN-en persons and
KLUE-NER locations (entity lists), each with its own output format (`ANS: x`, `정답 → x`, `[[x]]`, `ORG=a|b`, `PER: a; b`,
`장소{a, b}`); 200 train, 100 unlabeled and 200 test items per task. *Synthetic:* §4.

**Pre-registration.** For the real-data, generative, document-cache and silo experiments, every hypothesis, threshold and
pre-stated reading of the outcome was frozen in the experiment script's docstring before its first full run, and the script's
SHA-256 was recorded (Appendix A). The synthetic experiments (§4, §6.4) have no recorded hashes, so we treat them as
mechanism evidence rather than pre-registered tests; the union-constrained baseline, the k sweeps and the format/content
decomposition in §6.3 are exploratory or post hoc, as marked. For the later experiments the run queue checked each script's hash and refused to run an edited one. Where a design has dev and confirm seeds, the dev seeds were used only to pick a
merge and hypotheses are judged on confirm seeds; the real-data suites pool two seeds, as registered.

**Statistics.** Arms are compared on the same items with exact McNemar tests. Because items within a (seed, dataset) cell are
not independent, we also report cluster-bootstrap 95% CIs of the difference over cells (10,000 resamples) and the number of
cells in which each arm wins; Holm correction is applied over the directional tests of each script. Every reported number was
recomputed from the stored per-item outcomes by analysis code written separately from the experiment code; all accuracies and
p-values matched, and for the generative suite we re-scored every stored output with an independently written scorer
(0 disagreements).

## 6. Results

### 6.1 Real classification data

![Figure 3](fig/fig8_real_data.png)

*Figure 3. Accuracy on 8 real datasets (3,200 paired items) at two model sizes. Error bars are cluster-bootstrap CIs of each
arm's accuracy across the 16 (seed, dataset) cells, which vary widely in difficulty; paired differences are in Tables 1 and 2.*

**Table 1.** Real data, Qwen2.5-0.5B (k = 3; free generation unless noted).

| Prompt encoder → answering adapter | Accuracy | vs own | Cluster 95% CI of difference |
|---|---|---|---|
| own expert reads the whole prompt | 76.1 | — | — |
| RegMean cache → own expert | **74.8** | −1.3 (p = 0.002) | [−2.7, −0.1] |
| RegMean cache, router-free (99.6% correct selection) | 74.4 | −1.7 (p = 2e-4) | [−3.1, −0.3] |
| router-free, every expert reads the full prompt | 73.5 | −2.6 | |
| average-merge cache → own expert | 72.1 | −4.0 (p = 6e-10) | [−6.1, −1.8] |
| wrong expert's cache → own expert | 70.1 | −6.0 | |
| base-model cache → own expert | 69.7 | −6.4 (p = 2e-18) | [−9.6, −3.2] |
| router-free over the base cache | 69.6 | −6.5 | [−9.6, −3.3] |
| RegMean model, decoding restricted to the correct dataset's labels | 59.8 | −16.3 | |
| RegMean model, decoding restricted to the union of all labels | 59.8 | −16.3 | |
| RegMean model, free generation | 45.8 | −30.3 | [−38.5, −21.8] |
| average merge / base model, free generation | 8.6 / 0.0 | | |

Pre-registered outcomes:

- **A base cache is not enough** (failed: −6.4 > 3 points; 13 of 16 cells lose). Router-free selection over it routes 97.7% of
  prompts correctly but inherits the loss.
- **A merged cache beats the base cache.** The average merge recovers +2.4 points (p = 5e-7, CI [+0.6, +4.2]). The RegMean merge
  recovers +5.1 (p = 5e-15, CI [+2.3, +8.0]), 79% of the gap, and beats the average merge by +2.7 (p = 5e-7, CI [+1.3, +4.1]).
- **The RegMean cache stays within the 3-point margin** of the experts. Its loss is nevertheless significant and consistent
  (−1.0 and −1.7 on the two seeds; 11 of 16 cells), so we call it small, not lossless. Router-free selection over it costs a
  further 0.4 points.
- **The shared cache beats the merged model with a constrained decoder** by +14.6 points for router-free selection (+15.0 with
  the correct expert answering; p = 4e-71, CI [+10.5, +18.6], 14 of 16
  cells). We had pre-registered a *tie* here, because the two tied on the synthetic benchmark (78.1 vs 78.6, §6.4). The union
  constraint is not the problem: it picks the correct dataset for every item (its outputs equal those under the correct
  dataset's labels). The merged model is weak at answering *within* each dataset, while the same merge used as a reader loses
  1.3 points.
- **Honesty check:** RegMean alone does not solve the benchmark (45.8% free), so a known merge does not make the method
  unnecessary.

Where it is weakest: the RegMean cache is below its own expert on four of the eight datasets by more than a point: NSMC −4.75
(73.25 vs own 78.0, and below the base cache at 74.25), Emotion −3.25 (63.25 vs 66.5), KLUE-YNAT −1.75 (67.75 vs 69.5) and
DBpedia −1.25 (96.25 vs 97.5). On AG News, SST-2 and TREC it is within ±1 point of the experts. A wrong expert's cache is no better than the base cache (+0.4, CI [−0.9, +1.6]):
merged caches help not because they carry the right expert's features specifically, but because a merge of all experts adapts
the encoding so that every expert can read it. KLUE-NLI is at chance even for its own expert at 0.5B (35.8%); excluding it
changes no conclusion (RegMean cache −1.5, CI [−2.9, −0.1]).

### 6.2 Scale: Qwen2.5-1.5B

The same protocol, hypotheses and thresholds were re-registered and run on Qwen2.5-1.5B-Instruct with experts retrained on that
backbone (Fig. 3, right).

**Table 2.** The real-data RegMean protocol at two model sizes (3,200 paired items each).

| Arm | 0.5B | 1.5B | 1.5B vs own | 1.5B cluster CI |
|---|---|---|---|---|
| own expert reads the whole prompt | 76.1 | 83.3 | — | — |
| RegMean cache → own expert | 74.8 | **83.3** | 0.0 (p = 1.0) | [−1.2, +1.1] |
| RegMean cache, router-free | 74.4 | 82.7 | −0.6 (p = 0.10) | [−1.8, +0.5] |
| average-merge cache → own expert | 72.1 | 80.0 | −3.3 | |
| base-model cache → own expert | 69.7 | 79.3 | −4.0 | |
| RegMean model, correct-dataset labels | 59.8 | 79.0 | −4.3 | |
| RegMean model, free generation | 45.8 | 66.5 | −16.8 | [−30.8, −5.6] |

All pre-registered hypotheses hold at 1.5B, and the pre-stated reading is that the 0.5B result is not an artefact of model
size: the RegMean cache's pooled accuracy equals the experts' (8 cells better, 7 worse; by dataset, TREC is −3.5 and NSMC −2.0, Emotion +2.25), beats the base cache by +4.0 (p = 6e-14, CI [+1.3, +7.4])
and the average-merge cache by +3.3 (p = 4e-12, CI [+1.0, +6.0]), and router-free selection is correct for 99.2% of prompts.

Two margins shrink with scale, and we state them plainly. First, the base-cache loss falls from −6.4 to −4.0, and more than half
of the 1.5B loss comes from one dataset, KLUE-NLI (own 76.5, base cache 56.5, RegMean cache 75.0), which the 0.5B experts did not learn in this prompt format.
Without it a base cache costs −1.7 (CI [−3.6, −0.0]) and the RegMean cache's gain over it is +1.9 (CI [+0.6, +3.5]); the merged
encoder matters most where the decisive features relate parts of the prompt to each other (NLI's premise and hypothesis; TREC
80.0 → 84.2). Second, the gap to a constrained merged model falls from +14.6 to +3.7 for router-free selection (CI [+0.8, +6.7]; from +15.0 to
+4.3 with the correct expert answering; paired across sizes the shrinkage is −10.7 points, CI [−15.1, −6.5]), because the 1.5B RegMean
model under a label constraint is much stronger (79.0%). Its free generation still breaks the output interface (66.5%; TREC
10.2%), so against an unconstrained merge the cache remains far ahead.

### 6.3 No label set: generative experts

Constrained decoding is unavailable when outputs are open. Six generative tasks test this case (§5). The question sits inside
the cached prefix; the expert reads only the assistant header. Seed 0 served as a pre-registered gate (each task's expert must
beat the base model by ≥ 10 points; all six passed, by 35–59), and hypotheses were judged on seeds 1–2 (2,400 paired items).
The primary metric is strict: the first output line must match the task's own format and the normalised content must equal the
gold answer (set equality for lists).

![Figure 4](fig/fig9_generative.png)

*Figure 4. Strict exact match by task. The bracket on the pooled RegMean-model bar shows its score when format and list
separators are ignored (post hoc).*

**Table 3.** Generative experts, Qwen2.5-0.5B, confirm seeds (strict exact match).

| Arm | Accuracy | vs own | Cluster 95% CI (12 cells) |
|---|---|---|---|
| own expert reads the whole prompt | 66.9 | — | — |
| RegMean cache → own expert | **66.3** | −0.6 (p = 0.33) | [−1.8, +0.5] |
| average-merge cache → own expert | 64.7 | −2.2 | |
| base-model cache → own expert | 63.4 | −3.5 (p = 3e-6) | [−5.0, −2.2] |
| wrong expert's cache → own expert | 58.0 | −8.9 | |
| RegMean model (no expert) | 51.3 | −15.6 | [−24.9, −7.2] |
| average merge / base model (no expert) | 6.8 / 0.0 | | |

All four pre-registered hypotheses hold. The RegMean cache is +15.0 points ahead of the RegMean model (p = 8e-66, CI [+7.4, +23.4],
12 of 12 cells; +13.0 under a lenient metric that accepts any task's format), statistically indistinguishable from the experts
(−0.6, p = 0.33), and +2.9 ahead of the base cache (p = 3e-6, CI [+1.9, +4.1], 12 of 12 cells). Neither RegMean alone nor the
base model comes within 3 points of the experts.

How much of the 15 points is format? The merged model mixes the six output formats — for example `PER: a, b` with the KLUE
task's comma (88.7% of its outputs match the task's own format). A post-hoc score that ignores wrappers and list separators puts
the gap at +8.7 (57.6 vs 66.3; p = 1e-30; CI [+4.3, +13.2]): about 6 points are format mixing and about 9 are content. The
content gap is concentrated in CoNLL organisations (46.8 vs 66.5; the merged model lists one of several organisations or merges
"A v B" fixtures), KorQuAD (54.2 vs 65.5) and WikiANN persons (71.5 vs 87.5). On SQuAD, KLUE-MRC and KLUE locations the merged
model's content matches the cache's and its loss is format only. As in classification, who answers matters more than which
cache is read: the cache type spans 63.4–66.3, the answering model 51.3–66.3. A wrong expert's cache is worse than the base cache
here (−5.4, CI [−12.0, −0.7]), driven by KorQuAD encoded under the KLUE-MRC expert (35.5 vs 60.2): a foreign expert's prefix can
actively mislead.

### 6.4 Where the loss lives (synthetic benchmark)

On the synthetic benchmark (§4; confirm seeds, 800 paired items) base-cache reuse is much lossier: own 78.9, base cache 60.9
(−18.0, p = 6e-22, CI [+6.0, +30.2] for the gap), average-merge cache 70.1, RegMean cache 78.1 (−0.7, p = 0.53, CI [−5.4, +3.4]).
The prompts are short (~20 tokens) and their answer-determining features must be computed inside the prompt by expert-specific
attention. Three analyses use this larger effect.

**Table 4.** Synthetic benchmark, confirm seeds (n = 800).

| Arm | Accuracy |
|---|---|
| own expert reads the whole prompt | 78.9 |
| RegMean cache → own expert (router-free: 78.1, 100% correct selection) | 78.1 |
| RegMean model, decoding restricted to the union of all labels (exploratory) | 78.6 |
| average-merge cache → own expert | 70.1 |
| average-merge cache + PReCache-style K/V correction | 68.9 |
| base cache + PReCache-style K/V correction | 62.4 |
| base-model cache → own expert | 60.9 |
| wrong expert's cache → own expert | 59.4 |

**A per-expert K/V correction does not recover the loss.** We re-implemented the idea of PReCache [arXiv:2609.34054] from its
description: base hidden states, with each cached key and value receiving the expert's LoRA k/v update (768 floats per token per
expert, not propagated through layers). It gains +1.5 over the plain base cache (p = 0.11, not significant), while the
average-merge cache, with no per-expert storage, is +7.8 ahead of it (p = 5e-8); combining the two does not help (−1.2, p = 0.14).
A K/V-only patch on base hidden states cannot restore what the expert writes into the prefix residual stream, which a merged
adapter changes directly. This is evidence about our re-implementation in our setting (q/k/v/o adapters, r = 16, 0.5B), not about
PReCache in its own (q/v adapters, 8B).

**How much must the expert re-read?** Increasing k from 3 to 15 tokens (15% to 76% of the prompt; exploratory): with a base cache
the expert must re-read about 76% of the prompt to reach its own accuracy; with a RegMean cache 15% suffices (Fig. 5). On real
data k barely matters (average-merge cache 72.0 / 72.1 / 73.0 at k = 1 / 3 / 5).

![Figure 5](fig/fig7_ksweep.png)

*Figure 5. Synthetic benchmark, exploratory: accuracy as the expert re-reads more trailing prompt tokens, by prefix encoder.*

**A constrained merged model can tie the cache.** On this benchmark the label sets are disjoint and visually distinctive, the
RegMean model is strong, and decoding it under the union of all label strings ties the shared cache (78.6 vs 78.1; 87 vs 91
discordant items, p = 0.82) with one forward pass. On real data the same comparison is +14.6 for the cache at 0.5B and +3.7 at
1.5B (§6.1–6.2). The size of this advantage therefore depends on how good the merged model is as an answerer.

### 6.5 Caching only a shared document; 8-bit prefill

A different split of the prompt: the document comes first in its own user turn and is the only cached part; the instruction,
the assistant header and the answer always run under the expert, which therefore re-reads 23–62% of the prompt. Only the
document encoder varies, including versions of it whose transformer-block weights are rounded to 8 or 4 bits (per-channel
round-to-nearest, with a real KV hand-off from the quantised model to the full-precision expert). Same 8 real datasets, two
seeds pooled, 3,200 paired items; experts are trained on this document-first format.

**Table 5.** Document encoder → expert reads instruction and answer (Qwen2.5-0.5B).

| Document encoder | Accuracy | vs own |
|---|---|---|
| the expert itself | 77.6 | — |
| average of the 8 experts, fp32 | 75.3 | −2.2 |
| average of the 8 experts, 8-bit | 75.2 | −2.4 |
| base model, 8-bit | 74.9 | −2.7 |
| base model, fp32 | 74.6 | −3.0 |
| base model, 4-bit (reported, not a hypothesis) | 61.6 | −16.0 |

8-bit prefill is indistinguishable from full precision within ±1 point: 8-bit minus full-precision base is +0.25 (p = 0.28, CI
[−0.1, +0.6]), and the same holds for the merged encoder (−0.2, CI [−0.6, +0.2]) — both intervals lie inside the pre-registered
±1-point margin. Latency and memory were not measured. A base document cache costs 2.97
points against a 3-point margin; the loss is significant (p = 2e-7; 12 of 16 cells) and exceeds 3 points in 47% of cluster
resamples, so it passes the registered test only on the margin. The average-merge encoder is not significantly better than the
base one (+0.7, p = 0.096). With the expert re-reading the whole instruction turn, the choice of encoder matters little; with
k = 3 it matters (§6.1). Documents here are short (27–226 characters), so nothing is claimed about long documents, and only
weights were quantised.

### 6.6 Negative result: one-pass ensembles of label-skewed silo experts

Can one prompt pass also serve an *ensemble*? Each of 5 multi-class real tasks was split across K = 4 silos by a per-class
Dirichlet(α = 0.5) draw (label skew), with one LoRA per silo, in two regimes: all silos use the dataset's label strings
(*shared*), or each silo has its own code book, known at inference (*own*). The late-bound ensemble reads out all four silo
experts over one prompt prefix and mixes their class probabilities. The prefix (base model or a uniform average of the four
adapters) was chosen on seed 0; hypotheses were judged on seed 1 (1,000 items).

**Table 6.** Silo ensembles, confirm seed.

| | shared codes | own codes |
|---|---|---|
| one LoRA trained on the pooled data (reference) | 80.4 | 80.4 |
| full ensemble (each expert reads the whole prompt) | **72.2** | 56.3 |
| best single silo per task (chosen with hindsight) | 69.4 | **62.0** |
| late-bound ensemble, base prefix | 62.8 | 51.1 |
| late-bound ensemble, averaged prefix (selected) | 64.6 | 43.0 |
| uniform average of the four adapters | 56.1 | 21.8 |

With shared codes the silos do need each other (full ensemble +18.2 over the mean silo, +2.8 over the hindsight-best silo,
p = 0.032 — a thin margin). The late-bound ensemble loses −7.6 to the full ensemble (p = 1e-10; −21.5 on TREC), although it beats
weight averaging by +8.5. With own codes even the full ensemble is below the best single silo, and the late-bound ensemble loses
−13.3. The failure does not depend on post-hoc choices (other prefix −9.4; prior-corrected mixture −7.4). The pre-stated reading
applies: these experts must read the prompt themselves. Unlike §6.1–6.3, the experts here are weak, label-skewed views of one task
whose probability mixture amplifies read-out errors, and the only merged prefix tested was a uniform average (RegMean was not a
condition). We make no claim that late binding works for ensembles.

## 7. Discussion

The results support one asymmetry. Merging LoRA experts damages their ability to *answer* — valid formats, within-task
discrimination, complete entity lists — more than their ability to *encode* a prompt that each expert then reads. Late binding
exploits exactly this: on real classification and on generative tasks with no label set, a RegMean cache with expert read-out
is within about one point of the experts, while the same merge used as a model is 15 points behind. The cost is one prompt pass
plus k tokens per expert, and no per-expert cache state.

The advantage is concentrated in small models: from 0.5B to 1.5B the margin over a constrained merged model shrinks by 10.7
points (CI [−15.1, −6.5]), and larger models were not tested. The advantage is not unconditional. A base-model cache is close to enough when the expert re-reads much of the prompt (§6.5) or
when the model is larger (§6.2, outside KLUE-NLI), and a constrained merged model catches up with scale. If these trends
continue, the case for a merged encoder at larger scale rests on prompts whose decisive features are computed across the prompt
and on outputs with no label set; we tested the latter only at 0.5B. Ensembles of weak, overlapping experts do not survive the
shared prompt pass (§6.6).

## 8. Limitations

1. **Scale.** Two sizes of one model family (Qwen2.5 0.5B and 1.5B); the generative suite, the document cache and the silo
   ensembles only at 0.5B. The 1.5B run used bf16 and the 0.5B runs fp32, which confounds comparisons of levels across sizes
   (all hypotheses are within-model).
2. **Short outputs.** Classification labels, extractive spans and short entity lists (≤ 48 new tokens); no long-form generation.
3. **The cache is not lossless at 0.5B** (−1.3 on real classification; −2.5 pooled over all four synthetic seeds, where dev seeds
   alone give −4.2). Effects vary across seeds, and with 16–20 cells per comparison cluster CIs are wide.
4. **Router-free selection is defined for classification** (label-set probability mass); generative tasks used the oracle
   expert.
5. **Label sets are disjoint across experts** in every benchmark; overlapping label sets were not tested.
6. **Cost** is counted in token forwards and stored floats, not wall-clock time, energy or serving-engine memory.
7. **The PReCache-style baseline** is our re-implementation in a different configuration, not the authors' system.
8. **No multi-task LoRA baseline.** We did not train a single LoRA jointly on the eight classification tasks (or the six
   generative ones), which is the simplest alternative to merging experts; the only pooled-data reference is in the silo
   experiment (§6.6). Stronger merges (TIES, DARE, Expert Merging) were also not compared.
9. **Cost vs. a router.** The 18% saving is against running all experts; against one expert chosen by a perfect router the
   shared cache costs 1.41 times as much (§3).
10. **Seeds.** Two seeds for each real-data suite, two confirm seeds for the generative suite, one for the silo ensembles.

## 9. Conclusion

A merged LoRA adapter is a poor answerer and a good reader. Using it only to encode the prompt once — RegMean on the LoRA
updates, with Gram matrices from unlabeled prompts — and letting the right expert answer over that cache equals the experts' pooled
accuracy on real classification at 1.5B, comes within 1.3 points at 0.5B, needs no router, and is indistinguishable from the
experts on generative tasks where no constrained decoder exists, at under a fifth of the prompt computation of running every
expert (1.41 times that of one perfectly routed expert). The advantage shrinks with model size and larger models were not tested.
The hypotheses behind the real-data, generative, document-cache and silo results were registered with recorded hashes before
they were tested, including the ones that failed; the synthetic experiments were not.

## References

Entries marked arXiv are cited by identifier; full bibliographic details are to be completed before submission.

- Chen, L. et al. (2023). Punica: Multi-tenant LoRA serving. arXiv:2310.18547.
- Greenewald, K. et al. (2025). Activated LoRA: Fine-tuned LLMs for intrinsics. arXiv:2504.12397.
- Hu, E. J. et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR.
- Ilharco, G. et al. (2023). Editing models with task arithmetic. ICLR.
- Jeon et al. (2026). LRAgent. arXiv:2602.01053.
- Jin, X. et al. (2023). Dataless knowledge fusion by merging weights of language models (RegMean). ICLR.
- Jung et al. (2026). SyMerge. arXiv:2412.19098.
- Li et al. (2025). Activated-LoRA serving in vLLM. arXiv:2512.17910.
- Ostapenko, O. et al. (2024). Towards modular LLMs by building and reusing a library of LoRAs (Arrow). ICML. arXiv:2405.11157.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Rajput (2026). Shared-Prefix KV Reuse. arXiv:2609.17109.
- Sheng, Y. et al. (2023). S-LoRA: Serving thousands of concurrent LoRA adapters. arXiv:2311.03285.
- Woo et al. (2026a). ICaRus. ICLR. arXiv:2603.13281.
- Woo et al. (2026b). PrefillShare. arXiv:2602.12029.
- Xu et al. (2025). ProDistill. ICML. arXiv:2502.12706.
- Yadav, P. et al. (2023). TIES-Merging: Resolving interference when merging models. NeurIPS.
- Yang, E. et al. (2024a). AdaMerging: Adaptive model merging for multi-task learning. ICLR. arXiv:2310.02575.
- Yang, E. et al. (2024b). Representation Surgery for multi-task model merging. ICML.
- arXiv:2411.02820 (DroidSpeak); arXiv:2511.07129 (LoGo); arXiv:2601.21795 (LoRAuter); arXiv:2604.06370 (ForkKV);
  arXiv:2606.05698 (Rethinking LoRA memory via KV compression); arXiv:2609.34054 (PReCache).
- Datasets: SQuAD v1.1 (Rajpurkar et al., 2016); KorQuAD v1 (Lim et al., 2019); KLUE (Park et al., 2021); CoNLL-2003
  (Tjong Kim Sang and De Meulder, 2003); WikiANN (Pan et al., 2017); NSMC (Park, 2016); AG News and DBpedia (Zhang et al., 2015);
  SST-2 (Socher et al., 2013); TREC (Li and Roth, 2002); Emotion (Saravia et al., 2018).

## Appendix A. Pre-registration record

Hashes are SHA-256 prefixes of the experiment scripts, recorded before each script's first full run.

| Experiment | Hypotheses | Outcome |
|---|---|---|
| Real data, late binding (76040b71) | HRL.1 base cache within 3 points; HRL.2 merged > base cache; HRL.3 router-free over base cache; HRL.4 shared cache does not hurt selection | HRL.2 held; HRL.1, HRL.3, HRL.4 failed |
| Real data, RegMean cache (7f75d172) | HGR.1 within 3 points of own; HGR.2 > base cache; HGR.3 > average cache; HGR.4 router-free within 5 points; HGR.5 router-free > union-constrained RegMean model; honesty check | HGR.1–5 held (HGR.5 had been predicted to tie); RegMean alone does not solve the benchmark |
| Real data, RegMean cache, 1.5B (2d4217ac) | same as above, same thresholds | all held; HGR.1 exact tie |
| Generative experts (fd1dfa26; an earlier version 354647ff was superseded before any result was read) | gate; HQ.1 cache > RegMean model; HQ.2 within 3 points; HQ.3 > base cache; HQ.4 average cache > average model; two honesty checks | gate 6/6; HQ.1–4 held; neither honesty check triggered |
| Document cache (8e1a9531) | HD.1 base document cache within 3 points; HD.2 8-bit free; HD.3 merged encoder > base; HD.4 merged encoder survives 8-bit | HD.1 held on the margin (2.97); HD.2, HD.4 held; HD.3 failed |
| Silo ensembles (a4328539) | HE.1 silos need each other; HE.2 late-bound ensemble within 2 points of full; HE.3/4 versus weight averaging; HE.5 merged prefix > base prefix | shared codes: HE.1, HE.4 held, HE.2, HE.5 failed; own codes: HE.3 held, HE.1, HE.2 failed, HE.5 reversed |
| Synthetic late binding | HL.1–HL.6 | near-oracle (HL.3) and max-log-prob router-free selection (HL.6) failed; the rest held |
| Synthetic RegMean cache | HG.1–HG.4 + honesty check | held on confirm seeds (HG.1 fails on dev seeds; HG.3 item-level only) |
| Synthetic PReCache-style correction | HP.1–HP.4 | HP.2 held; HP.1, HP.3, HP.4 failed |
| Synthetic mechanism and CASH | HM.1–6, HS.1–8, H7.1–5 | see Appendix B; the probe hypothesis (HM.4) failed |
| Union-constrained baseline, k sweep | none (exploratory) | reported as exploratory |

## Appendix B. Constraint-amortized self-healing (CASH)

Given a merged adapter and the union of the experts' label vocabularies — no labels and no experts — CASH decodes unlabeled
prompts under the label-set constraint, fine-tunes the merged adapter on its own constrained outputs (2 epochs, lr 1e-4), and
does so only if the free-generation validity rate on unlabeled prompts is below τ = 0.9. On three domains it lifts a linear merge
from 31.3% to 59.3% (p = 5e-25). Across scaling cells on confirm seeds the gated version improves the merge by +28.8 points on
average and never hurts it (minimum +0.0 over 20 cells); at N = 10, SVD 43.0 → 69.6 and linear 1.2 → 54.9. In every confirm cell,
however, CASH equals the merged model with constrained decoding: self-training amortises the constraint into the weights and
adds no accuracy. RegMean, with no training and no labels, reaches 73.3% in free generation on the same seeds against CASH's
69.6%. This negative finding motivated using the merge as a reader rather than repairing it as a speaker.

## Appendix C. Reproducibility

Experiment scripts (with their frozen hypotheses) are in `validation/`, results in `validation/results/`, and the recorded
hashes in `validation/PREREG_HASHES.txt`. The independent re-analyses are in `paper/`: `reanalyze_latebind.py`,
`reanalyze_regmean.py`, `reanalyze_latebind_real.py`, `reanalyze_regmean_real.py` (both model sizes), `reanalyze_genqa.py`
(re-scores every stored output), `reanalyze_doccache.py` and `reanalyze_lbe.py`. Tables are generated by `make_tables.py` and
figures by `make_figures.py` and `make_figures_real.py`, from read-only copies of the result files in `paper/inputs/`.
