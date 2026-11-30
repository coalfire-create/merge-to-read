# Models and datasets used — licences

**Compiled from the maintainers' recollection of each upstream card, NOT yet re-verified against the live Hub pages. Re-check every row before publishing.** This repository ships no model weights and no dataset text (`validation/data/` and `paper/inputs/genqa_latebind*.json` (0.5B and 7B) are deliberately excluded because they contain third-party text; rebuild with `validation/cash_real_data.py` and `validation/genqa_data.py`).

| Resource | Used for | Licence (to verify) | Note |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | main backbone | Apache-2.0 | |
| Qwen2.5-1.5B-Instruct | scale run | Apache-2.0 | (3B and 72B have different terms; not used) |
| NSMC (`Blpeng/nsmc`) | classification | CC0-1.0 | |
| KLUE (`klue/klue`: YNAT, NLI, MRC, NER) | classification, QA, NER | CC BY-SA 4.0 | share-alike applies to redistributed derivatives |
| AG News (`fancyzhx/ag_news`) | classification | no explicit licence; "research use" terms from the source | non-commercial caveat |
| SST-2 (`stanfordnlp/sst2`) | classification | unspecified on the card | derived from Rotten Tomatoes reviews |
| TREC-QC (`SetFit/TREC-QC`) | classification | unspecified | |
| Emotion (`dair-ai/emotion`) | classification | card says "other" | |
| DBpedia-14 (`fancyzhx/dbpedia_14`) | classification | CC BY-SA 3.0 | |
| SQuAD (`rajpurkar/squad`) | extractive QA | CC BY-SA 4.0 | |
| KorQuAD 1.0 (`KorQuAD/squad_kor_v1`) | extractive QA | CC BY-ND 2.0 KR | **no-derivatives: do not redistribute subsets/outputs** |
| CoNLL-2003 (`tomaarsen/conll2003`) | NER | Reuters corpus research-only terms | **do not redistribute text** |
| WikiANN (`unimelb-nlp/wikiann`) | NER | unclear on the card | |

Code in this repository: Apache-2.0 (see `LICENSE`). Result JSONs shipped under `paper/inputs/` and `validation/results/` contain per-item correctness flags and aggregate numbers only (checked for the classification, scale, document-cache, silo-ensemble and synthetic suites); the generative-suite result file is withheld because it embeds prompts, gold spans and model outputs.
