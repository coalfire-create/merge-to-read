# Models and datasets used — licences

**Licence fields read from the Hugging Face cards on 2026-12-22** (NSMC from its GitHub README). This repository ships no model weights and no dataset text (`validation/data/` and `paper/inputs/genqa_latebind*.json` (0.5B and 7B) are deliberately excluded because they contain third-party text; rebuild with `validation/cash_real_data.py` and `validation/genqa_data.py`).

| Resource | Used for | Licence (card, 2026-12-22) | Note |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | main backbone | Apache-2.0 | |
| Qwen2.5-1.5B-Instruct | scale run | Apache-2.0 | |
| Qwen2.5-7B-Instruct | scale run | Apache-2.0 | |
| NSMC (`Blpeng/nsmc`) | classification | none on the card; CC0-1.0 in the original repository (`e9t/nsmc`) | |
| KLUE (`klue/klue`: YNAT, NLI, MRC, NER) | classification, QA, NER | CC BY-SA 4.0 | share-alike applies to redistributed derivatives |
| AG News (`fancyzhx/ag_news`) | classification | "unknown" on the card | check the source's terms before commercial use |
| SST-2 (`stanfordnlp/sst2`) | classification | "unknown" on the card | derived from Rotten Tomatoes reviews |
| TREC-QC (`SetFit/TREC-QC`) | classification | unspecified | |
| Emotion (`dair-ai/emotion`) | classification | card says "other" | |
| DBpedia-14 (`fancyzhx/dbpedia_14`) | classification | CC BY-SA 3.0 | |
| SQuAD (`rajpurkar/squad`) | extractive QA | CC BY-SA 4.0 | |
| KorQuAD 1.0 (`KorQuAD/squad_kor_v1`) | extractive QA | CC BY-ND 4.0 | **no-derivatives: do not redistribute subsets/outputs** |
| CoNLL-2003 (`tomaarsen/conll2003`) | NER | card says "other" (Reuters corpus terms) | **do not redistribute text** |
| WikiANN (`unimelb-nlp/wikiann`) | NER | "unknown" on the card | |

Code in this repository: Apache-2.0 (see `LICENSE`). Result JSONs shipped under `paper/inputs/` and `validation/results/` contain per-item correctness flags and aggregate numbers only (string contents checked for every file); the generative-suite result files are withheld, and the long-document file is shipped with its model outputs removed.
