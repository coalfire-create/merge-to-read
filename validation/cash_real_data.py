"""Build the fixed public-data subsets for cash_real.py (CPU only, run once).

8 public classification datasets (3 Korean, 5 English). For each domain:
  train  200  (from the official train split)  -> expert LoRA training only
  unlab  200  (train split, disjoint from train; labels are never used by CASH)
  test   300  (official test/validation split; never seen in training)
Labels are mapped to domain-specific code strings ("감성:긍정", "NEWS:Sports", ...) so that a
merged model must emit the right domain's interface. The subsets are sampled with a fixed data
seed (1234), independent of the training seeds, and written to data/cash_real.json.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parent / "data" / "cash_real.json"
N_TRAIN, N_UNLAB, N_TEST = 200, 200, 300
rng = random.Random(1234)


def clip(s: str, n: int = 280) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "…"


def take(rows: list[tuple[str, str]], n: int, exclude: set[str]) -> list[tuple[str, str]]:
    rows = [r for r in rows if r[0] not in exclude]
    rng.shuffle(rows)
    out, seen = [], set()
    for p, y in rows:
        if p not in seen:
            seen.add(p)
            out.append((p, y))
        if len(out) == n:
            break
    exclude |= {p for p, _ in out}
    return out


def build(name, train_rows, test_rows, labels, instruction):
    used: set[str] = set()
    test = take(test_rows, N_TEST, used)
    train = take(train_rows, N_TRAIN, used)
    unlab = take(train_rows, N_UNLAB, used)
    assert len(test) == N_TEST and len(train) == N_TRAIN and len(unlab) == N_UNLAB, name
    return {"name": name, "labels": labels, "instruction": instruction,
            "train": train, "unlab": unlab, "test": test}


def main() -> None:
    domains = []

    ds = load_dataset("Blpeng/nsmc")
    lab = {0: "감성:부정", 1: "감성:긍정"}
    f = lambda s: [(clip(r["document"]), lab[r["label"]]) for r in s if r["document"]]  # noqa: E731
    domains.append(build("nsmc", f(ds["train"].select(range(20000))), f(ds["test"].select(range(5000))),
                         list(lab.values()), "영화 리뷰의 감성을 분류하라."))

    ds = load_dataset("klue/klue", "ynat")
    names = ds["train"].features["label"].names
    lab = {i: f"주제:{n}" for i, n in enumerate(names)}
    f = lambda s: [(clip(r["title"]), lab[r["label"]]) for r in s]  # noqa: E731
    domains.append(build("klue_ynat", f(ds["train"].select(range(20000))), f(ds["validation"]),
                         list(lab.values()), "뉴스 제목의 주제를 분류하라."))

    ds = load_dataset("klue/klue", "nli")
    ko = {"entailment": "함의", "neutral": "중립", "contradiction": "모순"}
    names = ds["train"].features["label"].names
    lab = {i: f"관계:{ko[n]}" for i, n in enumerate(names)}
    f = lambda s: [(f"전제: {clip(r['premise'], 160)} / 가설: {clip(r['hypothesis'], 120)}", lab[r["label"]])  # noqa: E731
                   for r in s if r["label"] in lab]
    domains.append(build("klue_nli", f(ds["train"].select(range(20000))), f(ds["validation"]),
                         list(lab.values()), "전제와 가설의 관계를 분류하라."))

    ds = load_dataset("fancyzhx/ag_news")
    names = ds["train"].features["label"].names
    lab = {i: f"NEWS:{n}" for i, n in enumerate(names)}
    f = lambda s: [(clip(r["text"]), lab[r["label"]]) for r in s]  # noqa: E731
    domains.append(build("ag_news", f(ds["train"].select(range(20000))), f(ds["test"]),
                         list(lab.values()), "Classify the topic of this news article."))

    ds = load_dataset("stanfordnlp/sst2")
    lab = {0: "SENT:negative", 1: "SENT:positive"}
    f = lambda s: [(clip(r["sentence"]), lab[r["label"]]) for r in s]  # noqa: E731
    domains.append(build("sst2", f(ds["train"].select(range(20000))), f(ds["validation"]),
                         list(lab.values()), "Classify the sentiment of this movie review."))

    ds = load_dataset("SetFit/TREC-QC")
    f = lambda s: [(clip(r["text"]), f"QTYPE:{r['label_coarse_original']}") for r in s]  # noqa: E731
    labels = sorted({f"QTYPE:{x}" for x in ds["train"]["label_coarse_original"]})
    domains.append(build("trec", f(ds["train"]), f(ds["test"]), labels,
                         "Classify what type of answer this question asks for."))

    ds = load_dataset("dair-ai/emotion", "split")
    names = ds["train"].features["label"].names
    lab = {i: f"EMO:{n}" for i, n in enumerate(names)}
    f = lambda s: [(clip(r["text"]), lab[r["label"]]) for r in s]  # noqa: E731
    domains.append(build("emotion", f(ds["train"]), f(ds["test"]), list(lab.values()),
                         "Classify the emotion expressed in this text."))

    ds = load_dataset("fancyzhx/dbpedia_14")
    names = ds["train"].features["label"].names
    keep = [0, 1, 2, 3, 4, 6]  # Company, EducationalInstitution, Artist, Athlete, OfficeHolder, Building
    lab = {i: f"ENTITY:{names[i]}" for i in keep}
    f = lambda s: [(clip(f"{r['title']}. {r['content']}", 240), lab[r["label"]]) for r in s if r["label"] in lab]  # noqa: E731
    domains.append(build("dbpedia", f(ds["train"].shuffle(seed=0).select(range(30000))),
                         f(ds["test"].shuffle(seed=0).select(range(20000))), list(lab.values()),
                         "Classify the category of this Wikipedia entity."))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(domains, ensure_ascii=False))
    for d in domains:
        from collections import Counter
        print(d["name"], len(d["labels"]), "labels; test dist", dict(Counter(y for _, y in d["test"])))
    print("saved", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
