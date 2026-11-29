"""Build data/genqa.json for genqa_latebind.py (CPU only, run once; owned by the paper-support session).

Six generative tasks with NO enumerable answer set (3 English, 3 Korean).  Each task has its own
output format, the free-form analogue of cash_real.json's dataset-prefixed label codes: an expert
must produce the right span(s) AND its own format.
  squad        SQuAD v1.1 extractive QA (en)          ->  "ANS: <span>"
  korquad      KorQuAD v1 extractive QA (ko)          ->  "정답 → <span>"
  klue_mrc     KLUE-MRC, answerable only (ko)         ->  "[[<span>]]"
  conll_org    CoNLL-2003, list ORG entities (en)     ->  "ORG=<a>|<b>"      (sentences with >= 1 ORG)
  wikiann_per  WikiANN-en, list PER entities (en)     ->  "PER: <a>; <b>"    (sentences with >= 1 PER)
  klue_loc     KLUE-NER, list LC entities (ko)        ->  "장소{<a>, <b>}"     (sentences with >= 1 LC)
QA contexts are clipped to a character window that contains the answer (en 420, ko 180 chars; Korean tokenises at ~1 token per char) so
prompt + answer stay <= 250 tokens; items longer than that are dropped.  Splits per task, data seed
2026 (independent of training seeds): train 200 (train split), unlab 100 (train split, disjoint;
labels never used), test 200 (validation split).  Gold is stored as the formatted string plus the
raw content (span or entity list) for scoring.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import chat, load_tokenizer  # noqa: E402

OUT = HERE / "data" / "genqa.json"
N_TRAIN, N_UNLAB, N_TEST, MAX_TOK = 200, 100, 200, 250
rng = random.Random(2026)
tok = load_tokenizer()

FORMAT = {
    "squad": lambda xs: f"ANS: {xs[0]}",
    "korquad": lambda xs: f"정답 → {xs[0]}",
    "klue_mrc": lambda xs: f"[[{xs[0]}]]",
    "conll_org": lambda xs: "ORG=" + "|".join(xs),
    "wikiann_per": lambda xs: "PER: " + "; ".join(xs),
    "klue_loc": lambda xs: "장소{" + ", ".join(xs) + "}",
}
INSTR = {
    "squad": "Answer the question with a span copied from the passage.",
    "korquad": "지문에서 그대로 복사한 구절로 질문에 답하라.",
    "klue_mrc": "다음 뉴스 지문을 읽고 질문의 답을 지문에서 찾아 써라.",
    "conll_org": "List every organization mentioned in the sentence.",
    "wikiann_per": "List every person mentioned in the text.",
    "klue_loc": "문장에 나오는 장소 개체명을 모두 나열하라.",
}


def window(ctx: str, start: int, ans: str, width: int) -> str | None:
    ctx = ctx.replace("\n", " ")
    if ctx[start:start + len(ans)] != ans:
        start = ctx.find(ans)
        if start < 0:
            return None
    lo = max(0, min(start - (width - len(ans)) // 2, len(ctx) - width))
    w = ctx[lo:lo + width]
    return w if ans in w else None


def qa_rows(ds, width, lang):
    rows = []
    for ex in ds:
        if ex.get("is_impossible") or not ex["answers"]["text"]:
            continue
        ans, st = ex["answers"]["text"][0].strip(), ex["answers"]["answer_start"][0]
        w = window(ex["context"], st, ans, width)
        if w and ans:
            q = f"Passage: {w}\nQuestion: {ex['question']}" if lang == "en" else f"지문: {w}\n질문: {ex['question']}"
            rows.append((q, [ans]))
    return rows


def bio_rows(ds, tag_names, want, joiner):
    rows = []
    for ex in ds:
        names = [tag_names[t] for t in ex["ner_tags"]]
        ents, cur = [], []
        for w, t in zip(ex["tokens"], names):
            if t == f"B-{want}":
                if cur:
                    ents.append(joiner.join(cur))
                cur = [w]
            elif t == f"I-{want}" and cur:
                cur.append(w)
            else:
                if cur:
                    ents.append(joiner.join(cur))
                cur = []
        if cur:
            ents.append(joiner.join(cur))
        ents = list(dict.fromkeys(ents))
        if ents:
            rows.append((f"Text: {' '.join(ex['tokens'])}", ents))
    return rows


def klue_loc_rows(ds):
    rows = []
    for ex in ds:
        s = ex["sentence"]
        ents = list(dict.fromkeys(m.group(1) for m in re.finditer(r"<([^<>:]+):LC>", s)))
        raw = re.sub(r"<([^<>:]+):[A-Z]{2}>", r"\1", s)
        if ents and all(e in raw for e in ents):
            rows.append((f"문장: {raw}", ents))
    return rows


def fits(name, rows):
    keep = []
    for x, ys in rows:
        p = f"{INSTR[name]}\n{x}"
        if len(tok(chat(p, FORMAT[name](ys)), add_special_tokens=False)["input_ids"]) <= MAX_TOK:
            keep.append((x, ys))
    return keep


def build():
    src = {
        "squad": lambda sp: qa_rows(load_dataset("rajpurkar/squad", split=sp), 420, "en"),
        "korquad": lambda sp: qa_rows(load_dataset("KorQuAD/squad_kor_v1", split=sp), 180, "ko"),
        "klue_mrc": lambda sp: qa_rows(load_dataset("klue/klue", "mrc", split=sp), 180, "ko"),
        "conll_org": lambda sp: bio_rows(d := load_dataset("tomaarsen/conll2003", split=sp), d.features["ner_tags"].feature.names, "ORG", " "),
        "wikiann_per": lambda sp: bio_rows(d := load_dataset("unimelb-nlp/wikiann", "en", split=sp), d.features["ner_tags"].feature.names, "PER", " "),
        "klue_loc": lambda sp: klue_loc_rows(load_dataset("klue/klue", "ner", split=sp)),
    }
    out = []
    for name, f in src.items():
        tr = fits(name, f("train"))
        te = fits(name, f("validation"))
        rng.shuffle(tr)
        rng.shuffle(te)
        seen, train, unlab = set(), [], []
        for x, ys in tr:  # de-duplicate prompts across train / unlab
            if x in seen:
                continue
            seen.add(x)
            (train if len(train) < N_TRAIN else unlab).append((x, ys))
            if len(unlab) >= N_UNLAB:
                break
        test = [(x, ys) for x, ys in te if x not in seen][:N_TEST]
        assert len(train) == N_TRAIN and len(unlab) == N_UNLAB and len(test) == N_TEST, (name, len(train), len(unlab), len(test))
        pack = lambda rows: [{"x": x, "content": ys, "y": FORMAT[name](ys)} for x, ys in rows]  # noqa: E731
        out.append({"name": name, "instruction": INSTR[name], "train": pack(train), "unlab": pack(unlab), "test": pack(test)})
        print(name, "pool", len(tr), len(te), "| example:", test[0][0][:80].replace("\n", " "), "->", FORMAT[name](test[0][1]), flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    build()
