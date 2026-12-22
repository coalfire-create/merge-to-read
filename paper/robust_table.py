"""Prints the rows of Table tab:robust (peerj/main.tex, Appendix) from inputs/robust_stats.json."""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parent / "inputs" / "robust_stats.json"))
r1 = lambda x: Decimal(repr(round(x, 8))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)  # noqa: E731
sg = lambda x: f"{r1(x):+}" if r1(x) else "0.0"  # noqa: E731


def p(x):
    if x >= 0.0095:
        return f"{x:.2f}" if x >= 0.0995 else f"{x:.3f}"
    if x >= 0.0005:
        return f"{x:.4f}".rstrip("0")
    m, e = f"{x:.0e}".split("e")
    return f"{m}\\mathrm{{e}}{{-{int(e[1:])}}}"


ROWS = [("Classification, $k=3$ (8 datasets)", [(f"{s}: {lab}", f"cls {s}", key) for s in ("0.5B", "1.5B", "7B") for lab, key in (
            ("RegMean cache $-$ own", "HGR.1 RegMean cache vs own"), ("RegMean $-$ base cache", "HGR.2 RegMean vs base cache"),
            ("RegMean $-$ average cache", "HGR.3 RegMean vs average cache"), ("router-free $-$ constrained RegMean model", "HGR.5 router-free vs union-constrained RegMean model"))]
         + [("0.5B: merge without the reader $-$ full merge", "stale merge 0.5B", "merge without the reading expert vs full merge")]
         + [(f"0.5B: {lab}", "merges 0.5B", k) for lab, k in (("RegMean $-$ TIES cache", "HB.1a RegMean vs TIES cache"), ("RegMean $-$ DARE cache", "HB.1b RegMean vs DARE cache"),
            ("router-free $-$ constrained TIES model", "HB.2a router-free RegMean vs TIES model"), ("router-free $-$ constrained DARE model", "HB.2b router-free RegMean vs DARE model"))]
         + [(f"{s}: router-free $-$ joint LoRA", f"joint {s}", "HJ.2 router-free RegMean vs joint") for s in ("0.5B", "1.5B")]),
        ("Open outputs, $k=3$ (6 tasks)", [(f"{s}: {lab}", f"gen {s}", key) for s in ("0.5B", "1.5B", "7B") for lab, key in (
            ("RegMean cache $-$ own", "HQ.2 RegMean cache vs own"), ("RegMean $-$ base cache", "HQ.3 RegMean vs base cache"),
            ("RegMean cache $-$ RegMean model", "HQ.1 RegMean cache vs RegMean model"))]
         + [("1.5B: answers changed, base $-$ RegMean cache", "answers 1.5B", "FA.1 changed: base minus RegMean"),
            ("1.5B: answers changed, retrained $-$ RegMean", "answers 1.5B", "FA.3 changed: retrained minus RegMean (seed 1)"),
            ("1.5B: correct answers lost, base $-$ RegMean", "answers 1.5B", "FA.4 lost: base minus RegMean")]),
        ("Documents of 2,048 tokens (3 tasks)", [(f"0.5B: {lab}", "long 2048", key) for lab, key in (
            ("RegMean cache $-$ own", "RegMean cache vs own (HL.3)"), ("RegMean $-$ base cache", "RegMean cache vs base cache (HL.2)"),
            ("RegMean cache $-$ K/V correction", "RegMean cache vs K/V correction (HL.1)"))])]


def rows():
    out = []
    for head, items in ROWS:
        out.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{head}}}}} \\\\")
        for lab, g, k in items:
            c = R[g][k]
            lo, hi = c["dataset_t_ci"]
            out.append(f"{lab} & ${sg(c['diff'])}$ & ${p(c['mcnemar_p'])}$ & ${p(c['item_p'])}$ & $[{sg(lo)},{sg(hi)}]$ & {c['datasets_b_ahead']}/{c['datasets_b_behind']} \\\\")
    return out


if __name__ == "__main__":
    print("\n".join(rows()))
