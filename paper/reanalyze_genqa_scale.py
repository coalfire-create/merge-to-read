"""Independent re-analysis of a scale run of the generative suite (usage: python reanalyze_genqa_scale.py Qwen2.5-1.5B-Instruct).  (1) Re-score every stored output with a scorer written
here from the docstring's scoring spec (not imported from genqa_latebind.py) against gold in data/genqa.json,
and count disagreements with the recorded strict/lenient flags.  (2) Recompute HQ.1-4, H0.a/b on the confirm
seeds: exact McNemar, cluster bootstrap over the 12 (seed, task) cells, cell signs, Holm over HQ.1/3/4.
(3) Gold-side audit: gold items that contain their task's list separator (unreachable under STRICT)."""
import json, re, string, sys, unicodedata
from pathlib import Path
import numpy as np
from reanalyze_latebind_real import mcn, cboot, holm

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-7B-Instruct"
D = json.load(open(HERE / "inputs" / f"genqa_latebind_{TAG}.json"))
G = {t["name"]: t for t in json.load(open(HERE.parent / "validation" / "data" / "genqa.json"))}
TASKS = D["gated_tasks"]; CONF = [str(s) for s in D["confirm"]]
SPEC = {"squad": ("ANS:", None), "korquad": ("정답→", None), "klue_mrc": ("[[]]", None),
        "conll_org": ("ORG=", "|"), "wikiann_per": ("PER:", ";"), "klue_loc": ("장소{}", ",")}
P = set(string.punctuation) | set("·…“”‘’「」『』")

def nz(s):
    s = "".join(c for c in s.lower() if c not in P)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))

def own_body(line, task):
    l = line.strip()
    if task == "squad":   ok = l.startswith("ANS:"); b = l[4:]
    elif task == "korquad":
        m = re.match(r"정답\s*→", l); ok = bool(m); b = l[m.end():] if m else ""
    elif task == "klue_mrc": ok = l.startswith("[[") and l.endswith("]]") and len(l) > 4; b = l[2:-2]
    elif task == "conll_org": ok = l.startswith("ORG="); b = l[4:]
    elif task == "wikiann_per": ok = l.startswith("PER:"); b = l[4:]
    else: ok = l.startswith("장소{") and l.endswith("}") and len(l) > 4; b = l[3:-1]
    if not ok or not b.strip(): return None
    sep = SPEC[task][1]
    items = [nz(x) for x in (b.split(sep) if sep else [b])]
    return [x for x in items if x] if sep else ([nz(b)])

def strict(out, task, gold):
    line = out.strip().split("\n")[0] if out.strip() else ""
    p = own_body(line, task)
    return p is not None and sorted(set(p)) == sorted({nz(g) for g in gold})

dis = {}; flags = {}
for s in D["per_seed"]:
    for cond, per in D["per_seed"][s]["results"].items():
        for ti, task in enumerate(D["per_seed"][s]["tasks"]):
            test = G[task]["test"]; recs = per[ti]
            mine = [strict(r["out"], task, test[i]["content"]) for i, r in enumerate(recs)]
            n = sum(m != r["strict"] for m, r in zip(mine, recs))
            if n: dis[f"{s}/{cond}/{task}"] = n
            flags[(s, cond, task)] = np.array(mine, float)
            flags[(s, cond, task, "rec")] = np.array([r["strict"] for r in recs], float)
            flags[(s, cond, task, "len")] = np.array([r["lenient"] for r in recs], float)
print("strict disagreements (mine vs recorded):", dis or "none")
gold_sep = {t: sum(any(SPEC[t][1] in g for g in it["content"]) for it in G[t]["test"]) for t in TASKS if SPEC[t][1]}
print("gold items containing their own separator (unreachable):", gold_sep)

cells = lambda cond, kind="rec": [flags[(s, cond, t, kind)] if kind != "mine" else flags[(s, cond, t)] for s in CONF for t in TASKS]
T = [("HQ.1", "every:rm", "late:rm"), ("HQ.2", "own", "late:rm"), ("HQ.3", "late:base", "late:rm"),
     ("HQ.4", "every:avg", "late:avg"), ("H0.a", "own", "every:rm"), ("expl rm vs avg cache", "late:avg", "late:rm"),
     ("expl wrong vs base cache", "late:base", "late:wrong"), ("expl base cache vs own", "own", "late:base")]
out = {"disagreements": dis, "gold_sep": gold_sep, "tests": {}}
for tag, ka, kb in T:
    for kind in ("rec", "len"):
        ca, cb = cells(ka, kind), cells(kb, kind); a, b = np.concatenate(ca), np.concatenate(cb)
        p, n01, n10 = mcn(a, b); lo, hi = cboot(ca, cb)
        w = int(sum(x.mean() < y.mean() for x, y in zip(ca, cb))); l = int(sum(x.mean() > y.mean() for x, y in zip(ca, cb)))
        out["tests"][f"{tag}:{kind}"] = dict(a=ka, b=kb, acc_a=a.mean(), acc_b=b.mean(), diff=b.mean()-a.mean(), p=p,
                                             n01=n01, n10=n10, cluster_ci=[lo, hi], cells=[w, l])
        print(f"{tag:26s} {'STRICT ' if kind=='rec' else 'LENIENT'} {a.mean()*100:5.1f} -> {b.mean()*100:5.1f} d={(b.mean()-a.mean())*100:+5.1f} "
              f"p={p:.1e} ({n01} vs {n10}) CI[{lo*100:+.1f},{hi*100:+.1f}] cells {w}/{l}")
hp = holm([out["tests"][f"{t}:rec"]["p"] for t in ("HQ.1", "HQ.3", "HQ.4")]); print("Holm HQ.1/3/4:", hp)
out["per_task_strict"] = {c: {t: float(np.mean([flags[(s, c, t, 'rec')].mean() for s in CONF])) for t in TASKS}
                          for c in ["own", "late:rm", "late:avg", "late:base", "late:wrong", "every:rm", "every:avg", "every:base"]}
for c, v in out["per_task_strict"].items(): print(f"{c:12s}", " ".join(f"{x*100:5.1f}" for x in v.values()))
out["valid_every_rm"] = float(np.mean([r["valid"] for s in CONF for x in D["per_seed"][s]["results"]["every:rm"] for r in x]))
print("rm everywhere format-valid", out["valid_every_rm"])
json.dump(out, open(HERE / "inputs" / f"genqa_reanalysis_{TAG}.json", "w"), indent=1, default=float, ensure_ascii=False)


# Exploratory (post hoc): separator-agnostic content score -- strip any of the six format wrappers, split list
# tasks on any of , ; |, compare normalised sets; an item also counts if LENIENT already accepts it (gold
# entities may themselves contain a comma, e.g. WikiANN "Smedman , Lisa").  Separates "wrong separator / wrapper" from "wrong content".
WRAP = re.compile(r"^\s*(ANS:|정답\s*→|\[\[|ORG=|PER:?|장소\{)\s*|\s*(\]\]|\})\s*$")
def content_ok(out, task, gold):
    line = out.strip().split("\n")[0] if out.strip() else ""
    body = WRAP.sub("", WRAP.sub("", line))
    items = [nz(x) for x in re.split(r"[,;|]", body)] if SPEC[task][1] else [nz(body)]
    gs = {nz(g) for g in gold}
    if SPEC[task][1]:
        return {x for x in items if x} == gs or sorted({nz(re.sub(r"[,;|]", " ", g)) for g in gold}) == sorted({x for x in items if x})
    return items[0] == next(iter(gs))
agn = {}
for c in ["own", "late:rm", "every:rm", "every:avg"]:
    cl = [np.array([r["lenient"] or content_ok(r["out"], t, G[t]["test"][i]["content"]) for i, r in enumerate(D["per_seed"][s]["results"][c][TASKS.index(t)])], float)
          for s in CONF for t in TASKS]
    agn[c] = cl
    print(f"sep-agnostic {c:10s} {np.concatenate(cl).mean()*100:5.1f}  per task",
          " ".join(f"{np.mean([cl[si*len(TASKS)+j].mean() for si in range(len(CONF))])*100:5.1f}" for j in range(len(TASKS))))
a, b = np.concatenate(agn["every:rm"]), np.concatenate(agn["late:rm"]); p, n01, n10 = mcn(a, b); lo, hi = cboot(agn["every:rm"], agn["late:rm"])
print(f"HQ.1 sep-agnostic d={(b.mean()-a.mean())*100:+.1f} p={p:.1e} CI[{lo*100:+.1f},{hi*100:+.1f}]")
out["sep_agnostic"] = {c: float(np.concatenate(v).mean()) for c, v in agn.items()}
out["sep_agnostic_HQ1"] = dict(diff=float(b.mean()-a.mean()), p=p, cluster_ci=[float(lo), float(hi)])
json.dump(out, open(HERE / "inputs" / f"genqa_reanalysis_{TAG}.json", "w"), indent=1, default=float, ensure_ascii=False)
