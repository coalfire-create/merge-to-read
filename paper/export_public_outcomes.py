"""Per-item 0/1 outcomes of the generative suite without prompts, gold answers or model outputs, so that robust_stats.py and
make_figures_peerj.py run from files that can be shared (some dataset licences forbid redistributing text).
strict = correct in the task's own format; changed = answer text differs from the expert's own answer (rule of fidelity_confirm.py).
Reads inputs/genqa_latebind*.json (not shared), writes inputs/genqa_public_outcomes.json."""
import json
import re
from pathlib import Path

IN = Path(__file__).resolve().parent / "inputs"
FILES = {"0.5B": "genqa_latebind.json", "1.5B": "genqa_latebind_Qwen2.5-1.5B-Instruct.json", "7B": "genqa_latebind_Qwen2.5-7B-Instruct.json"}
ans = lambda s: re.sub(r"\s+", " ", s[:120].strip().split("\n")[0].lower()).strip()  # noqa: E731
bits = lambda f: "".join("1" if x else "0" for x in f)  # noqa: E731
out = {}
for size, f in FILES.items():
    P = json.load(open(IN / f))["per_seed"]
    out[size] = {"tasks": P["1"]["tasks"], "strict": {}, "changed": {}, "retrained_changed_seed2_vs_seed1": [
        bits(ans(x["out"]) != ans(y["out"]) for x, y in zip(a, b)) for a, b in zip(P["1"]["results"]["own"], P["2"]["results"]["own"])]}
    for s in P:
        R = P[s]["results"]
        out[size]["strict"][s] = {arm: [bits(r["strict"] for r in t) for t in R[arm]] for arm in R}
        out[size]["changed"][s] = {arm: [bits(ans(x["out"]) != ans(y["out"]) for x, y in zip(p, q)) for p, q in zip(R["own"], R[arm])] for arm in R}
json.dump(out, open(IN / "genqa_public_outcomes.json", "w"), indent=0)
print("saved", (IN / "genqa_public_outcomes.json").stat().st_size // 1024, "KB")
