"""Re-apply the registered FIDELITY analysis (validation/fidelity_confirm.py, hash 2e36634c, imported unchanged)
to the stored generative outputs of all three sizes.  1.5B is the registered confirmation; 0.5B and 7B are the
exploratory numbers that motivated it (re-computed here, not tested).  Writes inputs/fidelity_scale.json."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation"))
import fidelity_confirm as F
SRC = {"0.5B": HERE / "inputs" / "genqa_latebind.json",
       "1.5B": HERE / "inputs" / "genqa_latebind_Qwen2.5-1.5B-Instruct.json",
       "7B": HERE / "inputs" / "genqa_latebind_Qwen2.5-7B-Instruct.json"}
out = {}
for k, p in SRC.items():
    F.SRC = p
    F.FLOOR_F = HERE / "inputs" / ("fidelity_floor_qwen2.5-1.5b-instruct.json" if k == "1.5B" else "none.json")
    out[k] = F.analyse()
    r = out[k]
    print(k, "CHANGED", {a: round(v * 100, 1) for a, v in r["changed"].items() if a.startswith("late")},
          "retrain", round(r["tests"]["FA.3"]["b"] * 100, 1), "LOST", {a: round(v * 100, 1) for a, v in r["lost"].items() if a.startswith("late")},
          "floor", r.get("floor"))
    for t, v in r["tests"].items():
        print("  ", t, f"{v['a']*100:.1f} vs {v['b']*100:.1f} d={v['b_minus_a']*100:+.1f} CI[{v['ci'][0]*100:+.1f},{v['ci'][1]*100:+.1f}] p_holm={v['p_holm']:.1e} cells {v['cells_lower']}/{v['cells']} holds={v['holds']}")
json.dump(out, open(HERE / "inputs" / "fidelity_scale.json", "w"), indent=1)
