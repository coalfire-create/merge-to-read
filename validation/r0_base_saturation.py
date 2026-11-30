"""R0 (exploratory, see cloud7b/PREREG_R0_SATURATION.md): base model alone, own-label constrained decoding, 7B."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genqa_latebind_scale  # noqa: F401,E402  (Switch.set dtype cast; no adapter is used here)
from cash_latebind import Switch, argmax, label_scores  # noqa: E402
from common import chat, load_model, load_tokenizer, save_json  # noqa: E402

domains = json.loads((HERE / "data" / "cash_real.json").read_text())
ref = json.loads((HERE / "results" / "cash_regmean_real_Qwen2.5-7B-Instruct.json").read_text())["table"]["own"]["per_dataset"]
tok = load_tokenizer(); model = load_model(); sw = Switch(model); sw.set(None, None)
out, sat = {}, 0
for d in domains:
    test, labels = d["test"][:200], d["labels"]
    prompts, gold = [chat(f"{d['instruction']}\n{x}") for x, _ in test], [y for _, y in test]
    flags = [labels[argmax(x)] == g for x, g in zip(label_scores(model, tok, sw, prompts, labels, 0), gold)]
    acc, own = sum(flags) / len(flags), ref[d["name"]]
    s = acc >= own - 0.03; sat += s
    out[d["name"]] = {"base_cons": acc, "own": own, "gap": acc - own, "saturated": bool(s), "flags": flags}
    print(f"{d['name']:<10} base_cons={acc:.3f} own={own:.3f} gap={100*(acc-own):+.1f} saturated={s}", flush=True)
verdict = "near saturation (ceiling effect reading)" if sat >= 6 else "adapters still needed (reversal stands)"
print(f"saturated {sat}/8 -> {verdict}", flush=True)
print("saved", save_json({"saturated": sat, "verdict": verdict, "per_dataset": out}, "r0_base_saturation_Qwen2.5-7B-Instruct.json"))
