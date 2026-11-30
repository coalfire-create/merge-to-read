"""Late-binding exactness check (cash_latebind.impl_check, unchanged) on a larger model / CUDA, with the same
Switch.set dtype cast as the scale wrappers.  Usage: python impl_check_scale.py <expert_dir>
Prints max |logit| gaps: peft_vs_hooks, mask_vs_shortcut, cached_vs_recomputed (all should be ~0 up to bf16)."""
import json
import sys
from pathlib import Path
import genqa_latebind_scale  # noqa: F401  (applies the Switch.set cast)
import cash_latebind as LB
from common import chat, load_tokenizer

d = json.load(open(Path(__file__).resolve().parent / "data" / "genqa.json"))
t0 = d[0]
prompts = [chat(f"{t0['instruction']}\n{r['x']}") for r in t0["test"][:4]]
tok = load_tokenizer()
print(json.dumps(LB.impl_check(tok, Path(sys.argv[1]), prompts)), flush=True)
