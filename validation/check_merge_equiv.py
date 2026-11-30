"""Numerical check that the 7B memory-only edit of cash_regmean_cache.py leaves the merge unchanged.
Runs cache_matching_merge from the pre-7B version (cash_regmean_cache_pre7b.py) and the current version on the
same model, experts and unlabeled prompts, and prints the max |difference| of every merged LoRA update and of
the residual diagnostics.  Usage: RESEARCH_MODEL_PATH=<0.5B> RESEARCH_DTYPE=float32 python check_merge_equiv.py <expert_dir> ..."""
import json
import sys
from pathlib import Path
import torch
import cash_regmean_cache as NEW
import cash_regmean_cache_pre7b as OLD
from cash_latebind import Switch, load_lowrank
from common import load_model, load_tokenizer

dirs = [Path(x) for x in sys.argv[1:]]
d = json.load(open(Path(__file__).resolve().parent / "data" / "genqa.json"))
names = [p.name.replace("expert_", "") for p in dirs]
tasks = {t["name"]: t for t in d}
specs = [{"unlab": [(f"{tasks[n]['instruction']}\n{r['x']}", None) for r in tasks[n]["unlab"][:8]]} for n in names]
tok = load_tokenizer(); model = load_model(); sw = Switch(model); E = [load_lowrank(p) for p in dirs]
with torch.no_grad():
    a, ia = OLD.cache_matching_merge(model, tok, sw, E, specs)
    b, ib = NEW.cache_matching_merge(model, tok, sw, E, specs)
gap = max(max((x.float() - y.float()).abs().max().item() for x, y in zip(a[n], b[n])) for n in a)
print(json.dumps({"layers": len(a), "max_abs_diff_merged_factors": gap, "info_equal": ia == ib}), flush=True)
