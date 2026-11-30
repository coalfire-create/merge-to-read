"""Diagnostic for the bf16 impl_check gaps (not a registered test): on 16 prompts, compare the PEFT expert with the
hook path (expert everywhere) and late-bound cached vs recomputed decoding; report max |logit diff|, the bf16 spacing at
that logit magnitude, and whether the top-1 token agrees."""
import json, sys
from pathlib import Path
import torch
import genqa_latebind_scale  # noqa: F401
from cash_latebind import Switch, load_lowrank
from common import DEVICE, chat, load_model, load_tokenizer, release_memory
d = json.load(open(Path(__file__).resolve().parent / "data" / "genqa.json"))
prompts = [chat(f"{t['instruction']}\n{r['x']}") for t in d for r in t["test"][:3]][:16]
tok = load_tokenizer(); enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
with torch.no_grad():
    m = load_model(Path(sys.argv[1])); ref = m(**enc).logits[:, -1].float().cpu(); del m; release_memory()
    base = load_model(); sw = Switch(base); e = load_lowrank(Path(sys.argv[1])); sw.set(e, e)
    hook = base.lm_head(base.model(**enc).last_hidden_state[:, -1]).float().cpu()
gap = (ref - hook).abs().max().item(); mag = ref.abs().max().item()
ulp = 2.0 ** (torch.floor(torch.log2(torch.tensor(mag))).item() - 7)
print(json.dumps({"n_prompts": len(prompts), "max_abs_diff": gap, "max_logit": mag, "bf16_spacing_at_max": ulp,
                  "top1_agree": float((ref.argmax(-1) == hook.argmax(-1)).float().mean())}), flush=True)
