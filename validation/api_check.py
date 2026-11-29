"""CPU-only contract check: logits_to_keep + output_hidden_states together, on a tiny random model.

Validates the kwarg combination cash_mech.last_token_states / constrained_eval rely on, without
loading the real checkpoint (so it needs no GPU lock and ~no memory).
"""
import os
import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Only the architecture config is used (tiny random model is built from it); no weights are loaded.
# Set RESEARCH_MODEL_PATH to a local checkpoint dir, or leave unset to fetch the config from the Hub.
cfg = AutoConfig.from_pretrained(os.environ.get("RESEARCH_MODEL_PATH", "Qwen/Qwen2.5-0.5B-Instruct"))
cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size = 2, 64, 128
cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
m = AutoModelForCausalLM.from_config(cfg).eval()
ids = torch.randint(0, 100, (3, 12))
att = torch.ones_like(ids)

with torch.no_grad():
    r = m(input_ids=ids, attention_mask=att, output_hidden_states=True, logits_to_keep=1)
    print("both kwargs ok | hidden_states:", len(r.hidden_states),
          "each", tuple(r.hidden_states[0].shape), "| logits", tuple(r.logits.shape))
    assert len(r.hidden_states) == cfg.num_hidden_layers + 1
    assert r.hidden_states[-1].shape[1] == ids.shape[1], "hidden states must cover all positions"
    assert r.logits.shape[1] == 1, "logits must be restricted to the last position"

    full = m(input_ids=ids, attention_mask=att).logits
    assert torch.allclose(full[:, -1:], r.logits, atol=1e-5), "last-position logits must match"
    print("last-position logits identical to the unrestricted forward")

    span = 3
    k = m(input_ids=ids, attention_mask=att, logits_to_keep=span + 1).logits
    assert k.shape[1] == span + 1
    assert torch.allclose(full[:, -(span + 1):], k, atol=1e-5)
    print(f"logits_to_keep={span+1} slice equals full[:, -{span+1}:] -> constrained_eval slicing is sound")
print("PASS")
