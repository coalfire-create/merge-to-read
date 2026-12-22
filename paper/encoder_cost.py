"""What the merged encoder itself costs in weights and multiplications (added 2026-12-23; arithmetic, no model run).

dW* = (sum_i B_i A_i G_i)(sum_i G_i)^-1 = [B_1 ... B_N] [A_i G_i S^-1]_i, so its rank is at most N*r and it can be stored
exactly as one adapter of rank N*r (or densely, whichever is smaller, per map).  Writes inputs/encoder_cost.json."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
MODELS = {"0.5B": (896, 128, 24, 4), "1.5B": (1536, 256, 28, 2), "7B": (3584, 512, 28, 2)}  # hidden, k/v out, layers, bytes
R = 16
out = {}
for m, (h, kv, L, by) in MODELS.items():
    maps = [(h, h), (h, kv), (h, kv), (h, h)]  # q, k, v, o: (in, out)
    lora = lambda r: sum(r * (a + b) for a, b in maps) * L  # noqa: E731,B023
    for N in (6, 8):
        fac = sum(min(N * R * (a + b), a * b) for a, b in maps) * L
        out[f"{m} N={N}"] = {"one_expert_MB": lora(R) * by / 1e6, "encoder_factored_MB": fac * by / 1e6, "in_expert_adapters": fac / lora(R),
                             "encoder_folded_MB": sum(a * b for a, b in maps) * L * by / 1e6, "kv_bytes_per_token": 2 * kv * L * by,
                             "encoder_in_kv_tokens": fac * by / (2 * kv * L * by),
                             "patch_bytes_per_token_all_experts": 2 * R * L * by * N,
                             "breakeven_tokens_vs_patch": fac * by / (2 * R * L * by * N)}
base_macs = 494_032_768 - 151_936 * 896  # 0.5B parameters minus the tied embedding: multiplications per prefix token
out["extra_macs_per_prefix_token_0.5B_N6"] = out["0.5B N=6"]["encoder_factored_MB"] * 1e6 / 4 / base_macs
lat = json.load(open(H.parent / "validation" / "results" / "cash_long_latency.json"))
MiB = 2 ** 20 / 1e6  # the timing script stored MiB under the key "..._MB"
out["long_kv_MB"] = {L: {k: lat[L][f"kv_{k}_MB"] * MiB for k in ("separate", "shared", "kvbase")} for L in ("512", "1024", "2048", "4096")}
for L, v in out["long_kv_MB"].items():  # check the unit against tokens x bytes per token
    assert abs(v["shared"] * 1e6 / (lat[L]["mean_prefix_tokens"] * 24576) - 1) < 0.002, L
json.dump(out, open(H / "inputs" / "encoder_cost.json", "w"), indent=1)
if __name__ == "__main__":
    print(json.dumps(out, indent=1))
