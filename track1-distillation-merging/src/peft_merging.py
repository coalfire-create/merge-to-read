"""Apply weight-merging algorithms to real HuggingFace PEFT LoRA adapters."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import load_file, save_file

from merging import (
    linear_merge,
    measure_interference,
    svd_orthogonal_merge,
    symmetric_svd_orthogonal_merge,
    task_arithmetic_merge,
    ties_merge,
)

MergeMethod = Literal[
    "linear", "task_arithmetic", "ties", "svd_orthogonal", "symmetric_svd"
]


def _group_lora_pairs(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """Group `lora_A` and `lora_B` tensors by their base module prefix."""
    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for key, tensor in state_dict.items():
        if ".lora_A." in key:
            prefix = key.split(".lora_A.")[0]
            pairs[prefix]["A"] = tensor
            pairs[prefix]["A_key"] = key
        elif ".lora_B." in key:
            prefix = key.split(".lora_B.")[0]
            pairs[prefix]["B"] = tensor
            pairs[prefix]["B_key"] = key
    return pairs


def _factorize_delta_to_lora(
    delta: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress merged 2D delta matrix back into rank-r (lora_A, lora_B) via SVD."""
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    r = min(rank, s.numel())
    sqrt_s = torch.sqrt(s[:r])
    lora_b = (u[:, :r] * sqrt_s.unsqueeze(0)).to(delta.dtype)
    lora_a = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(delta.dtype)
    return lora_a, lora_b


def merge_peft_adapters(
    adapter_dirs: list[str | Path],
    output_dir: str | Path,
    method: MergeMethod = "svd_orthogonal",
    target_rank: int = 16,
    energy_threshold: float = 0.85,
    trim_density: float = 0.90,
    scaling: float = 1.0,
) -> dict[str, float]:
    """Merge multiple PEFT LoRA adapter directories into a single LoRA adapter.

    Returns mean layer-wise cosine similarity and subspace overlap between
    the first two adapters for diagnostic tracking.
    """
    if len(adapter_dirs) < 2:
        raise ValueError("Need at least two adapter directories to merge")

    loaded = []
    for d in adapter_dirs:
        sf_path = Path(d) / "adapter_model.safetensors"
        if not sf_path.exists():
            raise FileNotFoundError(f"Missing adapter_model.safetensors in {d}")
        loaded.append(_group_lora_pairs(load_file(str(sf_path))))

    common_prefixes = sorted(set.intersection(*(set(p.keys()) for p in loaded)))
    if not common_prefixes:
        raise ValueError("No overlapping LoRA target modules across adapters")

    merged_state: dict[str, torch.Tensor] = {}
    cos_sims: list[float] = []
    overlaps: list[float] = []

    for prefix in common_prefixes:
        deltas = [
            (pairs[prefix]["B"].float() @ pairs[prefix]["A"].float())
            for pairs in loaded
        ]

        if len(deltas) >= 2:
            stats = measure_interference(deltas[0], deltas[1])
            cos_sims.append(stats["cosine_similarity"])
            overlaps.append(stats["subspace_overlap"])

        if method == "linear":
            merged_delta = linear_merge(deltas)
        elif method == "task_arithmetic":
            merged_delta = task_arithmetic_merge(deltas, scaling=scaling)
        elif method == "ties":
            merged_delta = ties_merge(deltas, density=trim_density, scaling=scaling)
        elif method == "svd_orthogonal":
            merged_delta = svd_orthogonal_merge(
                deltas,
                energy_threshold=energy_threshold,
                trim_density=trim_density,
                scaling=scaling,
            )
        elif method == "symmetric_svd":
            merged_delta = symmetric_svd_orthogonal_merge(
                deltas,
                energy_threshold=energy_threshold,
                trim_density=trim_density,
                consensus_scale=0.5 * scaling,
                unique_scale=0.8 * scaling,
            )
        else:
            raise ValueError(f"Unknown merge method: {method}")

        orig_dtype = loaded[0][prefix]["A"].dtype
        lora_a, lora_b = _factorize_delta_to_lora(merged_delta, rank=target_rank)
        merged_state[loaded[0][prefix]["A_key"]] = lora_a.to(orig_dtype).contiguous()
        merged_state[loaded[0][prefix]["B_key"]] = lora_b.to(orig_dtype).contiguous()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file(merged_state, str(out_path / "adapter_model.safetensors"))

    # Update adapter_config.json to match target_rank while preserving alpha/r scale
    cfg_src = Path(adapter_dirs[0]) / "adapter_config.json"
    if cfg_src.exists():
        cfg = json.loads(cfg_src.read_text())
        orig_r = cfg.get("r", target_rank)
        orig_alpha = cfg.get("lora_alpha", target_rank * 2)
        cfg["r"] = target_rank
        cfg["lora_alpha"] = max(1, int(round(orig_alpha * (target_rank / max(orig_r, 1)))))
        (out_path / "adapter_config.json").write_text(json.dumps(cfg, indent=2))

    return {
        "num_merged_modules": float(len(common_prefixes)),
        "mean_cosine_similarity": sum(cos_sims) / max(len(cos_sims), 1),
        "mean_subspace_overlap": sum(overlaps) / max(len(overlaps), 1),
    }

