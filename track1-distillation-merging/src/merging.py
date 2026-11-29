"""Core algorithms for multi-adapter LoRA weight merging and interference analysis."""

from __future__ import annotations

import torch


def _orthonormal_bases_from_svd(
    matrix: torch.Tensor, energy_threshold: float = 0.90
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract left (U) and right (V) singular vectors capturing `energy_threshold` energy."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix for SVD, got shape {tuple(matrix.shape)}")

    u, s, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
    total_energy = torch.sum(s ** 2)
    if total_energy <= 1e-12:
        return u[:, :0], vh[:0, :].T

    cumulative_ratio = torch.cumsum(s ** 2, dim=0) / total_energy
    rank = int(torch.searchsorted(cumulative_ratio, energy_threshold).item()) + 1
    rank = min(rank, s.numel())
    return u[:, :rank], vh[:rank, :].T


def _trim_magnitude(tensor: torch.Tensor, density: float) -> torch.Tensor:
    """Keep only top-`density` fraction of parameters by absolute magnitude."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    if density == 1.0:
        return tensor

    flat = tensor.abs().view(-1)
    k = max(1, int(flat.numel() * density))
    threshold = torch.topk(flat, k, sorted=False).values.min()
    mask = tensor.abs() >= threshold
    return tensor * mask


def linear_merge(
    deltas: list[torch.Tensor], weights: list[float] | None = None
) -> torch.Tensor:
    """Weighted average of delta weights."""
    if not deltas:
        raise ValueError("deltas must not be empty")
    if weights is None:
        weights = [1.0 / len(deltas)] * len(deltas)
    if len(deltas) != len(weights):
        raise ValueError("deltas and weights must have the same length")

    merged = torch.zeros_like(deltas[0])
    for delta, w in zip(deltas, weights):
        merged = merged + w * delta
    return merged


def task_arithmetic_merge(
    deltas: list[torch.Tensor], scaling: float = 1.0
) -> torch.Tensor:
    """Sum task vectors scaled by `scaling`."""
    if not deltas:
        raise ValueError("deltas must not be empty")
    return scaling * sum(deltas[1:], start=deltas[0].clone())


def ties_merge(
    deltas: list[torch.Tensor], density: float = 0.7, scaling: float = 1.0
) -> torch.Tensor:
    """TIES-Merging: Trim low-magnitude weights, elect majority sign, disjoint mean."""
    if not deltas:
        raise ValueError("deltas must not be empty")

    trimmed = [_trim_magnitude(d, density) for d in deltas]
    stacked = torch.stack(trimmed, dim=0)

    # Elect dominant sign per parameter based on sum of magnitudes
    elected_sign = torch.sign(torch.sum(stacked, dim=0))
    # Mask parameters whose sign disagrees with the elected sign
    agree_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)

    summed = torch.sum(stacked * agree_mask, dim=0)
    counts = torch.clamp(torch.sum(agree_mask, dim=0), min=1)
    return scaling * (summed / counts)


def _expand_orthonormal_basis(
    existing: torch.Tensor, addition: torch.Tensor, max_rank: int
) -> torch.Tensor:
    if addition.shape[1] == 0:
        return existing
    if existing.shape[1] == 0:
        return addition[:, :max_rank]
    combined = torch.cat([existing, addition], dim=1)
    q, _ = torch.linalg.qr(combined, mode="reduced")
    return q[:, :max_rank]


def svd_orthogonal_merge(
    deltas: list[torch.Tensor],
    energy_threshold: float = 0.85,
    trim_density: float = 0.90,
    scaling: float = 1.0,
    max_rescale: float = 1.0,
) -> torch.Tensor:
    """Proposed: Bilateral Subspace-Orthogonal LoRA Merging with Energy Rescaling.

    Projects subsequent task deltas onto the orthogonal complement of both
    the input (V) and output (U) dominant subspaces of prior tasks:
        delta_perp = (I - U U^T) delta (I - V V^T)
    Then rescales the orthogonal component (capped by `max_rescale`) to preserve
    signal magnitude without re-introducing interference.
    """
    if not deltas:
        raise ValueError("deltas must not be empty")

    merged = deltas[0].clone()
    u_acc, v_acc = _orthonormal_bases_from_svd(merged, energy_threshold)
    max_rank = min(merged.shape)

    for delta in deltas[1:]:
        d = delta.float()
        orig_norm = torch.linalg.norm(d)
        if u_acc.shape[1] > 0:
            d = d - u_acc @ (u_acc.T @ d)
        if v_acc.shape[1] > 0:
            d = d - (d @ v_acc) @ v_acc.T

        ortho_norm = torch.linalg.norm(d)
        if ortho_norm > 1e-12 and orig_norm > 1e-12:
            rescale = min(max_rescale, float((orig_norm / ortho_norm).item()))
            d = d * rescale

        orthogonal_delta = d.to(delta.dtype)
        trimmed = _trim_magnitude(orthogonal_delta, trim_density)
        merged = merged + scaling * trimmed

        u_new, v_new = _orthonormal_bases_from_svd(trimmed, energy_threshold)
        u_acc = _expand_orthonormal_basis(u_acc, u_new, max_rank)
        v_acc = _expand_orthonormal_basis(v_acc, v_new, max_rank)

    return merged


def symmetric_svd_orthogonal_merge(
    deltas: list[torch.Tensor],
    energy_threshold: float = 0.70,
    trim_density: float = 0.85,
    consensus_scale: float = 0.5,
    unique_scale: float = 0.7,
) -> torch.Tensor:
    """Order-invariant Symmetric Subspace-Orthogonal Merging.

    Decomposes merging into:
      1. Consensus term via TIES-Merging across all tasks.
      2. Per-task unique term projected onto the orthogonal complement of all
         other tasks' dominant (U, V) subspaces, giving every task an
         interference-free channel without privileging the first task.
    """
    if not deltas:
        raise ValueError("deltas must not be empty")
    if len(deltas) == 1:
        return deltas[0].clone()

    consensus = ties_merge(deltas, density=trim_density, scaling=consensus_scale)
    unique_sum = torch.zeros_like(deltas[0], dtype=torch.float32)

    for idx, delta in enumerate(deltas):
        others = [d.float() for j, d in enumerate(deltas) if j != idx]
        other_sum = sum(others[1:], start=others[0].clone())
        u_other, v_other = _orthonormal_bases_from_svd(other_sum, energy_threshold)

        d_uniq = delta.float()
        if u_other.shape[1] > 0:
            d_uniq = d_uniq - u_other @ (u_other.T @ d_uniq)
        if v_other.shape[1] > 0:
            d_uniq = d_uniq - (d_uniq @ v_other) @ v_other.T

        unique_sum = unique_sum + _trim_magnitude(d_uniq, trim_density)

    return (consensus.float() + unique_scale * unique_sum).to(deltas[0].dtype)


def measure_interference(delta_a: torch.Tensor, delta_b: torch.Tensor) -> dict[str, float]:
    """Compute cosine similarity and principal subspace overlap between two deltas."""
    flat_a = delta_a.float().view(-1)
    flat_b = delta_b.float().view(-1)
    cos_sim = torch.nn.functional.cosine_similarity(
        flat_a.unsqueeze(0), flat_b.unsqueeze(0)
    ).item()

    u_a, _ = _orthonormal_bases_from_svd(delta_a, energy_threshold=0.90)
    u_b, _ = _orthonormal_bases_from_svd(delta_b, energy_threshold=0.90)
    if u_a.shape[1] == 0 or u_b.shape[1] == 0:
        subspace_overlap = 0.0
    else:
        singular_vals = torch.linalg.svdvals(u_a.T @ u_b)
        subspace_overlap = float(
            (torch.sum(singular_vals ** 2) / min(u_a.shape[1], u_b.shape[1])).item()
        )

    return {
        "cosine_similarity": cos_sim,
        "subspace_overlap": subspace_overlap,
    }

