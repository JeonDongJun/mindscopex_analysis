"""Small, dependency-light helpers for paired causal-subspace experiments."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch


def family_balanced_basis(
    differences: Sequence[torch.Tensor],
    families: Sequence[str],
    *,
    rank: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Fit an orthonormal basis while giving each semantic family equal weight."""

    if len(differences) != len(families) or not differences:
        raise ValueError("differences and families must have the same non-zero length")
    if rank < 1:
        raise ValueError("rank must be positive")
    grouped: dict[str, list[torch.Tensor]] = defaultdict(list)
    width = int(differences[0].numel())
    for vector, family in zip(differences, families, strict=True):
        flat = vector.detach().float().cpu().reshape(-1)
        if flat.numel() != width:
            raise ValueError("all differences must have the same width")
        norm = flat.norm()
        if float(norm.item()) <= 0:
            raise ValueError("differences must be non-zero")
        grouped[str(family)].append(flat / norm)
    family_vectors: list[torch.Tensor] = []
    for family in sorted(grouped):
        mean = torch.stack(grouped[family]).mean(dim=0)
        norm = mean.norm()
        if float(norm.item()) <= 0:
            raise ValueError(f"family {family!r} cancels to zero")
        family_vectors.append(mean / norm)
    if rank > len(family_vectors):
        raise ValueError(
            f"rank {rank} exceeds {len(family_vectors)} independent families"
        )
    matrix = torch.stack(family_vectors)
    _, singular_values, vh = torch.linalg.svd(matrix, full_matrices=False)
    basis = vh[:rank].T.contiguous()
    energy = singular_values.square()
    total = float(energy.sum().item())
    return basis, {
        "n_families": len(family_vectors),
        "singular_values": [float(value) for value in singular_values.tolist()],
        "rank_explained_fraction": float(energy[:rank].sum().item() / total),
        "top1_explained_fraction": float(energy[0].item() / total),
    }


def project_onto_basis(vector: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Project one flat vector onto an orthonormal column basis."""

    flat = vector.detach().float().cpu().reshape(-1)
    matrix = basis.detach().float().cpu()
    if matrix.ndim != 2 or matrix.shape[0] != flat.numel():
        raise ValueError("basis must have shape (vector_width, rank)")
    return matrix @ (matrix.T @ flat)
