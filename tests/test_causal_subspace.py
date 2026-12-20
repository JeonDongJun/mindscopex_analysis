import pytest
import torch

from mindscopex_analysis.causal_subspace import (
    family_balanced_basis,
    project_onto_basis,
)


def test_family_balanced_basis_does_not_overweight_repeated_family() -> None:
    differences = [
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0]),
    ]
    basis, diagnostics = family_balanced_basis(
        differences, ["repeated", "repeated", "single"], rank=2
    )

    projection = basis @ basis.T
    assert torch.allclose(projection, torch.diag(torch.tensor([1.0, 1.0, 0.0])))
    assert diagnostics["n_families"] == 2


def test_project_onto_basis_returns_only_spanned_component() -> None:
    basis = torch.tensor([[1.0], [0.0], [0.0]])
    projected = project_onto_basis(torch.tensor([2.0, 3.0, 4.0]), basis)
    assert torch.equal(projected, torch.tensor([2.0, 0.0, 0.0]))


def test_family_balanced_basis_rejects_rank_above_family_count() -> None:
    with pytest.raises(ValueError, match="independent families"):
        family_balanced_basis([torch.ones(3)], ["only"], rank=2)
