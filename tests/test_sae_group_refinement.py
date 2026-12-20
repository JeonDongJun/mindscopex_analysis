import pytest
import torch

from experiments.jobs.sae_group_refinement import refinement_vectors, select_refinements


def test_refinement_keeps_amplitude_and_loo_restores_only_one_member():
    decoder = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    members = [
        {"feature_id": 0, "activation_delta": -2.0},
        {"feature_id": 1, "activation_delta": -3.0},
    ]
    arms, vectors = refinement_vectors(members, decoder)
    torch.testing.assert_close(arms["single_0"], torch.tensor([-2.0, -6.0]))
    torch.testing.assert_close(arms["leave_out_0"], vectors[1])
    torch.testing.assert_close(arms["leave_out_1"] + arms["single_1"], arms["group_full"])
    torch.testing.assert_close(arms["group_half"] * 2, arms["group_full"])


def test_confirmation_answers_cannot_select_features():
    members = [
        {"feature_id": 0, "activation_delta": -1.0},
        {"feature_id": 1, "activation_delta": -1.0},
    ]
    rows = [
        {
            "phase": "discovery",
            "arm": "group_full",
            "answer_label": "correct",
            "baseline_label": "lure",
        },
        {"phase": "discovery", "arm": "single_0", "answer_label": "lure", "baseline_label": "lure"},
        {
            "phase": "discovery",
            "arm": "leave_out_0",
            "answer_label": "lure",
            "baseline_label": "lure",
        },
        {"phase": "discovery", "arm": "single_1", "answer_label": "lure", "baseline_label": "lure"},
        {
            "phase": "discovery",
            "arm": "leave_out_1",
            "answer_label": "correct",
            "baseline_label": "lure",
        },
        {
            "phase": "confirmation",
            "arm": "single_1",
            "answer_label": "correct",
            "baseline_label": "lure",
        },
    ]
    selected, _ = select_refinements(rows, members, 2)
    assert [row["feature_id"] for row in selected] == [0]


def test_rejects_duplicate_members_and_increasing_deltas():
    with pytest.raises(ValueError):
        refinement_vectors([{"feature_id": 0, "activation_delta": 1.0}], torch.ones(2, 1))
    with pytest.raises(ValueError):
        refinement_vectors([{"feature_id": 0, "activation_delta": -1.0}] * 2, torch.ones(2, 1))
