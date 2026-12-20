"""CPU projection regressions: ALL50, exact original24, signs and physical noops."""

import copy

import pytest
import torch

from scripts import project_targeted_L55_retained50_jacobian_20261007 as project

QwenScopeSAE = project.scanner.QwenScopeSAE


@pytest.fixture()
def fixture():
    encoder = torch.zeros((50, 5120), dtype=torch.float32)
    decoder = torch.zeros((5120, 50), dtype=torch.float32)
    for i in range(50):
        encoder[i, i] = -1.0 if i == 49 else 1.0
        decoder[i, i] = 1e-6 if i == 48 else 1.0
    sae = QwenScopeSAE(
        "toy_only_not_official", 55, encoder, decoder, torch.zeros(50), torch.zeros(5120), 50
    )
    cases = [
        {
            "case_id": k,
            "condition": k,
            "split": "discovery",
            "pair_id": project.source.science.PAIR_ID,
        }
        for k in ("trap", "clean")
    ]
    h0s = {
        "trap": torch.full((5120,), 2.0, dtype=torch.bfloat16),
        "clean": torch.ones(5120, dtype=torch.bfloat16),
    }
    encodings = {cid: project.scanner.canonical_encode(h0, sae) for cid, h0 in h0s.items()}
    anchors = {
        "h0_by_case": h0s,
        "feature_ids": torch.arange(24),
        "decoder_vectors": decoder[:, :24].contiguous(),
        "decoder_bias": sae.b_dec,
    }
    banks = [
        {"bank_id": "fixture" + str(n), "feature_ids": list(range(n)), "requested_widths": [n]}
        for n in (8, 24)
    ]
    asset = {
        "cases": cases,
        "banks": banks,
        "source_fit_encodings": encodings,
        "source_h0_sha256": {cid: project.tensor_digest(h0) for cid, h0 in h0s.items()},
    }
    gradient = torch.ones(5120, dtype=torch.float32)
    gradient[15:24] = -1
    tensors, diagnostics = {}, []
    for cid, h0 in h0s.items():
        g = gradient.clone() if cid == "trap" else -gradient.clone()
        tensors[cid + ":gradient"] = {"gradient": g, "state": h0.clone(), "actual": h0.clone()}
        diagnostics.append(
            {
                "case_id": cid,
                "status": "local_diagnostic_available",
                "gradient": {"gradient_sha256": project.tensor_digest(g)},
                "attribution": project.recipe.gradient_attribution(
                    g,
                    encodings[cid],
                    banks,
                    anchors["decoder_vectors"],
                    list(range(24)),
                    h0,
                ),
            }
        )
    return asset, anchors, diagnostics, tensors, sae


def test_ALL50_signed_rows_and_unchanged24_are_separate(fixture):
    untouched = copy.deepcopy(fixture[:-1])
    rows, encodings = project.projection_rows(*fixture)
    summary = project.summarize(rows)
    assert len(rows) == 50 and summary["original24_features"] == 24
    assert summary["eligible_positive_trap_and_contrast"] == 49
    assert summary["additional_eligible_omitted_by_original24"] == 25
    assert summary["omitted_derivative_helpful"] == 25
    assert summary["omitted_realized_single_quantized_noop"] == 1
    assert summary["new_bank_fitted_or_saved"] is False
    assert summary["dose_outcomes_read"] is False
    assert summary["CF_heldout_outcomes_used_for_projection_or_ranking"] is False
    assert encodings == fixture[0]["source_fit_encodings"]
    assert fixture[0] == untouched[0]
    assert fixture[2] == untouched[2]
    assert torch.equal(fixture[1]["decoder_vectors"], untouched[1]["decoder_vectors"])


def test_signed_negative_and_positive_quantized_noop_are_not_hidden(fixture):
    rows, _ = project.projection_rows(*fixture)
    by_id = {r["feature_id"]: r for r in rows}
    assert by_id[49]["trap_signed_z"] == -2.0
    assert by_id[49]["candidate_eligible"] is False
    assert by_id[49]["trap_positive_coefficient_actually_removed"] is False
    assert by_id[49]["trap_single_suppression_alpha1_actual_l2"] == 0
    assert by_id[48]["candidate_eligible"] is True
    assert by_id[48]["trap_g_dot_decoder"] > 0
    assert by_id[48]["trap_single_suppression_alpha1_quantized_noop"] is True
    assert by_id[48]["trap_single_suppression_alpha1_realized_prediction"] == 0


def test_original24_derivative_and_continuous_prediction_exact_without_tolerance(fixture):
    rows, _ = project.projection_rows(*fixture)
    saved = {r["feature_id"]: r for r in fixture[2][0]["attribution"]["features"]}
    for row in rows[:24]:
        old = saved[row["feature_id"]]
        assert row["trap_g_dot_decoder"] == old["decoder_direction_derivative"]
        assert (
            row["trap_own_positive_suppression_continuous_prediction"]
            == (old["own_positive_suppression_continuous_prediction"])
        )
    assert sum(r["trap_g_dot_decoder"] > 0 for r in rows[:24]) == 15
    assert sum(r["trap_g_dot_decoder"] < 0 for r in rows[:24]) == 9


@pytest.mark.parametrize(
    "mutation",
    [
        "old_derivative",
        "old_sign",
        "decoder",
        "encoding",
        "h0",
        "gradient",
        "bias",
        "CF",
        "heldout",
        "layer",
    ],
)
def test_bit_exact_native_and_original24_gates_reject_tamper(fixture, mutation):
    asset, anchors, diagnostics, tensors, sae = fixture
    if mutation == "old_derivative":
        diagnostics[0]["attribution"]["features"][0]["decoder_direction_derivative"] += 1e-12
    elif mutation == "old_sign":
        diagnostics[0]["attribution"]["features"][0]["decoder_direction_derivative"] *= -1
    elif mutation == "decoder":
        anchors["decoder_vectors"][0, 0] += 1
    elif mutation == "encoding":
        asset["source_fit_encodings"]["trap"]["values"][0] += 1e-6
    elif mutation == "h0":
        tensors["trap:gradient"]["state"][0] += 1
    elif mutation == "gradient":
        tensors["trap:gradient"]["gradient"][0] += 1e-6
    elif mutation == "bias":
        anchors["decoder_bias"] = anchors["decoder_bias"].clone()
        anchors["decoder_bias"][0] += 1
    elif mutation == "CF":
        asset["cases"][0]["condition"] = "counterfactual_1"
    elif mutation == "heldout":
        asset["cases"][0]["split"] = "heldout"
    elif mutation == "layer":
        sae.layer = 47
    with pytest.raises(ValueError):
        project.projection_rows(asset, anchors, diagnostics, tensors, sae)


def test_output_scope_is_specific_and_immutable(tmp_path, fixture):
    rows, _ = project.projection_rows(*fixture)
    data = {
        "source_FULL": {"archive_sha256": "f" * 64},
        "rows": rows,
        "summary": project.summarize(rows),
    }
    paths = project.save_projection(data, root=tmp_path)
    assert len(paths) == 2
    assert paths == project.save_projection(data, root=tmp_path)
    with pytest.raises(ValueError):
        project.save_projection(data, root=tmp_path, output_root="outside")
