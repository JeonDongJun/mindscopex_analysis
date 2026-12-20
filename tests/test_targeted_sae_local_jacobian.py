"""Frozen real source metadata and CPU-only direction/proposal gates."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest
import torch

from experiments.jobs import targeted_sae_local_jacobian as science
from experiments.jobs.sae_precision_bridge import tensor_digest
from scripts import prepare_targeted_sae_local_jacobian_20261007 as builder

BUNDLE = Path("results/analysis/targeted_20261007/structural27b_L55_partial_0030")


@pytest.fixture
def frozen():
    report, tensors, receipt = builder.source.read_scanner_bundle(BUNDLE)
    bundle = report["bundles"][0]
    own = tensors[bundle["tensor_bundle_key"]]
    return bundle, own, receipt


def test_prespecified_real_OTHER_bank_is_not_relabelled_foil(frozen):
    bundle, own, _ = frozen
    trap_id = next(cid for cid in bundle["fit_case_ids"] if cid.endswith("_trap"))
    case = bundle["native_source_cases"][trap_id]
    assert case["source_OFF_row"]["answer_label"] == "other"
    assert case["source_OFF_row"]["answer"] == "10"
    assert case["case"]["correct_answer"] == "7"
    assert case["case"]["lure_answer"] == "3"
    assert own["feature_ids"].numel() == 24
    assert set(science.causal.bank_arms(bundle["selection"]["banks"])) == {"K8", "K24"}


def test_actual_physical_directions_preserve_own_BF16_rounding(frozen):
    bundle, own, _ = frozen
    cid = bundle["fit_case_ids"][0]
    h0 = own["h0_by_case"][cid]
    directions = science.physical_directions(
        h0,
        bundle["signed_topk50_encodings"][cid],
        bundle["selection"]["banks"],
        own["decoder_vectors"],
        own["feature_ids"].tolist(),
    )
    for direction in directions.values():
        assert direction["post"].dtype == torch.bfloat16
        assert torch.equal(direction["physical_delta"], direction["post"].float() - h0.float())
        assert direction["alpha"] == 1.25
        assert all(feature["activation"] > 0 for feature in direction["active_features"])


def test_gradient_dot_columns_and_physical_delta_no_reranking(frozen):
    bundle, own, _ = frozen
    cid = bundle["fit_case_ids"][0]
    gradient = torch.linspace(-0.1, 0.1, 5120)
    result = science.gradient_attribution(
        gradient,
        bundle["signed_topk50_encodings"][cid],
        bundle["selection"]["banks"],
        own["decoder_vectors"],
        own["feature_ids"].tolist(),
        own["h0_by_case"][cid],
    )
    assert result["feature_ids_not_reranked"] == own["feature_ids"].tolist()
    assert [f["feature_id"] for f in result["features"]] == own["feature_ids"].tolist()
    assert result["features"][0]["decoder_direction_derivative"] == float(
        torch.dot(gradient.double(), own["decoder_vectors"][:, 0].double())
    )
    assert set(result["physical_banks"]) == {"K8", "K24"}


def test_unavailable_is_not_scientific_negative_or_attribution():
    summary = science.summarize(
        [
            {
                "status": "unavailable_exact_native_gradient_replay",
                "baseline_generation_calls": 1,
                "probe_forward_calls": 2,
                "backward_calls": 1,
            },
            {
                "status": "local_diagnostic_available",
                "baseline_generation_calls": 1,
                "probe_forward_calls": 10,
                "backward_calls": 1,
            },
        ],
        complete=True,
        weights=True,
        restoration=True,
    )
    assert summary["n_inputs"] == 2
    assert summary["n_unavailable_diagnostics"] == 1
    assert summary["n_native_baseline_generations"] == 2
    assert summary["n_probe_forward_calls"] == 12
    assert summary["trained_JLens_evaluated"] is False
    assert summary["whole_answer_probability"] is False
    assert summary["read_write_circuit_proven"] is False


def simulated_sources(bundle):
    cases = {cid: value["case"] for cid, value in bundle["native_source_cases"].items()}
    rows = {cid: value["source_OFF_row"] for cid, value in bundle["native_source_cases"].items()}
    h0s = torch.load(BUNDLE / "feature_bank_tensors.pt", map_location="cpu", weights_only=True)[
        bundle["tensor_bundle_key"]
    ]["h0_by_case"]
    return cases, rows, h0s, {}


def test_pure_proposal_bounded_two_inputs_and_single_backward(monkeypatch, frozen):
    bundle, _, _ = frozen
    monkeypatch.setattr(builder.source, "source_cases", lambda *_a, **_k: simulated_sources(bundle))
    files, jobs, status = builder.build_inputs(BUNDLE)
    assert status["GPU_calls"] == status["queue_writes"] == 0
    assert len(jobs) == 1 and len(files) == 3
    assert jobs[0]["expected_unique_inputs"] == jobs[0]["expected_baseline_generations"] == 2
    assert jobs[0]["expected_max_backward_calls"] == 2
    assert jobs[0]["expected_max_probe_forward_calls"] == 20
    assert jobs[0]["analysis"][0]["argv"][1] == builder.SCRIPT_PATH
    raw = next(raw for path, raw in files.items() if path.endswith(".json"))
    asset = json.loads(raw)
    assert asset["observed_wrong_answer"] == "10"
    assert asset["observed_wrong_answer_label"] == "other"
    assert asset["feature_selection_allowed"] is False
    assert asset["cases"][0]["condition"] == "trap"
    assert len(asset["source_fit_encodings"]) == 2


def test_no_named_weight_identity_means_no_proposal(monkeypatch, frozen):
    bundle, own, receipt = frozen
    report = {"bundles": [copy.deepcopy(bundle)]}
    report["bundles"][0]["native_named_weight_snapshot"] = None
    monkeypatch.setattr(
        builder.source,
        "read_scanner_bundle",
        lambda *_a, **_k: (report, {bundle["tensor_bundle_key"]: own}, receipt),
    )
    files, jobs, _ = builder.build_inputs(BUNDLE)
    assert files == {} and jobs == []


def test_waiting_scanner_does_not_attempt_any_model_or_SAE(monkeypatch):
    monkeypatch.setattr(builder.source, "read_scanner_bundle", lambda *_a, **_k: (None, None, {}))
    assert builder.build_inputs(BUNDLE)[0:2] == ({}, [])


def test_native_OFF_config_and_sourcepins_are_explicit(monkeypatch, frozen):
    bundle, _, _ = frozen
    monkeypatch.setattr(builder.source, "source_cases", lambda *_a, **_k: simulated_sources(bundle))
    files, _, _ = builder.build_inputs(BUNDLE)
    import tomllib

    config = tomllib.loads(
        next(raw.decode() for path, raw in files.items() if path.endswith(".toml"))
    )
    assert config["generation"]["max_new_tokens"] == 64
    assert config["generation"]["use_cache"] is True
    assert config["generation"]["max_retries"] == 0
    assert config["model"]["dtype"] == "bfloat16"
    assert config["probe"]["finite_steps"] == [0.01, 0.03]
    assert config["provenance"]["kernel_source_path"] == builder.KERNEL_PATH
    anchors = torch.load(
        io.BytesIO(next(raw for path, raw in files.items() if path.endswith(".pt"))),
        map_location="cpu",
        weights_only=True,
    )
    raw_asset = next(raw for path, raw in files.items() if path.endswith(".json"))
    assert tensor_digest(anchors["decoder_vectors"]) == json.loads(raw_asset)["decoder_sha256"]
