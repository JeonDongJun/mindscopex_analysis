"""CPU-only correction tests; none of these outputs are native GPU evidence."""

import copy
import hashlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import lure_mechanism_factorial_v3_20261031 as historical
from experiments.jobs import lure_mechanism_factorial_v4_20261101 as worker
from experiments.runners.config import load_toml
from scripts import prepare_official_sae_correction_20261101 as prepare


def test_official_worker_has_isolated_globals_and_keeps_frozen_bytes():
    assert hashlib.sha256(worker.FROZEN_V3.read_bytes()).hexdigest() == worker.FROZEN_V3_SHA256
    assert historical.private.JOB == "lure_mechanism_factorial_v3_20261031"
    assert worker.private.JOB == worker.JOB
    assert worker.private is not historical.private
    assert worker.sparse_encoding is not historical.sparse_encoding
    assert worker.CONTROL_ALGORITHM != historical.CONTROL_ALGORITHM
    assert historical.private.CONTROL_ALGORITHM == historical.CONTROL_ALGORITHM


def fixture_sae():
    return SimpleNamespace(
        W_enc=torch.eye(64), W_dec=torch.eye(64),
        b_enc=torch.zeros(64), b_dec=torch.full((64,), 2.0), top_k=50,
    )


def test_worker_uses_official_noncentered_nonnegative_encoder_not_abs():
    checkpoint = fixture_sae()
    h = torch.ones(64, dtype=torch.bfloat16)
    h[0], h[1] = -100, 4
    sparse, active = worker.sparse_encoding(checkpoint, h)
    assert sparse[0] == 0 and sparse[1] == 4
    assert 0 not in active.tolist()
    assert (sparse >= 0).all()
    legacy, _ = historical.sparse_encoding(checkpoint, h)
    assert legacy[0] == -102 and legacy[1] == 2


def test_actual_policy_removes_only_official_nonnegative_contribution():
    checkpoint = fixture_sae()
    h = torch.ones(64, dtype=torch.bfloat16)
    h[0], h[1] = -100, 4
    candidate = {"kind": "sae_group", "alpha": 0.5, "feature_ids": [0, 1]}
    post, receipt = worker.policy_post(h, candidate, checkpoint)
    assert post[0] == h[0] and post[1] == 2
    assert receipt["actual_feature_ids"] == [1]
    assert receipt["signed_coefficients"] == [0, 4]
    reverse, _ = worker.policy_post(h, candidate, checkpoint, reverse=True)
    assert reverse[1] == 6


def test_new_candidates_and_dense_controls_have_explicit_new_protocol():
    pool = [{"feature_id": i, "score": 1.0} for i in range(16)]
    pairs = [{"family": "fixture", "pair_id": "p"}]
    candidates = worker.candidate_variants(
        pool, layer=20, region="last_prefill", pairs=pairs, direction=torch.ones(64),
    )
    assert len(candidates) == 36
    assert all(c["sae_encoding_id"] == worker.ENCODING_ID for c in candidates)
    assert all(c["control_algorithm"] == worker.CONTROL_ALGORITHM for c in candidates)
    assert all(c["signed_suppression"] is False for c in candidates if c["kind"] == "sae_group")


def test_prepare_four_sizes_preserves_exact_common_data_and_old_configs(tmp_path):
    templates = list((prepare.ROOT / "experiments/configs").glob(
        "research_20261031_factorial_c00_*.toml"
    ))
    old = {path: prepare.sha(path) for path in templates}
    records = prepare.prepare(tmp_path / "configs")
    assert len(records) == 4 and len({r["cohort_sha256"] for r in records}) == 1
    assert all(not r["remote_launched"] and not r["GPU_model_loaded"] for r in records)
    assert prepare.prepare(tmp_path / "configs") == records
    for row in records:
        config = load_toml(row["config"])
        assert config["run"]["job"] == worker.JOB
        assert config["probe"]["phase"] == "mechanism_discovery"
        assert "fixed_policy_path" not in config["probe"]
        job = worker.MechanismSearch(row["config"], tmp_path / "constructor_outputs")
        assert job.model is None and job.calls() == 0
        assert len(job.cases) == 324 and len(job.inventory["confirmation_case_ids"]) == 162
    assert all(prepare.sha(path) == digest for path, digest in old.items())


def test_contract_rejects_unversioned_or_unpinned_encoder_before_model_loading(tmp_path):
    records = prepare.prepare(tmp_path)
    config = load_toml(records[0]["config"])
    legacy = copy.deepcopy(config)
    legacy["probe"].pop("sae_encoding_id")
    with pytest.raises(ValueError, match="Explicit_official_encoder"):
        worker.validate_encoder_contract(legacy)
    legacy = copy.deepcopy(config)
    legacy["provenance"]["worker_contract_sources"].pop(worker.OFFICIAL_HELPER)
    with pytest.raises(ValueError, match="must_be_pinned"):
        worker.validate_encoder_contract(legacy)


def test_proof_declares_encoder_without_claiming_model_execution(monkeypatch):
    fake = SimpleNamespace(phase_details={}, proof={})
    monkeypatch.setattr(worker, "_base_publish", lambda self, status, failure: status)
    assert worker.publish_with_encoding(fake, "CPU_fixture") == "CPU_fixture"
    assert fake.proof["sae_encoding_id"] == worker.ENCODING_ID
    assert "SAE_loaded" not in fake.proof
    assert fake.phase_details["sae_encoding"]["subtract_decoder_bias"] is False


def test_discovery_to_freeze_to_CONFIRM_runs_with_official_encoder(tmp_path):
    from tests import test_lure_mechanism_search_v2_20261024 as previous_tests

    original = previous_tests.__dict__[
        "test_positive_discovery_route_runs_real_gate_localization_pool_promotion_freeze_and_CONFIRM"
    ]
    source = (
        inspect.getsource(original)
        .replace("prepare_weekend_mechanism_dataset_20261024",
                 "prepare_factorial_mechanism_dataset_20261031")
        .replace('s["DISC_cases"] == 54', 's["DISC_cases"] == 162')
        .replace("len(confirm) == 81 * 6", "len(confirm) == 162 * 6")
    )
    class OfficialToySAE(previous_tests.SAE):
        top_k = 50

    namespace = {**original.__globals__, "worker": worker, "SAE": OfficialToySAE}
    exec(compile(source, "CPU_only_official_encoder_positive_path", "exec"), namespace)
    namespace[original.__name__](tmp_path)


def test_confirmation_rejects_actual_old_fixed_policy_before_model_loading(tmp_path):
    records = prepare.prepare(tmp_path / "configs")
    config = load_toml(records[-1]["config"])
    template = load_toml(prepare.ROOT / (
        "experiments/configs/research_20261031_factorial_c00_"
        "mechanism_confirmation_35ba3b.toml"
    ))
    config["probe"]["phase"] = "mechanism_confirmation"
    for key in ("fixed_policy_path", "fixed_policy_sha256"):
        config["probe"][key] = template["probe"][key]
    path = tmp_path / "old_policy_confirmation.toml"
    path.write_text(prepare.toml_text(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen_policy_site_dose_and_control_algorithm"):
        worker.MechanismSearch(path, tmp_path / "outputs")
