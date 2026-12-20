from __future__ import annotations

import copy
import hashlib
import json
import tomllib
from unittest import mock

import pytest

from experiments.jobs.sae_type_intervention import cohort_cases, generation_execution_policy
from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_layer_discovery_20261006 as builder


@pytest.fixture
def frozen_root(tmp_path):
    cohort = tmp_path / builder.COHORT_PATH
    cohort.parent.mkdir(parents=True)
    cohort.write_bytes((builder.ROOT / builder.COHORT_PATH).read_bytes())
    return tmp_path


def make_queue(root):
    config = root / "experiments/configs/existing.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[run]\nname="existing"\n', encoding="utf-8")
    path = root / "queue.json"
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "layer-test",
        "sessions": ["layer-test-a", "layer-test-b", "layer-test-c"],
        "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml"}],
    }
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path, plan


def test_exact_three_layers_share_main_protocol_and_honest_development_metadata(frozen_root):
    files, jobs = builder.build_inputs(frozen_root)
    assert len(files) == len(jobs) == 3
    assert [tomllib.loads(files[j["config"]])["model"]["layer"] for j in jobs] == [31, 39, 63]
    assert len({j["id"] for j in jobs}) == 3
    assert not (frozen_root / "experiments/configs").exists()
    common = []
    for entry in jobs:
        cfg = tomllib.loads(files[entry["config"]])
        assert cfg["model"]["id"] == builder.MODEL
        assert cfg["sae"]["repo_id"] == builder.SAE_REPO
        assert cfg["sae"]["operation"] == "suppress"
        assert cfg["sae"]["top_n_per_type"] == 6
        assert cfg["sae"]["min_group_support"] == 1
        assert cfg["sae"]["fractions"] == [0.5, 1.0]
        assert cfg["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert cfg["sae"]["random_match_attempts"] == 64
        assert not any("feature_bank" in key or "frozen_feature" in key for key in cfg["sae"])
        assert cfg["generation"]["system_prompt"] == builder.SYSTEM
        policy = generation_execution_policy(cfg["generation"])
        assert policy["do_sample"] is False and policy["generation_seeds"] == [42]
        assert policy["num_beams"] == 1 and cfg["generation"]["max_new_tokens"] == 64
        assert cfg["probe"]["include_numeric_controls"] is True
        assert cfg["probe"]["include_transfer_probes"] is False
        assert cfg["probe"]["evaluate_discovery"] is False
        assert cfg["probe"]["discovery_requires_behavior"] is True
        assert cfg["probe"]["min_trap_lure"] == cfg["probe"]["min_clean_correct"] == 1
        assert cfg["probe"]["evaluation_role"] == "development"
        assert cfg["probe"]["token_site"] == "last"
        assert "case_selection_path" not in cfg["probe"]
        assert cfg["discovery_design"]["all_types_including_empty_retained"] is True
        assert cfg["discovery_design"]["later_transfer_requires_verified_frozen_bank"] is True
        assert cfg["provenance"]["feature_selection_split"] == "discovery"
        assert cfg["provenance"]["prespecified_layers"] == [31, 39, 63]
        for key in ("type_universal_claim", "layer_optimum_claim",
                    "fresh_outcomes_read_for_selection", "independent_final_test",
                    "layer_selection_by_transfer_outcome"):
            assert cfg["provenance"][key] is False
        assert entry["expected_total_cases"] == entry["expected_baseline_responses"] == 66
        assert entry["expected_pair_cases"] == 60 and entry["expected_arithmetic_cases"] == 6
        assert "depends_on" not in entry and "when" not in entry
        assert entry["analysis"][0]["argv"][1] == "scripts/analyze_overnight_run.py"
        assert validate_provenance_assets(cfg, frozen_root)["cohort"]["sha256"] == (
            builder.COHORT_SHA256
        )
        comparable = copy.deepcopy(cfg)
        comparable["run"]["name"] = "same"
        comparable["model"]["layer"] = "same"
        common.append(comparable)
    assert common[0] == common[1] == common[2]


def test_exact_cohort_is_numeric_pair_compatible_and_semantic_family_disjoint(frozen_root):
    cohort = builder.frozen_cohort(frozen_root)
    cases, metadata = cohort_cases(cohort)
    assert len(cases) == len(metadata) == 60
    assert len(cohort["pairs"]) == 30
    assert len({p["semantic_group"] for p in cohort["pairs"]}) == 28
    discovery = {p["semantic_group"] for p in cohort["pairs"] if p["split"] == "discovery"}
    validation = {p["semantic_group"] for p in cohort["pairs"] if p["split"] == "heldout"}
    assert discovery.isdisjoint(validation)


def test_changed_cohort_is_rejected_before_any_config_or_queue_write(frozen_root):
    queue, _ = make_queue(frozen_root)
    original = queue.read_bytes()
    path = frozen_root / builder.COHORT_PATH
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        builder.prepare(queue, root=frozen_root, apply=True)
    assert queue.read_bytes() == original
    assert len(list((frozen_root / "experiments/configs").glob("*.toml"))) == 1


def test_default_is_queue_readonly_and_explicit_apply_preserves_prefix_idempotently(frozen_root):
    queue, plan = make_queue(frozen_root)
    before = queue.read_bytes()
    result = builder.prepare(queue, root=frozen_root)
    assert result["applied"] is False and queue.read_bytes() == before
    assert result["prespecified_layers"] == [31, 39, 63]
    assert result["resulting_jobs"] == 4
    files, _ = builder.build_inputs(frozen_root)
    frozen = {name: hashlib.sha256((frozen_root / name).read_bytes()).hexdigest() for name in files}
    builder.prepare(queue, root=frozen_root, apply=True)
    applied = json.loads(queue.read_bytes())
    assert applied["jobs"][:1] == plan["jobs"]
    assert len(applied["jobs"]) == 4
    assert {k: applied[k] for k in plan if k != "jobs"} == {
        k: plan[k] for k in plan if k != "jobs"
    }
    builder.prepare(queue, root=frozen_root, apply=True)
    assert len(json.loads(queue.read_bytes())["jobs"]) == 4
    assert all(hashlib.sha256((frozen_root / name).read_bytes()).hexdigest() == value
               for name, value in frozen.items())


def test_same_name_config_or_job_mutations_are_never_overwritten(frozen_root):
    queue, plan = make_queue(frozen_root)
    files, jobs = builder.build_inputs(frozen_root)
    builder.prepare(queue, root=frozen_root)
    cfg = frozen_root / jobs[0]["config"]
    old = cfg.read_bytes()
    cfg.write_bytes(old + b"# user changes\n")
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="Changed frozen discovery config"):
        builder.prepare(queue, root=frozen_root, apply=True)
    assert cfg.read_bytes() == old + b"# user changes\n"
    assert queue.read_bytes() == before
    cfg.write_bytes(files[jobs[0]["config"]].encode("utf-8"))
    changed = copy.deepcopy(jobs[0])
    changed["timeout_seconds"] = 4
    plan["jobs"].append(changed)
    queue.write_text(json.dumps(plan), encoding="utf-8")
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="Existing job definition differs"):
        builder.prepare(queue, root=frozen_root, apply=True)
    assert queue.read_bytes() == before


def test_queue_and_cohort_concurrent_change_fail_closed(frozen_root):
    queue, _ = make_queue(frozen_root)
    original_save = builder.save_new_inputs

    def change_queue(root, files):
        original_save(root, files)
        queue.write_bytes(queue.read_bytes() + b" ")

    with mock.patch.object(builder, "save_new_inputs", side_effect=change_queue):
        with pytest.raises(ValueError, match="Queue changed"):
            builder.prepare(queue, root=frozen_root, apply=True)

    def change_cohort(root, files):
        original_save(root, files)
        path = root / builder.COHORT_PATH
        path.write_bytes(path.read_bytes() + b" ")

    with mock.patch.object(builder, "save_new_inputs", side_effect=change_cohort):
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            builder.prepare(queue, root=frozen_root, apply=True)


def test_pure_builder_never_reads_fresh_or_results_artifacts(frozen_root):
    original_read = type(frozen_root).read_bytes
    observed = []

    def audited_read(path):
        observed.append(path.resolve())
        return original_read(path)

    with mock.patch.object(type(frozen_root), "read_bytes", audited_read):
        files, jobs = builder.build_inputs(frozen_root)
    assert files and jobs
    assert set(observed) == {(frozen_root / builder.COHORT_PATH).resolve()}


def test_frozen_input_validator_rejects_nonpairs_and_split_leakage(frozen_root, monkeypatch):
    path = frozen_root / builder.COHORT_PATH
    cohort = json.loads(path.read_bytes())
    discovery = next(p for p in cohort["pairs"] if p["split"] == "discovery")
    heldout = next(p for p in cohort["pairs"] if p["split"] == "heldout")
    discovery["semantic_group"] = heldout["semantic_group"]
    content = json.dumps(cohort).encode("utf-8")
    path.write_bytes(content)
    monkeypatch.setattr(builder, "COHORT_SHA256", hashlib.sha256(content).hexdigest())
    with pytest.raises(ValueError, match="family inventory/splits"):
        builder.frozen_cohort(frozen_root)


def test_frozen_input_validator_rejects_changed_clean_ground_truth(frozen_root, monkeypatch):
    path = frozen_root / builder.COHORT_PATH
    cohort = json.loads(path.read_bytes())
    cohort["pairs"][0]["clean"]["correct_answer"] = "1234567"
    content = json.dumps(cohort).encode("utf-8")
    path.write_bytes(content)
    monkeypatch.setattr(builder, "COHORT_SHA256", hashlib.sha256(content).hexdigest())
    with pytest.raises(ValueError, match="same answer"):
        builder.frozen_cohort(frozen_root)
