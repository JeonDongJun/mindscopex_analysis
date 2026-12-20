from __future__ import annotations

import copy
import json
import shutil
import tomllib
from collections import Counter

import pytest

from scripts import append_greedy_hagendorff_transfer_20261006 as builder
from scripts.append_greedy_hagendorff27b_20261006 import source_dataset


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    source, _ = source_dataset(builder.ROOT)
    dataset = tmp_path / builder.DATASET_PATH
    dataset.parent.mkdir(parents=True)
    shutil.copyfile(builder.ROOT / builder.DATASET_PATH, dataset)
    for bank_path in (builder.BANK55,
                      "experiments/assets/overnight_generated/"
                      "research_20261006_greedy_new_types_l47_discovery_feature_bank.json"):
        target = tmp_path / bank_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / bank_path, target)
    plan = json.loads((builder.ROOT / builder.QUEUE_PATH).read_bytes())
    # The live queue grows throughout the day; proposal fixtures must not reuse
    # already submitted target jobs with different synthetic source evidence.
    plan["jobs"] = [entry for entry in plan["jobs"]
                    if entry["id"] in {builder.SOURCE55, builder.SOURCE47}]
    source55 = next(x for x in plan["jobs"] if x["id"] == builder.SOURCE55)
    config_path = tmp_path / source55["config"]
    config_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(builder.ROOT / source55["config"], config_path)
    config55 = tomllib.loads(config_path.read_text(encoding="utf-8"))
    run55 = tmp_path / "results/runs/fixture_matched_main"
    run55.mkdir(parents=True)
    shutil.copyfile(config_path, run55 / "config.toml")
    policy = {"do_sample": False, "num_beams": 1, "generation_seeds": [42],
              "model_training": False}
    bank55 = json.loads((tmp_path / builder.BANK55).read_bytes())
    artifacts = {
        "config_snapshot.json": {
            **copy.deepcopy(config55), "effective_generation_policy": policy,
            "sae_operation": "suppress",
        },
        "feature_bank_source.json": {"bank": bank55},
        "selected_features.json": bank55["selections"],
        "summary.json": {"identity_mismatches": 0},
        "identity_audit.json": {"mismatches": 0, "all_cases_all_seeds": True},
        "runtime.json": {"layer_zero_based": 55, "model_id": builder.MODEL},
        "baselines.json": [{}], "responses.json": [{}],
    }
    receipt = {"baseline_rows": 1, "intervention_rows": 1, "archive_sha256": "b" * 64}
    def payloads(run, required):
        return (artifacts, {}, receipt) if run == run55 else ({}, {}, {})
    monkeypatch.setattr(builder, "verified_payloads", payloads)
    # These tests isolate immutable proposal assembly. Actual complete ledger
    # verification, including raw identity rows, has separate audit regressions.
    monkeypatch.setattr(builder, "source_identity_gate", lambda *args, **kwargs: None)
    bank47_path = "experiments/assets/overnight_generated/" + \
                  "research_20261006_greedy_new_types_l47_discovery_feature_bank.json"
    config47 = tomllib.loads((builder.ROOT / "experiments/configs/"
                            "research_20261006_greedy_new_types_l47_discovery.toml")
                            .read_text(encoding="utf-8"))
    source47 = {"source_job_id": config47["run"]["name"],
                "source_run_directory": "results/runs/fixture_l47",
                "feature_bank_path": bank47_path, "feature_bank_sha256": builder.BANK47_SHA}
    monkeypatch.setattr(builder, "verified_source", lambda *args: (source47, config47))
    state = {"deadline": plan["deadline"], "jobs": {
        builder.SOURCE55: {"status": "succeeded", "run_dir": str(run55),
                           "fingerprint": builder.fingerprint(source55)},
    }}
    queue = tmp_path / "experiments/queues/greedy_20261006.json"
    queue.parent.mkdir(parents=True)
    # No config validation is needed to inspect an immutable proposal.
    queue.write_text(json.dumps(plan), encoding="utf-8")
    state_path = tmp_path / builder.STATE_PATH
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return tmp_path, plan, state, artifacts, receipt, source47, source


def test_all150_per_bank_exact_questions_and_native_labels(workspace):
    root, plan, state, _, _, _, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    assert len(jobs) == 6
    assert len(files) == 11
    by_id = {row["case_id"]: row for row in source["cases"]}
    for layer in (47, 55):
        selected = [job for job in jobs if f"_l{layer}_" in job["id"]]
        rows = []
        for job in selected:
            config = tomllib.loads(files[job["config"]].decode("utf-8"))
            assert config["generation"] == {
                "do_sample": False, "num_beams": 1, "seeds": [42],
                "system_prompt": builder.SYSTEM, "max_new_tokens": 64,
            }
            assert config["sae"]["fractions"] == [1.0]
            assert config["probe"]["cohort_path"] == config["probe"]["additional_cases_path"]
            assert config["sae"]["operation"] == "suppress"
            assert job["evaluation_role"] == builder.ROLE
            assert job["independent_generalization"] is False
            assert job["feature_selection_allowed"] is False
            assert job["expected_main_case_arms"] == 50
            payload = json.loads(files[config["probe"]["cohort_path"]])
            assert payload["pairs"] == []
            rows.extend(payload["cases"])
        assert len(rows) == 150
        assert len({row["case_id"] for row in rows}) == 150
        assert Counter(row["semantic_group"] for row in rows) == {
            "crt_difference": 50, "crt_growth": 50, "crt_rate": 50,
        }
        for row in rows:
            original = by_id[row["case_id"]]
            assert row["prompt"] == original["question"] + "\nAnswer:"
            assert row["condition"] == "published_original"
            assert row["known_development"] is True
            for key in ("correct_answer", "lure_answer"):
                assert builder.numeric_value(row[key]) == builder.numeric_value(
                    original[key], label=True
                )
                assert row["original_" + key] == original[key]


def test_dry_prepare_writes_nothing(workspace):
    root, *_ = workspace
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = builder.prepare(root / builder.QUEUE_PATH, root=root)
    after = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert result["resulting_jobs"] - result["previous_jobs"] == 6
    assert result["applied"] is False
    assert before == after


def test_frozen_subsets_do_not_include_other_banks(workspace):
    root, plan, state, *_ = workspace
    files, _ = builder.build_inputs(root, plan, state)
    for layer, name, count in ((47, "premise", 6), (55, "cat24", 24)):
        path = f"experiments/assets/greedy_20261006_hag_transfer_l{layer}_bank.json"
        bank = json.loads(files[path])
        assert set(bank["selections"]) == {name}
        assert len(bank["selections"][name]["members"]) == count
        assert bank["layer"] == layer


@pytest.mark.parametrize("mutation", ["identity", "model", "layer", "policy", "count", "bank"])
def test_bad_source_evidence_is_rejected(workspace, mutation):
    root, plan, state, artifacts, receipt, *_ = workspace
    if mutation == "identity":
        artifacts["identity_audit.json"]["mismatches"] = 1
    elif mutation in {"model", "layer"}:
        field = "model_id" if mutation == "model" else "layer_zero_based"
        artifacts["runtime.json"][field] = "wrong"
    elif mutation == "policy":
        artifacts["config_snapshot.json"]["effective_generation_policy"]["do_sample"] = True
    elif mutation == "count":
        receipt["intervention_rows"] = 2
    else:
        artifacts["feature_bank_source.json"]["bank"] = {}
    with pytest.raises(ValueError):
        builder.build_inputs(root, plan, state)


def test_source_not_complete_does_not_start(workspace):
    root, plan, state, *_ = workspace
    state["jobs"][builder.SOURCE55]["status"] = "running"
    with pytest.raises(builder.SourceUnavailable):
        builder.build_inputs(root, plan, state)


def test_source_bank_hash_drift_is_not_silently_replaced(workspace):
    root, plan, state, _, _, source47, *_ = workspace
    source47["feature_bank_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Prespecified L47 bank changed"):
        builder.build_inputs(root, plan, state)


def test_duplicate_append_is_idempotent_and_changed_definition_rejected(workspace):
    root, plan, state, *_ = workspace
    _, jobs = builder.build_inputs(root, plan, state)
    extended = builder.append_only(plan, jobs)
    assert extended["jobs"][:len(plan["jobs"])] == plan["jobs"]
    assert builder.append_only(extended, jobs) == extended
    changed = copy.deepcopy(jobs)
    changed[0]["provenance"]["fixed_fraction"] = .5
    with pytest.raises(ValueError):
        builder.append_only(extended, changed)
