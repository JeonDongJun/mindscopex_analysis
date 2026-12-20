"""CPU boundary tests; synthetic sources do not substitute for actual FULL audits."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from scripts import prepare_targeted_reasoning_budget_proposals_20261007 as proposal


def source_fixture():
    path = proposal.ROOT / "tests/test_targeted_reasoning_budget_followup.py"
    spec = importlib.util.spec_from_file_location("budget_fixture_only", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = module.source_fixture()
    source["source_evidence"]["source_job"] = "targeted_multimodel_behavior"
    for row in source["rows"]:
        row["elapsed_seconds"] = 55.0
    return source


def routed_fixture(tmp_path):
    root = tmp_path
    asset = next(p for p in proposal.ALLOWED_ASSETS if "structural" in p)
    (root / asset).parent.mkdir(parents=True)
    (root / asset).write_bytes(b"{}")
    config_rel = "experiments/configs/fixture.toml"
    source = source_fixture()
    config = (
        '[run]\njob="targeted_multimodel_behavior"\n'
        f'[model]\nid="{source["model_manifest"]["id"]}"\n'
        f'[probe]\ncohort_path="{asset}"\n'
        f'[provenance]\ncohort_sha256="{proposal.digest(b"{}")}"\n'
    ).encode()
    (root / config_rel).parent.mkdir(parents=True)
    (root / config_rel).write_bytes(config)
    run = root / "results/runs/source_fixture"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(config)
    source["source_evidence"]["run_dir"] = "results/runs/source_fixture"
    for relative in (
        proposal.frozen.JOB_PATH,
        proposal.frozen.BUILDER_PATH,
        proposal.frozen.COMMON_PATH,
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes((proposal.ROOT / relative).read_bytes())
    entry = {
        "id": "targeted_20261007_structural96_2b_c01",
        "config": config_rel,
        "model_id": source["model_manifest"]["id"],
        "dataset_sha256": proposal.digest(b"{}"),
    }
    state = {
        "jobs": {
            entry["id"]: {
                "status": "succeeded",
                "run_dir": str(run),
                "fingerprint": proposal.fingerprint(entry),
            }
        }
    }
    return root, {"jobs": [entry]}, state, source


def test_actual_verified_source_prepares_one_finite_job_without_mutations(tmp_path):
    root, plan, state, source = routed_fixture(tmp_path)
    originals = copy.deepcopy((plan, state, source))
    files, report = proposal.prepare(plan, state, root=root, source_reader=lambda *a, **k: source)
    assert (plan, state, source) == originals
    assert report["eligible_unique_cases"] == 1
    assert len(report["jobs"]) == 1
    assert report["jobs"][0]["min_remaining_seconds"] == 600
    assert report["jobs"][0]["combine_with_full96_accuracy_allowed"] is False
    assert report["prefix_comparison_required_generated_token_count"] == 4096
    assert report["GPU_calls"] == report["queue_writes"] == 0
    assert report["cost_estimates"][0]["generation_seconds_linear_estimate"] == 110
    selected = report["source_chunks"][0]["selected"][0]
    assert selected["ON4096_actual_generated_tokens"] == 4096
    assert selected["OFF_actual_answer"] != selected["gold"]
    assert all(not (root / p).exists() for p in files)


@pytest.mark.parametrize("status", ["pending", "running", "failed", "collecting"])
def test_noncompleted_sources_never_reach_official_reader(tmp_path, status):
    root, plan, state, _ = routed_fixture(tmp_path)
    state["jobs"][plan["jobs"][0]["id"]]["status"] = status

    def forbidden(*a, **k):
        raise AssertionError("computed/uncollected source reached auditor")

    files, report = proposal.prepare(plan, state, root=root, source_reader=forbidden)
    assert files == {}
    assert report["eligible_unique_cases"] == 0
    assert report["source_chunks"][0]["status"] == "waiting"


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("fingerprint", "fingerprint_mismatch"),
        ("config", "differs_from_queue"),
        ("dataset", "routing_changed"),
        ("v2job", "generic_V1"),
    ],
)
def test_actual_routing_boundaries_fail_closed(tmp_path, mutation, reason):
    root, plan, state, source = routed_fixture(tmp_path)
    entry = plan["jobs"][0]
    prior = state["jobs"][entry["id"]]
    if mutation == "fingerprint":
        prior["fingerprint"] = "changed"
    elif mutation == "config":
        Path(prior["run_dir"], "config.toml").write_bytes(b"changed")
    elif mutation == "dataset":
        entry["dataset_sha256"] = "wrong"
        prior["fingerprint"] = proposal.fingerprint(entry)
    else:
        for p in (root / entry["config"], Path(prior["run_dir"], "config.toml")):
            p.write_bytes(
                p.read_bytes().replace(
                    b'targeted_multimodel_behavior"', b'targeted_multimodel_behavior_v2"'
                )
            )
    files, report = proposal.prepare(plan, state, root=root, source_reader=lambda *a, **k: source)
    assert not files and not report["jobs"]
    assert reason in report["source_chunks"][0]["reason"]


def test_bad_source_audit_and_clean_wrong_are_not_selected(tmp_path):
    root, plan, state, source = routed_fixture(tmp_path)
    source["status"] = "computed_not_collected"
    _, report = proposal.prepare(plan, state, root=root, source_reader=lambda *a, **k: source)
    assert report["source_chunks"][0]["status"] == "unavailable"
    source["status"] = "verified_FULL_source"
    next(r for r in source["rows"] if r["condition"] == "clean" and not r["enable_thinking"])[
        "answer_label"
    ] = "other"
    _, report = proposal.prepare(plan, state, root=root, source_reader=lambda *a, **k: source)
    assert report["source_chunks"][0]["eligible_DISC_cases"] == 0


def test_old_named_27b_and_old9b_are_explicitly_outside_new_source_routing(tmp_path):
    plan = {
        "jobs": [
            {"id": "research_20261006_greedy_27b_structural_numeric_screen_c01"},
            {"id": "research_20261006_greedy_structural_numeric_screen_v2_c01"},
        ]
    }
    files, report = proposal.prepare(plan, {"jobs": {}}, root=tmp_path)
    assert not files and not report["source_chunks"]
    assert "old_named_27B" in report["excluded_legacy_sources"]


def test_path_and_immutable_generated_input_gates(tmp_path):
    with pytest.raises(ValueError, match="inside_repository"):
        proposal.resolve_run("../../outside", root=tmp_path)
    assert proposal.resolve_run("/mnt/d/dev/colab/results/runs/x", root=tmp_path) == (
        tmp_path / "results/runs/x"
    )
    out = tmp_path / "new.json"
    proposal.write_new(out, b"first")
    proposal.write_new(out, b"first")
    with pytest.raises(ValueError, match="immutable"):
        proposal.write_new(out, b"second")
    assert out.read_bytes() == b"first"


def test_report_json_strict_encoding_and_scope_pattern():
    assert json.loads(proposal.frozen.encoded({"GPU_calls": 0}))["GPU_calls"] == 0
    assert proposal.SOURCE_PATTERN.fullmatch("targeted_20261007_typepilot96v2_27b_c03")
    assert not proposal.SOURCE_PATTERN.fullmatch("targeted_20261007_cat18_27b_c01")
