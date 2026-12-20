"""Offline metadata recovery, immutable raw artifacts and carried cost checks."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "opus_v2_tests", ROOT / "scripts/generate_opus_type_expansion_20261007_v2.py"
)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)
FIXTURE_SPEC = importlib.util.spec_from_file_location(
    "opus_fixture_tests", ROOT / "tests/test_generate_opus_type_expansion_20261007_v1.py"
)
fixture = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(fixture)


def described_candidate():
    row = fixture.candidate()
    row["semantic_family"] = "A descriptive label for the compound scaling relation"
    return row


def test_only_metadata_description_gate_changes_and_original_file_unchanged():
    row = described_candidate()
    with pytest.raises(ValueError, match="Unsafe_family_identifier"):
        fixture.generator.validate_candidate(row, "relation")
    before = copy.deepcopy(row)
    result = adapter.V1.validate_candidate(row, "relation")
    assert row == before
    assert result == fixture.generator.validate_candidate(fixture.candidate(), "relation")
    assert adapter.V1.sha_bytes(adapter.V1_PATH.read_bytes()) == adapter.V1_SHA


@pytest.mark.parametrize("description", ["", "abc", "\nunsafe", "a" * 401, None, 123])
def test_invalid_metadata_description_rejected(description):
    row = described_candidate()
    row["semantic_family"] = description
    with pytest.raises(ValueError):
        adapter.V1.validate_candidate(row, "relation")


@pytest.mark.parametrize(
    "change", ["wrong_gold", "unsafe_family", "forbidden_expression", "unchanged_cf"]
)
def test_numeric_text_and_other_gates_not_relaxed(change):
    row = described_candidate()
    if change == "wrong_gold":
        row["correct_answer"] = "35"
    elif change == "unsafe_family":
        row["family_id"] = "not a safe identifier"
    elif change == "forbidden_expression":
        row["gold_expression"] = "original.__class__"
    else:
        row["cf_facts"] = copy.deepcopy(row["facts"])
    with pytest.raises(ValueError):
        adapter.V1.validate_candidate(row, "relation")


def make_source(tmp_path):
    source, destination = tmp_path / "source_v1", tmp_path / "new_v2"
    source.mkdir()
    reference = tmp_path / "reference.json"
    reference.write_text('{"cases": []}', encoding="utf-8")
    options = adapter.parse_args(
        [
            "--model",
            "verified/model",
            "--prompt-usd-per-million",
            "4",
            "--completion-usd-per-million",
            "20",
            "--source",
            str(reference),
            "--audit-dir",
            str(destination),
            "--output",
            str(tmp_path / "new_asset.json"),
        ]
    )
    dry = copy.copy(options)
    dry.dry_run = True
    plan = adapter.V1.run(dry)["plan"]
    old_plan = {
        **plan,
        "script_sha256": adapter.V1_SHA,
        "dataset_id": "opus_type_expansion_20261007_v1",
    }
    row = described_candidate()
    parsed = {"candidates": [row]}
    request_name = "001_relation_01_propose_request.json"
    response_name = "001_relation_01_propose_response.json"
    request = {
        "payload": {
            "model": "verified/model",
            "messages": [
                {"role": "system", "content": "offline"},
                {"role": "user", "content": "original historical prompt"},
            ],
            "response_format": adapter.V1.proposal_schema(1),
        }
    }
    response = {
        "raw_response": {
            "choices": [{"message": {"content": json.dumps(parsed)}}],
            "usage": {"cost": 0.12},
        }
    }
    adapter.V1.write_json(source / request_name, request)
    adapter.V1.write_json(source / response_name, response)
    entry = {
        "label": "relation_01_propose",
        "request": request_name,
        "response": response_name,
        "request_sha256": adapter.V1.sha_bytes((source / request_name).read_bytes()),
        "response_sha256": adapter.V1.sha_bytes((source / response_name).read_bytes()),
        "status": "parsed",
        "parsed": parsed,
        "reserve_usd": 0.2,
    }
    rejection = {
        "batch": "relation_01",
        "status": "STRUCTURE_REJECT",
        "candidate": row,
        "reasons": ["Unsafe_family_identifier"],
    }
    state = {
        "plan": old_plan,
        "requests": [entry],
        "request_count": 1,
        "reported_cost_usd": 0.12,
        "budget_charged_usd": 0.12,
        "accepted": [],
        "pending": [],
        "rejected": [rejection],
        "completed_batches": ["relation_01"],
    }
    adapter.V1.write_json(source / "checkpoint.json", state)
    adapter.V1.write_json(source / "source_snapshot.json", plan["references"])
    return source, destination, options


def test_metadata_recovery_preserves_raws_source_rejection_and_paid_cost(tmp_path, monkeypatch):
    source, destination, options = make_source(tmp_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    monkeypatch.setattr(
        adapter.V1, "http_json", lambda *a, **kw: pytest.fail("Recovery called API")
    )
    adapter.migrate_checkpoint(source, options)
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    state = adapter.V1.read_json(destination / "checkpoint.json")
    assert state["request_count"] == 1
    assert state["reported_cost_usd"] == state["budget_charged_usd"] == 0.12
    assert len(state["original_v1_metadata_rejections"]) == 1
    assert state["completed_batches"] == state["rejected"] == []
    for name in ("001_relation_01_propose_request.json", "001_relation_01_propose_response.json"):
        assert (destination / name).read_bytes() == before[name]
    assert (destination / "original_v1_checkpoint.json").read_bytes() == before["checkpoint.json"]
    assert state["v2_recovery"]["question_expression_or_answer_rewritten"] is False
    assert state["plan"]["dataset_id"] == adapter.V2_ID


def test_cached_historical_generation_context_difference_explicit_no_new_call(
    tmp_path, monkeypatch
):
    source, destination, options = make_source(tmp_path)
    adapter.migrate_checkpoint(source, options)
    checkpoint = destination / "checkpoint.json"
    state = adapter.V1.read_json(checkpoint)
    monkeypatch.setattr(adapter.V1, "http_json", lambda *a, **kw: pytest.fail("Reuse called API"))
    result = adapter.reuse_paid_v1_proposal(
        "NOT_READ_OR_SAVED",
        "verified/model",
        "different context with previous accepted cases",
        adapter.V1.proposal_schema(1),
        "relation_01_propose",
        destination,
        state,
        state["plan"],
        checkpoint,
    )
    assert result == {"candidates": [described_candidate()]}
    assert state["request_count"] == 1 and state["budget_charged_usd"] == 0.12
    assert state["recovery_reuse_events"][-1]["generation_context_changed"] is True
    assert state["recovery_reuse_events"][-1]["new_API_request"] is False
    assert "NOT_READ_OR_SAVED" not in checkpoint.read_text()


@pytest.mark.parametrize(
    "change", ["tamper_raw", "changed_budget", "in_flight", "wrong_source_pin"]
)
def test_recovery_fail_closed_before_new_directory(tmp_path, change):
    source, destination, options = make_source(tmp_path)
    if change == "tamper_raw":
        (source / "001_relation_01_propose_response.json").write_text("{}", encoding="utf-8")
    elif change == "changed_budget":
        options.max_cost = 6
    else:
        state = adapter.V1.read_json(source / "checkpoint.json")
        if change == "in_flight":
            state["requests"][0]["status"] = "in_flight"
        else:
            state["plan"]["script_sha256"] = "0" * 64
        adapter.V1.write_json(source / "checkpoint.json", state)
    with pytest.raises(ValueError):
        adapter.migrate_checkpoint(source, options)
    assert not destination.exists()
