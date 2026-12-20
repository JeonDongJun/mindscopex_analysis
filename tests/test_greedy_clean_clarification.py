"""CPU-only facts, fixed rewrites, cached truncation and exact sanity regressions."""

from __future__ import annotations

import copy
import io
import json
import tomllib
from collections import Counter

import pytest
import torch
from test_greedy_counterfactual_behavior import scored_fixture_row

from experiments.jobs import greedy_clean_clarification as clean
from experiments.jobs import greedy_counterfactual_behavior as original
from scripts import append_greedy_clean_clarification_20261006 as builder
from scripts import build_greedy_type_screen_20261006 as dataset


@pytest.fixture(scope="module")
def actual_proposal():
    return builder.build_inputs()


@pytest.fixture
def inventory(actual_proposal):
    return json.loads(actual_proposal[0][builder.INVENTORY_PATH])


@pytest.fixture
def anchors(actual_proposal):
    return torch.load(
        io.BytesIO(actual_proposal[0][builder.STATES_PATH]), weights_only=True, map_location="cpu"
    )


def test_all16_one_frozen_rewrite_and_no_holdout(inventory):
    cases = inventory["cases"]
    assert len(cases) == 32
    assert Counter(c["condition"] for c in cases) == {"trap": 16, "clean": 16}
    assert Counter(c["template_id"] for c in cases[16:]) == {name: 2 for name in dataset.TEMPLATES}
    assert {c["split"] for c in cases} == {"discovery"}
    assert len({c["semantic_group"] for c in cases}) == 7
    assert len({c["case_id"] for c in cases}) == 32
    source = {c["case_id"]: c for c in inventory["original_DISC_cases"]}
    for case in cases[:16]:
        assert case == source[case["case_id"]]
    for case in cases[16:]:
        old = source[case["source_case_id"]]
        changed = {k for k in old if old[k] != case[k]}
        assert changed == {"case_id", "question", "prompt"}
        assert case["prompt"] == case["question"] + dataset.RUNTIME_SUFFIX
        assert case["prompt"].count("Answer:") == 1
        assert case["facts"] == old["facts"]
        assert case["correct_answer"] == old["correct_answer"]
        assert case["lure_answer"] == old["lure_answer"]


@pytest.mark.parametrize("index", range(16))
def test_math_and_exact_question_snapshot(inventory, index):
    case = inventory["cases"][16 + index]
    reference = builder.mathematical_reference(case)
    assert reference["correct"]["numeric_label"] == case["correct_answer"]
    assert reference["foil"]["numeric_label"] == case["lure_answer"]
    assert case["question"] == clean.clarification_question(case)
    assert "therefore" not in case["question"].lower()
    assert "multiply" not in case["question"].lower()
    assert "divide" not in case["question"].lower()
    assert "2023" not in case["question"] and "2024" not in case["question"]
    if case["template_id"] == "river_capacity":
        assert "plus at most " + str(case["facts"]["cargo_capacity"]) in case["question"]
        assert "return with" not in case["question"]
    if case["template_id"] == "worker_apiece":
        assert "each machine produces" in case["question"]
        assert "per minute" not in case["question"]


@pytest.mark.parametrize("mutation", ["facts", "gold", "foil", "question", "subset", "policy"])
def test_frozen_inventory_mutation_rejected(inventory, mutation):
    if mutation == "facts":
        inventory["cases"][16]["facts"]["initial_dollars"] += 1
    elif mutation == "gold":
        inventory["cases"][16]["correct_answer"] = "100"
    elif mutation == "foil":
        inventory["cases"][16]["lure_answer"] = "96"
    elif mutation == "question":
        inventory["cases"][16]["question"] += " The answer is 96."
    elif mutation == "subset":
        inventory["cases"].pop()
    else:
        inventory["optimization_after_new_responses_allowed"] = True
    with pytest.raises(ValueError):
        builder.validate_inventory(inventory)


def test_sanity_checks_raw_tokens_all_four_original_states(inventory, anchors):
    cached = next(r for r in inventory["cached_source_rows"] if not r["enable_thinking"])
    vector = anchors[cached["case_id"]]
    assert clean.sanity_identity(cached, cached, vector, vector)["passed"] is True
    for field in ("raw_text", "generated_token_ids", "prompt_token_ids", "prompt"):
        row = copy.deepcopy(cached)
        row[field] = "different" if isinstance(row[field], str) else [1, 2]
        assert clean.sanity_identity(row, cached, vector, vector)["passed"] is False
    changed = {layer: value.clone() for layer, value in vector.items()}
    changed[15][0] += 1
    assert clean.sanity_identity(cached, cached, changed, vector)["passed"] is False
    changed[15] = vector[15].float()
    assert clean.sanity_identity(cached, cached, changed, vector)["passed"] is False
    changed[15] = torch.full((4096,), float("nan"), dtype=torch.bfloat16)
    assert clean.sanity_identity(cached, cached, changed, vector)["passed"] is False


def complete_rows(inventory, anchors):
    cached = {(r["case_id"], r["enable_thinking"]): r for r in inventory["cached_source_rows"]}
    rows, states, identities = [], {}, []
    for case in inventory["cases"][:16]:
        row = copy.deepcopy(cached[(case["case_id"], False)])
        row["clarification_phase"] = "trap_OFF_sanity"
        rows.append(row)
        states[case["case_id"]] = anchors[case["case_id"]]
        identities.append(
            clean.sanity_identity(
                row,
                cached[(case["case_id"], False)],
                states[case["case_id"]],
                anchors[case["case_id"]],
            )
        )
    for thinking in (False, True):
        for case in inventory["cases"][16:]:
            own = anchors[case["source_case_id"]]
            row = scored_fixture_row(case, thinking, own)
            row["clarification_phase"] = "new_clean_ON" if thinking else "new_clean_OFF"
            rows.append(row)
            if not thinking:
                states[case["case_id"]] = own
    return rows, states, identities


def test_summary_caches_not_actual_and_trunc_cannot_qualify(inventory, anchors):
    rows, _, identities = complete_rows(inventory, anchors)
    summary = clean.summary(
        rows, inventory["cached_source_rows"], inventory["cases"], identities, complete=True
    )
    assert summary["total_generated_responses"] == 48
    assert summary["cached_source_rows"] == 64
    assert summary["n_new_clean_questions"] == 16
    assert summary["qualified_development_pairs"] == 3
    assert summary["loose_OTHER_development_pairs"] == 3
    assert summary["cached_trap_ON_truncated"] == 7
    assert len(summary["paired_behavior"]) == 16
    for pair in summary["paired_behavior"]:
        if pair["cached_trap_ON_truncated"]:
            assert not pair["strict_development_pair"]
            assert not pair["loose_OTHER_development_pair"]
    assert not summary["independent_final_test"]
    assert not summary["automatic_sae_discovery_gate_allowed"]


def test_new_clean_ON_only_safety_not_hidden_candidate_gate(inventory, anchors):
    rows, _, identities = complete_rows(inventory, anchors)
    before = clean.summary(
        rows, inventory["cached_source_rows"], inventory["cases"], identities, complete=True
    )
    for row in rows[32:]:
        row.update(behavior_label="truncated", hit_max_tokens=True, valid_complete_answer=False)
    after = clean.summary(
        rows, inventory["cached_source_rows"], inventory["cases"], identities, complete=True
    )
    assert after["qualified_development_pairs"] == before["qualified_development_pairs"] == 3
    assert after["new_clean_ON_correct"] == 0
    assert after["truncated"] == 16


@pytest.mark.parametrize("failure", [None, "sanity", "third_generation", "proof"])
def test_runner_48calls_or_retained_partial_no_false_success(
    tmp_path, monkeypatch, actual_proposal, inventory, anchors, failure
):
    from mindscopex_analysis import pinned_qwen35_9b as pinned

    files = actual_proposal[0]
    for relative in (*builder.HELPERS, builder.JOB_PATH):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((builder.ROOT / relative).read_bytes())
    for relative, raw in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    monkeypatch.setattr(clean, "ROOT", tmp_path)
    monkeypatch.setattr(original, "require_model_proof", lambda *_: None)
    proof = copy.deepcopy(inventory["source_model_proof"])
    if failure == "proof":
        proof["head_dtype"] = "torch.float32"
    monkeypatch.setattr(pinned, "load_verified_model", lambda *_, **__: (None, None, proof))
    rows, states, _ = complete_rows(inventory, anchors)
    calls = []

    def generate(_model, _processor, case, thinking):
        calls.append((case["case_id"], thinking))
        if failure == "third_generation" and len(calls) == 3:
            raise RuntimeError("simulated interruption")
        row = copy.deepcopy(rows[len(calls) - 1])
        row.pop("clarification_phase")
        if failure == "sanity" and len(calls) == 1:
            row["raw_text"] += "different"
        return row, states.get(case["case_id"], {}) if not thinking else {}

    monkeypatch.setattr(original, "generate_case", generate)
    target = tmp_path / "output" / clean.NAME
    if failure:
        with pytest.raises(RuntimeError):
            clean.run(tmp_path / builder.CONFIG_PATH, tmp_path / "output")
        result = json.loads((target / "summary.json").read_bytes())
        assert result["all_conditions_complete"] is False
        assert result["status"] == "failed_technical_clarification"
        assert len(calls) == {"sanity": 16, "third_generation": 3, "proof": 0}[failure]
        assert len(json.loads((target / "baselines.json").read_bytes())) == (
            2 if failure == "third_generation" else len(calls)
        )
    else:
        clean.run(tmp_path / builder.CONFIG_PATH, tmp_path / "output")
        assert len(calls) == 48 and sum(mode for _, mode in calls) == 16
        assert all(not mode for _, mode in calls[:32])
        result = json.loads((target / "summary.json").read_bytes())
        assert result["all_conditions_complete"] is True
        assert result["source_identity_sanity_passed"] is True
        assert len(torch.load(target / "off_prefill_states.pt", weights_only=True)) == 32
        with pytest.raises(ValueError, match="overwrite"):
            clean.run(tmp_path / builder.CONFIG_PATH, tmp_path / "output")
    assert tomllib.loads(files[builder.CONFIG_PATH].decode())["generation"]["max_retries"] == 0
