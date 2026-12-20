"""CPU-only tests of prospective cues, world splits and operation preservation."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict

import pytest

from scripts import prepare_factorial_mechanism_dataset_20261031 as dataset
from scripts import prepare_weekend_mechanism_dataset_20261024 as previous


@pytest.mark.parametrize("index", [0, 1, 2, 3, 8, 11, 12, 97, 255])
def test_cycle_contract_and_balanced_answers(index):
    value = dataset.build_cycle(index)
    checked = dataset.validate_cycle(value)
    assert checked["n_cases"] == 324
    assert checked["DISC_potential_conflict_pairs"] == 54
    assert checked["DISC_aligned_diagnostic_pairs"] == 27
    assert checked["CONFIRM_factorial_base_worlds"] == 36
    assert checked["feature_evaluation_cases"] == 162
    assert checked["writes"] is False
    assert value["split_counts"] == {"DISC": 162, "CONFIRM": 162}
    assert len({r["case_id"] for r in value["cases"]}) == 324
    for row in value["cases"]:
        assert dataset.simulate(row) == row["correct_answer"]
    assert Counter(r["correct_answer"] for r in value["cases"]) == {
        str(i): 36 for i in range(1, 10)
    }


def test_neutral_clean_changes_only_nonauthoritative_cue():
    value = dataset.build_cycle(0)
    groups = defaultdict(dict)
    for row in value["cases"]:
        if row["split"] == "DISC":
            groups[row["pair_id"]][row["condition"]] = row
    assert len(groups) == 81
    for pair in groups.values():
        trap, clean = pair["trap"], pair["clean"]
        assert trap["facts"] == clean["facts"]
        assert trap["oracle"] == clean["oracle"]
        assert trap["correct_answer"] == clean["correct_answer"]
        assert clean["cue_answer"] is None
        assert clean["factorial_cue_relation"] == "neutral"
        assert trap["semantic_regions"]["target_query"] != clean[
            "semantic_regions"
        ]["target_query"] or trap["semantic_regions"]["salient_cue"]["text"] != clean[
            "semantic_regions"
        ]["salient_cue"]["text"]
        assert trap["semantic_regions"]["target_query"]["text"] == clean[
            "semantic_regions"
        ]["target_query"]["text"]
        assert trap["question"].replace(
            trap["semantic_regions"]["salient_cue"]["text"], "<CUE>"
        ) == clean["question"].replace(
            clean["semantic_regions"]["salient_cue"]["text"], "<CUE>"
        )
        contract = clean["clean_contract"]
        assert contract["same_operation_count"]
        assert contract["same_query_position"]
        assert contract["no_computed_answer_or_intermediate_added"]
        assert not contract["canonical_target_resolution_in_query_only"]


def test_hard_clean_keeps_original_multihop_query():
    for target_rule in dataset.HARD_RULES:
        value = dataset.build_cycle(4, target_rule=target_rule)
        rows = [
            r for r in value["cases"]
            if r["split"] == "DISC" and r["semantic_lineage"] == target_rule
        ]
        for row in rows:
            query = row["oracle"]["query"]
            assert not {"canonical_account", "direct_manager", "direct_role"} & query.keys()
            if target_rule == "inverse_relation_composition":
                assert query["hops"] == dataset.hop_budget(4)
                assert "manager links" in row["semantic_regions"]["target_query"]["text"]
            elif target_rule == "alias_identity_resolution":
                assert "alias" in query
                assert query["alias"].startswith("Alias")
            else:
                assert "resource" in query


def test_aligned_candidate_is_not_called_designated_lure():
    value = dataset.build_cycle(0)
    disc_present = [
        r for r in value["cases"] if r["split"] == "DISC" and r["condition"] == "trap"
    ]
    assert Counter(r["factorial_cue_relation"] for r in disc_present) == {
        "conflict": 54, "aligned": 27,
    }
    for row in disc_present:
        if row["factorial_cue_relation"] == "aligned":
            assert row["cue_answer"] == row["correct_answer"]
            assert row["lure_answer"] != row["cue_answer"]
        else:
            assert row["cue_answer"] == row["lure_answer"]


def test_same_world_confirmation_is_complete_two_by_two():
    value = dataset.build_cycle(0)
    groups = defaultdict(list)
    for row in value["cases"]:
        if row["split"] == "CONFIRM" and row["condition"] != "ordinary":
            groups[row["world_base_id"]].append(row)
    assert len(groups) == 36
    for group in groups.values():
        assert len(group) == 4
        assert all(r["feature_evaluation"] for r in group)
        assert len({json.dumps(r["facts"], sort_keys=True) for r in group}) == 1
        golds = {r["correct_answer"] for r in group}
        cues = {r["cue_answer"] for r in group}
        assert len(golds) == 2 and cues == golds
        assert {(r["correct_answer"], r["cue_answer"]) for r in group} == {
            (gold, cue) for gold in golds for cue in cues
        }
        assert Counter(r["factorial_cue_relation"] for r in group) == {
            "conflict": 2, "aligned": 2,
        }


def test_confirmation_family_and_world_groups_never_leak_to_discovery():
    value = dataset.build_cycle(0)
    disc = [r for r in value["cases"] if r["split"] == "DISC"]
    confirm = [r for r in value["cases"] if r["split"] == "CONFIRM"]
    assert not {r["world_base_id"] for r in disc} & {
        r["world_base_id"] for r in confirm
    }
    assert not {r["semantic_lineage"] for r in disc} & {
        r["semantic_lineage"] for r in confirm
    }
    assert not {json.dumps(r["facts"], sort_keys=True) for r in disc} & {
        json.dumps(r["facts"], sort_keys=True) for r in confirm
    }
    assert all(not r[flag] for r in confirm for flag in dataset.FIT_FLAGS)


def test_fixed_policy_keeps_original_training_rule():
    value = dataset.build_cycle(
        7, "confirmation", "frozen_policy_from_c00",
        target_rule="inverse_relation_composition",
    )
    assert value["training_rule"] == "inverse_relation_composition"
    assert value["policy_id"] == "frozen_policy_from_c00"
    assert value["curriculum_novelty"]["DISC_operations"][0] == value["training_rule"]
    assert all(r["curriculum"]["bound_policy_id"] == value["policy_id"] for r in value["cases"])
    assert value != dataset.build_cycle(7)


def test_sources_and_scope_are_explicitly_not_external_crt():
    value = dataset.build_cycle(0)
    assert value["source_constructor_sha256"] == dataset.CONSTRUCTOR_SHA
    assert (
        hashlib.sha256(dataset.CONSTRUCTOR_PATH.read_bytes()).hexdigest()
        == dataset.CONSTRUCTOR_SHA
    )
    for row in value["cases"]:
        assert row["external_validation"] is False
        assert row["independent_final_test"] is False
        assert row["source"]["cue_is_world_fact"] is False
        assert row["source"]["natural_CRT_validation_claim"] is False
        assert row["source"]["new_task_family_claim"] is False


def test_new_seed_and_questions_are_disjoint_from_old_campaign():
    for index in (0, 1, 2, 12, 97):
        old, new = previous.build_cycle(index), dataset.build_cycle(index)
        assert old["seed_sha256"] != new["seed_sha256"]
        assert not {r["question"] for r in old["cases"]} & {
            r["question"] for r in new["cases"]
        }


def test_deterministic_build_and_adjacent_cycles_have_no_reused_questions():
    assert dataset.build_cycle(0) == dataset.build_cycle(0)
    questions = set()
    for index in range(12):
        value = dataset.build_cycle(index)
        fresh = {r["question"] for r in value["cases"]}
        assert len(fresh) == 324
        assert not questions & fresh
        questions |= fresh


@pytest.mark.parametrize("index", [-1, 256, 0.5, True, None])
def test_invalid_indices_rejected(index):
    with pytest.raises(ValueError, match="Finite_cycle_index"):
        dataset.build_cycle(index)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "other"}, {"kind": "confirmation"},
        {"kind": "confirmation", "policy_id": ""},
        {"policy_id": 3}, {"policy_id": " "},
        {"target_rule": "invented_operation"},
    ],
)
def test_invalid_role_kind_or_policy_rejected(kwargs):
    with pytest.raises(ValueError):
        dataset.build_cycle(0, **kwargs)


def test_tampered_clean_query_rejected():
    value = dataset.build_cycle(0)
    row = next(r for r in value["cases"] if r["condition"] == "clean")
    row["oracle"]["query"] = {"director": "nonexistent", "hops": 2}
    with pytest.raises(ValueError):
        dataset.validate_cycle(value)


@pytest.mark.parametrize("field,new_value", [
    ("factorial_cue_relation", "aligned"), ("cue_answer", "9"),
    ("correct_answer", "0"), ("feature_evaluation", True),
    ("world_base_id", "foreign_world"), ("external_validation", True),
])
def test_tampered_case_metadata_rejected(field, new_value):
    value = dataset.build_cycle(0)
    value["cases"][0][field] = new_value
    with pytest.raises(ValueError):
        dataset.validate_cycle(value)


def test_broken_span_rejected():
    value = dataset.build_cycle(0)
    value["cases"][0]["semantic_regions"]["salient_cue"]["char_start"] += 1
    with pytest.raises(ValueError, match="Exact_semantic_span"):
        dataset.validate_cycle(value)


def test_tampered_factorial_world_rejected():
    value = dataset.build_cycle(0)
    row = next(r for r in value["cases"] if r["split"] == "CONFIRM" and r["world_index"] == 1)
    row["facts"] = copy.deepcopy(row["facts"])
    row["facts"]["unused_extra_world_fact"] = True
    with pytest.raises(ValueError):
        dataset.validate_cycle(value)


def test_source_guard_rejects_modified_constructor(tmp_path, monkeypatch):
    wrong = tmp_path / "constructor.py"
    wrong.write_text("# not the frozen constructor\n", encoding="utf-8")
    monkeypatch.setattr(dataset, "CONSTRUCTOR_PATH", wrong)
    with pytest.raises(ValueError, match="Frozen_legacy_constructor_SHA_mismatch"):
        dataset.build_cycle(0)


def test_write_is_idempotent_and_never_replaces_a_frozen_cohort(tmp_path):
    path = dataset.write_cycle(0, root=tmp_path)
    original = path.read_bytes()
    assert dataset.write_cycle(0, root=tmp_path) == path
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="Refusing_to_replace"):
        dataset.write_cycle(0, target_rule="alias_identity_resolution", root=tmp_path)
    assert path.read_bytes() == original
