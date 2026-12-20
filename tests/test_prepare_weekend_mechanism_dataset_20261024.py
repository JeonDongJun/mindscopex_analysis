"""CPU-only checks for revised discovery coverage and canonical clean pairs."""

from __future__ import annotations

import copy
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from scripts import prepare_feature_iteration_dataset as previous
from scripts import prepare_weekend_mechanism_dataset_20261024 as dataset


@pytest.fixture(scope="module")
def cycles():
    return [dataset.build_cycle(index) for index in range(12)]


def test_all_new_twelve_cohorts_are_balanced_disjoint_and_not_old_questions(cycles):
    old_questions = {
        row["question"] for index in range(12) for row in previous.build_cycle(index)["cases"]
    }
    questions = []
    for index, value in enumerate(cycles):
        assert dataset.validate_cycle(value)["oracle_verified"]
        assert value["split_counts"] == {"DISC": 54, "CONFIRM": 162}
        assert value["feature_evaluation_cases"] == 81
        discovery, held_out = dataset.rule_roles(index)
        assert discovery[0] == dataset.HARD_RULES[index % 3]
        assert set(discovery).isdisjoint(held_out)
        assert len(set(discovery) | set(held_out)) == 7
        assert Counter(row["correct_answer"] for row in value["cases"]) == {
            str(i): 24 for i in range(1, 10)
        }
        assert Counter(
            row["correct_answer"] for row in value["cases"] if row["feature_evaluation"]
        ) == {str(i): 9 for i in range(1, 10)}
        questions.extend(row["question"] for row in value["cases"])
        assert "not_new_families" in value["curriculum_novelty"]["family_status"]
    assert len(set(questions)) == len(questions) == 12 * 216
    assert set(questions).isdisjoint(old_questions)


def test_all_256_cycles_are_finite_unique_and_hops_cycle_within_two_to_seven():
    questions, worlds = set(), set()
    for index in range(256):
        value = dataset.build_cycle(index)
        assert value["curriculum_novelty"]["event_or_hop_budget"] == 2 + (index % 12) // 2
        assert questions.isdisjoint(row["question"] for row in value["cases"])
        assert worlds.isdisjoint(row["world_id"] for row in value["cases"])
        questions.update(row["question"] for row in value["cases"])
        worlds.update(row["world_id"] for row in value["cases"])
    assert len(questions) == 256 * 216
    for bad in (-1, 256, True, 0.0):
        with pytest.raises(ValueError, match="Finite"):
            dataset.build_cycle(bad)


def test_hard_disc_clean_preserves_world_gold_and_no_answer_numeral(cycles):
    for value in cycles:
        groups = defaultdict(list)
        for row in value["cases"]:
            assert dataset.simulate(row) == row["correct_answer"]
            for part in row["semantic_regions"].values():
                assert row["question"][part["char_start"] : part["char_end"]] == part["text"]
            groups[row["world_id"]].append(row)
        count = 0
        for rows in groups.values():
            first = rows[0]
            if first["split"] != "DISC" or first["semantic_lineage"] not in dataset.HARD_RULES:
                continue
            trap, clean = rows
            assert (trap["condition"], clean["condition"]) == ("trap", "clean")
            assert trap["facts"] == clean["facts"]
            assert trap["correct_answer"] == clean["correct_answer"]
            assert trap["oracle"]["query"] != clean["oracle"]["query"]
            target = clean["semantic_regions"]["target_query"]["text"]
            assert not any(character.isdigit() for character in target)
            assert clean["clean_style"] == dataset.canonical_query_style(value["cycle_index"])
            assert clean["clean_contract"]["no_computed_answer_added"]
            assert not clean["clean_contract"]["no_computed_answer_or_intermediate_added"]
            assert clean["clean_contract"]["canonical_target_resolution_in_query_only"]
            count += 1
        assert count == 9


def test_counterfactuals_are_never_used_as_clean_and_reverse_gold(cycles):
    for value in cycles:
        groups = defaultdict(list)
        for row in value["cases"]:
            if row["split"] == "CONFIRM":
                groups[row["world_id"]].append(row)
        assert sum(len(rows) == 1 for rows in groups.values()) == 18
        assert sum(len(rows) == 2 for rows in groups.values()) == 72
        for rows in groups.values():
            if len(rows) == 1:
                continue
            trap, cf = rows
            assert (trap["condition"], cf["condition"]) == ("trap", "counterfactual")
            assert trap["facts"] == cf["facts"]
            assert trap["correct_answer"] == cf["lure_answer"]
            assert cf["correct_answer"] == trap["lure_answer"]
            assert trap["correct_answer"] != cf["correct_answer"]
            assert "clean_contract" not in trap and "clean_contract" not in cf


def test_canonical_query_position_alternates_by_three_cycle_blocks(cycles):
    observed = defaultdict(set)
    for value in cycles:
        index = value["cycle_index"]
        position = "first" if (index // 3) % 2 else "last"
        assert value["curriculum_novelty"]["hard_clean_query_position"] == position
        observed[position].add(value["training_rule"])
        for row in value["cases"]:
            if (
                row["split"] != "DISC"
                or row["condition"] != "clean"
                or row["semantic_lineage"] not in dataset.HARD_RULES
            ):
                continue
            target = row["semantic_regions"]["target_query"]["text"]
            assert row["question"].startswith(target + "\n") == (position == "first")
            assert row["question"].endswith(target) == (position == "last")
            assert not any(character.isdigit() for character in target)
    assert observed == {"first": set(dataset.HARD_RULES), "last": set(dataset.HARD_RULES)}


def test_confirmation_policy_is_bound_before_names_and_outputs():
    with pytest.raises(ValueError, match="frozen"):
        dataset.build_cycle(0, kind="confirmation")
    first = dataset.build_cycle(1, "confirmation", "fixed_policy_a")
    assert first == dataset.build_cycle(1, "confirmation", "fixed_policy_a")
    other = dataset.build_cycle(1, "confirmation", "fixed_policy_b")
    assert first["seed_sha256"] != other["seed_sha256"]
    assert {r["question"] for r in first["cases"]}.isdisjoint(r["question"] for r in other["cases"])
    assert all(r["curriculum"]["bound_policy_id"] == "fixed_policy_a" for r in first["cases"])
    for bad in ("", " ", False, 1):
        with pytest.raises(ValueError):
            dataset.build_cycle(0, policy_id=bad)


def test_training_rule_is_pinned_across_fresh_confirmation_cycles():
    discovery = dataset.build_cycle(0)
    training_rule = discovery["training_rule"]
    for index in (1, 2, 127, 255):
        value = dataset.build_cycle(
            index, "confirmation", "frozen_policy", target_rule=training_rule
        )
        assert value["training_rule"] == training_rule
        assert (
            value["curriculum_novelty"]["DISC_operations"]
            == discovery["curriculum_novelty"]["DISC_operations"]
        )
        assert (
            value["curriculum_novelty"]["CONFIRM_operations"]
            == discovery["curriculum_novelty"]["CONFIRM_operations"]
        )
        assert all(row["curriculum"]["training_rule"] == training_rule for row in value["cases"])
        assert dataset.validate_cycle(value)["disjoint_fit_confirmation_operations"]
    fixed = dataset.build_cycle(1, "confirmation", "frozen_policy", target_rule=training_rule)
    rotated = dataset.build_cycle(1, "confirmation", "frozen_policy")
    assert fixed["seed_sha256"] != rotated["seed_sha256"]
    assert {row["question"] for row in fixed["cases"]}.isdisjoint(
        row["question"] for row in rotated["cases"]
    )
    for bad in ("debt_snapshot", "", 0, False):
        with pytest.raises(ValueError, match="training_rule"):
            dataset.build_cycle(0, target_rule=bad)


def test_independent_direct_clean_oracles_and_equivalence():
    assert (
        dataset.simulate(
            "alias_identity_resolution",
            {"canonical_accounts": {"canonical": 7}, "aliases": {"nickname": "canonical"}},
            {"canonical_account": "canonical"},
        )
        == "7"
    )
    assert (
        dataset.simulate(
            "inverse_relation_composition",
            {"employees": [2, 5], "manager_of": {"2": "near", "near": "director", "5": "other"}},
            {"direct_manager": "near"},
        )
        == "2"
    )
    assert (
        dataset.simulate(
            "role_resource_authorization",
            {"users": [3, 8], "memberships": [[3, "role"], [8, "other"]]},
            {"direct_role": "role"},
        )
        == "3"
    )
    with pytest.raises(ValueError, match="one_employee"):
        dataset.simulate(
            "inverse_relation_composition",
            {"employees": [2, 5], "manager_of": {"2": "near", "5": "near"}},
            {"direct_manager": "near"},
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "gold",
        "fit",
        "split",
        "seed",
        "span",
        "feature_subset",
        "family_roles",
        "canonical_query",
        "canonical_contract",
        "scope",
        "training_rule",
        "case_training_rule",
    ],
)
def test_validator_fails_closed_on_malformed_or_leaky_data(cycles, mutation):
    value = copy.deepcopy(cycles[0])
    row = next(r for r in value["cases"] if r["split"] == "CONFIRM")
    if mutation == "gold":
        row["correct_answer"] = "9" if row["correct_answer"] != "9" else "8"
    elif mutation == "fit":
        row["steering_direction_fit_allowed"] = True
    elif mutation == "split":
        row["split"] = "TEST"
    elif mutation == "seed":
        value["seed_sha256"] = "unbound"
    elif mutation == "span":
        row["semantic_regions"]["decisive_premise"]["char_end"] -= 1
    elif mutation == "feature_subset":
        row["feature_evaluation"] = False
    elif mutation == "family_roles":
        value["curriculum_novelty"]["DISC_operations"] = list(dataset.HARD_RULES)
    elif mutation in {"canonical_query", "canonical_contract"}:
        clean = next(
            r for r in value["cases"] if r.get("clean_style") == "canonical_target_clarification"
        )
        if mutation == "canonical_query":
            clean["oracle"]["query"] = {"direct_manager": "missing"}
        else:
            clean["clean_contract"]["no_computed_answer_or_intermediate_added"] = True
    elif mutation == "training_rule":
        value["training_rule"] = dataset.HARD_RULES[1]
    elif mutation == "case_training_rule":
        row["curriculum"]["training_rule"] = dataset.HARD_RULES[1]
    else:
        row["source"]["new_task_family_claim"] = True
    with pytest.raises(ValueError):
        dataset.validate_cycle(value)


def test_new_builder_does_not_mutate_frozen_legacy_functions_or_module():
    path = Path(previous.__file__)
    before_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    previous_question = previous.build_cycle(0)
    dataset.build_cycle(0)
    dataset.build_cycle(95)
    assert previous_question == previous.build_cycle(0)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_sha
    assert previous.DISC_RULES == ("locker_swaps", "reported_claim_scope", "debt_snapshot")


@pytest.mark.parametrize("entrypoint", ["build", "validate", "simulate"])
def test_constructor_source_pin_fails_closed_for_mutated_mock_path(
    tmp_path, monkeypatch, cycles, entrypoint
):
    original = Path(previous.__file__).read_bytes()
    fixture = tmp_path / "constructor.py"
    fixture.write_bytes(original)
    monkeypatch.setattr(dataset, "CONSTRUCTOR_PATH", fixture)
    monkeypatch.setattr(dataset, "_CONSTRUCTOR_STAT_CACHE", None)
    assert (
        dataset.constructor_guard()
        == hashlib.sha256(original).hexdigest()
        == dataset.CONSTRUCTOR_SHA
    )
    fixture.write_bytes(original + b"\n# Changed constructor must never be accepted.\n")
    with pytest.raises(ValueError, match="constructor_SHA_mismatch"):
        if entrypoint == "build":
            dataset.build_cycle(0)
        elif entrypoint == "validate":
            dataset.validate_cycle(cycles[0])
        else:
            dataset.simulate(cycles[0]["cases"][0])
    assert dataset._CONSTRUCTOR_STAT_CACHE is None


def test_constructor_missing_or_wrong_metadata_is_not_accepted(tmp_path, monkeypatch, cycles):
    invalid = copy.deepcopy(cycles[0])
    invalid["source_constructor_sha256"] = "wrong"
    with pytest.raises(ValueError, match="constructor_metadata"):
        dataset.validate_cycle(invalid)
    monkeypatch.setattr(dataset, "CONSTRUCTOR_PATH", tmp_path / "missing.py")
    with pytest.raises(ValueError, match="constructor_unavailable"):
        dataset.simulate(cycles[0]["cases"][0])


def test_simulate_checks_cached_constructor_without_repeated_source_reads(monkeypatch, cycles):
    actual_read = Path.read_bytes
    reads = []

    def count_read(path):
        if path.resolve() == Path(dataset.CONSTRUCTOR_PATH).resolve():
            reads.append(path)
        return actual_read(path)

    monkeypatch.setattr(Path, "read_bytes", count_read)
    monkeypatch.setattr(dataset, "_CONSTRUCTOR_STAT_CACHE", None)
    for row in cycles[0]["cases"][:20]:
        dataset.simulate(row)
    assert len(reads) == 1
    # A full audit always re-checks actual bytes even when stat was cached.
    dataset.validate_cycle(cycles[0])
    assert len(reads) == 2
    assert cycles[0]["source_constructor_sha256"] == dataset.CONSTRUCTOR_SHA
    assert dataset.validate_cycle(cycles[0])["source_constructor_sha256"] == dataset.CONSTRUCTOR_SHA


def test_generic_old_family_confirm_helpers_reverse_same_world_truth():
    for family in ("locker_swaps", "reported_claim_scope", "debt_snapshot"):
        for label in range(1, 10):
            for world in (0, 1):
                trap, cf = dataset.confirm_pair(0, "discovery", None, family, label, world)
                assert dataset.simulate(trap) == str(label)
                assert dataset.simulate(cf) == trap["lure_answer"]
                assert cf["lure_answer"] == str(label)
                assert trap["facts"] == cf["facts"]


def test_immutable_writer_and_allowlisted_destination(tmp_path):
    path = dataset.write_cycle(0, root=tmp_path)
    assert path.relative_to(tmp_path).as_posix() == dataset.ASSET_ROOT + "/c00/cohort.json"
    before = path.read_bytes()
    assert dataset.write_cycle(0, root=tmp_path) == path
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="frozen"):
        dataset.write_cycle(0, "confirmation", "other", root=tmp_path)
    assert path.read_bytes() == before
