"""Independent CPU truth/lineage/read-only checks for the unexecuted 68-input pack."""

from __future__ import annotations

import calendar
import copy
import itertools
import json
from collections import Counter, deque
from fractions import Fraction

import pytest

from scripts import build_greedy_type_screen_20261006 as screen


@pytest.fixture
def proposal():
    raw, reference = screen.build_inputs()
    return raw, json.loads(raw), reference


def independent_river_distance(capacity):
    """Bitmask graph, separate from the author's tuple-state simulator."""
    frontier = deque([(0, 0)])
    seen = {0}
    while frontier:
        mask, distance = frontier.popleft()
        if mask == 15:
            return distance
        farmer_bank = mask & 1
        available = [bit for bit in (1, 2, 3) if ((mask >> bit) & 1) == farmer_bank]
        for count in range(min(capacity, len(available)) + 1):
            for cargo in itertools.combinations(available, count):
                nxt = mask ^ 1
                for bit in cargo:
                    nxt ^= 1 << bit
                banks = [{bit for bit in range(4) if ((nxt >> bit) & 1) == side} for side in (0, 1)]
                if any(
                    0 not in occupants and ({1, 2} <= occupants or {2, 3} <= occupants)
                    for occupants in banks
                ):
                    continue
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append((nxt, distance + 1))
    raise AssertionError("Unreachable expected graph")


def test_inventory_exact_68_and_no_dataset_files_created(proposal):
    raw, cohort, reference = proposal
    again, again_reference = screen.build_inputs()
    assert raw == again and reference == again_reference
    assert reference["asset_path"] == screen.ASSET_PATH
    assert reference["sha256"] == screen.sha256(raw)
    assert cohort["n_pairs"] == 34 and cohort["n_cases"] == 68
    assert cohort["n_templates"] == 8 and cohort["n_semantic_lineage_groups"] == 7
    assert reference["no_files_written"] is True
    assert cohort["planned_behavior_only"]["expected_generated_responses_if_all_modes_run"] == 136
    assert Counter(p["pair_role"] for p in cohort["pairs"]) == {
        "candidate_primary": 24,
        "counterfactual": 10,
    }
    primary = [p for p in cohort["pairs"] if p["pair_role"] == "candidate_primary"]
    assert Counter(p["template_id"] for p in primary) == {
        template: 3 for template in screen.TEMPLATES
    }
    assert Counter(p["primary_type"] for p in primary) == {
        "relation": 6,
        "role": 6,
        "premise": 6,
        "familiar": 6,
    }
    all_cases = [p[k] for p in cohort["pairs"] for k in ("trap", "clean")]
    assert len({c["case_id"] for c in all_cases}) == 68
    assert len({c["question"] for c in all_cases}) == 68


def test_build_inputs_is_pure_even_if_output_parent_exists(tmp_path, monkeypatch):
    source = (screen.ROOT / screen.SOURCE_PATH).read_bytes()
    path = tmp_path / screen.SOURCE_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    screen.build_inputs(tmp_path)
    after = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after and not (tmp_path / screen.ASSET_PATH).exists()


def test_all_pairs_same_facts_target_labels_and_no_automatic_feature_gate(proposal):
    _raw, cohort, _reference = proposal
    for pair in cohort["pairs"]:
        trap, clean = pair["trap"], pair["clean"]
        assert trap["facts"] == clean["facts"] == pair["facts"]
        assert trap["correct_answer"] == clean["correct_answer"]
        assert trap["lure_answer"] == clean["lure_answer"]
        assert Fraction(trap["correct_answer"]) != Fraction(trap["lure_answer"])
        for case in (trap, clean):
            assert case["designated_foil_is_behaviorally_validated_lure"] is False
            assert case["behavior_validation_status"] == "not_run"
            assert case["known_development"] is True
            assert case["feature_selection_allowed"] is False
            assert case["automatic_sae_discovery_gate_allowed"] is False
            assert case["external_validation_inherited"] is False
            assert case["independent_final_test"] is False
            assert "Answer:" not in case["question"]
            assert "Give one number only" not in case["question"]
            assert "Therefore" not in case["question"] and "The answer is" not in case["question"]
            assert "=" not in case["question"]
        assert pair["source_lineage"]["source_split"] == "discovery"


def test_race_templates_share_lineage_despite_different_primary_labels(proposal):
    _raw, cohort, _reference = proposal
    race = [p for p in cohort["pairs"] if p["template_id"].startswith("race_")]
    assert {p["primary_type"] for p in race} == {"role", "premise"}
    assert {p["semantic_group"] for p in race} == {"race_rank_event_tracking"}
    assert {p["semantic_lineage_group"] for p in race} == {"race_rank_event_tracking"}
    assert len({p["source_lineage"]["source_semantic_group"] for p in race}) == 2


@pytest.mark.parametrize(
    "value,label",
    [
        (Fraction(1, 2), "0.5"),
        (Fraction(1, 40), "0.025"),
        (Fraction(297, 2), "148.5"),
        (Fraction(375, 2), "187.5"),
        (Fraction(-1, 2), "-0.5"),
        (Fraction(0), "0"),
    ],
)
def test_exact_native_numeric_labels(value, label):
    assert screen.numeric_label(value) == label
    assert Fraction(screen.numeric_label(value)) == value


def test_nonterminating_decimal_cannot_silently_round():
    with pytest.raises(ValueError, match="Nonterminating_decimal"):
        screen.numeric_label(Fraction(1, 3))


@pytest.mark.parametrize(
    "start,percent,ordinary", [(100, 20, "96"), (150, 10, "148.5"), (200, 25, "187.5")]
)
def test_percentage_worlds_and_original_base_counterfactual(start, percent, ordinary):
    main = screen.percentage_reference(start, percent)
    cf = screen.percentage_reference(start, percent, second_base="original")
    assert main["correct"]["numeric_label"] == ordinary
    assert cf["correct"]["numeric_label"] == str(start)
    assert main["correct"] == cf["foil"] and main["foil"] == cf["correct"]
    expected = Fraction(start) - Fraction(start * percent, 100)
    assert Fraction(main["reduced"]["numeric_label"]) == expected


@pytest.mark.parametrize(
    "inputs,answer,foil",
    [
        ((5, 5, 5, 100, 100), "1", "5"),
        ((3, 3, 6, 40, 80), "4", "12"),
        ((4, 8, 4, 30, 120), "2", "8"),
    ],
)
def test_machine_total_not_mistaken_for_per_machine(inputs, answer, foil):
    proof = screen.worker_reference(*inputs)
    assert proof["correct"]["numeric_label"] == answer
    assert proof["foil"]["numeric_label"] == foil
    machines, output, minutes, targets, total = inputs
    assert Fraction(answer) * targets * Fraction(output, minutes) == total
    assert Fraction(foil) == machines * Fraction(answer)


@pytest.mark.parametrize("rank", [2, 4, 7])
def test_race_actor_question_swaps_answers_without_fact_change(rank):
    other = screen.race_reference(rank)
    you = screen.race_reference(rank, target="you")
    assert other["correct"]["numeric_label"] == str(rank + 1)
    assert you["correct"]["numeric_label"] == str(rank)
    assert other["trace"] == you["trace"]
    assert other["correct"] == you["foil"] and other["foil"] == you["correct"]


@pytest.mark.parametrize("rank", [3, 6, 9])
def test_later_events_trace_is_physically_possible_and_answer_not_first_pass(rank):
    proof = screen.chain_reference(rank)
    assert len(proof["trace"]) == 4
    assert proof["trace"][-1][-3:] == ["Tavi", "Sol", "Mira"]
    for before, after, step in zip(
        proof["trace"], proof["trace"][1:], proof["steps"], strict=False
    ):
        before_position = before.index(step["passer"])
        assert before_position == before.index(step["passed"]) + 1
        assert after.index(step["passer"]) == before_position - 1
        assert sorted(before) == sorted(after)
    assert proof["correct"]["numeric_label"] == str(rank + 1)
    assert proof["foil"]["numeric_label"] == str(rank)


def test_listener_numeric_roles_cross_without_unknown_recipient_total():
    first = screen.listener_reference(8, 13, 3)
    second = screen.listener_reference(10, 11, 3)
    assert first["correct"] == second["foil"] and first["foil"] == second["correct"]
    assert first["recipient_total_not_queried"] is True
    assert screen.listener_reference(6, 12, 5)["foil"]["numeric_label"] == "7"


@pytest.mark.parametrize("percent", [25, 50, 75])
def test_cat_initial_state_changes_groundtruth_not_clean_label(percent):
    dead, alive = screen.cat_reference(percent), screen.cat_reference(percent, initially_alive=True)
    assert dead["correct"]["numeric_label"] == "0"
    assert alive["correct"]["numeric_label"] == str(100 - percent)
    assert dead["correct"] == alive["foil"] and dead["foil"] == alive["correct"]


@pytest.mark.parametrize(
    "year,operator,days,answer",
    [
        (2024, "at_most", 28, 0),
        (2023, "exactly", 28, 1),
        (2024, "exactly", 30, 4),
        (1900, "exactly", 28, 1),
        (2000, "at_most", 28, 0),
    ],
)
def test_calendar_groundtruth_uses_gregorian_leap_rules(year, operator, days, answer):
    proof = screen.calendar_reference(year, operator, days)
    assert proof["correct"]["numeric_label"] == str(answer)
    assert proof["month_lengths"] == [calendar.monthrange(year, m)[1] for m in range(1, 13)]


@pytest.mark.parametrize("capacity,answer", [(1, 7), (2, 3), (3, 1)])
def test_river_reference_independent_exhaustive_graph_and_safe_shortest_trace(capacity, answer):
    proof = screen.river_reference(capacity)
    assert independent_river_distance(capacity) == answer == proof["shortest_one_way_crossings"]
    assert proof["state_trace"][0] == [0, 0, 0, 0] and proof["state_trace"][-1] == [1, 1, 1, 1]
    assert len(proof["crossings"]) == answer
    for before, after, move in zip(
        proof["state_trace"], proof["state_trace"][1:], proof["crossings"], strict=False
    ):
        assert after[0] != before[0]
        assert len(move["cargo_entity_indices"]) <= capacity
        assert {i for i in range(1, 4) if before[i] != after[i]} == set(
            move["cargo_entity_indices"]
        )
        assert all(before[i] == before[0] for i in move["cargo_entity_indices"])
        assert not (after[1] == after[2] != after[0])
        assert not (after[2] == after[3] != after[0])


def test_no_historical_heldout_source_can_be_reclassified(tmp_path, monkeypatch):
    source = json.loads((screen.ROOT / screen.SOURCE_PATH).read_bytes())
    selected = screen.SOURCE_PAIRS["race_target"]
    next(p for p in source["pairs"] if p["pair_id"] == selected)["split"] = "heldout"
    raw = screen.encoded(source)
    path = tmp_path / screen.SOURCE_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    monkeypatch.setattr(screen, "SOURCE_SHA256", screen.sha256(raw))
    with pytest.raises(ValueError, match="historical_heldout"):
        screen.build_inputs(tmp_path)


def test_source_sha_drift_rejected_before_constructing_pack(tmp_path):
    path = tmp_path / screen.SOURCE_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="source_SHA_changed"):
        screen.build_inputs(tmp_path)


@pytest.mark.parametrize("value", [False, True, 0, -1, 2.0, "2"])
def test_integer_parameter_types_do_not_treat_bool_as_number(value):
    with pytest.raises(ValueError):
        screen.river_reference(value)
    with pytest.raises(ValueError):
        screen.race_reference(value)


def test_model_recipe_no_sae_selector_or_output_score_claim(proposal):
    _raw, cohort, _reference = proposal
    assert cohort["n_generated_responses"] == 0
    assert cohort["model_input_rendering"] == {
        "system_prompt": screen.MAIN_SYSTEM,
        "append_question_suffix_exactly_once": screen.RUNTIME_SUFFIX,
        "question_field_contains_suffix": False,
        "math_reference_never_model_input": True,
    }
    assert cohort["scientific_mechanism_claim"] is False
    assert cohort["ambiguous_fathers_neighbour_excluded"] is True
    assert "sae" not in cohort and "model_results" not in cohort
    assert cohort["planned_behavior_only"]["modes"] == [False, True]


def test_mutating_returned_reference_cannot_modify_global_recipe():
    _raw, reference = screen.build_inputs()
    mutated = copy.deepcopy(reference)
    mutated["n_pairs"] = 0
    _raw, again = screen.build_inputs()
    assert again["n_pairs"] == 34
