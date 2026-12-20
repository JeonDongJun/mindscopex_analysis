import copy
from collections import Counter, defaultdict

import pytest

from scripts import build_layer_data_expansion_20261007 as builder


@pytest.fixture(scope="module")
def asset():
    return builder.build_asset()


def test_pure_build_is_exact_100_input_shared_dataset(asset):
    builder.validate_asset(asset)
    assert len(asset["cases"]) == 100
    assert len(set(c["case_id"] for c in asset["cases"])) == 100
    assert len(asset["existing_probe_cases"]) == 16
    assert len(asset["fresh_synthetic_case_ids"]) == 72
    assert len(asset["numeric_control_case_ids"]) == 12
    assert asset["same_data_models"] == ["2B", "9B", "27B", "35B-A3B"]
    assert asset["frontier_generated_or_reviewed"] is False


def test_fresh_triplets_discovery_and_same_family_holdout_are_separate(asset):
    fresh_ids = set(asset["fresh_synthetic_case_ids"])
    fresh = [c for c in asset["cases"] if c["case_id"] in fresh_ids]
    assert Counter(c["split"] for c in fresh) == {"DISC": 36, "HELD_SAME_FAMILY": 36}
    groups = defaultdict(list)
    for c in fresh:
        groups[c["pair_id"]].append(c)
        assert c["feature_selection_allowed"] is (c["variant_index"] <= 2)
    assert len(groups) == 24
    assert len({c["semantic_group"] for c in fresh}) == 6
    assert all(
        {c["condition"] for c in group} == set(builder.CONDITIONS) for group in groups.values()
    )
    assert all(c["independent_family_generalization"] is False for c in fresh)


def test_clean_only_reorders_facts_no_solution_hints_and_cf_changes_one_premise(asset):
    groups = defaultdict(dict)
    for c in asset["cases"]:
        if c["case_id"] in asset["fresh_synthetic_case_ids"]:
            groups[c["pair_id"]][c["condition"]] = c
    for group in groups.values():
        trap, clean, cf = (group[c] for c in builder.CONDITIONS)
        assert trap["factual_sentences"] == clean["factual_sentences"]
        assert trap["question_target"] == clean["question_target"] == cf["question_target"]
        assert trap["correct_answer"] == clean["correct_answer"]
        assert trap["question"] != clean["question"]
        changes = [
            i
            for i, (a, b) in enumerate(
                zip(trap["factual_sentences"], cf["factual_sentences"], strict=True)
            )
            if a != b
        ]
        assert changes == cf["counterfactual_changed_sentence_indices"]
        assert len(changes) == 1
        assert cf["correct_answer"] == trap["lure_answer"]
        assert cf["correct_answer"] != trap["correct_answer"]
        assert cf["lure_answer"] == trap["correct_answer"]
        for c in group.values():
            assert "Give one number only" not in c["question"]
            assert "Answer:" not in c["question"]
            assert "the answer is" not in c["question"].lower()
            assert c["oracle"]["references_agree"] is True


@pytest.mark.parametrize("family", tuple(builder.PARAMETERS))
def test_all_family_parameters_have_two_agreeing_exact_references(family):
    golds = []
    for p in builder.PARAMETERS[family]:
        trap = builder.exact_reference(family, p)
        cf = builder.exact_reference(family, p, cf=True)
        assert trap["answer"] == trap["independent_answer"]
        assert cf["answer"] == cf["independent_answer"]
        assert trap["method"] != trap["independent_reference"]
        assert trap["answer"] != cf["answer"]
        golds.append(trap["answer"])
    if family != "deadcat":
        assert len(set(golds)) >= 3


def test_independent_reference_known_numbers():
    assert builder.exact_reference("precedence", (2, 5, 3))["answer"] == "10"
    assert builder.exact_reference("precedence", (2, 5, 3), cf=True)["answer"] == "5"
    assert builder.exact_reference("route", (2, 3, 6, 8))["answer"] == "9"
    assert builder.exact_reference("route", (2, 3, 6, 8), cf=True)["answer"] == "2"
    assert builder.exact_reference("weighted_mean", (2, 6, 90, 50))["answer"] == "60"
    assert builder.exact_reference("weighted_mean", (2, 6, 90, 50), cf=True)["answer"] == "70"
    assert builder.exact_reference("debt_target", (50, 20, 15))["answer"] == "15"
    assert builder.exact_reference("debt_target", (50, 20, 15), cf=True)["answer"] == "45"
    assert builder.exact_reference("deadcat", (25,), cf=True)["answer"] == "75"


def test_probe_questions_only_terminal_instruction_removed_with_complete_source_record(asset):
    probes = [c for c in asset["cases"] if c["case_id"] in asset["existing_probe_cases"]]
    assert len({c["pair_id"] for c in probes}) == 8
    for c in probes:
        assert c["question"] + c["removed_terminal_instruction"] == c["source_original_question"]
        assert c["source_original_prompt"].startswith(c["question"])
        assert c["source_asset_sha256"] == builder.SOURCE_PINS[c["source_asset_path"]]
        assert c["prior_source_input_reproduction_guaranteed"] is False
        assert c["new_common_runtime_regime_revalidation_required"] is True
        assert c["source_CF_included_in_this_existing_probe_pair"] is False
        assert c["split"] == "exploratory_probe"
        assert c["source_baseline_regime"]["OFF_answer"] != ""
        assert "posthoc" in c["selection_basis"]
    assert {c["condition"] for c in probes} == {"trap", "clean"}


def test_known_truncation_is_not_labeled_reasoning_correct(asset):
    probes = {
        c["case_id"]: c for c in asset["cases"] if c["case_id"] in asset["existing_probe_cases"]
    }
    precedence = probes["opus1007_premise_precedence_chain_vs_parallel_crews__trap"][
        "source_baseline_regime"
    ]
    assert precedence["ON_label"] == "truncated"
    assert precedence["ON8192_followup"]["label"] == "truncated"
    race = probes["canonical_traps_v1::race_third__backgrounded"]["source_baseline_regime"]
    assert race["ON_label"] == "truncated"
    assert race["ON8192_followup"]["label"] == "correct"
    route = probes["key_bound_shortest_route__p01__trap"]["source_baseline_regime"]
    assert route["ON8192_followup"]["answer"] == "10"


def test_metadata_collision_prevented_and_type_imbalance_disclosed(asset):
    assert all(c["family"] == c["primary_type"] for c in asset["cases"])
    assert asset["existing_probe_pair_primary_type_counts"] == {
        "premise": 6,
        "role": 1,
        "familiar": 1,
        "relation": 0,
    }
    assert asset["fresh_family_primary_type_counts"] == {
        "premise": 4,
        "role": 1,
        "relation": 1,
        "familiar": 0,
    }
    assert "not unseen-family generalization" in asset["interpretation_limit"]


def test_twelve_controls_include_5_and_10_with_no_feature_fitting_authority(asset):
    controls = [c for c in asset["cases"] if c["case_id"] in asset["numeric_control_case_ids"]]
    assert len(controls) == 12
    counts = Counter(c["correct_answer"] for c in controls)
    assert counts["5"] == 2 and counts["10"] == 2
    assert [c["correct_answer"] for c in controls[:2]] == ["5", "10"]
    assert all(
        c["condition"] == "numeric_control" and not c["feature_selection_allowed"] for c in controls
    )


def test_coarse_grid_prespecified_34_inputs_not_selected_by_new_outputs(asset):
    chosen = [c for c in asset["cases"] if c["coarse_grid_member"]]
    assert len(chosen) == asset["counts"]["coarse_grid_inputs"] == 34
    assert sum(c["split"] == "exploratory_probe" for c in chosen) == 16
    assert sum(c["split"] == "DISC" for c in chosen) == 18
    assert all(c["variant_index"] == 1 for c in chosen if c["split"] == "DISC")
    assert all(
        not c["coarse_grid_member"]
        for c in asset["cases"]
        if c["split"] in ("HELD_SAME_FAMILY", "numeric_control")
    )


def test_fresh_literal_questions_do_not_duplicate_existing_source_questions(asset):
    old_literals = {
        builder.canonical_question(c["question"])[0]
        for path in builder.SOURCE_PINS
        for c in builder._source_case_map(builder._read_source(path, builder.ROOT)).values()
    }
    assert asset["fresh_literal_inputs_reuse_source_questions"] is False
    fresh_ids = set(asset["fresh_synthetic_case_ids"])
    assert not any(
        c["question"] in old_literals for c in asset["cases"] if c["case_id"] in fresh_ids
    )


@pytest.mark.parametrize(
    "mutation",
    (
        "gold",
        "foil",
        "question",
        "split",
        "source_hash",
        "family",
        "cf_axis",
        "omit_case",
        "duplicate_case",
    ),
)
def test_mutated_protocol_metadata_text_and_labels_fail_closed(asset, mutation):
    changed = copy.deepcopy(asset)
    target = next(
        c for c in changed["cases"] if c["case_id"] in changed["fresh_synthetic_case_ids"]
    )
    if mutation == "gold":
        target["correct_answer"] = "999"
    elif mutation == "foil":
        target["lure_answer"] = "999"
    elif mutation == "question":
        target["question"] += " The answer is 10."
    elif mutation == "split":
        target["split"] = "independent_external_test"
    elif mutation == "source_hash":
        changed["source_asset_pins"][builder.COMMON] = "0" * 64
    elif mutation == "family":
        target["family"] = "precedence_chain_vs_parallel_crews"
    elif mutation == "cf_axis":
        target["counterfactual_axis"] = "changed_solution"
    elif mutation == "omit_case":
        changed["cases"].pop()
    else:
        changed["cases"][-1] = copy.deepcopy(changed["cases"][0])
    with pytest.raises(ValueError):
        builder.validate_asset(changed)


@pytest.mark.parametrize(
    "family,params",
    (
        ("route", (0, 3, 6, 8)),
        ("debt_target", (50, 20, 40)),
        ("warranty", (5, 6, 2)),
        ("deadcat", (101,)),
        ("weighted_mean", (2, 3, 90, 51)),
    ),
)
def test_invalid_or_nonintegral_parameters_fail_closed(family, params):
    with pytest.raises(ValueError):
        builder.exact_reference(family, params)


def test_immutable_output_refuses_different_existing_file(tmp_path, monkeypatch, asset):
    monkeypatch.setattr(builder, "build_asset", lambda **kwargs: copy.deepcopy(asset))
    monkeypatch.setattr(builder, "validate_asset", lambda *args, **kwargs: None)
    target = tmp_path / builder.ASSET_PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(b"user-existing-artifact")
    with pytest.raises(ValueError, match="immutable"):
        builder.materialize(root=tmp_path)
    assert target.read_bytes() == b"user-existing-artifact"
