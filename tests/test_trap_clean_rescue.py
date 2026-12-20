"""Static invariants for the post-revalidation development controls."""

from __future__ import annotations

from collections import defaultdict

from mindscopex_analysis import load_lure_dataset


def test_rescue_ab_preserves_source_prompts_and_answers() -> None:
    source = {}
    for dataset_id in (
        "frontier_qwen_matched_candidates_v1",
        "frontier_qwen_matched_candidates_round2_v1",
        "canonical_clean_twins_confirmation_v1",
    ):
        source.update({case.case_id: case for case in load_lure_dataset(dataset_id)})

    cases = load_lure_dataset("trap_clean_rescue_ab_dev_v1")
    assert len(cases) == 39
    grouped = defaultdict(dict)
    for case in cases:
        grouped[case.pair_id][case.condition] = case
    assert len(grouped) == 13
    for pair in grouped.values():
        assert set(pair) == {"trap", "old_clean", "clean"}
        trap = pair["trap"]
        old = pair["old_clean"]
        revised = pair["clean"]
        parent_pair_id = trap.pair_id.removesuffix("_rescue_v1_ab")
        expected_old = source.get(f"{parent_pair_id}__clean") or source.get(
            f"{parent_pair_id}__clean_twin"
        )
        assert expected_old is not None
        assert trap.prompt == source[f"{parent_pair_id}__trap"].prompt
        assert old.prompt == expected_old.prompt
        assert revised.prompt != old.prompt
        assert {case.correct_answer for case in pair.values()} == {trap.correct_answer}
        assert {case.lure_answer for case in pair.values()} == {trap.lure_answer}


def test_hagendorff_twins_keep_the_published_trap_answer() -> None:
    published = {case.case_id: case for case in load_lure_dataset("hagendorff_crt")}
    twins = load_lure_dataset("hagendorff_same_answer_clean_dev_v1")
    grouped = defaultdict(dict)
    for case in twins:
        grouped[case.pair_id][case.condition] = case
    assert len(grouped) == 11
    for pair_id, pair in grouped.items():
        assert set(pair) == {"trap", "clean"}
        source_id = pair_id.removeprefix("hagclean_")
        source = published[source_id]
        assert pair["trap"].prompt == source.prompt
        assert pair["clean"].prompt != source.control_prompt
        assert pair["clean"].correct_answer == source.correct_answer
        assert pair["clean"].lure_answer == source.lure_answer


def test_structural_expansion_pairs_have_matching_answers() -> None:
    cases = load_lure_dataset("trap_clean_structural_expansion_dev_v1")
    grouped = defaultdict(dict)
    for case in cases:
        grouped[case.pair_id][case.condition] = case
    assert len(grouped) == 9
    assert len({case.family for case in cases}) == 6
    for pair in grouped.values():
        assert set(pair) == {"trap", "clean"}
        assert pair["trap"].prompt != pair["clean"].prompt
        assert pair["trap"].correct_answer == pair["clean"].correct_answer
        assert pair["trap"].lure_answer == pair["clean"].lure_answer
