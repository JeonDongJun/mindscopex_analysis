import copy

import pytest

from scripts.render_overnight_report import counterfactual_behavior_section


def record():
    groups = []
    pairs = []
    types = ("relation", "role", "premise", "familiar")
    for scope, per_type in (("discovery", [4] * 4),
                            ("internal_heldout_development", [2] * 4),
                            ("safety_only", [3, 3, 3, 1])):
        for kind, pair_n in zip(types, per_type, strict=True):
            for mode in (False, True):
                groups.append({"primary_type": kind, "split": scope,
                               "enable_thinking": mode, "n_responses": pair_n * 2,
                               "labels": {"correct": pair_n * 2}})
            for i in range(pair_n):
                pairs.append({"pair_id": f"{scope}-{kind}-{i}", "primary_type": kind,
                              "split": scope, "labels": ["correct"] * 4,
                              "qualified_development_pair": False,
                              "loose_OTHER_development_pair": False})
    return {"job": "greedy_counterfactual_behavior",
            "status": "verified_complete_development_behavior_screen",
            "archive_sha256": "a" * 64,
            "model_proof": {"weights_revision_established": True},
            "behavior_summary": {"all_conditions_complete": True,
                                 "total_generated_responses": 136,
                                 "groups": groups, "paired_behavior": pairs}}


def test_complete_matrix_keeps_scopes_and_independence_limits():
    text = counterfactual_behavior_section(record())
    assert "34쌍, 68문항" in text
    assert "136조건의 파일" not in text
    assert "특징 선택에 사용하지 않음" in text
    assert "7개 문제 계열" in text
    assert "함정 문항만의 정답률은 아닙니다" in text
    assert "아직 함정 특징이나 개입 효과를 찾은 결과는 아닙니다" in text


@pytest.mark.parametrize("mutation", ["partial", "typed", "missing_group", "duplicate",
                                     "wrong_counts", "proof", "archive", "pair", "claim"])
def test_incomplete_or_inconsistent_data_blocks_candidate_display(mutation):
    run = record()
    summary = run["behavior_summary"]
    if mutation == "partial":
        summary["all_conditions_complete"] = False
    elif mutation == "typed":
        summary["groups"][0]["enable_thinking"] = 0
    elif mutation == "missing_group":
        summary["groups"].pop()
    elif mutation == "duplicate":
        summary["groups"][-1] = copy.deepcopy(summary["groups"][0])
    elif mutation == "wrong_counts":
        summary["groups"][0]["labels"]["correct"] = True
    elif mutation == "proof":
        run["model_proof"]["weights_revision_established"] = 1
    elif mutation == "archive":
        run["archive_sha256"] = "not-full"
    elif mutation == "pair":
        summary["paired_behavior"].pop()
    else:
        summary["paired_behavior"][0]["qualified_development_pair"] = True
    assert "전체 136조건의 파일" in counterfactual_behavior_section(run)


def test_OTHER_and_hypothesized_foil_candidates_are_not_merged():
    run = record()
    pairs = run["behavior_summary"]["paired_behavior"]
    pairs[0].update(labels=["hypothesized_foil", "correct", "correct", "correct"],
                    qualified_development_pair=True)
    pairs[1].update(labels=["other", "correct", "correct", "correct"],
                    loose_OTHER_development_pair=True)
    pairs[-1]["labels"] = ["hypothesized_foil", "correct", "correct", "correct"]
    text = counterfactual_behavior_section(run)
    assert "발견용 지정 오답 쌍" in text and "발견용 다른 오답 쌍" in text
    assert text.count("1/4") == 2
    assert "전체 136조건의 파일" not in text


def test_other_jobs_do_not_get_this_section():
    run = record()
    run["job"] = "sae_type_intervention"
    assert counterfactual_behavior_section(run) == ""
