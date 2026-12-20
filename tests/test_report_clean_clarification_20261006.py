import copy

import pytest

from scripts.render_overnight_report import clean_clarification_section


def fixture():
    groups = [{"phase": p, "enable_thinking": m, "planned": 16, "actual": 16,
               "labels": {label: 16}}
              for p, m, label in (("trap_OFF_sanity", False, "hypothesized_foil"),
                                  ("new_clean_OFF", False, "correct"),
                                  ("new_clean_ON", True, "correct"))]
    cached = [{"original_condition": c, "enable_thinking": m, "n_cached_rows": 16,
               "counts_as_new_generation": False,
               "labels": {"hypothesized_foil" if c == "trap" and not m else "correct": 16}}
              for c in ("trap", "clean") for m in (False, True)]
    pairs = [{"pair_id": f"pair_{i}", "primary_type": "familiar",
              "labels": ["hypothesized_foil", "correct", "correct", "correct"],
              "original_clean_labels": ["correct", "correct"],
              "strict_development_pair": True, "loose_OTHER_development_pair": False,
              "automatic_feature_discovery_allowed": False} for i in range(16)]
    s = {"n_cases": 32, "n_new_clean_questions": 16, "n_templates": 8,
         "n_semantic_lineage_groups": 7, "n_baselines": 48, "total_generated_responses": 48,
         "planned_generations": 48, "cached_source_rows": 64, "n_interventions": 0,
         "all_conditions_complete": True, "source_identity_sanity_passed": True,
         "old_trap_ON_regenerated": False, "feature_selection_allowed": False,
         "causal_interpretation_allowed": False, "independent_final_test": False,
         "groups": groups, "cached_source_groups": cached, "paired_behavior": pairs,
         "qualified_development_pairs": 16, "loose_OTHER_development_pairs": 0}
    return {"job": "greedy_clean_clarification",
            "status": "verified_complete_posthoc_development_clean_clarification",
            "evaluation_role": "posthoc_development_clean_clarification_screen",
            "source_identity_sanity_passed": True, "independent_final_test": False,
            "archive_sha256": "a" * 64, "summary": s, "behavior_summary": s}


def test_complete_clarification_counts_cache_separately_and_preserves_input():
    run = fixture()
    before = copy.deepcopy(run)
    text = clean_clarification_section(run)
    assert "실제 새 생성 48회" in text
    assert "기존 64개 답안은 캐시" in text
    assert "함정답 조건을 충족한 개발 쌍 16/16개" in text
    assert "전체 결과와 원 입력 재현 확인 전" not in text
    assert run == before


@pytest.mark.parametrize("mutation", ["partial", "identity", "boolean_count", "duplicate",
                                     "positive_count", "renamed_OTHER", "group_count",
                                     "cached_mode", "causal_claim"])
def test_inconsistent_or_partial_evidence_blocks_effect_table(mutation):
    run = fixture()
    s = run["summary"]
    if mutation == "partial":
        s["all_conditions_complete"] = False
    elif mutation == "identity":
        run["source_identity_sanity_passed"] = False
    elif mutation == "boolean_count":
        s["qualified_development_pairs"] = True
    elif mutation == "duplicate":
        s["paired_behavior"][1]["pair_id"] = s["paired_behavior"][0]["pair_id"]
    elif mutation == "positive_count":
        s["qualified_development_pairs"] = 15
    elif mutation == "renamed_OTHER":
        s["paired_behavior"][0]["labels"][0] = "other"
    elif mutation == "group_count":
        s["groups"][1]["labels"] = {"correct": 15, "other": 1}
    elif mutation == "cached_mode":
        s["cached_source_groups"][0]["enable_thinking"] = 0
    else:
        s["causal_interpretation_allowed"] = True
    text = clean_clarification_section(run)
    assert "전체 결과와 원 입력 재현 확인 전" in text
    assert "실제 새 생성 48회" not in text


def test_unrelated_job_has_no_clarification_section():
    assert clean_clarification_section({"job": "sae_cached_type_causal"}) == ""


def test_case_identifier_is_escaped():
    run = fixture()
    run["summary"]["paired_behavior"][0]["pair_id"] = "<script>"
    text = clean_clarification_section(run)
    assert "&lt;script&gt;" in text
    assert "<script>" not in text
