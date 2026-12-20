from __future__ import annotations

import copy

import pytest

from scripts.render_overnight_report import published_crt_primary_section


def run9(shard=1, *, off=(19, 3, 3), on=(19, 0, 0, 6)):
    family = ("crt_difference", "crt_rate", "crt_growth")[(shard - 1) // 2]
    rows = []
    for mode, counts, mean in (("non_thinking", (*off, 0), 0.12), ("thinking", on, 18.77)):
        correct, lure, other, truncated = counts
        rows.append({"model_id": "Qwen/Qwen3.5-9B", "mode": mode, "condition": "trap",
                     "target_type": family, "n_cases": 25, "n_responses": 25,
                     "correct": correct, "lure": lure, "other_completed": other,
                     "truncated": truncated, "invalid_protocol": 0, "invalid_format": 0,
                     "mean_seconds_per_response": mean})
    return {
        "run_name": f"research_20261006_greedy_hagendorff_9b_c0{shard}_4096",
        "job": "crt_text_responses",
        "effective_generation_policy": {"do_sample": False, "num_beams": 1,
                                        "decoding": "greedy", "temperature": None,
                                        "sampling_parameters": None},
        "counts": {"baselines": 50, "interventions": 0,
                   "truncated": on[3], "invalid_numeric": on[3]},
        "summary": {"model_ids": ["Qwen/Qwen3.5-9B"], "dataset": "hagendorff_crt",
                    "n_cases": 25},
        "behavior": rows,
    }


def all9():
    return [run9(1), run9(2, off=(13, 4, 8), on=(22, 0, 0, 3)),
            run9(3, off=(23, 2, 0), on=(25, 0, 0, 0)),
            run9(4, off=(22, 3, 0), on=(25, 0, 0, 0)),
            run9(5, off=(25, 0, 0), on=(24, 0, 0, 1)),
            run9(6, off=(24, 1, 0), on=(25, 0, 0, 0))]


def test_real_counts_same_150_dual_modes_correct_budget_and_no_retry_pooling():
    primary = all9()
    retry = copy.deepcopy(primary[0])
    retry["run_name"] = "research_20261006_greedy_hagendorff_9b_c01_8192_retry"
    output = published_crt_primary_section([*primary, retry])
    assert "126/150" in output and "140/150" in output
    assert output.count("150/150문항 완료") == 2
    assert "9B" in output and "답만 · 최대 4096토큰" in output
    assert "실제 출력은 4~7토큰" in output and "상한 64토큰으로 실행한 결과는 아닙니다" in output
    assert "300개의 독립 문제가 아닙니다" in output
    assert "0.12초" in output and "18.77초" in output
    assert "추가 길이 재시도" in output and "8192" not in output
    assert "모델 로딩·회수 시간을 제외" in output


def test_9b_and_27b_conditions_never_merge_or_borrow_denominators():
    model27 = {"run_name": "research_20261006_greedy_hagendorff_27b_c01_off64",
               "job": "crt_text_responses",
               "effective_generation_policy": {"do_sample": False, "num_beams": 1},
               "behavior": [{**copy.deepcopy(run9()["behavior"][0]),
                             "model_id": "Qwen/Qwen3.5-27B", "correct": 24,
                             "lure": 0, "other_completed": 1}]}
    output = published_crt_primary_section([*all9(), model27])
    assert "126/150" in output and "140/150" in output and "24/25" in output
    assert "27B" in output and "答" not in output
    assert "답만 · 최대 64토큰" in output and "답만 · 최대 4096토큰" in output
    assert "150/175" not in output and "164/175" not in output


def test_missing_shard_keeps_honest_coverage_not_150_completion():
    output = published_crt_primary_section(all9()[:-1])
    assert output.count("125/150문항 완료") == 2
    assert "150/150문항 완료" not in output and "4~7토큰" not in output
    assert "102/125" in output and "115/125" in output


def test_duplicate_shard_is_excluded_for_both_modes():
    rows = all9()
    output = published_crt_primary_section([*rows, copy.deepcopy(rows[0])])
    assert output.count("125/150문항 완료") == 2
    assert "107/125" in output and "121/125" in output


@pytest.mark.parametrize("mutate", [
    lambda r: r["behavior"].pop(),
    lambda r: r["behavior"].append(copy.deepcopy(r["behavior"][0])),
    lambda r: r["behavior"][1].update(mode="non_thinking"),
    lambda r: r["behavior"][1].update(model_id="Qwen/Qwen3.5-27B"),
    lambda r: r["behavior"][0].update(target_type="crt_growth"),
    lambda r: r["behavior"][1].update(condition="clean"),
    lambda r: r["behavior"][0].update(n_cases=50),
    lambda r: r["behavior"][0].update(n_responses=24),
    lambda r: r["behavior"][0].update(correct=20),
    lambda r: r["behavior"][0].update(lure=True),
    lambda r: r["behavior"][1].update(invalid_protocol=-1),
    lambda r: r["behavior"][1].update(invalid_format=0.0),
    lambda r: r["behavior"][1].update(truncated="6"),
    lambda r: r["behavior"][1].update(truncated=None),
    lambda r: r["counts"].update(baselines=25),
    lambda r: r["counts"].update(interventions=True),
    lambda r: r["counts"].update(truncated=5),
    lambda r: r["counts"].update(invalid_numeric=False),
    lambda r: r["summary"].update(n_cases=50),
    lambda r: r["summary"].update(dataset="crt_pilot"),
    lambda r: r["summary"].update(model_ids=["Qwen/Qwen3.5-27B"]),
    lambda r: r["effective_generation_policy"].update(do_sample=True),
    lambda r: r["effective_generation_policy"].update(num_beams=True),
    lambda r: r["effective_generation_policy"].update(decoding="sampling"),
    lambda r: r["effective_generation_policy"].update(temperature=0),
    lambda r: r["effective_generation_policy"].update(sampling_parameters={}),
    lambda r: r.update(job="cohort_reasoning_behavior"),
    lambda r: r.update(run_name="research_20261006_greedy_hagendorff_9b_c07_4096"),
])
def test_invalid_9b_dual_shard_excluded_whole_not_partial_mode(mutate):
    record = run9()
    mutate(record)
    assert published_crt_primary_section([record]) == ""


def test_valid_invalid_and_truncation_counts_are_not_reclassified_as_correct():
    record = run9()
    record["behavior"][1].update(correct=17, invalid_protocol=1, invalid_format=1)
    output = published_crt_primary_section([record])
    assert "17/25" in output and "19/25" in output
    assert "종료·형식 오류" in output
    assert "잘린 추론 속에 정답 숫자가 있어도 완결 정답으로 세지 않습니다" in output


@pytest.mark.parametrize("time", [None, True, -1, float("nan"), float("inf")])
def test_missing_or_malformed_timing_does_not_invent_zero_seconds(time):
    record = run9()
    record["behavior"][0]["mean_seconds_per_response"] = time
    assert "미기록" in published_crt_primary_section([record])
