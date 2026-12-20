from __future__ import annotations

import copy

import pytest

from scripts.render_overnight_report import published_crt_primary_section


def run(shard=1, protocol="off64"):
    mode = "non_thinking" if protocol == "off64" else "thinking"
    return {
        "run_name": f"research_20261006_greedy_hagendorff_27b_c0{shard}_{protocol}",
        "job": "crt_text_responses",
        "effective_generation_policy": {"do_sample": False, "num_beams": 1},
        "behavior": [{
            "model_id": "Qwen/Qwen3.5-27B", "mode": mode, "condition": "trap",
            "target_type": ("crt_difference", "crt_rate", "crt_growth")[(shard - 1) // 2],
            "n_cases": 25, "n_responses": 25, "correct": 22, "lure": 0,
            "other_completed": 3, "truncated": 0, "invalid_protocol": 0, "invalid_format": 0,
        }],
    }


def test_primary_shards_sum_coverage_and_separate_modes_not_retries():
    records = [run(n) for n in range(1, 7)] + [run(1, "on4096")]
    records.append({**run(), "run_name": run()["run_name"] + "_8192_retry"})
    result = published_crt_primary_section(records)
    assert "150/150문항 완료" in result and "132/150" in result
    assert "25/150문항 완료" in result and "22/25" in result
    assert "추가 길이 재시도" in result and "새 독립 평가가 아닙니다" in result
    assert "지정 함정답이 0이어도 다른 오답" in result
    assert "154/175" not in result


def test_duplicate_run_id_is_not_counted_twice():
    record = run()
    assert published_crt_primary_section([record, copy.deepcopy(record)]) == ""


@pytest.mark.parametrize("field,value", [
    ("n_cases", 50), ("n_responses", 24), ("correct", 23), ("lure", True),
    ("mode", "thinking"), ("condition", "clean"), ("target_type", "crt_growth"),
    ("model_id", "Qwen/Qwen3.5-9B"),
])
def test_invalid_or_incomparable_denominator_is_excluded(field, value):
    record = run()
    record["behavior"][0][field] = value
    assert published_crt_primary_section([record]) == ""


def test_sampled_or_unrecognized_jobs_never_enter_primary_total():
    sampled = run()
    sampled["effective_generation_policy"]["do_sample"] = True
    assert published_crt_primary_section([sampled]) == ""
    other = run()
    other["run_name"] = "research_20261006_greedy_hagendorff_9b_c01_4096"
    assert published_crt_primary_section([other]) == ""
