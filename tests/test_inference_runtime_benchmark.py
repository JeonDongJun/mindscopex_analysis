"""CPU-only checks for runtime benchmark reporting."""

from experiments.jobs.inference_runtime_benchmark import _summary


def test_summary_separates_warmup_from_per_case_and_reasoning() -> None:
    rows = [
        {"phase": "warmup", "call_wall_seconds": 3.0},
        {"phase": "non_thinking", "generation_seconds": 0.2, "call_wall_seconds": 0.3},
        {"phase": "non_thinking", "generation_seconds": 0.4, "call_wall_seconds": 0.5},
        {
            "phase": "thinking_cap",
            "max_new_tokens": 128,
            "output_tokens": 128,
            "generation_seconds": 4.0,
            "call_wall_seconds": 4.1,
            "hit_max_tokens": True,
            "evaluation_label": "hallucination",
        },
    ]

    summary = _summary(rows, load_seconds=10.0, wall_seconds=18.0)

    assert summary["model_load_seconds"] == 10.0
    assert summary["warmup_seconds"] == 3.0
    assert summary["non_thinking_cases"] == 2
    assert summary["non_thinking_median_generation_seconds"] == 0.3
    assert summary["non_thinking_median_call_seconds"] == 0.4
    assert summary["non_thinking_total_call_seconds"] == 0.8
    assert summary["reasoning_cap_rows"][0]["output_tokens"] == 128
