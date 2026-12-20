import json
from pathlib import Path

from scripts.build_j_lens_web_report import (
    build_html,
    discover_followups,
    discover_runs,
)


def _write_run(root: Path, stamp: str, model: str, lure: int) -> None:
    label = model.rsplit("-", 1)[-1].lower()
    artifacts = root / f"{stamp}_hagendorff_j_lens_pilot_{label}" / "artifacts"
    artifacts.mkdir(parents=True)
    summary = {
        "model_id": model,
        "n_fit_cases": 15,
        "n_eval_cases": 1,
        "n_hostile_lure_preferred": lure,
        "n_behavior_valid_pairs": 0,
    }
    manifest = {
        "source_layers": [5],
        "target_layer": 6,
        "positions": [-1],
        "elapsed_seconds": 60,
    }
    rows = [
        {
            "case_id": "case-1",
            "family": "crt_rate",
            "condition": "hostile",
            "layer": 5,
            "position": -1,
            "j_margin": 1.0,
            "logit_lens_margin": -1.0,
            "final_choice_margin": 1.0,
            "hostile_choice_margin": 1.0 if lure else -1.0,
        }
    ]
    for name, value in (
        ("summary.json", summary),
        ("manifest.json", manifest),
        ("j_lens_readouts.json", rows),
    ):
        (artifacts / name).write_text(json.dumps(value), encoding="utf-8")


def test_discover_runs_keeps_latest_per_model(tmp_path: Path) -> None:
    _write_run(tmp_path, "20260101-000000", "Qwen/Qwen3.5-2B", 0)
    _write_run(tmp_path, "20260102-000000", "Qwen/Qwen3.5-2B", 1)
    _write_run(tmp_path, "20260101-000000", "Qwen/Qwen3.5-9B", 0)

    runs = discover_runs(tmp_path)

    assert [run["label"] for run in runs] == ["2B", "9B"]
    assert runs[0]["lure"] == 1


def test_build_html_embeds_all_result_data(tmp_path: Path) -> None:
    _write_run(tmp_path, "20260101-000000", "Qwen/Qwen3.5-2B", 1)

    html = build_html(discover_runs(tmp_path))

    assert "Hagendorff CRT" in html
    assert '"label":"2B"' in html
    assert "레이어 × 토큰 위치" in html


def test_discover_followups_is_empty_without_completed_runs(tmp_path: Path) -> None:
    assert discover_followups(tmp_path) == []


def test_build_html_embeds_followup_explanation(tmp_path: Path) -> None:
    _write_run(tmp_path, "20260101-000000", "Qwen/Qwen3.5-2B", 1)
    followups = [
        {
            "title": "인과 실험",
            "meaning": "상태를 바꿉니다.",
            "result": "전환 0개",
            "verdict": "효과 없음",
            "tone": "fail",
        }
    ]

    html = build_html(discover_runs(tmp_path), followups)

    assert 'const followups=[{"title":"인과 실험"' in html
    assert "후속 실험: 실제로 답을 바꿀 수 있었나" in html
