"""Separate formal-coin diagnostic view; no pooling with prior wording or 96 cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import build_targeted_coin_formal_constraints_20261007 as creator  # noqa: E402
from scripts import report_targeted_coin_controls_20261007 as frozen  # noqa: E402
from scripts.render_targeted_causal_presentation_20261007 import esc  # noqa: E402

ASSET_SHA = "33fd8dfd3dac76261edb203975fe386c7d097a53851dd088f2db2b16f279ac0b"
BUILDER_SHA = "86edbb8ad7e983b4f5ee7194aa7ba633f8633e9e0633ac5fd57066970e2dac92"
FROZEN_REPORT_SHA = "304fc9666003da355367919055c4dd7ddb23d190dd999df404c8c70ab4ae66a8"
PREFIX = "targeted_20261007_coinformalv1_"
DEFAULT = ROOT / "results/analysis/presentation/2026-10-07/coin_formal_diagnostic"
LIMIT = (
    "이미 본 동전 계열의 30·55센트 두 조건을 제약식으로 표현한 별도 진단입니다. "
    "동전·5센트 금지·정확 결제·정답은 같지만, 변수와 산식을 쓰면서 입력 표현이 바뀌었습니다. "
    "문장 순서만 바꾼 대조가 아닙니다. 정답을 맞추면 표현에 민감했다는 근거이고, "
    "특정 전제 누락 피처를 찾았다는 증거는 아닙니다. 틀려도 스티어링 불가능을 뜻하지 않습니다. "
    "기존 함정·대조·명확화 문항 결과와 96문항 성능은 그대로 남겨두며 합산하지 않습니다. "
    "새 대조 권한·SAE 피처 적합·정답을 보고 문구 다시 고르기는 진행하지 않습니다."
)


def binding():
    """Reuse narrow fresh-native FULL readers in private globals; original unchanged."""
    if hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest() != FROZEN_REPORT_SHA:
        raise ValueError("Frozen_native_coin_reader_source_changed")
    namespace = {
        **vars(frozen),
        "creator": creator,
        "ASSET_SHA": ASSET_SHA,
        "BUILDER_SHA": BUILDER_SHA,
        "PREFIX": PREFIX,
        "LIMIT": LIMIT,
    }
    for key in ("verify_asset", "read_run", "collect"):
        function = getattr(frozen, key)
        clone = FunctionType(
            function.__code__,
            namespace,
            function.__name__,
            function.__defaults__,
            function.__closure__,
        )
        clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
        namespace[key] = clone
    return namespace


_BOUND = binding()
read_run = _BOUND["read_run"]


def collect(plan, state, *, root=ROOT, reader=read_run):
    result = _BOUND["collect"](plan, state, root=root, reader=reader)
    result.pop("new_clean_OFF_correctness_established", None)
    result.update(
        diagnostic="one_fixed_formal_coin_representation_two_amounts",
        original_and_prior_clarification_counts_combined=False,
        wording_reselected_after_results=False,
        new_repaired_clean_authority=False,
        source_family_count=1,
        planned_actual_generations=16,
        inherited_clean_condition_is_representation_not_order_control=True,
    )
    return result


def outputs(result):
    import csv
    import io

    columns = (
        "model_id",
        "case_id",
        "correct_answer",
        "enable_thinking",
        "actual_final_answer",
        "answer_label",
        "valid_complete_answer",
        "parsed_but_incomplete_answer_not_scored",
        "actual_generated_tokens",
        "generation_seconds",
        "archive_sha256",
        "actual_raw_text",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(result["rows"])
    table = "".join(
        "<tr><td>"
        + esc(model["model_id"])
        + "</td><td>"
        + f"{model['OFF_completed_correct']}/{model['OFF_cases']}"
        + "</td><td>"
        + f"{model['ON_completed_correct']}/{model['ON_cases']}"
        + "</td><td>"
        + str(model["ON_truncated"])
        + "</td></tr>"
        for model in result["models"]
    )
    prompts = list(dict.fromkeys(row["prompt_verbatim"] for row in result["rows"]))
    examples = "".join('<div class="bubble">영어 원문<br>' + esc(q) + "</div>" for q in prompts)
    statuses = "".join(
        "<li>"
        + esc(status["job_id"])
        + " · "
        + ("FULL 검증 완료" if status["available"] else "미확보 · " + esc(status["status"]))
        + "</li>"
        for status in result["source_statuses"]
    )
    html = (
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>동전 제약식 진단</title>'
        "<style>body{font:16px/1.6 system-ui;max-width:1000px;margin:32px auto;padding:0 20px;"
        "color:#26364a}.bubble{background:#f1f5fa;padding:20px;border-radius:16px;margin:18px 0}"
        "table{border-collapse:collapse;width:100%}th,td{padding:12px;border-bottom:1px solid #ddd;"
        "text-align:left}</style><h1>같은 동전 문제 · 제약식으로 표현</h1><p>"
        + f"실제 FULL 검증 {len(result['rows'])}/16개 예정 출력. "
        + "미확보 결과는 0점으로 세지 않습니다."
        + "</p><table><tr><th>모델</th><th>추론 없음 · 완료 정답</th>"
        + "<th>추론 있음 · 완료 정답</th><th>4096토큰 중단</th></tr>"
        + table
        + "</table>"
        + examples
        + "<p>"
        + esc(LIMIT)
        + "</p><h2>회수 상태</h2><ul>"
        + statuses
        + "</ul>"
        + '<p><a href="cases.csv">실제 답·토큰·시간 CSV</a> · '
        + '<a href="metrics.json">원문·FULL 근거</a> · <a href="README.md">요약</a> · '
        + '<a href="../coin_controls/report.html">기존 명확화 문항 결과 · 별도</a></p></html>'
    )
    readme = (
        "# 동전 제약식 · 형식 대조 진단\n\n"
        + LIMIT
        + "\n\n"
        + "- 네 모델에 같은 두 문제, 각 문제 추론 OFF64/ON4096으로 한 번씩.\n"
        + "- 30센트 정답 3개, 55센트 정답 4개. 입력에는 정답·조합·풀이 없음.\n"
        + f"- 현재 과학적 FULL 검증 출력 {len(result['rows'])}/16개.\n"
        + "- 중단된 추론의 임시 숫자는 최종 정답 아님. 원 성능·다른 문구와 합산 없음.\n"
    )
    files = {
        "metrics.json": frozen.common.encoded(result),
        "cases.csv": stream.getvalue().encode(),
        "README.md": readme.encode(),
        "report.html": html.encode(),
    }
    manifest = {
        "exporter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_reader_source_sha256": FROZEN_REPORT_SHA,
        "asset_sha256": ASSET_SHA,
        "builder_source_sha256": BUILDER_SHA,
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
        "actual_verified_rows": len(result["rows"]),
        "model_generation_calls": 0,
        "queue_writes": 0,
    }
    return {**files, "report_manifest.json": frozen.common.encoded(manifest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = collect(json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes()))
    if args.save:
        DEFAULT.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(result).items():
            (DEFAULT / name).write_bytes(raw)
    print(
        json.dumps(
            {
                "actual_rows": len(result["rows"]),
                "models": result["models"],
                "saved": args.save,
                "output": str(DEFAULT),
                "GPU_calls": 0,
                "queue_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
