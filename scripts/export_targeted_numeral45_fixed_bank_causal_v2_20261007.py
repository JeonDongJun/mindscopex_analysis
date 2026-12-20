"""Presentation-order V2 only: retain original fresh native FULL numerical auditor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import export_targeted_numeral45_fixed_bank_causal_20261007 as original  # noqa: E402

ROOT = original.ROOT
ORIGINAL_SHA = "cf9603bf0fc2e9a7efe311c280ed5d963edb7f190e460a65469ca525a1e3bcf9"
SCRIPT_PATH = "scripts/export_targeted_numeral45_fixed_bank_causal_v2_20261007.py"
NOTE = (
    "원 V1은 실제 응답 기록 순서를 계획 조건 순서로 가정해 표시 단계에서 종료됐습니다. "
    "과학 감사·FULL 검증은 통과한 뒤 발생한 표시 오류이며 실험 실패가 아닙니다. "
    "원 응답 48행·조건 기록·FULL·원 감사와 exporter는 그대로 보존합니다. V2는 중복·누락·"
    "외래 키가 없음을 확인한 후 표시용 view만 계획 순서로 만듭니다. 원 baseline8개가 "
    "먼저 기록된 실제 순서는 metrics에 따로 남겼습니다. 수치 감사 함수와 기준은 그대로입니다."
)


def presentation_data(proof, asset, rows, attempts):
    if original.sha(Path(original.__file__).read_bytes()) != ORIGINAL_SHA:
        raise ValueError("Frozen_original_normal_presentation_reader_changed")
    keys = [(row.get("case_id"), row.get("arm")) for row in rows]
    expected = [
        (a.get("case_id"), a.get("arm")) for a in attempts if a.get("status") != "unavailable"
    ]
    if (
        len(set(keys)) != len(keys)
        or len(set(expected)) != len(expected)
        or set(keys) != set(expected)
    ):
        raise ValueError("Exact_unique_available_key_bijection_before_order_view_required")
    lookup = dict(zip(keys, rows, strict=True))
    # Never mutate the actual saved ledger or make aliases; this is a separate read-only view.
    canonical_view = [lookup[key] for key in expected]
    result = original.presentation_data(proof, asset, canonical_view, attempts)
    result.update(
        presentation_only_row_order_view=True,
        original_response_ledger_key_order=[dict(case_id=cid, arm=arm) for cid, arm in keys],
        display_row_order=[dict(case_id=cid, arm=arm) for cid, arm in expected],
        original_response_ledger_reordered_or_modified=False,
        original_native_scientific_protocol_changed=False,
        original_presentation_reader_sha256=ORIGINAL_SHA,
        original_V1_export_failure_not_scientific_failure=True,
        original_V1_display_exception="Unique_exact_available_verified_rows_required",
        presentation_order_note=NOTE,
    )
    return result


def namespace():
    ns = {**vars(original), "ROOT": ROOT, "__file__": __file__}
    for key, function in vars(original).items():
        if isinstance(function, FunctionType) and function.__module__ == original.__name__:
            clone = FunctionType(
                function.__code__,
                ns,
                function.__name__,
                function.__defaults__,
                function.__closure__,
            )
            clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
            ns[key] = clone
    ns["presentation_data"] = presentation_data
    return ns


_BOUND = namespace()
_ORIGINAL_OUTPUTS = _BOUND["outputs"]
read_actual = _BOUND["read_actual"]
for _name in (
    "OUTPUT",
    "JOB",
    "PREFIX",
    "STATUS",
    "PINS",
    "ARMS",
    "LIMIT",
    "encoded",
    "sha",
    "typed",
    "dataset",
    "file_sha",
):
    if _name in vars(original):
        globals()[_name] = vars(original)[_name]


def outputs(result):
    files = _ORIGINAL_OUTPUTS(result)
    files["README.md"] += ("\n\n" + NOTE + "\n").encode("utf8")
    files["report.html"] = files["report.html"].replace(
        b"</html>", ("<p>" + original.html.escape(NOTE) + "</p></html>").encode("utf8")
    )
    manifest = json.loads(files["report_manifest.json"])
    manifest.update(
        original_presentation_reader_sha256=ORIGINAL_SHA,
        original_native_scientific_protocol_changed=False,
        files={
            name: original.sha(raw) for name, raw in files.items() if name != "report_manifest.json"
        },
    )
    files["report_manifest.json"] = original.encoded(manifest)
    return files


_BOUND["outputs"] = outputs
main = _BOUND["main"]


if __name__ == "__main__":
    main()
