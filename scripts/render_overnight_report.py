"""Render a self-contained Korean HTML report from completed overnight analyses."""
# ruff: noqa: E501 -- HTML/CSS templates keep complete elements on one line.

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from scripts.recover_cpu_audit_20261006 import (  # noqa: E402
    merge_verified_cpu_audit_recoveries,
)
from scripts.report_cached_type_causal_20261006 import (  # noqa: E402
    cached_type_causal_section,
)
from scripts.report_fixed_direction_transfer_20261006 import (  # noqa: E402
    fixed_direction_transfer_section,
)
from scripts.report_structural_numeric_screen_20261006 import (  # noqa: E402
    structural_numeric_overview,
    structural_numeric_section,
)

DEFAULT_DIR = ROOT / "results/analysis/overnight_20261004"
TYPE_NAMES = {
    "relation": "수치 관계 놓침",
    "premise": "결정적 전제 놓침",
    "role": "질문 대상 혼동",
    "familiar": "익숙한 답 재사용",
    "numeric_control": "기본 계산",
    "known_cat_43": "기존 고양이 특징 43개",
    "frozen_cat_43": "기존 고양이 특징 43개",
    "crt_difference": "가격 차이",
    "crt_rate": "작업률",
    "crt_growth": "배증",
}
CONDITIONS = {
    "trap": "함정 문항",
    "clean": "대조 문항",
    "numeric_control": "기본 계산",
    "changed_number": "숫자 변경",
    "changed_premise": "전제 변경",
    "changed_target": "질문 대상 변경",
    "paraphrase": "문장 변경",
    "number_wording_probe": "숫자·문장 변경",
    "counterfactual": "조건 변경",
    "counterfactual_control": "조건 변경",
    "published_original": "출판 원본 함정 문항",
}
STATUS_NAMES = {
    "pending": "대기",
    "running": "실험 중",
    "analyzing": "분석 중",
    "collecting": "결과 회수 중",
    "awaiting_collection": "결과 회수 대기 · VM 보존",
    "succeeded": "완료",
    "failed": "오류",
    "retry_wait": "재시도 대기",
    "skipped_condition": "후속 조건 미충족",
    "blocked_dependency": "선행 실험 미완료",
    "skipped_deadline": "마감으로 종료",
}
LABEL_NAMES = {
    "correct": "정답",
    "lure": "함정답",
    "other": "그 외 답",
    "invalid": "형식 오류",
    "truncated": "길이 제한",
}
TERMINAL_SUPERVISOR_STATUSES = {
    "deadline",
    "queue_exhausted",
    "interrupted",
    "supervisor_error",
    "sessions_unavailable",
}


def escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def safe_inline_json(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def local_run_dir(value: str) -> Path | None:
    path = Path(value).resolve()
    allowed = (ROOT / "results/runs").resolve()
    if path.is_relative_to(allowed) and path.is_dir():
        return path
    # Analyses may have been collected by WSL and viewed by Windows Python.
    match = re.search(r"[/\\]results[/\\]runs[/\\]([^/\\]+)[/\\]?$", value)
    if match:
        path = allowed / match.group(1)
        if path.is_dir():
            return path
    return None


def attach_cached_causal_evidence(run: dict, directory: Path | None) -> dict:
    """Load only immutable, FULL-audited causal evidence; never trust stale payloads."""
    # Only the new top-level evidence key changes. Copying every historical
    # ledger here is expensive and unnecessary; the pure renderer mutates none.
    result = dict(run)
    result.pop("cached_type_causal_evidence", None)
    if run.get("job") != "sae_cached_type_causal" or directory is None:
        return result
    names = ("frozen_source", "selection", "baselines", "identity", "responses")
    try:
        if run.get("technical_audit") != "passed":
            return result
        archive = directory / "artifacts.zip"
        if hashlib.sha256(archive.read_bytes()).hexdigest() != run.get("archive_sha256"):
            return result
        artifacts = directory / "artifacts"
        hashes = run["file_sha256"]
        manifest_bytes = (artifacts / "artifact_manifest.json").read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != hashes["artifact_manifest.json"]:
            return result
        manifest = json.loads(manifest_bytes)
        if (manifest.get("run_name") != run.get("run_name")
                or manifest.get("job") != run["job"]
                or type(manifest.get("job_returncode")) is not int
                or manifest["job_returncode"] != 0):
            return result
        members = manifest["files"]
        seen = set()
        for member in members:
            name = member["name"]
            path = (artifacts / name).resolve()
            if (not isinstance(name, str) or name in seen
                    or path.parent != artifacts.resolve()
                    or type(member.get("size")) is not int):
                return result
            seen.add(name)
            raw = path.read_bytes()
            if (len(raw) != member["size"]
                    or hashlib.sha256(raw).hexdigest() != member["sha256"]):
                return result
        evidence = {}
        for name in names:
            filename = name + ".json"
            raw = (artifacts / filename).read_bytes()
            if filename not in seen or hashlib.sha256(raw).hexdigest() != hashes[filename]:
                return result
            evidence[name] = json.loads(raw)
        result["cached_type_causal_evidence"] = evidence
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return result


def merge_verified_recoveries(index: dict, registry: Path) -> dict:
    """Keep native transport failures visible; add only independently verified compute."""
    from scripts.verify_recovered_remote_completion import verify_recovered_remote_completion

    result = dict(index)
    result["runs"] = list(index.get("runs", []))
    existing = {run.get("run_name") for run in result["runs"]}
    for candidate in read_json(registry, {"runs": []}).get("runs", []):
        run_dir = local_run_dir(str(candidate.get("run_dir", "")))
        if run_dir is None:
            continue
        try:
            verified = verify_recovered_remote_completion(
                run_dir, allow_transport_disconnect=True
            )
            path = run_dir / "analysis.json"
            if hashlib.sha256(path.read_bytes()).hexdigest() != candidate.get("analysis_sha256"):
                continue
            analysis = read_json(path, {})
            if (analysis.get("run_name") != verified["run_name"]
                    or analysis.get("job") != verified["job"]
                    or verified["run_name"] in existing):
                continue
            analysis["transport_recovery"] = verified
            result["runs"].append(analysis)
            existing.add(verified["run_name"])
        except (OSError, ValueError, KeyError, TypeError):
            # Missing or changed evidence is never treated as a successful run.
            continue
    return result


def seconds(value: Any) -> str:
    if value is None:
        return "—"
    number = float(value)
    if number < 60:
        return f"{number:.1f}초"
    if number < 3600:
        return f"{number / 60:.1f}분"
    return f"{number / 3600:.1f}시간"


def kind(value: Any) -> str:
    return TYPE_NAMES.get(str(value), str(value or "유형 미표기"))


def table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return '<p class="muted">아직 집계된 결과가 없습니다.</p>'
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def count(value: int, total: int) -> str:
    return f"{value}/{total}회"


def result_change(group: dict[str, Any]) -> str:
    n = int(group.get("n", 0))
    return f"{group.get('baseline_correct', 0)}/{n} → {group.get('correct', 0)}/{n}회"


def partition_section(run: dict[str, Any], artifacts: Path | None) -> str:
    groups = run.get("groups", [])
    rows = []
    for group in groups:
        source = group.get("source_case", "")
        case = group.get("case_id", "")
        arm = group.get("arm", "")
        if not source or source != case or "random" in arm:
            continue
        name = (
            "고양이"
            if "cat" in source
            else "경주"
            if "race" in source or "runner" in source
            else source
        )
        arm_name = {
            "decrease_full": "함정에서 더 켜진 특징 줄이기 · 전체",
            "decrease_half": "함정에서 더 켜진 특징 줄이기 · 절반",
            "increase_full": "대조에서 더 켜진 특징 늘리기 · 전체",
            "increase_half": "대조에서 더 켜진 특징 늘리기 · 절반",
            "sae_full": "SAE 상태 바꾸기 · 전체",
            "full_full": "중간 상태 바꾸기 · 전체",
            "error_full": "SAE 잔여 성분 바꾸기 · 전체",
        }.get(arm, arm)
        rows.append(
            [
                name,
                arm_name,
                result_change(group),
                count(group.get("lure", 0), group["n"]),
                group.get("invalid_numeric", 0),
                group.get("truncated", 0),
            ]
        )
    if not rows:
        return ""
    output = '<h3>고양이·경주 원문에 개입</h3><p class="muted">같은 문항을 여러 번 생성한 결과입니다. 대조 문항의 상태 차이를 원문에 적용한 진단 실험입니다.</p>'
    output += table(
        ["사례", "개입", "정답: 개입 전 → 후", "함정답", "형식 오류", "길이 제한"], rows
    )
    if artifacts:
        members = read_json(artifacts / "partition_members.json", {})
        for source, parts in members.items():
            name = "고양이" if "cat" in source else "경주"
            for direction, items in parts.items():
                if not isinstance(items, list):
                    continue
                ids = [str(item["feature_id"]) for item in items]
                label = "줄인 후보" if direction == "decrease" else "늘린 후보"
                output += f'<details><summary>{escape(name)} · {label} {len(ids)}개</summary><p class="feature-ids">{escape(", ".join(ids))}</p></details>'
        baselines = read_json(artifacts / "baselines.json", [])
        if isinstance(baselines, dict):
            baselines = list(baselines.values())
        sources = {
            group.get("source_case")
            for group in groups
            if group.get("source_case") == group.get("case_id")
        }
        examples = []
        for source in sorted(sources):
            candidates = [row for row in baselines if row["case_id"] == source]
            candidates.sort(key=lambda row: row.get("answer_label") != "lure")
            if not candidates:
                continue
            row = candidates[0]
            name = "이미 죽은 고양이" if "cat" in source else "추월한 상대의 순위"
            examples.append(
                f'<article class="example"><span class="tag">{escape(name)}</span><blockquote>{escape(row.get("prompt", source))}</blockquote><p class="muted">정답 {escape(row.get("correct_answer", "—"))} · 함정답 {escape(row.get("lure_answer", "—"))}</p><div>개입 전 실제 답 <b>{escape(row.get("answer", "—"))}</b> · 시드 {escape(row["seed"])}</div></article>'
            )
        if examples:
            output += '<h4>실제 입력 문항</h4><div class="examples">' + "".join(examples) + "</div>"
    return output


DEVELOPMENT_SCOPES = {
    "development", "development_direction_diagnostic", "development_matched_prompt_validation",
    "exploratory_development_norm_diagnostic",
    "exploratory_development_component_decomposition",
    "exploratory_development_source_causal_check",
    "exploratory_development_candidate_width",
    "posthoc_development_MAIN_norm_reduction",
    "development_output_head_precision_bridge",
    "development_base_to_post_sae_domain_transfer_preflight",
    "posthoc_development_prompt_surface_budget_cross_diagnostic",
    "development_zero_generation_pinned_loader_metadata_diagnostic",
}
FRESH_SCOPES = {
    "fresh_synthetic_transfer", "exploratory_fresh_transfer_from_development",
    "exploratory_reused_synthetic_transfer_from_development",
}
PUBLISHED_TRANSFER_SCOPE = "external_published_source_transfer"


def matrix_splits(scope: str) -> set[str]:
    if scope in DEVELOPMENT_SCOPES:
        return {"discovery", "heldout", "control"}
    if scope in FRESH_SCOPES:
        return {"heldout", "control"}
    if scope == PUBLISHED_TRANSFER_SCOPE:
        return {"control"}
    return {"heldout"}


def scoped_transfer_matrix(run: dict[str, Any], *, role_scope: str | None = None) -> list[dict]:
    """Use audited counts; expand DEV diagnostics explicitly, never relabel as new tests."""
    summary = run.get("summary", {})
    scope = role_scope or summary.get("evaluation_role", "")
    allowed = matrix_splits(scope)
    matrix = [dict(row) for row in summary.get("transfer_matrix", []) if row.get("split") in allowed]
    # The analyzer excludes incomplete responses when scoring correct. Carry its
    # audited counts into the matrix instead of the job's preliminary raw labels.
    audited: dict[tuple, list[dict]] = defaultdict(list)
    for group in run.get("groups", []):
        if group.get("phase") in allowed:
            key = (
                group.get("phase"),
                group.get("source_type"),
                group.get("target_type"),
                group.get("condition"),
                group.get("arm"),
                float(group.get("fraction", 1)),
            )
            audited[key].append(group)
    for row in matrix:
        key = (
            row["split"],
            row["source_type"],
            row["target_type"],
            row["condition"],
            row["arm"],
            float(row.get("fraction", 1)),
        )
        checks = audited.get(key, [])
        if checks:
            for field in ("n", "baseline_correct", "correct", "lure", "truncated"):
                row[field] = sum(group.get(field, 0) for group in checks)
            row["invalid"] = sum(group.get("invalid_numeric", 0) for group in checks)
            row["n_cases"] = len({group["case_id"] for group in checks})
            for field in ("paired_correct_to_lure", "paired_correct_to_other", "paired_correct_to_correct"):
                if all(field in group for group in checks):
                    row[field] = sum(group[field] for group in checks)
                else:
                    row.pop(field, None)
            row["case_ids"] = sorted({group["case_id"] for group in checks})
    return matrix


def transfer_section(run: dict[str, Any], *, role_scope: str | None = None) -> str:
    summary = run.get("summary", {})
    if summary.get("sae_operation", "suppress") == "amplify":
        return ""
    scope = role_scope or summary.get("evaluation_role", "")
    development_diagnostic = scope in DEVELOPMENT_SCOPES
    matrix = scoped_transfer_matrix(run, role_scope=scope)
    if not matrix:
        return ""
    if development_diagnostic or str(scope).startswith("development"):
        output = '<h3>개발 문항에서 유형별 특징 줄이기</h3><p class="muted">기존 개발 문항과 그 숫자·문장·조건 변경 대조입니다. 새 독립 문항의 일반화 검증으로 해석하지 않습니다. 무작위 방향과 무작위 활성 특징은 별도 비교 조건입니다.</p>'
        if development_diagnostic:
            output += f'<p class="muted">전체 적용 범위 {escape(summary.get("n_cases", "—"))}문항 · discovery·heldout·control을 모두 표시합니다. 이 구분은 개발용 내부 분할입니다.</p>'
        if scope == "exploratory_development_candidate_width":
            output += '<p class="muted">원래 후보 순서를 유지해 12개·24개와 전체 양수 후보 조합을 검사했습니다. 특징 개수와 수정량이 함께 달라지므로, 개선만으로 특징 간 협력을 입증하지는 않습니다. 이 66문항에는 별도 반사실 문항이 없습니다.</p>'
    elif scope == PUBLISHED_TRANSFER_SCOPE:
        output = '<h3>하겐도르프 원본에서 고정 특징 전이</h3><p class="muted">출판 원본 150문항을 세 문제 계열별로 검증합니다. 특징·강도를 고정하고 문항을 재선별하지 않습니다. 과거 개발용 문항과 겹치므로 새 독립 평가가 아닙니다. 표의 control은 실행 코드의 분할 이름이며, 함정을 제거한 대조 문항을 뜻하지 않습니다.</p>'
    else:
        description = ("특징을 고를 때 제외한 문제와 전제 변경·기본 계산 대조로 검증했습니다."
                       if scope in FRESH_SCOPES else "특징을 고를 때 제외한 문제로 검증했습니다.")
        output = '<h3>새 문항에서 유형별 특징 줄이기</h3><p class="muted">' + description + ' 무작위 방향과 무작위 활성 특징은 별도 비교 조건입니다.</p>'
        if scope == "exploratory_fresh_transfer_from_development":
            output += '<p class="muted">한 문제 계열에서 나온 탐색적 후보도 포함합니다. 발견 때와 지시문도 달라졌으므로, 유형 공통 특징의 확증이 아니라 새 조건으로의 전이 검사입니다.</p>'
        if scope == "exploratory_reused_synthetic_transfer_from_development":
            output += '<p class="muted">앞서 사용한 42문항을 다른 층의 고정 후보에 다시 적용했습니다. 후보 선택에는 이 문항의 결과를 사용하지 않았지만, 별도의 새 독립 평가로 세지 않습니다.</p>'
    output += '<p class="muted">전체 정답 증가와 원래 정답의 손상을 따로 표시합니다. 무작위 활성 특징은 개수·수정량이 일치한 문항만 비교하므로 분모가 다를 수 있습니다. 다른 문항 묶음의 정답률 차이를 곧바로 개입 효과로 해석하지 않습니다.</p>'
    for fraction in sorted({float(row.get("fraction", 1)) for row in matrix}):
        subset = [row for row in matrix if float(row.get("fraction", 1)) == fraction]
        keyed: dict[tuple, list[dict]] = defaultdict(list)
        for row in subset:
            keyed[(row["split"], row["source_type"], row["target_type"], row["condition"])].append(row)
        rows = []
        for (split, source, target, condition), group in sorted(keyed.items()):
            suppress = next((row for row in group if row["arm"] == "suppress"), None)
            if suppress is None:
                continue
            random_columns = []
            for prefix in ("random_direction", "random_active"):
                controls = [row for row in group if row["arm"].startswith(prefix)]
                random_columns.append(
                    " · ".join(
                        f"{row['arm'].rsplit('_', 1)[-1]}: {result_change(row)}" for row in controls
                    )
                    or "비교 결과 없음"
                )
            values = [
                    kind(source),
                    kind(target),
                    CONDITIONS.get(condition, condition),
                    f"{suppress.get('n_cases', '—')} / {suppress.get('n_semantic_groups', '—')}",
                    result_change(suppress),
                    preservation(suppress),
                    (
                        suppress.get("baseline_correct", 0)
                        - suppress["paired_correct_to_correct"]
                        if "paired_correct_to_correct" in suppress else "미집계"
                    ),
                    *random_columns,
                    f"{suppress.get('invalid', 0)} / {suppress.get('truncated', 0)}",
                ]
            if development_diagnostic:
                values.insert(3, f"개발 {split}")
            rows.append(values)
        output += f"<h4>활성값 {fraction * 100:g}% 줄이기</h4>"
        headers = [
                "선택한 특징 유형",
                "적용한 문제 유형",
                "문항",
                "문항 수 / 문제 계열 수",
                "정답: 개입 전 → 후",
                "개입 전 정답 유지",
                "정답→오답·미완료",
                "무작위 방향 · 시드별",
                "무작위 활성 특징 · 시드별",
                "형식 오류 / 길이 제한",
            ]
        if development_diagnostic:
            headers.insert(3, "내부 분할")
        output += table(headers, rows)
    return output


def preservation(row: dict[str, Any]) -> str:
    if "paired_correct_to_correct" not in row:
        return "미집계"
    return count(row["paired_correct_to_correct"], row.get("baseline_correct", 0))


def amplification_section(run: dict[str, Any], artifacts: Path | None = None) -> str:
    """Reverse-direction diagnosis: designated-lure induction is not accuracy gain."""
    summary = run.get("summary", {})
    if summary.get("sae_operation", "suppress") != "amplify":
        return ""
    matrix = scoped_transfer_matrix(run)
    if not matrix:
        return '<h3>특징 강화 진단</h3><p class="muted">집계할 강화 결과가 없습니다.</p>'
    output = '<h3>특징 강화 진단</h3><p class="muted">현재 켜진 고정 후보를 더했을 때, 정답이 미리 지정한 함정답으로 바뀌는지 확인하는 역방향 인과 진단입니다. 정답률 개선 실험이 아닙니다. 다른 오답·형식 오류·길이 제한은 함정 유도로 세지 않습니다.</p>'
    if summary.get("evaluation_role") == "development_direction_diagnostic":
        output += f'<p class="muted">전체 적용 범위 {escape(summary.get("n_cases", "—"))}문항 · 기존 개발 문항과 숫자·문장·전제 변경 대조입니다. 새 독립 문제군이나 최종 일반화 검증이 아닙니다. discovery·heldout·control은 개발용 내부 분할입니다.</p>'
    output += '<p class="muted">정답 보존은 개입 전 정답이었던 응답 중, 개입 후에도 완성된 숫자 정답인 횟수입니다. 살아 있는 고양이의 지정값 0은 이미 관측된 함정이 아니라 부작용 진단값입니다. 특징이 꺼진 문항은 무수정이며 전체 분모에 남습니다.</p>'
    output += '<p class="muted">무작위 활성 특징 대조는 개수·수정 크기가 일치한 경우만 표시합니다. 비교 결과 없음은 효과가 0이라는 뜻이 아닙니다. 제외된 대조 때문에 분모가 다를 수 있으므로 각 응답 횟수를 함께 확인하세요.</p>'
    audit = read_json(artifacts / "random_active_audit.json", []) if artifacts else []
    if not isinstance(audit, list):
        audit = []
    for fraction in sorted({float(row.get("fraction", 1)) for row in matrix}):
        grouped: dict[tuple, list[dict]] = defaultdict(list)
        for row in matrix:
            if float(row.get("fraction", 1)) == fraction:
                grouped[(row["split"], row["source_type"], row["target_type"], row["condition"])].append(row)
        rows = []
        for (split, source, target, condition), members in sorted(grouped.items()):
            main = next((row for row in members if row.get("arm") == "amplify"), None)
            if main is None:
                continue
            comparisons = []
            for prefix in ("random_direction", "random_active"):
                controls = [row for row in members if str(row.get("arm", "")).startswith(prefix)]
                comparison = " · ".join(
                    f"{row['arm'].rsplit('_', 1)[-1]}: {result_change(row)}; 정답→함정 {row.get('paired_correct_to_lure', '미집계')}회; 보존 {preservation(row)}"
                    for row in controls
                ) or "비교 결과 없음"
                if prefix == "random_active":
                    cases = set(main.get("case_ids", []))
                    peers = [item for item in audit if item.get("source_type") == source and item.get("case_id") in cases and float(item.get("fraction", 1)) == fraction and item.get("sae_operation", "suppress") == "amplify"]
                    if peers:
                        matched = sum(bool(item.get("matched")) and item.get("count_matched", True) for item in peers)
                        comparison += f" · 개수·수정 크기 일치 {matched}/{len(peers)}개; 미일치 {len(peers) - matched}개(제외)"
                    else:
                        comparison += " · 개수·수정 크기 일치 감사 미확인"
                comparisons.append(comparison)
            rows.append([
                kind(source), kind(target), CONDITIONS.get(condition, condition), f"개발 {split}" if summary.get("evaluation_role") == "development_direction_diagnostic" else split,
                f"{main.get('n_cases', '—')} / {main.get('n_semantic_groups', '—')}",
                result_change(main), main.get("paired_correct_to_lure", "미집계"),
                main.get("paired_correct_to_other", "미집계"), preservation(main),
                f"{main.get('invalid', 0)} / {main.get('truncated', 0)}", *comparisons,
            ])
        output += f"<h4>현재 활성값 {fraction * 100:g}% 추가</h4>"
        output += table([
            "고정 특징 후보", "문제 유형", "문항·대조", "평가 구간", "문항 / 문제 계열",
            "정답: 개입 전 → 후", "정답→지정 함정답", "정답→다른 오답", "정답 보존",
            "형식 오류 / 길이 제한", "무작위 방향 · 시드별", "무작위 활성 특징 · 시드별",
        ], rows)
    details = []
    baselines = read_json(artifacts / "baselines.json", []) if artifacts else []
    if isinstance(baselines, dict):
        baselines = list(baselines.values())
    labels = {row["case_id"]: row for row in baselines}
    allowed = matrix_splits(summary.get("evaluation_role", ""))
    for group in run.get("groups", []):
        if group.get("arm") != "amplify" or group.get("phase") not in allowed:
            continue
        case = labels.get(group["case_id"], {})
        details.append([
            group["case_id"], kind(group.get("source_type")),
            CONDITIONS.get(group.get("condition", ""), group.get("condition", "")),
            group.get("fraction", 1),
            f"{case.get('correct_answer', '—')} / {case.get('lure_answer', '—')}",
            result_change(group), group.get("paired_correct_to_lure", "미집계"),
            group.get("paired_correct_to_other", "미집계"), preservation(group),
            f"{group.get('invalid_numeric', 0)} / {group.get('truncated', 0)}",
        ])
    if details:
        output += '<details><summary>전체 문항별 강화 결과 · 숫자·전제 대조를 분리해 확인</summary>'
        output += table([
            "문항 ID", "고정 후보", "문항·대조", "강도", "정답 / 지정 함정답",
            "정답: 개입 전 → 후", "정답→지정 함정답", "정답→다른 오답", "정답 보존",
            "형식 오류 / 길이 제한",
        ], details) + "</details>"
    return output


def feature_section(run: dict[str, Any]) -> str:
    sets = run.get("feature_sets", {})
    if not sets:
        return ""
    frozen = run.get("summary", {}).get("selection_mode") == "frozen_confirmation"
    description = "이전 개발 실험에서 선택한 고정 후보입니다. 이번 평가 문항으로 다시 고르지 않았습니다." if frozen else "함정·대조 문항의 활성 차이로 고른 후보입니다."
    output = f'<h3>선택한 특징 후보</h3><p class="muted">{description} 실제 효과는 개입 결과로 판단합니다.</p>'
    if isinstance(sets, list):
        ids = [item.get("feature_id") for item in sets]
        return (
            output
            + f'<p>후보 {len(ids)}개</p><p class="feature-ids">{escape(", ".join(map(str, ids)))}</p>'
        )
    for source, selection in sorted(sets.items()):
        members = selection.get("members", [])
        ids = [str(item["feature_id"]) for item in members]
        status = (
            "기존 고정후보"
            if frozen
            else "기존 실험 후보"
            if selection.get("external_development_candidate")
            else "이번 발견 문항에서 선택"
        )
        output += f'<details><summary>{escape(kind(source))} · {len(ids)}개 · {status}</summary><p>발견 문항 {escape(selection.get("n_discovery_pairs", "—"))}개 · 문제 계열 {escape(selection.get("n_discovery_groups", "—"))}개</p><p class="feature-ids">{escape(", ".join(ids)) if ids else "선택된 후보 없음"}</p></details>'
    overlaps = run.get("summary", {}).get("feature_overlaps", [])
    if overlaps:
        output += table(
            ["유형 A", "유형 B", "공통 특징 수", "공통 특징 번호"],
            [
                [
                    kind(row["source_type_a"]),
                    kind(row["source_type_b"]),
                    row["n_shared"],
                    ", ".join(map(str, row.get("shared_ids", []))),
                ]
                for row in overlaps
            ],
        )
    return output


def behavior_section(run: dict[str, Any], artifacts: Path | None) -> str:
    summary = run.get("summary", {})
    if (
        summary.get("mode") != "cohort_reasoning_behavior"
        and run.get("job") != "crt_text_responses"
    ) or artifacts is None:
        return ""
    baselines = read_json(artifacts / "scored_behavior.json", None)
    if baselines is None:
        baselines = read_json(artifacts / "baselines.json", [])
    if isinstance(baselines, dict):
        baselines = list(baselines.values())
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in baselines:
        groups[
            (
                row.get("target_type", ""),
                row.get("condition", ""),
                bool(row.get("enable_thinking", False)),
            )
        ].append(row)
    output = '<h3>추론 설명 OFF / ON</h3><p class="muted">OFF: 답만 생성 · ON: 추론 뒤 답 생성. 정답·함정답·형식 오류·길이 제한을 따로 셉니다.</p>'
    if summary.get("evaluation_role") == "development_clarification_behavior_diagnostic":
        output += '<p class="callout">힌트·명료화 행동 진단: 원본과 정답이 같은 11쌍이지만, 대조 문항에 관계식이나 풀이 단서가 포함됩니다. 함정 특징의 순수한 비교나 새 독립 평가가 아닙니다. 이 결과로 SAE 특징을 자동 발견하지 않습니다.</p>'
    for condition in ("trap", "clean", "numeric_control"):
        rows = []
        for (target, current, thinking), members in sorted(groups.items()):
            if current != condition:
                continue
            labels = [row.get("answer_label", "") for row in members]
            rows.append(
                [
                    kind(target),
                    "ON" if thinking else "OFF",
                    len(members),
                    len({row["case_id"] for row in members}),
                    len({row.get("semantic_group", row["case_id"]) for row in members}),
                    labels.count("correct"),
                    labels.count("lure"),
                    labels.count("other"),
                    sum(
                        label in {"invalid", "invalid_format", "invalid_protocol"}
                        for label in labels
                    ),
                    sum(row.get("hit_max_tokens", False) for row in members),
                    seconds(sum(row.get("elapsed_seconds", 0) for row in members) / len(members)),
                ]
            )
        if rows:
            output += f"<h4>{CONDITIONS[condition]}</h4>"
            output += table(
                [
                    "문제 유형",
                    "추론",
                    "응답 횟수",
                    "문항 수",
                    "문제 계열 수",
                    "정답",
                    "함정답",
                    "그 외 답",
                    "형식 오류",
                    "길이 제한",
                    "평균 시간",
                ],
                rows,
            )
    paired = read_json(artifacts / "paired_mode_changes.json", [])
    if paired:
        changed = sum(bool(row.get("lure_to_correct")) for row in paired)
        output += f'<p class="callout">같은 문항·시드에서 함정답 → 정답: <strong>{changed}/{len(paired)}회</strong></p>'
    cohort = read_json(artifacts / "cohort.json", {})
    questions = {
        row["case_id"]: row
        for pair in cohort.get("pairs", [])
        for row in (pair["trap"], pair["clean"])
    }
    pairs: dict[tuple, dict[bool, dict]] = defaultdict(dict)
    for row in baselines:
        if row.get("condition") == "trap":
            pairs[(row["case_id"], row["seed"])][bool(row.get("enable_thinking", False))] = row
    examples = []
    types = sorted(
        {row.get("target_type", "") for row in baselines if row.get("condition") == "trap"}
    )
    for target in types:
        eligible = [
            modes
            for modes in pairs.values()
            if next(iter(modes.values())).get("target_type") == target
        ]
        eligible.sort(
            key=lambda modes: (
                not (
                    modes.get(False, {}).get("answer_label") == "lure"
                    and modes.get(True, {}).get("answer_label") == "correct"
                ),
                modes.get(False, {}).get("answer_label") != "lure",
            )
        )
        if not eligible:
            continue
        modes = eligible[0]
        sample = next(iter(modes.values()))
        question = questions.get(sample["case_id"], {})
        prompt = question.get("prompt", sample.get("prompt", sample["case_id"]))
        answers = []
        for mode in (False, True):
            row = modes.get(mode)
            if row:
                text = str(row.get("scored_text", row.get("answer", row.get("raw_text", ""))))
                if len(text) > 140:
                    text = text[:140] + "…"
                answers.append(
                    f'<div><b>{"ON" if mode else "OFF"}</b> {escape(text)} <span class="muted">· {escape(LABEL_NAMES.get(row.get("answer_label"), row.get("answer_label", "")))}</span></div>'
                )
        examples.append(
            f'<article class="example"><span class="tag">{escape(kind(target))}</span><blockquote>{escape(prompt)}</blockquote><p class="muted">정답 {escape(question.get("correct_answer", sample.get("correct_answer", "—")))} · 함정답 {escape(question.get("lure_answer", sample.get("lure_answer", "—")))} · 시드 {escape(sample["seed"])}</p>{"".join(answers)}</article>'
        )
    if examples:
        output += (
            '<h4>실제 응답 예시</h4><p class="muted">유형별 대표 사례 1개입니다. 답이 바뀐 사례를 먼저 표시했습니다.</p><div class="examples">'
            + "".join(examples)
            + "</div>"
        )
    return output


def refinement_section(run: dict[str, Any]) -> str:
    if run.get("job") != "sae_group_refinement":
        return ""
    rows = []
    for group in run.get("groups", []):
        if group.get("phase") not in {
            "confirmation",
            "heldout",
            "evaluation",
        } or "random" in group.get("arm", ""):
            continue
        rows.append(
            [
                group["case_id"],
                group["arm"],
                result_change(group),
                group.get("invalid_numeric", 0),
                group.get("truncated", 0),
            ]
        )
    return "<h3>후보를 하나씩 줄이거나 복원</h3>" + table(
        ["문항", "개입 조건", "정답: 개입 전 → 후", "형식 오류", "길이 제한"], rows
    )


def format_diagnostic_section(run: dict[str, Any]) -> str:
    summary = run.get("summary", {})
    if summary.get("evaluation_role") != "exploratory_answer_format_loop_conditional_diagnostic":
        return ""
    rows = []
    for row in summary.get("diagnostic_group_summary", []):
        name = {"previous_loop_failure": "기존 반복·잘림 6문항",
                "previous_completed_control": "기존 완료 대조 6문항"}.get(
                    row["diagnostic_group"], row["diagnostic_group"])
        rows.append([
            name, "추론 ON" if row["mode"] == "thinking" else "추론 OFF",
            row["n_responses"], row["completed_final_answers"], row["correct"],
            row["currency_auxiliary_correct"], row["invalid_format"], row["truncated"],
        ])
    return (
        '<h3>답 표기·종료 루프 진단</h3><p class="muted">기존에 잘렸던 6문항과 완료했던 6문항을 고른 탐색적 비교입니다. 함정 교정·새 문제 검증이 아니며 메인 CRT 성능에 합산하지 않습니다. 통화 표기 허용 정답은 정상 종료한 최종 답에만 적용한 보조 점수입니다. 엄격한 숫자 정답과 구분합니다.</p>'
        + table(["고정 문항군", "모드", "응답", "최종 답 완료", "숫자만 정답",
                 "통화 표기 허용 정답", "숫자 형식 오류", "길이 제한"], rows)
    )


def output_sensitivity_section(run: dict[str, Any], artifacts: Path | None) -> str:
    """Separate a completed diagnostic from a validated local derivative."""
    if run.get("job") != "sae_output_sensitivity":
        return ""
    summary = run.get("summary", {})
    verified = (summary.get("technical_gate") is True
                and summary.get("attribution_validated") is True
                and run.get("status") == "validated_local_sensitivity")
    paths = read_json(artifacts / "path_audit.json", []) if artifacts else []
    finite = read_json(artifacts / "finite_differences.json", []) if artifacts else []
    attribution = read_json(artifacts / "attributions.json", []) if artifacts else []
    state = "검증 통과" if verified else "계산 종료 · 민감도 분석 미검증"
    content = (f'<h3>실제 출력까지의 국소 민감도 · {state}</h3>'
               '<p>이미 고른 55층 특징 24개를 그대로 사용합니다. 고양이·전제 변경·계산 대조의 '
               '개발 문항 4개에서 정답과 함정답의 <strong>전체 답변</strong>을 비교합니다. '
               '미분 결과와 아주 작은 실제 개입의 효과가 맞는지 먼저 확인합니다.</p>'
               '<p>고정 문항 4개 · 미분 8회 · 작은 개입 확인 56회</p>')
    content += table(["점검", "통과 / 확보", "계획"], [
        ["계산 경로", f'{sum(r.get("passed") is True for r in paths)}/{len(paths)}', "4개 문항"],
        ["작은 실제 개입", f'{sum(r.get("passed") is True for r in finite)}/{len(finite)}', "56개 조건"],
        ["미분 실행", str(summary.get("backward_calls", 0)), "8회"],
    ])
    if not verified:
        return content + ('<p class="callout">분석 점검이 통과하지 않은 결과입니다. 특징별 영향 방향이나 '
                          '중요도를 결론 내리지 않습니다. 모델이 문제를 틀렸다는 뜻도 아닙니다.</p>')
    rows = []
    for item in attribution:
        features = item.get("features", [])
        active = [f for f in features if f.get("own_positive_activation", 0) > 0]
        helpful = sum(f.get("activation_weighted_derivative", 0) > 0 for f in active)
        harmful = sum(f.get("activation_weighted_derivative", 0) < 0 for f in active)
        rows.append([item.get("case_id", ""), len(active), helpful, harmful])
    content += table(["문항", "활성 특징", "줄이면 정답 쪽", "줄이면 함정답 쪽"], rows)
    return content + ('<p class="muted">방향은 원래 상태 근처의 아주 작은 변화에 대한 예측입니다. '
                      '강하게 줄였을 때의 실제 정답 변화와는 별도입니다. 한 고양이 문제군에서 찾은 '
                      '24개 후보에 대한 분석이며, 학습된 공식 J-Lens·전체 회로 복원·다른 유형의 '
                      '성능 향상을 입증한 결과가 아닙니다.</p>')


def precision_bridge_section(run: dict[str, Any]) -> str:
    """Show fixed physical edits without confusing precision with feature discovery."""
    if run.get("job") != "sae_precision_bridge":
        return ""
    summary, proof = run.get("summary", {}), run.get("precision_bridge_audit", {})
    rows = run.get("precision_bridge_rows", [])
    phases = ("bf16_initial", "fp32_head", "bf16_restored")
    labels = ("원래 정밀도", "출력부만 높은 정밀도", "원래 정밀도로 복원")
    keys = [(row.get("phase"), row.get("case_id"), row.get("arm")) for row in rows]
    case_ids = list(dict.fromkeys(row.get("case_id") for row in rows))
    complete = (len(rows) == len(set(keys)) == 36
                and len(case_ids) == 4
                and set(keys) == {(phase, cid, arm) for phase in phases for cid in case_ids
                                  for arm in ("baseline", "identity", "fixed_alpha1")}
                and all(sum(row.get("phase") == phase and row.get("arm") == arm
                            for row in rows) == 4
                        for phase in phases for arm in ("baseline", "identity", "fixed_alpha1")))
    qualified = (complete and proof.get("receipt_verified") is True
                 and proof.get("precision_causal_gate") is True
                 and summary.get("precision_causal_gate") is True)
    content = ('<h3>같은 문제·같은 수정, 계산 정밀도만 비교</h3>'
               '<p>이미 본 개발 문항 4개를 고정합니다. 저장한 55층 수정 벡터를 그대로 주입하고 '
               '모델의 출력부만 높은 정밀도로 바꿉니다. 특징을 새로 고르거나 수정량을 다시 맞추지 않습니다.</p>')
    content += table(["점검", "확보 / 계획"], [
        ["실제 생성", f"{len(rows)}/36회"],
        ["원래 개입 재현", "통과" if summary.get("first_bf16_source_replication_passed") is True else "미통과"],
        ["실제 주입 벡터 일치", "통과" if summary.get("applied_state_identity_passed") is True else "미통과"],
        ["가중치·응답·첫 점수 복원", "통과" if summary.get("restored_weight_identity_passed") is True and summary.get("restored_raw_and_first_logits_passed") is True else "미통과"],
    ])
    totals = []
    for phase, label in zip(phases, labels, strict=True):
        group = [row for row in rows if row.get("phase") == phase]
        totals.append([label, f'{sum(r.get("evaluation_label") == "correct" and r.get("arm") == "baseline" for r in group)}/4',
                       f'{sum(r.get("evaluation_label") == "correct" and r.get("arm") == "fixed_alpha1" for r in group)}/4',
                       sum(r.get("hit_max_tokens") is True for r in group),
                       sum(r.get("valid_complete_answer") is not True for r in group)])
    content += table(["계산", "개입 전 정답", "고정 개입 후 정답", "길이 제한", "미완결·형식 오류"], totals)
    lookup = {(r.get("phase"), r.get("case_id"), r.get("arm")): r for r in rows}
    examples = [[cid, *[lookup.get((phase, cid, "fixed_alpha1"), {}).get("raw_text", "미확보")
                        for phase in phases]] for cid in case_ids]
    content += table(["개발 문항", *labels], examples)
    if not qualified:
        content += '<p class="callout">점검을 모두 통과하지 않았습니다. 확보한 답은 표시하되, 정밀도가 답 변화의 원인이라고 결론 내리지 않습니다.</p>'
    else:
        content += '<p class="callout">같은 모델 안에서 출력부 정밀도 차이를 비교할 조건이 충족됐습니다. 답이 달라졌는지는 위 원문 응답으로 확인합니다. 특징의 보편적 효과를 입증한 결과는 아닙니다.</p>'
    return content + ('<p class="muted">36회는 36개 문제가 아닙니다. 4개 문항 × 3가지 정밀도 × 무수정·동일 상태·고정 수정입니다. '
                      '마지막 복원은 독립 반복 실험이 아닙니다. 첫 토큰 점수는 전체 답변의 확률이나 정답률과 다릅니다.</p>')


def strength_precision_section(run: dict[str, Any]) -> str:
    if run.get("job") != "sae_strength_precision_curve":
        return ""
    rows = run.get("strength_precision_curve_rows", [])
    proof = run.get("strength_precision_audit", {})
    alphas = (0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5)
    phases = ("bf16_initial", "fp32_head", "bf16_restored")
    content = ('<h3>개입 효과가 유지되는 범위</h3>'
               '<p>기존 수정량의 50~150%를 사전에 정한 아홉 단계로 비교합니다. '
               '고정한 4개 개발 입력과 수정 방향은 그대로 유지합니다. '
               '100%보다 큰 값은 기존 수정량을 넘어 이동하는 조건입니다.</p>')
    try:
        ids = list(dict.fromkeys(r["case_id"] for r in rows))
        lookup = {(r["phase"], r["case_id"], r["arm"]): r for r in rows}
        arms = ["baseline", "identity", *["fixed_alpha1" if a == 1 else f"fixed_alpha_{a:g}"
                                          for a in alphas]]
        expected = {(phase, cid, arm) for phase in phases for cid in ids
                    for arm in (arms if phase != "bf16_restored" else
                                ["baseline", "identity", "fixed_alpha1"])}
        complete = (len(ids) == 4 and len(rows) == len(lookup) == 100
                    and set(lookup) == expected and proof.get("receipt_verified") is True)
    except (KeyError, TypeError):
        complete = False
    if not complete:
        return content + '<p class="callout">전체 100조건의 파일·구성을 아직 확인하지 못했습니다. 일부 강도만 골라 효과를 요약하지 않습니다.</p>'

    def answer(row):
        if row.get("hit_max_tokens") is True:
            return "미완료"
        if row.get("valid_complete_answer") is not True:
            return "형식·종료 오류"
        return row.get("raw_text", "미확보").replace("<|im_end|>", "")

    captions = []
    for cid in ids:
        row = lookup[("bf16_initial", cid, "baseline")]
        captions.append(f'{row.get("condition", cid)} · 정답 {row.get("correct_answer", "미확보")}')
    matrix = []
    for alpha in alphas:
        arm = "fixed_alpha1" if alpha == 1 else f"fixed_alpha_{alpha:g}"
        matrix.append([f"{alpha * 100:g}%", *[
            f'{answer(lookup[(phases[0], cid, arm)])} / {answer(lookup[(phases[1], cid, arm)])}'
            for cid in ids]])
    content += '<p class="muted">각 칸: 기존 정밀도 / 출력부만 높은 정밀도. 숫자는 실제 답이며 점수나 정답률이 아닙니다.</p>'
    content += table(["저장된 수정량 대비", *captions], matrix)
    gate = proof.get("strength_precision_gate") is True
    content += ('<p class="callout">입력·수정 상태·가중치·복원을 모두 확인했습니다. 전체 범위와 정상 입력의 답을 함께 봅니다.</p>'
                if gate else '<p class="callout">비교를 위한 점검 중 미통과 항목이 있습니다. 답은 표시하되 강도·정밀도의 원인 효과로 결론 내리지 않습니다.</p>')
    return content + ('<p class="muted">100회는 4개 입력의 서로 다른 계산·개입 조건과 복원 확인입니다. '
                      '새 문제 100개나 독립 반복 100회가 아닙니다. 가장 잘 맞는 강도를 자동 선택하지 않으며, '
                      '다른 유형·새 문항의 성능 향상을 입증한 실험도 아닙니다.</p>')


def sae_domain_preflight_section(run: dict[str, Any]) -> str:
    if run.get("job") != "sae_domain_transfer_preflight":
        return ""
    proof = run.get("preflight_audit", {})
    summary = run.get("descriptive_reconstruction_diagnostic", {})
    content = ('<h3>9B용 SAE가 모델 상태를 얼마나 복원하는가</h3>'
               '<p>현재 9B 모델과 SAE의 학습 대상이 다릅니다. 기본 모델용 SAE를 후속 학습 모델에 '
               '적용하므로, 특징 억제 전에 복원 상태와 무수정 출력을 확인합니다. '
               '27B 특징 번호는 사용하지 않습니다.</p>'
               '<p>기존 개발 문항 66개 · 15·23·27·31층 · 기본 생성 66회 + 동일 상태 264회 + 복원 상태 264회 = 594회</p>')
    qualified = (proof.get("technical_audit") == "passed"
                 and type(proof.get("total_generations")) is int
                 and proof.get("total_generations") == 594
                 and type(summary.get("total_generated_responses")) is int
                 and summary.get("total_generated_responses") == 594
                 and summary.get("all_expected_case_layer_arms_present") is True
                 and summary.get("identity_exact") is True
                 and type(summary.get("identity_checks")) is int
                 and summary.get("identity_checks") == 264
                 and set(summary.get("layers", {})) == {"15", "23", "27", "31"}
                 and all(type(summary["layers"][str(layer)].get(field)) is int
                         and summary["layers"][str(layer)][field] == 66
                         for layer in (15, 23, 27, 31)
                         for field in ("identity_rows", "reconstruction_rows", "metric_case_count")))
    if not qualified:
        return content + '<p class="callout">전체 파일·594회 구성·무수정 일치 점검이 끝나지 않았습니다. 부분 결과를 복원 품질의 결론으로 사용하지 않습니다.</p>'
    rows = []
    for layer in (15, 23, 27, 31):
        own = summary.get("layers", {}).get(str(layer), {})
        metric = own.get("metrics", {}).get("relative_l2_error", {})
        error = metric.get("mean")
        rows.append([f"{layer}층", f'{own.get("identity_rows", 0)}/66',
                     f'{own.get("reconstruction_output_changed", 0)}/66',
                     "미정의" if error is None else f"{float(error) * 100:.1f}%",
                     own.get("reconstruction_truncated", 0), own.get("reconstruction_invalid", 0)])
    content += table(["층", "동일 상태 확인", "복원 후 원문 답 변화", "평균 복원 오차", "길이 제한", "형식·종료 오류"], rows)
    content += ('<p class="muted">복원 오차는 원래 벡터 길이 대비 차이입니다. 정답률이나 '
                '오답 비율이 아닙니다. 답 변화에는 좋아진 답·나빠진 답·동일 숫자의 다른 표기가 모두 포함됩니다.</p>')
    return content + ('<p class="callout">기술 점검 통과와 SAE 해석의 신뢰성은 다릅니다. '
                      '이 실험은 전체 상태의 복원 진단이며, 함정 특징을 찾거나 억제해 성능을 높인 실험이 아닙니다. '
                      '복원 오차와 유형별 답 변화를 확인한 뒤 다음 특징 실험을 결정합니다.</p>')


def cached_type_preflight_section(run: dict[str, Any]) -> str:
    """A complete cached-state diagnosis is not a successful feature intervention."""
    if run.get("job") != "sae_cached_type_preflight":
        return ""
    content = ('<h3>저장한 상태로 SAE 복원 점검</h3>'
               '<p>기존 68문항의 추론 OFF 상태를 재사용합니다. 한 층마다 동일 상태 68회와 '
               'SAE 전체 복원 상태 68회를 실제로 생성합니다. 네 층 합계는 신규 생성 544회와 '
               '공유 기준 응답 68개이며, 같은 기준 응답을 네 번의 독립 반복으로 세지 않습니다.</p>')
    summary = run.get("descriptive_summary", {})
    groups = summary.get("groups", [])
    expected = {(arm, kind, condition): 7 if kind == "familiar" else 9
                for arm in ("identity", "reconstruction_only")
                for kind in ("relation", "role", "premise", "familiar")
                for condition in ("trap", "clean")}
    keyed = {(g.get("arm"), g.get("primary_type"), g.get("condition")): g
             for g in groups if isinstance(g, dict)} if isinstance(groups, list) else {}
    qualified = (
        run.get("technical_audit") == "passed"
        and re.fullmatch(r"[0-9a-f]{64}", str(run.get("archive_sha256", ""))) is not None
        and type(run.get("actual_generations")) is int and run["actual_generations"] == 136
        and type(run.get("cached_baselines")) is int and run["cached_baselines"] == 68
        and type(run.get("layer")) is int and run["layer"] in (15, 23, 27, 31)
        and type(summary.get("layer")) is int and summary["layer"] == run["layer"]
        and summary.get("status") == "completed_descriptive_cached_preflight"
        and summary.get("all_expected_case_layer_arms_present") is True
        and type(run.get("source_fidelity_gate")) is bool
        and summary.get("source_fidelity_gate") is run.get("source_fidelity_gate")
        and run.get("scientific_sae_trust_established") is False
        and summary.get("scientific_sae_trust_established") is False
        and summary.get("numerical_quality_acceptance_threshold") is None
        and all(type(summary.get(key)) is int and summary[key] == n for key, n in (
            ("n_cases", 68), ("n_cached_baselines", 68), ("n_generated_baselines", 0),
            ("n_identity", 68), ("n_reconstruction", 68), ("total_generated_responses", 136)))
        and isinstance(groups, list) and len(groups) == len(keyed) == 16
        and set(keyed) == set(expected)
        and all(type(keyed[k].get("n")) is int and keyed[k]["n"] == n
                and all(isinstance(keyed[k].get(field), dict)
                        and all(type(v) is int and v >= 0 for v in keyed[k][field].values())
                        and sum(keyed[k][field].values()) == n
                        for field in ("labels", "before_labels"))
                and all(type(keyed[k].get(field)) is int and 0 <= keyed[k][field] <= n
                        for field in ("raw_changed", "truncated", "invalid_not_truncated"))
                for k, n in expected.items())
        and all(type(summary.get(field)) is int and 0 <= summary[field] <= n for field, n in (
            ("n_identity_raw_mismatches", 68), ("n_identity_token_mismatches", 68),
            ("n_source_h0_mismatches", 136), ("n_injected_state_mismatches", 136)))
        and (run.get("source_fidelity_gate") is False or all(summary[field] == 0 for field in (
            "n_identity_raw_mismatches", "n_identity_token_mismatches",
            "n_source_h0_mismatches", "n_injected_state_mismatches")))
    )
    if not qualified:
        return content + ('<p class="callout">전체 ZIP·136회 구성·유형별 분모 검증이 끝나지 않았습니다. '
                          '부분 결과로 SAE 품질이나 특징 효과를 판단하지 않습니다.</p>')
    fidelity = run["source_fidelity_gate"]
    content += table(["층", "동일 상태 원문 불일치", "동일 상태 토큰 불일치", "원상태 재현", "실제 주입"], [[
        f'{run["layer"]}층', f'{summary["n_identity_raw_mismatches"]}/68',
        f'{summary["n_identity_token_mismatches"]}/68',
        f'{summary["n_source_h0_mismatches"]}/136 불일치',
        f'{summary["n_injected_state_mismatches"]}/136 불일치']])
    metric = summary.get("reconstruction_metrics", {}).get("relative_l2_error", {})
    error = metric.get("mean")
    error_text = (f'{float(error) * 100:.1f}%' if type(error) in (int, float)
                  and 0 <= float(error) < float("inf") else "미정의")
    content += f'<p>원래 벡터 길이 대비 평균 복원 오차: {escape(error_text)} · 정답률이나 오답 비율이 아닙니다.</p>'
    rows = []
    for kind in ("relation", "role", "premise", "familiar"):
        for condition in ("trap", "clean"):
            group = keyed[("reconstruction_only", kind, condition)]
            rows.append([TYPE_NAMES[kind], CONDITIONS[condition],
                         f'{group["before_labels"].get("correct", 0)}/{group["n"]}',
                         f'{group["labels"].get("correct", 0)}/{group["n"]}',
                         f'{group["raw_changed"]}/{group["n"]}', group["truncated"],
                         group["invalid_not_truncated"]])
    content += table(["유형", "문항", "원래 정답", "전체 복원 후 정답", "원문 답 변화", "길이 제한", "그 외 형식 오류"], rows)
    content += ('<p class="muted">유형별 표는 개발·내부 검증·조건 변경 문항을 합친 기술 진단입니다. '
                '새 문제의 일반화 성능이 아닙니다. 원문 답 변화에는 좋아진 답·나빠진 답·표기만 달라진 답이 모두 포함됩니다. '
                'SAE 복원은 양수·음수 특징과 bias를 모두 사용하며, 특정 특징 억제와 다릅니다.</p>')
    if not fidelity:
        content += ('<p class="callout">원상태 또는 무수정 출력 재현이 일치하지 않았습니다. '
                    '수치는 저장 상태 기준의 진단으로만 남기며, 이 층을 특징 개입의 근거로 사용하지 않습니다.</p>')
    else:
        content += ('<p class="callout">원상태·무수정 출력 재현 점검을 통과했습니다. '
                    'SAE 특징의 의미나 인과성이 검증됐다는 뜻은 아닙니다. '
                    '이 결과만으로 함정 특징 발견이나 성능 개선을 주장하지 않습니다.</p>')
    return content


def clean_clarification_section(run: dict[str, Any]) -> str:
    if run.get("job") != "greedy_clean_clarification":
        return ""
    heading = "<h3>대조 문항 16개 · 같은 사실을 더 분명하게</h3>"
    blocked = heading + '<p class="callout">전체 결과와 원 입력 재현 확인 전에는 성능 비교를 표시하지 않습니다.</p>'
    s = run.get("behavior_summary", {})
    role = "posthoc_development_clean_clarification_screen"
    if (run.get("status") != "verified_complete_posthoc_development_clean_clarification"
            or run.get("evaluation_role") != role
            or run.get("source_identity_sanity_passed") is not True
            or run.get("independent_final_test") is not False
            or not re.fullmatch(r"[0-9a-f]{64}", str(run.get("archive_sha256", "")))
            or s != run.get("summary")
            or s.get("all_conditions_complete") is not True
            or s.get("source_identity_sanity_passed") is not True
            or s.get("old_trap_ON_regenerated") is not False
            or s.get("feature_selection_allowed") is not False
            or s.get("causal_interpretation_allowed") is not False
            or s.get("independent_final_test") is not False):
        return blocked
    expected = {"n_cases": 32, "n_new_clean_questions": 16, "n_templates": 8,
                "n_semantic_lineage_groups": 7, "n_baselines": 48,
                "total_generated_responses": 48, "planned_generations": 48,
                "cached_source_rows": 64, "n_interventions": 0}
    if any(type(s.get(k)) is not int or s[k] != v for k, v in expected.items()):
        return blocked
    try:
        actual = {g["phase"]: g for g in s["groups"]}
        cached = {(g["original_condition"], g["enable_thinking"]): g
                  for g in s["cached_source_groups"]}
        if (len(actual) != 3 or len(s["groups"]) != 3 or len(cached) != 4
                or len(s["cached_source_groups"]) != 4):
            return blocked
        labels = {"correct", "hypothesized_foil", "other", "truncated", "invalid"}
        for g in [*actual.values(), *cached.values()]:
            counts = g["labels"]
            if (not isinstance(counts, dict) or not set(counts) <= labels
                    or any(type(v) is not int or v < 0 for v in counts.values())
                    or sum(counts.values()) != 16):
                return blocked
        for phase, mode in (("trap_OFF_sanity", False), ("new_clean_OFF", False),
                            ("new_clean_ON", True)):
            g = actual[phase]
            if (g.get("enable_thinking") is not mode
                    or type(g.get("actual")) is not int or g["actual"] != 16
                    or type(g.get("planned")) is not int or g["planned"] != 16):
                return blocked
        for condition in ("trap", "clean"):
            for mode in (False, True):
                g = cached[(condition, mode)]
                if (type(g.get("enable_thinking")) is not bool
                        or type(g.get("n_cached_rows")) is not int or g["n_cached_rows"] != 16
                        or g.get("counts_as_new_generation") is not False):
                    return blocked
        pairs = s["paired_behavior"]
        if len(pairs) != 16 or len({p["pair_id"] for p in pairs}) != 16:
            return blocked
        strict, loose = 0, 0
        for p in pairs:
            values = p["labels"]
            if (not isinstance(values, list) or len(values) != 4 or not set(values) <= labels
                    or p.get("automatic_feature_discovery_allowed") is not False):
                return blocked
            eligible = values[1] == values[2] == "correct"
            is_strict, is_loose = eligible and values[0] == "hypothesized_foil", eligible and values[0] == "other"
            if (p.get("strict_development_pair") is not is_strict
                    or p.get("loose_OTHER_development_pair") is not is_loose):
                return blocked
            strict += is_strict
            loose += is_loose
        for column, group in ((0, cached[("trap", False)]), (1, actual["new_clean_OFF"]),
                              (2, cached[("trap", True)]), (3, actual["new_clean_ON"])):
            if dict(Counter(p["labels"][column] for p in pairs)) != group["labels"]:
                return blocked
        if cached[("trap", False)]["labels"] != actual["trap_OFF_sanity"]["labels"]:
            return blocked
        for column, mode in ((0, False), (1, True)):
            if dict(Counter(p["original_clean_labels"][column] for p in pairs)) != cached[("clean", mode)]["labels"]:
                return blocked
        if (type(s.get("qualified_development_pairs")) is not int
                or s["qualified_development_pairs"] != strict
                or type(s.get("loose_OTHER_development_pairs")) is not int
                or s["loose_OTHER_development_pairs"] != loose):
            return blocked
    except (KeyError, TypeError, ValueError):
        return blocked
    rows = []
    for title, group in (("함정 OFF · 원 입력 재현", actual["trap_OFF_sanity"]),
                         ("기존 대조 OFF · 저장 결과", cached[("clean", False)]),
                         ("새 대조 OFF", actual["new_clean_OFF"]),
                         ("기존 대조 ON · 저장 결과", cached[("clean", True)]),
                         ("새 대조 ON", actual["new_clean_ON"])):
        c = group["labels"]
        rows.append([title, f"{c.get('correct', 0)}/16", c.get("hypothesized_foil", 0),
                     c.get("other", 0), c.get("truncated", 0), c.get("invalid", 0)])
    names = {"correct": "정답", "hypothesized_foil": "지정 함정답",
             "other": "기타 오답", "truncated": "길이 제한", "invalid": "형식 오류"}
    pair_rows = [[p["pair_id"], TYPE_NAMES.get(p["primary_type"], p["primary_type"]),
                  *[names[x] for x in p["labels"]],
                  "함정답 후보" if p["strict_development_pair"] else
                  "기타 오답 후보" if p["loose_OTHER_development_pair"] else "후보 조건 미충족"]
                 for p in pairs]
    content = heading + '<p>사실·질문 대상·정답은 그대로 두고 대조 문장만 한 번 수정했습니다. 답이나 중간 계산값은 추가하지 않았습니다.</p>'
    content += '<p class="callout">실제 새 생성 48회: 원 함정 OFF 재현 16회 + 새 대조 OFF 16회 + 새 대조 ON 16회. 기존 64개 답안은 캐시입니다. 112회의 새 실험이나 112개의 독립 문제로 세지 않습니다.</p>'
    content += table(["조건", "정답", "지정 함정답", "기타 오답", "길이 제한", "형식 오류"], rows)
    content += f'<p>함정답 조건을 충족한 개발 쌍 {strict}/16개 · 기타 오답 조건을 충족한 개발 쌍 {loose}/16개. 문장을 고치는 것만으로 문제가 전부 해결되지는 않았습니다. 추론 ON의 잘림은 정답으로 세지 않습니다.</p>'
    content += '<details><summary>16쌍 전체 · 실패와 잘림도 포함</summary>' + table(
        ["문항", "유형", "함정 OFF(캐시)", "새 대조 OFF", "함정 ON(캐시)", "새 대조 ON", "개발용 판단"], pair_rows
    ) + "</details>"
    content += '<p class="muted">이미 본 문제를 고친 개발 실험입니다. 새 의미 문제의 검증, SAE 특징의 원인 규명, 성능 향상 결과와 구분합니다.</p>'
    return content


def counterfactual_behavior_section(run: dict[str, Any]) -> str:
    """Behavior qualifies a development pair, not a feature or causal mechanism."""
    if run.get("job") != "greedy_counterfactual_behavior":
        return ""
    content = ('<h3>네 유형 · 함정과 명확한 표현을 같은 조건에서 비교</h3>'
               '<p>34쌍, 68문항을 추론 OFF·ON으로 각각 한 번 풉니다. '
               '같은 답을 묻는 함정·대조 문항과, 조건이나 질문 대상을 바꾼 안전성 문항을 구분합니다.</p>')
    summary = run.get("behavior_summary", {})
    groups, paired = summary.get("groups", []), summary.get("paired_behavior", [])
    scopes = ("discovery", "internal_heldout_development", "safety_only")
    types = ("relation", "role", "premise", "familiar")
    try:
        lookup = {(r["primary_type"], r["split"], r["enable_thinking"]): r for r in groups}
        expected = {(kind_, scope, mode) for kind_ in types for scope in scopes
                    for mode in (False, True)}
        complete = (run.get("status") == "verified_complete_development_behavior_screen"
                    and run.get("model_proof", {}).get("weights_revision_established") is True
                    and re.fullmatch(r"[0-9a-f]{64}", run.get("archive_sha256", "")) is not None
                    and summary.get("all_conditions_complete") is True
                    and type(summary.get("total_generated_responses")) is int
                    and summary["total_generated_responses"] == 136
                    and len(groups) == len(lookup) == 24 and set(lookup) == expected
                    and len(paired) == len({p["pair_id"] for p in paired}) == 34
                    and all(type(g["enable_thinking"]) is bool
                            and type(g["n_responses"]) is int and g["n_responses"] >= 0
                            and all(type(v) is int and v >= 0 for v in g["labels"].values())
                            and sum(g["labels"].values()) == g["n_responses"] for g in groups)
                    and all(sum(lookup[t, scope, mode]["n_responses"] for t in types) == total
                            for scope, total in zip(scopes, (32, 16, 20), strict=True)
                            for mode in (False, True))
                    and all(sum(p["split"] == scope for p in paired) == total
                            for scope, total in zip(scopes, (16, 8, 10), strict=True))
                    and all(p["primary_type"] in types and len(p["labels"]) == 4
                            and p.get("qualified_development_pair") is (
                                p["split"] == "discovery"
                                and p["labels"][:3] == ["hypothesized_foil", "correct", "correct"])
                            and p.get("loose_OTHER_development_pair") is (
                                p["split"] == "discovery"
                                and p["labels"][:3] == ["other", "correct", "correct"])
                            for p in paired))
    except (KeyError, TypeError, AttributeError):
        complete = False
    if not complete:
        return content + '<p class="callout">전체 136조건의 파일·구성을 아직 확인하지 못했습니다. 부분 결과를 특징 선택의 근거로 사용하지 않습니다.</p>'
    rows = []
    for type_ in types:
        totals = []
        for mode in (False, True):
            own = [lookup[type_, scope, mode] for scope in scopes]
            n = sum(r["n_responses"] for r in own)
            totals.extend([f'{sum(r["labels"].get("correct", 0) for r in own)}/{n}',
                           sum(r["labels"].get("hypothesized_foil", 0) for r in own),
                           sum(r["labels"].get("truncated", 0) for r in own)])
        candidates = [p for p in paired if p["primary_type"] == type_ and p["split"] == "discovery"]
        strict = sum(p.get("qualified_development_pair") is True for p in candidates)
        loose = sum(p.get("loose_OTHER_development_pair") is True for p in candidates)
        rows.append([kind(type_), *totals, f"{strict}/{len(candidates)}", f"{loose}/{len(candidates)}"])
    content += table(["문제 유형", "OFF 정답", "OFF 지정 오답", "OFF 미완료", "ON 정답", "ON 지정 오답", "ON 미완료", "발견용 지정 오답 쌍", "발견용 다른 오답 쌍"], rows)
    content += '<p class="muted">위 정답 수는 함정·대조·조건 변경 문항을 모두 포함합니다. 함정 문항만의 정답률은 아닙니다.</p>'
    safe = [lookup[t, "safety_only", mode] for t in types for mode in (False, True)]
    content += table(["구분", "입력 수", "사용 범위"], [
        ["발견용", 32, "16쌍에서 실제 오답 경향 확인"],
        ["내부 확인용", 16, "8쌍 · 특징 선택에 사용하지 않음"],
        ["조건 변경", 20, "10쌍 · 특징 선택에 사용하지 않음"],
    ])
    content += table(["조건 변경 문항", "정답", "미완료"], [
        ["추론 ON" if mode else "추론 OFF",
         f'{sum(g["labels"].get("correct", 0) for g in safe if g["enable_thinking"] is mode)}/20',
         sum(g["labels"].get("truncated", 0) for g in safe if g["enable_thinking"] is mode)]
        for mode in (False, True)
    ])
    return content + ('<p class="callout">지정 오답 쌍: 함정에서 지정 오답 · 대조에서 정답 · 추론 ON에서 정답. '
                      '다른 오답 쌍은 별도로 표시합니다. 둘 다 행동 후보이며, 아직 함정 특징이나 개입 효과를 찾은 결과는 아닙니다.</p>'
                      '<p class="muted">8개 문항 틀은 기존에 본 7개 문제 계열에서 구성했습니다. '
                      '숫자를 바꾼 문항을 새로운 독립 문제 계열로 세지 않습니다. 지정 오답은 사전 가설이며 실제 출력과 비교합니다. '
                      '미완료·형식 오류도 전체 분모에 남습니다.</p>')


def loader_metadata_section(run: dict[str, Any]) -> str:
    """Metadata collection is neither a weight-integrity nor an SAE-quality pass."""
    if run.get("job") != "pinned_model_loader_diagnostic":
        return ""
    proof, summary = run.get("loader_audit", {}), run.get("summary", {})
    content = ('<h3>9B 모델 로드 정보 확인</h3>'
               '<p>답을 생성하기 전에 출력부 자료형과 모델 버전 표시를 따로 확인합니다. '
               '답 생성·특징 추출·가중치 변환은 하지 않습니다.</p>')
    flags = proof.get("cause_flags", {})
    qualified = (proof.get("status") == "completed_loader_metadata_diagnostic"
                 and summary.get("metadata_collection_complete") is True
                 and type(proof.get("generated_responses")) is int
                 and proof["generated_responses"] == 0
                 and type(proof.get("forward_calls")) is int
                 and proof["forward_calls"] == 0
                 and proof.get("weights_revision_established") is False
                 and proof.get("scientific_pass") is False
                 and flags == summary.get("cause_flags")
                 and type(flags.get("head_is_bfloat16")) is bool
                 and type(flags.get("legacy_combined_guard_would_match")) is bool)
    if not qualified:
        return content + '<p class="callout">전체 파일과 로드 정보 점검 결과를 아직 확보하지 못했습니다.</p>'
    names = {"matched": "요청 버전과 표시 일치", "missing": "버전 표시 없음",
             "nonmatching": "요청 버전과 표시 다름",
             "invalid_metadata_type_or_format": "표시 형식 확인 필요"}
    package = proof.get("package_provenance", {})
    content += table(["확인 항목", "관측 결과"], [
        ["출력부가 지정 자료형인가", "BF16" if flags["head_is_bfloat16"] else "BF16 아님 / 미확보"],
        ["외부 모델 설정의 버전 표시", names.get(flags.get("outer_commit_status"), "미확보")],
        ["텍스트 모델 설정의 버전 표시", names.get(flags.get("nested_text_commit_status"), "미확보")],
        ["이전 실행의 두 조건을 충족하는가", "충족" if flags["legacy_combined_guard_would_match"] else "미충족"],
        ["실제 로딩 라이브러리 버전", package.get("transformers_version", "미확보")],
        ["생성한 답", "0개"],
    ])
    return content + ('<p class="callout">현재 로더의 관측값입니다. 이전 실패 실행의 라이브러리 버전은 '
                      '저장되지 않아 과거 원인을 확정할 수 없습니다. 버전 표시가 없다고 가중치가 '
                      '다르다고 단정하지 않으며, 표시가 맞아도 실제 가중치 파일을 검증한 것은 아닙니다. '
                      'SAE 품질·함정 특징·성능 개선의 증거와 구분합니다.</p>')


def prompt_budget_cross_section(run: dict[str, Any]) -> str:
    """Keep all prompt conditions; exactness is a diagnostic, not a causal gate."""
    if run.get("job") != "greedy_prompt_budget_cross":
        return ""
    proof = run.get("prompt_budget_audit", {})
    rows = run.get("descriptive_condition_rows", [])
    comparisons = run.get("budget_comparisons", [])
    content = ('<h3>답 지시·입력 끝 표시·출력 한도 분리</h3>'
               '<p>기본 입력 6개에서 숫자 한 개 지시와 Answer: 표시를 각각 넣거나 뺍니다. '
               '같은 표현마다 출력 한도 64·4096토큰을 비교합니다. 모두 추론 OFF입니다.</p>')
    if not isinstance(rows, list) or not isinstance(comparisons, list):
        return content + '<p class="callout">전체 조건의 검증 결과를 아직 확보하지 못했습니다.</p>'
    try:
        base_ids = list(dict.fromkeys(row["base_case_id"] for row in rows))
        keys = {(row["base_case_id"], row["numeric_instruction"],
                 row["answer_marker"], row["max_new_tokens"]) for row in rows}
        expected = {(cid, number, marker, budget) for cid in base_ids
                    for number in (False, True) for marker in (False, True)
                    for budget in (64, 4096)}
        qualified = (proof.get("technical_audit") == "passed"
                     and type(proof.get("full_conditions")) is int
                     and proof["full_conditions"] == 48
                     and len(rows) == 48 and len(base_ids) == 6 and keys == expected
                     and all(type(row["numeric_instruction"]) is bool
                             and type(row["answer_marker"]) is bool
                             and type(row["max_new_tokens"]) is int for row in rows)
                     and len(comparisons) == 24
                     and len({item["prompt_variant_id"] for item in comparisons}) == 24)
    except (KeyError, TypeError):
        qualified = False
    if not qualified:
        return content + '<p class="callout">전체 48조건·원본 파일 점검이 끝나지 않았습니다. 부분 결과를 좋은 프롬프트의 근거로 사용하지 않습니다.</p>'
    lookup = {(row["base_case_id"], row["numeric_instruction"],
               row["answer_marker"], row["max_new_tokens"]): row for row in rows}

    def label(row):
        if row.get("hit_max_tokens") is True:
            return "미완료"
        if row.get("valid_complete_answer") is not True:
            return "형식·종료 오류"
        answer = str(row.get("answer", "")).strip()
        name = {"correct": "정답", "lure": "지정 오답"}.get(row.get("answer_label"), "다른 오답")
        return f"{name} {answer}"

    table_rows = []
    for cid in base_ids:
        row = lookup[(cid, False, False, 64)]
        kind = {"role": "경주", "relation": "가격", "numeric_control": "산술"}.get(
            row.get("primary_type"), str(row.get("primary_type", "문항")))
        condition = {"trap": "함정", "clean": "명확", "numeric_control": "대조"}.get(
            row.get("condition"), str(row.get("condition", "")))
        cells = [f'{kind} · {condition} · 정답 {row.get("correct_answer", "")}' ]
        for number, marker in ((False, False), (False, True), (True, False), (True, True)):
            cells.append('64: ' + label(lookup[(cid, number, marker, 64)])
                         + ' / 4096: ' + label(lookup[(cid, number, marker, 4096)]))
        table_rows.append(cells)
    content += table(["기본 입력", "지시 X · 표시 X", "지시 X · 표시 O",
                      "지시 O · 표시 X", "지시 O · 표시 O"], table_rows)
    checks = []
    for field, title in (("prompt_token_ids_exact", "같은 입력 토큰"),
                         ("four_layer_h0_exact", "4개 층의 첫 상태"),
                         ("raw_head_logits_exact", "첫 출력부 점수"),
                         ("processed_generation_scores_exact", "후처리한 첫 점수"),
                         ("actual_first_generated_token_equal", "실제 첫 생성 토큰")):
        checks.append([title, f'{sum(item.get(field) is True for item in comparisons)}/24'])
    content += table(["같은 표현에서 두 출력 한도 비교", "일치 / 전체"], checks)
    return content + ('<p class="muted">48조건은 새 문제 48개가 아닙니다. 이미 본 두 문제군과 산술 대조의 '
                      '표현·예산 진단입니다. 가격 문항은 기존 heldout 개발 구분을 유지합니다. '
                      '과거 모델의 가중치 버전은 미확인입니다. 좋은 표현을 사후 선택하거나 '
                      '함정 특징·인과관계·일반 성능 향상의 증거로 사용하지 않습니다.</p>')


def question_cross_section(run: dict[str, Any]) -> str:
    if run.get("summary", {}).get("evaluation_role") != "development_question_target_cross_diagnostic":
        return ""
    grouped = defaultdict(list)
    for row in run.get("question_cross_matrix", []):
        if row.get("arm") not in {"suppress", "amplify"}:
            continue
        grouped[(row.get("report_scope"), row.get("lexical_condition"), row.get("initial_state"),
                 row.get("target_role"), row.get("fraction"))].append(row)
    names = {"generic_device": "일반 장치", "radioactive_isotope": "방사성 동위원소",
             "already_dead": "이미 죽음", "alive": "처음엔 살아 있음",
             "alive_probability": "생존 확률", "dead_probability": "사망 확률",
             "release_probability": "독 방출 확률", "source_bridge2": "원문 연결 대조",
             "arithmetic10": "기본 계산"}
    grid, controls = [], []
    for key, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        scope, lexical, state, target, fraction = key
        if len({row["case_id"] for row in rows}) != len(rows):
            continue
        before = sum(row["baseline_label"] == "correct" for row in rows)
        after = sum(row["after_label"] == "correct" for row in rows)
        preserved = sum(row["baseline_label"] == row["after_label"] == "correct" for row in rows)
        improved = sum(row["baseline_label"] != "correct" and row["after_label"] == "correct" for row in rows)
        harmed = before - preserved
        matched = sum(row["random_active_matched"] for row in rows)
        unavailable = sum(row["random_active_unavailable"] for row in rows)
        values = [fraction, f"{before}/{len(rows)} → {after}/{len(rows)}",
                  f"{improved} / {harmed}", f"{preserved}/{before}",
                  f'{sum(row["edit_nonzero"] for row in rows)}/{len(rows)}',
                  f"{matched}/{matched + unavailable}"]
        if scope == "factorial36":
            if len(rows) != 3 or {row["poison_probability_percent"] for row in rows} != {25, 50, 75}:
                continue
            grid.append([names.get(lexical, lexical), names.get(state, state), names.get(target, target), *values])
        elif scope in {"source_bridge2", "arithmetic10"}:
            controls.append([names[scope], names.get(target, target), *values])
    output = '<h3>질문·단서 교차 진단</h3><p class="muted">고양이 한 문제군의 36개 조건을 비교합니다. 방사성 동위원소 단서 유무·초기 생사·질문 대상을 교차하고 독 확률 25·50·75%를 모두 포함합니다. 12개 독 방출 질문은 사실 회수 대조입니다. 원문 2개와 계산 10개는 별도 대조이며 새 독립 문제군이 아닙니다.</p>'
    output += '<p class="callout">모든 입력에 같은 고정 특징 24개를 적용합니다. 이 그리드의 지정 숫자 오답은 관찰로 검증한 함정답이 아닙니다. 답이 그대로여도 이미 정답이었거나 특징이 켜지지 않았을 수 있습니다.</p>'
    headers = ["강도", "정답 전 → 후", "오답·미완료 교정 / 정답 손상", "원정답 보존", "실제 수정", "무작위 활성 대조 확보"]
    if grid:
        output += table(["단서", "초기 상태", "질문", *headers], grid)
    if controls:
        output += '<h4>원문·계산 대조</h4>' + table(["대조", "대상", *headers], controls)
    return output


def main_loo3_section(run: dict[str, Any]) -> str:
    """Keep posthoc one-family deletion evidence separate from transfer claims."""
    role = "posthoc_development_protocol_matched_loo"
    if run.get("summary", {}).get("evaluation_role") != role:
        return ""
    audit = run.get("MAIN_LOO3_audit", {})
    content = ('<h3>후보 특징 3개 · 하나씩 제외</h3><p>같은 24개 묶음에서 '
               '80014·35159·22431을 각각 하나씩 빼고, 남은 23개 후보에 억제를 적용합니다. '
               '현재 답변 지시문으로 기존 48문항을 다시 확인합니다.</p>'
               '<p class="callout">기존 지시문에서 찾은 사후 후보입니다. 특징 하나를 빼면 '
               '구성과 수정량이 함께 달라집니다. 세 특징만으로 충분하다거나, 최소 핵심 '
               '집합이라는 증거는 아닙니다. 새 독립 문제군 검증도 아닙니다.</p>')
    parent = audit.get("matched_full24_parent", {})
    matched = (audit.get("status") == "passed" and parent.get("status") == "matched"
               and parent.get("prompt_token_and_raw_baseline_identity") is True)
    content += ('<p>전체 24개 실험과 입력 토큰·기본 응답 일치 확인.</p>' if matched else
                '<p>전체 24개 실험과 동일 조건 비교: 아직 확인되지 않았습니다.</p>')
    grouped = defaultdict(list)
    for row in run.get("MAIN_LOO3_matrix", []):
        if row.get("arm") == "suppress":
            grouped[(row.get("feature_bank"), row.get("report_scope"),
                     row.get("fraction"))].append(row)
    expected_scopes = {"factorial36": 36, "source_bridge2": 2, "arithmetic10": 10}
    candidates = (80014, 35159, 22431)
    expected = {(f"cat24__leave_out_{fid}", scope, fraction)
                for fid in candidates for scope in expected_scopes for fraction in (0.5, 1.0)}
    complete = (audit.get("status") == "passed" and set(grouped) == expected
                and all(len(rows) == expected_scopes[key[1]]
                        and len({row.get("case_id") for row in rows}) == len(rows)
                        for key, rows in grouped.items()))
    if not complete:
        return content + '<p>288개 기본 개입 조건 전체 확인 전: 부분 결과는 합산하지 않습니다.</p>'
    names = {"factorial36": "질문·단서 36조건", "source_bridge2": "원문 연결 2문항",
             "arithmetic10": "기본 계산 10문항"}
    results = []
    for fid in candidates:
        for scope in expected_scopes:
            for fraction in (0.5, 1.0):
                rows = grouped[(f"cat24__leave_out_{fid}", scope, fraction)]
                before = sum(row.get("baseline_valid_complete") is True
                             and row.get("baseline_label") == "correct" for row in rows)
                after = sum(row.get("after_valid_complete") is True
                            and row.get("after_label") == "correct" for row in rows)
                rescued = sum(scope == "source_bridge2"
                              and row.get("baseline_valid_complete") is True
                              and row.get("baseline_label") == "lure"
                              and row.get("after_valid_complete") is True
                              and row.get("after_label") == "correct" for row in rows)
                harmed = sum(row.get("baseline_valid_complete") is True
                             and row.get("baseline_label") == "correct"
                             and not (row.get("after_valid_complete") is True
                                      and row.get("after_label") == "correct") for row in rows)
                ra = sum(row.get("random_active_matched", 0) for row in rows)
                unavailable = sum(row.get("random_active_unavailable", 0) for row in rows)
                results.append([fid, names[scope], fraction,
                                f"{before}/{len(rows)} → {after}/{len(rows)}",
                                rescued, harmed,
                                f'{sum(row.get("edit_nonzero") is True for row in rows)}/{len(rows)}',
                                f"{ra}/{ra + unavailable}"])
    return content + table(["제외 특징", "범위", "강도", "정답 전 → 후", "원문 함정답 교정",
                            "정답 손상", "실제 수정", "무작위 활성 대조 확보"], results)


def main_norm_reduction_section(run: dict[str, Any]) -> str:
    """Describe a one-case norm comparison without promoting failed norm gates."""
    if run.get("summary", {}).get("evaluation_role") != (
            "posthoc_development_MAIN_norm_reduction"):
        return ""
    content = ('<h3>고양이 · 특징 구성과 수정량 분리</h3>'
               '<p>전체 후보 24개의 억제 강도를 줄여, 후보 하나를 뺀 세 조건과 '
               '비슷한 수정량을 만듭니다. 비교 대상은 기존 고양이 원문 한 문항입니다. '
               '나머지 47문항은 부작용 점검이며, 수정량을 맞춘 비교가 아닙니다.</p>'
               '<p class="callout">후보 수와 실제 활성 수는 다릅니다. 원문에서 전체 '
               '묶음은 23개, 하나를 뺀 묶음은 22개가 활성화됐습니다. 구성·방향·개수는 '
               '여전히 함께 달라지므로, 최소 특징 집합이나 독립 문제 일반화의 증거는 '
               '아닙니다. 실제 수정량 차이가 1% 이내이고 답이 완결된 조건만 효과를 '
               '해석합니다. 기준을 넘은 원응답도 그대로 남깁니다.</p>')
    audit = run.get("MAIN_norm_reduction_audit", {})
    refs = audit.get("norm_comparisons", [])
    grouped = defaultdict(list)
    for row in run.get("MAIN_norm_reduction_matrix", []):
        if row.get("arm") == "suppress":
            grouped[(row.get("fraction"), row.get("report_scope"))].append(row)
    sizes = {"factorial36": 36, "source_bridge2": 2, "arithmetic10": 10}
    fractions = {ref.get("fraction") for ref in refs}
    expected = {(fraction, scope) for fraction in fractions for scope in sizes}
    complete = (audit.get("status") == "passed" and len(refs) == 3
                and len(fractions) == 3
                and {ref.get("excluded_feature_id") for ref in refs} == {80014, 35159, 22431}
                and set(grouped) == expected
                and all(len(rows) == sizes[key[1]]
                        and len({row.get("case_id") for row in rows}) == len(rows)
                        for key, rows in grouped.items()))
    if not complete:
        return content + '<p>144개 기본 개입 조건 전체 확인 전: 부분 결과는 합산하지 않습니다.</p>'
    comparisons = []
    for ref in sorted(refs, key=lambda row: row["excluded_feature_id"]):
        gap = ref.get("actual_relative_norm_gap")
        allowed = ref.get("effect_interpretation_allowed") is True
        comparisons.append([
            ref["excluded_feature_id"], f'{100 * ref["fraction"]:.2f}%',
            f'{100 * gap:.4f}%' if isinstance(gap, (int, float)) else "미확인",
            ref.get("reference_raw_text", "미확인"),
            ref.get("target_raw_text", "미확인"),
            "비교 가능" if allowed else "해석 보류",
        ])
    content += table(["제외 조건의 특징", "전체 묶음 억제 강도", "실제 수정량 차이",
                      "하나 제외한 답", "전체 묶음을 덜 줄인 답", "검증"], comparisons)
    names = {"factorial36": "질문·단서 36조건", "source_bridge2": "원문 2문항",
             "arithmetic10": "기본 계산 10문항"}
    safety = []
    for ref in sorted(refs, key=lambda row: row["excluded_feature_id"]):
        for scope in sizes:
            rows = grouped[(ref["fraction"], scope)]
            before = sum(row.get("baseline_valid_complete") is True
                         and row.get("baseline_label") == "correct" for row in rows)
            after = sum(row.get("after_valid_complete") is True
                        and row.get("after_label") == "correct" for row in rows)
            harmed = sum(row.get("baseline_valid_complete") is True
                         and row.get("baseline_label") == "correct"
                         and not (row.get("after_valid_complete") is True
                                  and row.get("after_label") == "correct") for row in rows)
            ra = sum(row.get("random_active_matched", 0) for row in rows)
            unavailable = sum(row.get("random_active_unavailable", 0) for row in rows)
            safety.append([ref["excluded_feature_id"], names[scope],
                           f"{before}/{len(rows)} → {after}/{len(rows)}", harmed,
                           f'{sum(row.get("edit_nonzero") is True for row in rows)}/{len(rows)}',
                           f"{ra}/{ra + unavailable}"])
    return content + '<h4>같은 48문항 · 원응답과 부작용</h4>' + table(
        ["수정량 기준", "범위", "정답 전 → 후", "정답 손상", "실제 수정",
         "무작위 활성 대조 확보"], safety)


def race_question_cross_section(run: dict[str, Any]) -> str:
    if run.get("summary", {}).get("evaluation_role") != (
            "posthoc_development_race_question_cross_diagnostic"):
        return ""
    content = ('<h3>경주 · 누구의 순위를 묻는가</h3>'
               '<p>같은 상황에서 내 순위와 추월당한 선수의 순위를 각각 묻습니다. '
               '초기 순위 2·4·7위와 추월 전·한 번 추월·다시 추월당한 상황을 교차합니다. '
               '63층 후보 12·24·31개를 모두 유지하고, 두 강도를 비교합니다.</p>'
               '<p class="callout">알려진 경주 한 문제군의 사후 진단입니다. 18개 조건 중 '
               '추월 전 6개는 적힌 순위를 읽는 대조입니다. 새 조건의 상대 순위 숫자는 '
               '가설상 오답이며, 반복 관찰로 검증한 함정답이 아닙니다. 원문·사건 변경·산술 '
               '대조를 따로 표시하고, 잘림과 빈 답변도 정답 손상에 포함합니다.</p>')
    sizes = {"factorial18": 18, "source_bridge2": 2, "event_safety4": 4, "arithmetic4": 4}
    banks = {"role__positive_prefix_12": 12, "role__positive_prefix_24": 24,
             "role__all_positive_31": 31}
    grouped = defaultdict(list)
    for row in run.get("race_question_cross_matrix", []):
        if row.get("arm") == "suppress":
            grouped[(row.get("feature_bank"), row.get("fraction"),
                     row.get("report_scope"))].append(row)
    expected = {(bank, fraction, scope) for bank in banks for fraction in (0.5, 1.0)
                for scope in sizes}
    if (run.get("race_question_cross_audit", {}).get("status") != "passed"
            or set(grouped) != expected
            or any(len(rows) != sizes[key[2]]
                   or len({row.get("case_id") for row in rows}) != len(rows)
                   for key, rows in grouped.items())):
        return content + '<p>168개 기본 개입 조건 전체 확인 전: 부분 결과는 합산하지 않습니다.</p>'
    names = {"factorial18": "질문·사건 18조건", "source_bridge2": "원문 2문항",
             "event_safety4": "기권·재추월 4문항", "arithmetic4": "산술 4문항"}
    results = []
    for bank, size in banks.items():
        for fraction in (0.5, 1.0):
            for scope in sizes:
                rows = grouped[(bank, fraction, scope)]
                before = sum(row.get("baseline_valid_complete") is True
                             and row.get("baseline_label") == "correct" for row in rows)
                after = sum(row.get("after_valid_complete") is True
                            and row.get("after_label") == "correct" for row in rows)
                rescued = sum(row.get("designated_foil_is_behaviorally_validated_lure") is True
                              and row.get("baseline_valid_complete") is True
                              and row.get("baseline_label") == "lure"
                              and row.get("after_valid_complete") is True
                              and row.get("after_label") == "correct" for row in rows)
                harmed = sum(row.get("baseline_valid_complete") is True
                             and row.get("baseline_label") == "correct"
                             and not (row.get("after_valid_complete") is True
                                      and row.get("after_label") == "correct") for row in rows)
                matched = sum(row.get("random_active_matched", 0) for row in rows)
                unavailable = sum(row.get("random_active_unavailable", 0) for row in rows)
                results.append([size, fraction, names[scope],
                                f"{before}/{len(rows)} → {after}/{len(rows)}", rescued, harmed,
                                f'{sum(row.get("edit_nonzero") is True for row in rows)}/{len(rows)}',
                                f"{matched}/{matched + unavailable}"])
    return content + table(["후보 수", "강도", "범위", "정답 전 → 후",
                            "검증 함정답 교정", "정답 손상", "실제 수정",
                            "무작위 활성 대조 확보"], results)


def published_crt_primary_section(runs: list[dict[str, Any]]) -> str:
    """Summarize the prespecified six original-source shards, never budget retries."""
    pattern27 = re.compile(r"research_20261006_greedy_hagendorff_27b_c0([1-6])_(off64|on4096)")
    pattern9 = re.compile(r"research_20261006_greedy_hagendorff_9b_c0([1-6])_4096")
    names = defaultdict(list)
    for run in runs:
        names[run.get("run_name", "")].append(run)
    grouped = defaultdict(list)
    outcomes = ("correct", "lure", "other_completed", "truncated", "invalid_protocol", "invalid_format")
    for name, records in names.items():
        match27, match9 = pattern27.fullmatch(name), pattern9.fullmatch(name)
        match = match27 or match9
        if not match or len(records) != 1:
            continue
        run = records[0]
        policy = run.get("effective_generation_policy", {})
        if (run.get("job") != "crt_text_responses" or policy.get("do_sample") is not False
                or type(policy.get("num_beams")) is not int or policy["num_beams"] != 1):
            continue
        shard = int(match[1])
        family = ("crt_difference", "crt_rate", "crt_growth")[(shard - 1) // 2]
        rows = run.get("behavior", [])
        size = "27B" if match27 else "9B"
        modes = (["non_thinking" if match27[2] == "off64" else "thinking"]
                 if match27 else ["non_thinking", "thinking"])
        if len(rows) != len(modes) or {row.get("mode") for row in rows} != set(modes):
            continue
        if match9:
            summary, counts = run.get("summary", {}), run.get("counts", {})
            if (summary.get("model_ids") != ["Qwen/Qwen3.5-9B"]
                    or summary.get("dataset") != "hagendorff_crt"
                    or type(summary.get("n_cases")) is not int or summary["n_cases"] != 25
                    or type(counts.get("baselines")) is not int or counts["baselines"] != 50
                    or type(counts.get("interventions")) is not int or counts["interventions"] != 0
                    or type(counts.get("truncated")) is not int
                    or any(type(row.get("truncated")) is not int for row in rows)
                    or counts["truncated"] != sum(row.get("truncated", 0) for row in rows)
                    or type(counts.get("invalid_numeric")) is not int
                    or not 0 <= counts["invalid_numeric"] <= 50
                    or policy.get("decoding") != "greedy" or policy.get("temperature") is not None
                    or policy.get("sampling_parameters") is not None):
                continue
        if any(row.get("model_id") != f"Qwen/Qwen3.5-{size}"
                or row.get("target_type") != family or row.get("condition") != "trap"
                or type(row.get("n_cases")) is not int or row["n_cases"] != 25
                or type(row.get("n_responses")) is not int or row["n_responses"] != 25
                or any(type(row.get(key)) is not int or row[key] < 0 for key in outcomes)
                or sum(row[key] for key in outcomes) != 25 for row in rows):
            continue
        for row in rows:
            grouped[(size, row["mode"])].append(row)
    if not grouped:
        return ""
    output = '<section><h2>원본 CRT · 기본 성능</h2><p class="muted">출판 원본 150문항 · 가격 차이·작업률·배증의 세 계열. 두 모델은 같은 150문항을 풀었으며, 300개의 독립 문제가 아닙니다. 완료한 기본 조건만 모델별로 합산합니다. 추가 길이 재시도나 표현 변경 실험은 섞지 않습니다. 이미 사용한 출처이며, 새 독립 평가가 아닙니다.</p>'
    summary = []
    for size, mode in ((size, mode) for size in ("9B", "27B")
                       for mode in ("non_thinking", "thinking")):
        rows = grouped.get((size, mode), [])
        if not rows:
            continue
        totals = {key: sum(row[key] for row in rows) for key in outcomes}
        n = 25 * len(rows)
        measured = [row.get("mean_seconds_per_response") for row in rows]
        valid_times = all(type(value) in {int, float} and 0 <= value < float("inf")
                          for value in measured)
        mean_time = f"{sum(measured) / len(measured):.2f}초" if valid_times else "미기록"
        summary.append([
            size, "답만 · 최대 4096토큰" if size == "9B" and mode == "non_thinking" else
            "답만 · 최대 64토큰" if mode == "non_thinking" else "추론 뒤 답 · 최대 4096토큰",
            f"{n}/150문항 완료", f'{totals["correct"]}/{n}', totals["lure"],
            totals["other_completed"], totals["truncated"],
            totals["invalid_protocol"] + totals["invalid_format"], mean_time,
        ])
    if all(len(grouped.get(("9B", mode), [])) == 6 for mode in ("non_thinking", "thinking")):
        output += '<p class="muted">9B의 두 모드 모두 상한은 4096토큰입니다. 이번 답만 모드의 실제 출력은 4~7토큰이었으며, 상한 64토큰으로 실행한 결과는 아닙니다.</p>'
    return output + table(["모델", "조건", "확보 범위", "정답", "지정 함정답", "다른 오답", "길이 제한", "종료·형식 오류", "문항당 평균 생성 시간"], summary) + '<p class="muted">지정 함정답이 0이어도 다른 오답은 남을 수 있습니다. 함정답 교정과 다른 오답 교정을 구분합니다. 잘린 추론 속에 정답 숫자가 있어도 완결 정답으로 세지 않습니다. 생성 시간은 모델 로딩·회수 시간을 제외한 실측입니다.</p></section>'


def render(index: dict[str, Any], state: dict[str, Any]) -> str:
    runs = index.get("runs", [])
    now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S KST")
    jobs = state.get("jobs", {})
    active = [
        (identifier, row)
        for identifier, row in jobs.items()
        if row.get("status") in {"running", "analyzing"}
    ]
    content = '<div class="hero"><p class="eyebrow">CRT · SAE 특징 개입</p><h1>야간 실험 결과</h1><p>함정에 관여하는 특징 후보 · 유형별 재현 · 추론 없이 정답으로 바뀌는지 검증</p>'
    content += f'<p class="muted">업데이트 {now} · 완료 분석 {len(runs)}개 · 진행 작업 {len(active)}개</p></div>'
    content += '<div class="callout">응답 횟수에는 서로 다른 개입 조건과 검증된 동일 상태 재사용이 포함됩니다. 독립 문항 수가 아닙니다. 같은 문제의 숫자·표현 변형은 같은 계열로 묶습니다.</div>'
    content += published_crt_primary_section(runs)
    try:
        structural_overview = structural_numeric_overview(runs)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        structural_overview = (
            '<p class="callout">새 숫자 문항의 전체 검증 증거가 일치하지 않습니다. '
            '검증 전에는 통합 성과를 표시하지 않습니다.</p>'
        )
    if structural_overview:
        content += '<section><h2>새 문항군 · 행동 비교</h2>' + structural_overview + '</section>'
    if jobs:
        rows = [
            [
                identifier,
                STATUS_NAMES.get(row.get("status"), row.get("status", "—")),
                row.get("session", "—"),
                row.get("attempts", 0),
                row.get("error", ""),
            ]
            for identifier, row in jobs.items()
        ]
        content += "<section><h2>진행 상태</h2>"
        if state.get("deadline"):
            content += f"<p>실험 마감 {escape(state['deadline'])} · 상태 {escape(state.get('supervisor_status', '미표기'))}</p>"
        content += (
            "<details><summary>전체 실험 순서와 상태</summary>"
            + table(["실험", "상태", "세션", "시도", "확인 사항"], rows)
            + "</details></section>"
        )
    if not runs:
        content += "<section><h2>분석 결과 대기</h2><p>완료된 실험의 응답과 개입 조건을 확인하면 이 리포트에 추가됩니다.</p></section>"
    else:
        content += '<div class="toolbar"><label for="run-filter">결과 선택</label><select id="run-filter"><option value="all">전체 결과</option>'
        for index_number, run in enumerate(runs):
            content += (
                f'<option value="{index_number}">{escape(run.get("run_name", "실험"))}</option>'
            )
        content += "</select></div>"
    metadata = []
    for index_number, run in enumerate(runs):
        directory = local_run_dir(run.get("run_dir", ""))
        run = attach_cached_causal_evidence(run, directory)
        artifacts = directory / "artifacts" if directory else None
        runtime = read_json(artifacts / "runtime.json", {}) if artifacts else {}
        config = read_json(artifacts / "config_snapshot.json", {}) if artifacts else {}
        summary = run.get("summary", {})
        model = summary.get(
            "model_id", runtime.get("model_id", config.get("model", {}).get("id", "모델 미표기"))
        )
        if len(summary.get("model_ids", [])) == 1:
            model = summary["model_ids"][0]
        layer = run.get("layer")
        timing = run.get("timing", {})
        n_cases = summary.get("n_cases", "—")
        n_groups = summary.get("n_semantic_groups", summary.get("n_semantic_lineage_groups", "—"))
        title = {
            "sae_state_decomposition": "고양이·경주 개입 재현",
            "sae_type_intervention": "유형별 특징 전이",
            "cohort_reasoning_behavior": "추론 OFF / ON 비교",
            "sae_group_refinement": "43개 후보 좁히기",
            "sae_output_sensitivity": "후보 특징 → 실제 출력 민감도",
            "sae_precision_bridge": "고양이 · 계산 정밀도 분리",
            "sae_strength_precision_curve": "고양이 · 수정 강도와 정밀도 비교",
            "greedy_counterfactual_behavior": "9B · 네 유형의 행동 검증",
            "greedy_clean_clarification": "9B · 대조 문항 명료화 재검증",
            "greedy_structural_numeric_screen_v2": "9B · 새 문항군의 추론 비교",
            "greedy_cat_component_precision": "27B · 고양이 특징 하나씩 분해",
            "greedy_structural_sae_pipeline": "9B · 유형별 특징과 실제 개입",
            "sae_cached_type_preflight": "9B · 네 유형의 SAE 복원 점검",
            "sae_cached_type_causal": "9B · 고정 후보 특징의 실제 개입",
            "fixed_direction_type_transfer": "27B · 고양이 수정 방향의 유형 전이",
            "sae_domain_transfer_preflight": "9B · SAE 복원 품질 사전 점검",
            "greedy_prompt_budget_cross": "9B · 답 지시와 출력 한도 분리",
            "pinned_model_loader_diagnostic": "9B · 모델 로드 정보 점검",
        }.get(run.get("job"), run.get("job", "실험"))
        if summary.get("sae_operation") == "amplify":
            title = "특징 강화 진단"
        if summary.get("evaluation_role") == "exploratory_answer_format_loop_conditional_diagnostic":
            title = "답 표기·종료 진단"
        if summary.get("evaluation_role") == "exploratory_development_norm_diagnostic":
            title = "같은 수정량에서 특징 구성 비교"
        if summary.get("evaluation_role") == PUBLISHED_TRANSFER_SCOPE:
            title = "하겐도르프 원본 · 특징 전이"
        if summary.get("evaluation_role") == "exploratory_development_candidate_width":
            title = "후보 조합 크기 비교"
        if summary.get("evaluation_role") == "development_clarification_behavior_diagnostic":
            title = "힌트·명료화 행동 진단"
        if summary.get("evaluation_role") == "development_question_target_cross_diagnostic":
            title = "질문·단서 교차 진단"
        if summary.get("evaluation_role") == "posthoc_development_protocol_matched_loo":
            title = "후보 특징 3개 · 하나씩 제외"
        if summary.get("evaluation_role") == "posthoc_development_race_question_cross_diagnostic":
            title = "경주 · 질문 대상과 사건 비교"
        if summary.get("evaluation_role") == "posthoc_development_MAIN_norm_reduction":
            title = "고양이 · 특징 구성과 수정량 분리"
        recovery = run.get("transport_recovery")
        cpu_recovery = run.get("cpu_audit_recovery")
        tag = "원격 완료 · 연결 회수" if recovery else "완료"
        if run.get("job") == "sae_output_sensitivity":
            tag = "민감도 검증 통과" if run.get("status") == "validated_local_sensitivity" else "계산 종료 · 분석 미검증"
        if run.get("job") == "sae_precision_bridge":
            tag = "정밀도 비교 조건 통과" if summary.get("precision_causal_gate") is True else "계산 종료 · 정밀도 비교 미검증"
        if run.get("job") == "sae_domain_transfer_preflight":
            tag = "복원 진단 · 성능 개선 실험 아님"
        if run.get("job") == "sae_cached_type_preflight":
            tag = "저장 상태 복원 진단 · 특징 선택 없음"
        if run.get("job") == "sae_cached_type_causal":
            tag = "개발용 개입 · 공통 함정 특징 미확인"
        if run.get("job") == "fixed_direction_type_transfer":
            tag = "개발용 방향 전이 · 유형별 특징 발견 아님"
        if run.get("job") == "greedy_counterfactual_behavior":
            tag = "행동 검증 · 특징 개입 없음"
        if run.get("job") == "greedy_clean_clarification":
            tag = "문장 수정 진단 · 개발용 결과"
        if run.get("job") == "greedy_structural_numeric_screen_v2":
            tag = "새 개발 문항 · 행동 비교 · 특징 개입 없음"
        if run.get("job") == "greedy_cat_component_precision":
            tag = "알려진 사례의 특징 분해 · 개발용 진단"
        if run.get("job") == "greedy_structural_sae_pipeline":
            tag = "새 문항군 기반 · 개발용 특징 분석"
        if run.get("job") == "greedy_prompt_budget_cross":
            tag = "표현·예산 진단 · 특징 실험 아님"
        if run.get("job") == "pinned_model_loader_diagnostic":
            tag = "로드 정보 진단 · 답 생성 없음"
        content += f'<section class="run" data-run="{index_number}"><div class="run-header"><h2>{escape(title)}</h2><span class="tag">{tag}</span></div><p class="run-id">{escape(run.get("run_name", ""))}</p>'
        if recovery:
            content += f'<p class="callout">모델 계산은 정상 완료했습니다. 로컬 연결 종료 코드 {escape(recovery["original_cli_returncode"])}는 실패 기록 그대로 보존했습니다. 전체 ZIP·파일 해시·실제 완료 표식·문항 수·동일 상태 대조를 별도로 검증해 회수한 결과입니다. 모델 계산은 다시 실행하지 않았습니다.</p>'
        if cpu_recovery:
            content += '<p class="callout">원래 로컬 분석 실패 기록은 그대로 보존했습니다. Linux CPU에서 동일한 감사 기준으로 전체 결과를 다시 검증한 분석입니다. 모델 재실행·원자료 수정·수치 기준 완화는 없었습니다.</p>'
        cards = [
            (
                "모델 / 층",
                f"{model.rsplit('/', 1)[-1]} / {'—' if layer is None else str(layer) + '층'}",
            ),
            ("전체 실행 시간", seconds(timing.get("elapsed_seconds"))),
            ("문항 / 문항군(대조 포함)", f"{n_cases} / {n_groups}개"),
            (
                "기본 응답 / 개입 응답",
                f"{run.get('counts', {}).get('baselines', 0)} / {run.get('counts', {}).get('interventions', 0)}회",
            ),
        ]
        if summary.get("n_interventions", 0) and "n_generated_interventions" in summary:
            cards.append((
                "실제 개입 생성 / 동일 상태 재사용",
                f"{summary['n_generated_interventions']} / {summary.get('n_noop_reused', 0)}회",
            ))
        content += (
            '<div class="cards">'
            + "".join(
                f"<div><span>{escape(label)}</span><strong>{escape(value)}</strong></div>"
                for label, value in cards
            )
            + "</div>"
        )
        content += f'<p class="muted">층 번호는 코드 기준 0부터 셉니다. 모델 준비 {escape(seconds(timing.get("model_load_seconds")))} · 실제 생성 {escape(seconds(timing.get("generation_seconds")))} · 개입 응답 평균 {escape(seconds(timing.get("mean_response_seconds")))}</p>'
        content += format_diagnostic_section(run)
        content += precision_bridge_section(run)
        content += strength_precision_section(run)
        content += sae_domain_preflight_section(run)
        content += cached_type_preflight_section(run)
        content += cached_type_causal_section(run)
        content += fixed_direction_transfer_section(run)
        content += counterfactual_behavior_section(run)
        content += clean_clarification_section(run)
        content += structural_numeric_section(run)
        content += loader_metadata_section(run)
        content += prompt_budget_cross_section(run)
        content += question_cross_section(run)
        content += main_loo3_section(run)
        content += main_norm_reduction_section(run)
        content += race_question_cross_section(run)
        content += output_sensitivity_section(run, artifacts)
        content += behavior_section(run, artifacts) + partition_section(run, artifacts)
        content += amplification_section(run, artifacts) + transfer_section(run) + refinement_section(run) + feature_section(run)
        audit = run.get("counts", {})
        content += f'<p class="audit">응답 점검 · 숫자 형식 불충족(잘림 포함) {escape(audit.get("invalid_numeric", 0))}회 · 길이 제한 {escape(audit.get("truncated", 0))}회 · 추론 태그 {escape(audit.get("raw_think_tags", 0))}회</p>'
        content += "</section>"
        metadata.append(
            {
                "run_name": run.get("run_name"),
                "model": model,
                "layer": layer,
                "counts": run.get("counts", {}),
                "timing": timing,
            }
        )
    css = """
    :root{color-scheme:light;--ink:#202d3b;--muted:#647487;--line:#dce4eb;--blue:#235b89;--bg:#f5f7fa}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 system-ui,-apple-system,'Malgun Gothic',sans-serif}
    main{max-width:1350px;margin:auto;padding:32px 24px 70px}.hero{padding:12px 0 20px}.eyebrow{color:var(--blue);font-size:12px;letter-spacing:.1em}
    h1{font-size:34px;line-height:1.25;margin:8px 0 14px}h2{font-size:22px;margin:0 0 12px}h3{font-size:18px;margin:28px 0 8px}h4{font-size:15px;margin:22px 0 9px}
    p{margin:8px 0}.muted{color:var(--muted);font-size:13px}.callout{border-left:3px solid var(--blue);padding:13px 17px;background:#eaf2f8;margin:18px 0 24px}
    section{background:white;border:1px solid var(--line);border-radius:13px;padding:25px;margin:20px 0}.run-header{display:flex;align-items:center;justify-content:space-between;gap:16px}
    .run-id{font:12px/1.5 ui-monospace,monospace;color:var(--muted);overflow-wrap:anywhere}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
    .cards>div{background:#f6f8fb;border:1px solid #e6edf3;border-radius:9px;padding:15px}.cards span{display:block;font-size:12px;color:var(--muted)}.cards strong{display:block;font-size:18px;margin-top:5px;overflow-wrap:anywhere}
    .tag{font-size:12px;white-space:nowrap;background:#edf4f9;color:var(--blue);border-radius:30px;padding:4px 11px}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:7px;margin:10px 0 20px}
    table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e7ecf1;vertical-align:top}th{background:#f3f6f9;font-weight:600;white-space:nowrap}tbody tr:last-child td{border:0}td{min-width:70px}
    .feature-ids{font:13px/1.9 ui-monospace,monospace;overflow-wrap:anywhere}details{margin:12px 0;border:1px solid var(--line);border-radius:7px;padding:11px 14px}summary{cursor:pointer;font-size:14px}
    .examples{display:grid;grid-template-columns:repeat(2,1fr);gap:15px}.example{border:1px solid #cdddeb;border-radius:12px;padding:20px;background:#f8fbfe}blockquote{margin:14px 0;border-left:3px solid #94b7d4;padding-left:13px;font-size:14px}
    .audit{font-size:12px;color:var(--muted);margin-top:24px}.toolbar{display:flex;gap:12px;align-items:center;margin:26px 0 4px}select{max-width:85%;padding:10px;border:1px solid var(--line);border-radius:7px;background:white;color:var(--ink)}
    [hidden]{display:none!important}@media(max-width:850px){.cards{grid-template-columns:repeat(2,1fr)}main{padding:20px 12px}section{padding:18px}.examples{grid-template-columns:1fr}h1{font-size:28px}}
    @media print{body{background:white}main{padding:0}.toolbar{display:none}section{break-inside:avoid;border-radius:0}.table-wrap{overflow:visible}.run-id{font-size:10px}}
    """
    javascript = """const filter=document.getElementById('run-filter');if(filter){filter.addEventListener('change',()=>{document.querySelectorAll('.run').forEach(el=>{el.hidden=filter.value!=='all'&&el.dataset.run!==filter.value;});});}"""
    return (
        '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>야간 실험 결과 · 함정 특징 분석</title><style>"
        + css
        + "</style></head><body><main>"
        + content
        + '</main><script type="application/json" id="report-data">'
        + safe_inline_json({"runs": metadata, "generated_at": now})
        + "</script><script>"
        + javascript
        + "</script></body></html>"
    )


def write_report(index: dict[str, Any], state: dict[str, Any], output: Path) -> None:
    index = merge_verified_recoveries(index, output.parent / "recovered_runs.json")
    # CPU recovery deduplication only needs existing names. Do not deep-copy
    # the entire 177 MB historical index inside its immutable verifier.
    names = [{"run_name": run.get("run_name")} for run in index.get("runs", [])]
    recovered = merge_verified_cpu_audit_recoveries(
        {"runs": names}, output.parent / "cpu_audit_recovered_runs.json", root=ROOT, state=state
    )
    index = {**index, "runs": [*index.get("runs", []), *recovered["runs"][len(names):]]}
    document = render(index, state)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, delete=False
    ) as handle:
        handle.write(document)
        temporary = Path(handle.name)
    temporary.replace(output)


def parse_watch_deadline(value: str) -> datetime:
    try:
        deadline = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("watch deadline must be an ISO date and time") from exc
    if deadline.tzinfo is None:
        raise argparse.ArgumentTypeError("watch deadline must include its timezone")
    return deadline.astimezone(UTC)


def utc_now() -> datetime:
    return datetime.now(UTC)


def report_status(index: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for job in state.get("jobs", {}).values():
        counts[job.get("status", "unknown")] += 1
    return {
        "completed_runs": len(index.get("runs", [])),
        "supervisor_status": state.get("supervisor_status"),
        "job_status_counts": dict(sorted(counts.items())),
    }


def watch_report(
    index_path: Path,
    state_path: Path | None,
    output: Path,
    deadline: datetime,
    *,
    interval_seconds: float = 60,
    cleanup_grace_seconds: float = 120,
) -> None:
    """Refresh local files only; no Colab calls, model inference, or subprocesses."""
    if deadline.tzinfo is None:
        raise ValueError("watch deadline must include its timezone")
    deadline = deadline.astimezone(UTC)
    grace_end = deadline + timedelta(seconds=max(0, cleanup_grace_seconds))
    interval = min(60, max(1, interval_seconds))
    index: dict[str, Any] = {"runs": []}
    state: dict[str, Any] = {}
    last_status: dict[str, Any] | None = None
    last_error: str | None = None
    deadline_announced = False
    while True:
        try:
            # Every refresh reads the producer's atomic snapshots again.
            fresh_index = read_json(index_path, {"runs": []})
            fresh_state = read_json(state_path, {}) if state_path else {}
            if not isinstance(fresh_index, dict) or not isinstance(fresh_state, dict):
                raise ValueError("index and state snapshots must be JSON objects")
            index, state = fresh_index, fresh_state
            last_error = None
        except (OSError, ValueError) as exc:
            error = str(exc)
            if error != last_error:
                print(
                    json.dumps(
                        {
                            "utc": utc_now().isoformat(),
                            "event": "report_read_error",
                            "error": error,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                last_error = error
        now = utc_now()
        terminal = state.get("supervisor_status") in TERMINAL_SUPERVISOR_STATUSES
        final = terminal or now >= grace_end
        try:
            write_report(index, state, output)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = str(exc)
            if error != last_error:
                print(
                    json.dumps(
                        {
                            "utc": utc_now().isoformat(),
                            "event": "report_render_error",
                            "error": error,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                last_error = error
        status = report_status(index, state)
        if status != last_status or final:
            print(
                json.dumps(
                    {
                        "utc": now.isoformat(),
                        "event": "report_final" if final else "report_refreshed",
                        "report": str(output.resolve()),
                        **status,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            last_status = status
        if final:
            return
        if now >= deadline and not deadline_announced:
            print(
                json.dumps(
                    {
                        "utc": now.isoformat(),
                        "event": "report_waiting_for_final_cleanup",
                        "grace_until": grace_end.isoformat(),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            deadline_announced = True
        boundary = grace_end if now >= deadline else deadline
        time.sleep(min(interval, max(0.01, (boundary - utc_now()).total_seconds())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_DIR / "index.json")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "report.html")
    parser.add_argument(
        "--watch-until",
        type=parse_watch_deadline,
        help="Refresh every 60 seconds until this timezone-aware deadline or supervisor completion.",
    )
    args = parser.parse_args()
    if args.watch_until:
        watch_report(args.index, args.state, args.output, args.watch_until)
        return
    index = read_json(args.index, {"runs": []})
    state = read_json(args.state, {}) if args.state else {}
    write_report(index, state, args.output)
    print(
        json.dumps(
            {"report": str(args.output.resolve()), "completed_runs": len(index.get("runs", []))},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
