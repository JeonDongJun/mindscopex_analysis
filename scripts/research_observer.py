"""Monitor the finite research queue and publish verified findings to its Notion page.

This observer never executes model jobs, edits a live queue's existing jobs, or
stops runtimes. The separate supervisor owns dispatch, collection and teardown.
Only collected, analyzed runs in the exact queue are summarized here.
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from publish_notion_2026_08_23 import NOTION_API, PARENT_PAGE_ID, headers

from experiments.runners.overnight_research import SAFE_ID, StateLock, atomic_json, parse_deadline

KST = timezone(timedelta(hours=9))
TYPE_NAMES = {
    "relation": "수치 관계",
    "premise": "결정적 조건",
    "role": "질문 대상",
    "familiar": "익숙한 답",
    "numeric_control": "일반 계산",
}


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def rich(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": {"content": text[:1900]}}]


def block(kind: str, text: str) -> dict[str, Any]:
    return {"object": "block", "type": kind, kind: {"rich_text": rich(text)}}


def api(method: str, route: str, payload: Any = None) -> dict[str, Any]:
    """Do not blindly retry ambiguous Notion writes; the next tick checks markers."""
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        NOTION_API + route, data=body, headers=headers(), method=method
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.loads(response.read())


def page_blocks(page_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    cursor = None
    for _ in range(40):
        route = f"/blocks/{page_id}/children?page_size=100"
        if cursor:
            route += "&start_cursor=" + cursor
        data = api("GET", route)
        items.extend(data.get("results", []))
        cursor = data.get("next_cursor")
        if not data.get("has_more"):
            return items
    raise RuntimeError("Notion page exceeded the bounded read limit")


def text_of(item: dict[str, Any]) -> str:
    value = item.get(item.get("type", ""), {})
    return "".join(
        part.get("plain_text", part.get("text", {}).get("content", ""))
        for part in value.get("rich_text", [])
    )


def publish_once(page_id: str, key: str, blocks: list[dict[str, Any]]) -> bool:
    marker = "실험 기록 ID: " + key
    if any(marker == text_of(item) for item in page_blocks(page_id)):
        return True
    # An ambiguous timeout is handled by reading this marker on the next tick.
    api("PATCH", f"/blocks/{page_id}/children", {"children": blocks + [block("paragraph", marker)]})
    return True


def group_findings(analysis: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    changes = [
        g
        for g in analysis.get("groups", [])
        if (
            g.get("phase") not in {"discovery", "fit"}
            or str(analysis.get("run_name", "")).startswith("research_20261006")
        )
        and "random" not in g.get("arm", "")
        and g.get("arm") not in {"identity", "self"}
    ]
    positive = [
        g
        for g in changes
        if g.get("correct_gain", 0) > 0 and g.get("paired_lure_to_correct", 0) > 0
    ]
    negative = [g for g in changes if g.get("correct_gain", 0) < 0]
    positive.sort(key=lambda g: (-g.get("paired_lure_to_correct", 0), -g.get("correct_gain", 0)))
    negative.sort(key=lambda g: g.get("correct_gain", 0))
    return positive, negative


def behavior_lines(artifacts: Path) -> list[str]:
    rows = read_json(artifacts / "scored_behavior.json", None)
    if rows is None:
        rows = read_json(artifacts / "baselines.json", [])
    if isinstance(rows, dict):
        rows = list(rows.values())
    grouped: dict[tuple[bool, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(bool(row.get("enable_thinking", False)), str(row.get("condition", "")))].append(
            row
        )
    lines = []
    for thinking, condition in sorted(grouped):
        values = grouped[(thinking, condition)]
        complete = [row for row in values if valid_behavior_completion(row)]
        correct = sum(row.get("answer_label") == "correct" for row in complete)
        lure = sum(row.get("answer_label") == "lure" for row in complete)
        truncated = sum(bool(row.get("hit_max_tokens")) for row in values)
        invalid = sum(
            not row.get("hit_max_tokens", False) and not valid_behavior_completion(row)
            for row in values
        )
        mode = "추론 ON" if thinking else "추론 OFF"
        if condition:
            mode += "/" + {"trap": "함정", "clean": "대조", "numeric_control": "일반 계산"}.get(
                condition, condition
            )
        elapsed = [
            row["elapsed_seconds"]
            for row in values
            if isinstance(row.get("elapsed_seconds"), (int, float))
        ]
        timing = f"평균 {sum(elapsed) / len(elapsed):.2f}초" if elapsed else "시간 미기록"
        lines.append(
            f"{mode}: {len(values)}응답 중 정답 {correct}회, 함정답 {lure}회, "
            f"형식·프로토콜 위반 {invalid}회, 길이 제한 {truncated}회, {timing}."
        )
    return lines


def valid_behavior_completion(row: dict[str, Any]) -> bool:
    if (
        row.get("hit_max_tokens", False)
        or not row.get("valid_complete_answer", True)
        or row.get("answer_label") == "invalid"
        or row.get("protocol_valid") is False
        or row.get("thinking_protocol_ok") is False
        or row.get("valid_numeric") is False
        or row.get("strict_numeric_output") is False
    ):
        return False
    text = row.get("numeric_scoring_text")
    if text is None:
        text = row.get("answer") if row.get("enable_thinking", False) else row.get("raw_text")
    if text is None:
        return True  # Older minimal rows expose only their recorded labels.
    if not isinstance(text, str):
        return False
    text = text.strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(marker):
                text = text[: -len(marker)].strip()
                break
        else:
            break
    return bool(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text))


def describe_group(group: dict[str, Any]) -> str:
    n = group.get("n", group.get("count", 0))
    source = str(group.get("source_type", group.get("source_case", "")))
    return (
        f"{group.get('case_id')}: {source} / {group.get('arm')} / "
        f"강도 {group.get('fraction', 1)} — 정답 {group.get('baseline_correct', 0)}"
        f"→{group.get('correct', 0)}회({n}회 반복), "
        f"함정답→정답 {group.get('paired_lure_to_correct', 0)}회, "
        f"정답→오답 {group.get('paired_correct_to_wrong', 0)}회, "
        f"형식 위반 {group.get('invalid_numeric', 0)}회·길이 제한 {group.get('truncated', 0)}회."
    )


def aggregate_lines(analysis: dict[str, Any]) -> list[str]:
    """Show whole applied-set results, without pooling different arms or doses."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in analysis.get("groups", []):
        source = str(row.get("source_type", row.get("source_case", "")))
        arm = row.get("arm", "")
        if "random" in arm or arm in {"identity", "self"}:
            continue
        if "__single_" in source or "__leave_out_" in source:
            continue
        if arm not in {"suppress", "group_full", "group_half"}:
            continue
        condition = row.get("condition", "")
        kind = (
            "함정" if condition == "trap" else "clean" if condition == "clean" else "일반·변형 대조"
        )
        grouped[(source, arm, row.get("fraction", 1.0), kind)].append(row)
    lines = []
    for (source, arm, fraction, kind), rows in sorted(grouped.items()):
        lines.append(
            f"적용 범위 합계 — {source}/{arm}/강도 {fraction}/{kind}: "
            f"{len({row['case_id'] for row in rows})}문항, "
            f"{sum(row.get('n', 0) for row in rows)}응답, 정답 "
            f"{sum(row.get('baseline_correct', 0) for row in rows)}"
            f"→{sum(row.get('correct', 0) for row in rows)}회."
        )
    return lines


def control_audit_line(run_dir: Path, group: dict[str, Any]) -> str:
    """An omitted count/norm-matched control must never look like a negative result."""
    rows = read_json(run_dir / "artifacts/random_active_audit.json", [])
    if not isinstance(rows, list):
        rows = []
    peers = [
        row
        for row in rows
        if row.get("case_id") == group.get("case_id")
        and row.get("source_type") == group.get("source_type")
        and row.get("fraction", 1.0) == group.get("fraction", 1.0)
    ]
    if not peers:
        return "활성 특징 무작위 대조: 개수·수정 크기 일치 감사 기록이 없어 해당 비교는 미확인."
    matched = sum(bool(row.get("matched")) and row.get("count_matched", True) for row in peers)
    unmatched = len(peers) - matched
    text = f"활성 특징 무작위 대조: {len(peers)}개 중 일치 {matched}개, 미일치·제외 {unmatched}개."
    if unmatched:
        text += " 제외는 실패한 교정 결과가 아니며, 일치 대조 없는 조건의 우위는 미확인."
    return text


def finding_blocks(job: dict[str, Any], run_dir: Path, analysis: dict[str, Any]) -> list[dict]:
    positive, negative = group_findings(analysis)
    output = [
        block("heading_3", job["id"]),
        block("paragraph", "질문: " + job.get("study_question", "개발용 후속 검증")),
    ]
    if analysis.get("job") == "cohort_reasoning_behavior":
        lines = behavior_lines(run_dir / "artifacts")
        output.extend(block("bulleted_list_item", line) for line in lines[:12])
        if len(lines) > 12:
            output.append(
                block(
                    "paragraph",
                    f"모드·조건 집계 총 {len(lines)}개 중 12개 표시. 나머지는 로컬 리포트 참조.",
                )
            )
    else:
        totals = aggregate_lines(analysis)
        output.extend(block("bulleted_list_item", line) for line in totals[:12])
        if len(totals) > 12:
            output.append(
                block(
                    "paragraph",
                    f"은행×강도×조건 집계 총 {len(totals)}개 중 12개 표시. "
                    "나머지는 로컬 리포트 참조.",
                )
            )
        for group in positive[:3]:
            output.append(block("bulleted_list_item", "교정 후보 — " + describe_group(group)))
            peers = [
                candidate
                for candidate in analysis.get("groups", [])
                if candidate.get("case_id") == group.get("case_id")
                and candidate.get("source_type") == group.get("source_type")
                and candidate.get("source_case", "") == group.get("source_case", "")
                and candidate.get("phase") == group.get("phase")
                and candidate.get("fraction", 1.0) == group.get("fraction", 1.0)
                and "random" in candidate.get("arm", "")
            ]
            for control in sorted(peers, key=lambda row: row.get("arm", ""))[:10]:
                output.append(
                    block("bulleted_list_item", "무작위 대조 — " + describe_group(control))
                )
            if len(peers) > 10:
                output.append(
                    block(
                        "paragraph",
                        f"대조 {len(peers)}개 중 이름순 10개 표시. 전체는 근거 파일 참조.",
                    )
                )
            output.append(block("paragraph", control_audit_line(run_dir, group)))
        for group in negative[:3]:
            output.append(block("bulleted_list_item", "손상 관찰 — " + describe_group(group)))
        if not positive and not negative:
            output.append(
                block(
                    "paragraph",
                    "확인한 범위에서 순정답 증가를 동반한 함정 교정이나 정답 감소는 없음.",
                )
            )
    output.append(
        block(
            "paragraph",
            "해석: 개발용 관찰. 여러 조건에서 고른 사례이며, "
            "반복 응답은 독립 문제 수가 아님. 무작위 대조와 새 문제군의 성능 확인 전에는 "
            "유형별 원인·범용 성능 향상으로 해석하지 않음.",
        )
    )
    if positive:
        output.append(
            block(
                "paragraph",
                "다음: 저장한 특징을 바꾸지 않고 새 시드 확인·"
                "다른 유형·clean·반사실 대조와 함께 비교.",
            )
        )
    elif negative:
        output.append(
            block(
                "paragraph",
                "다음: 손상을 남겨 두고 무차별 적용을 피함. "
                "해당 조건을 성공할 때까지 반복하지 않음.",
            )
        )
    output.append(block("paragraph", f"근거 파일: results/runs/{run_dir.name}/analysis.json"))
    # At most 12 aggregates, 3 candidates with 10 controls each, 3 harms and
    # interpretation notes: keep headroom for publish_once's marker under 100.
    assert len(output) < 80
    return output


class Observer:
    def __init__(
        self,
        plan: Path,
        supervisor_state: Path,
        state: Path,
        output: Path,
        *,
        publish_notion: bool = True,
    ):
        self.plan_path, self.supervisor_state, self.state_path, self.output = (
            plan,
            supervisor_state,
            state,
            output,
        )
        self.state = read_json(state, {"published": {}, "seen": {}, "failures": {}})
        self.verified_page = False
        self.publish_notion = publish_notion

    def check_runtimes(self, supervisor: dict[str, Any], plan: dict[str, Any]) -> None:
        """Observe actual kernel state, without interrupting a running notebook cell."""
        now = time.time()
        if now - self.state.get("runtime_checked_epoch", 0) < 120:
            return
        sessions = plan.get("sessions")
        owned = supervisor.get("owned_sessions", [])
        active = supervisor.get("active_sessions", {})
        if (
            not isinstance(sessions, list)
            or not isinstance(owned, list)
            or not isinstance(active, dict)
            or any(
                not isinstance(value, str) or not SAFE_ID.fullmatch(value)
                for value in sessions + owned
            )
            or any(
                not isinstance(session, str) or not isinstance(job, str)
                for session, job in active.items()
            )
            or not set(active) <= set(sessions) & set(owned)
        ):
            raise ValueError("Runtime check outside the exact owned session allowlist")
        checks = {}
        for session, job_id in active.items():
            if plan.get("remote_health_probes", False):
                from experiments.runners.artifact_transport import probe_existing_kernel

                health = probe_existing_kernel(session, timeout=15)
                code = health.get("health_code")
                status = {"remote_idle": "IDLE", "remote_busy": "BUSY"}.get(code, "UNVERIFIED")
                checks[session] = {"job": job_id, "kernel_status": status, "health": health}
                continue
            try:
                result = subprocess.run(
                    ["colab", "status", "-s", session],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                combined = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout + result.stderr)
                match = re.search(
                    r"Status:\s*(IDLE|BUSY|READY|STARTING|DISCONNECTED|NOT_FOUND)\b", combined, re.I
                )
                if "not found" in combined.lower() or (
                    match and match.group(1).upper() == "NOT_FOUND"
                ):
                    status = "NOT_FOUND"
                elif result.returncode == 0 and match:
                    status = match.group(1).upper()
                else:
                    status = "UNVERIFIED"
                checks[session] = {
                    "job": job_id,
                    "kernel_status": status,
                    "status_check_returncode": result.returncode,
                }
            except (OSError, subprocess.TimeoutExpired):
                checks[session] = {"job": job_id, "kernel_status": "CHECK_DEFERRED"}
        self.state["runtime_checks"] = checks
        self.state["runtime_checked_epoch"] = now
        print(json.dumps({"event": "runtime_health", "checks": checks}), flush=True)

    @staticmethod
    def publication_deferred(exc: Exception, job: str = "") -> None:
        payload = {
            "event": "notion_publication_deferred",
            "error_type": type(exc).__name__,
            "job": job,
        }
        if isinstance(exc, urllib.error.HTTPError):
            payload["status"] = exc.code
        print(json.dumps(payload), flush=True)

    def tick(self) -> None:
        plan = read_json(self.plan_path, {})
        supervisor = read_json(self.supervisor_state, {})
        if not plan or not supervisor:
            return
        self.check_runtimes(supervisor, plan)
        page_id = plan.get("notion_page_id")
        if self.publish_notion and not self.verified_page:
            try:
                page = api("GET", f"/pages/{page_id}")
                if page.get("parent", {}).get("page_id", "").replace(
                    "-", ""
                ) != PARENT_PAGE_ID.replace("-", ""):
                    raise ValueError("Notion destination is outside the authorized parent")
                self.verified_page = True
            except (OSError, urllib.error.URLError) as exc:
                self.publication_deferred(exc)
        analyses = []
        for job in plan["jobs"]:
            progress = supervisor.get("jobs", {}).get(job["id"], {})
            if progress.get("status") != "succeeded" or not progress.get("run_dir"):
                continue
            run_dir = Path(progress["run_dir"]).resolve()
            if not run_dir.is_relative_to(ROOT / "results/runs"):
                raise ValueError("Run outside the exact experiment artifact directory")
            analysis = read_json(run_dir / "analysis.json")
            if not analysis:
                continue
            analyses.append(analysis)
            digest = hashlib.sha256(json.dumps(analysis, sort_keys=True).encode()).hexdigest()[:20]
            key = job["id"] + ":" + digest
            positive, negative = group_findings(analysis)
            notable = bool(
                positive
                or negative
                or analysis.get("job") in {"cohort_reasoning_behavior", "crt_text_responses"}
            )
            if notable and key not in self.state["published"] and self.verified_page:
                try:
                    publish_once(page_id, key, finding_blocks(job, run_dir, analysis))
                    self.state["published"][key] = datetime.now(UTC).isoformat()
                    atomic_json(self.state_path, self.state)
                    print(
                        json.dumps({"event": "notion_finding_published", "job": job["id"]}),
                        flush=True,
                    )
                except (OSError, urllib.error.URLError) as exc:
                    self.publication_deferred(exc, job["id"])
            self.state["seen"][job["id"]] = {
                "run_dir": str(run_dir),
                "signals": analysis.get("signals", {}),
                "notable": notable,
            }
        self.output.mkdir(parents=True, exist_ok=True)
        atomic_json(self.output / "index.json", {"runs": analyses})
        atomic_json(self.output / "state.json", supervisor)
        atomic_json(self.output / "observer.json", self.state)
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/render_overnight_report.py"),
                    "--index",
                    str(self.output / "index.json"),
                    "--state",
                    str(self.output / "state.json"),
                    "--output",
                    str(self.output / "report.html"),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=40,
            )
            if result.returncode:
                print(json.dumps({"event": "report_refresh_deferred"}), flush=True)
        except (OSError, subprocess.TimeoutExpired):
            pass
        counts = dict(
            Counter(job.get("status", "unknown") for job in supervisor.get("jobs", {}).values())
        )
        self.state["last_check"] = datetime.now(UTC).isoformat()
        self.state["counts"] = counts
        self.state["active_sessions"] = supervisor.get("active_sessions", {})
        atomic_json(self.state_path, self.state)
        print(
            json.dumps(
                {
                    "event": "observer_heartbeat",
                    "counts": counts,
                    "active": self.state["active_sessions"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        checkpoint = int(time.time() // 1800)
        completed_count = len(analyses)
        due = self.state.get("published_checkpoint") != checkpoint
        completed_changed = (
            completed_count > 0 and self.state.get("completed_placeholder_count") != completed_count
        )
        if (due or completed_changed) and self.verified_page:
            text = (
                f"현재 상태: {datetime.now(KST):%m/%d %H:%M} 확인. "
                f"활성 작업 {len(self.state['active_sessions'])}개, "
                f"완료 {counts.get('succeeded', 0)}개, "
                f"회수 중 {counts.get('collecting', 0)}개, "
                f"오류 {counts.get('failed', 0)}개. "
                "작업 수는 GPU 사용률을 뜻하지 않음."
            )
            try:
                for item in page_blocks(page_id):
                    existing_text = text_of(item)
                    if due and existing_text.startswith("현재 상태:"):
                        api(
                            "PATCH",
                            f"/blocks/{item['id']}",
                            {"paragraph": {"rich_text": rich(text)}},
                        )
                        self.state["published_checkpoint"] = checkpoint
                    if completed_changed and (
                        existing_text == "아직 없음. 파일 회수와 채점까지 확인된 결과만 추가한다."
                        or existing_text.startswith("검증 완료 결과 ")
                    ):
                        completion = (
                            f"검증 완료 결과 {completed_count}개. "
                            "아래 실행 기록에 교정·손상·대조를 함께 정리."
                        )
                        api(
                            "PATCH",
                            f"/blocks/{item['id']}",
                            {"paragraph": {"rich_text": rich(completion)}},
                        )
                        self.state["completed_placeholder_count"] = completed_count
                atomic_json(self.state_path, self.state)
            except (OSError, urllib.error.URLError) as exc:
                self.publication_deferred(exc)

    def run(self, interval: float = 60) -> None:
        plan = read_json(self.plan_path, {})
        deadline = parse_deadline(plan["deadline"])
        with StateLock(self.state_path.with_suffix(".lock")):
            while True:
                try:
                    self.tick()
                except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
                    # Do not log request headers, credentials, raw responses or signed URLs.
                    error = {"event": "observer_check_deferred", "error_type": type(exc).__name__}
                    if isinstance(exc, urllib.error.HTTPError):
                        error["status"] = exc.code
                    print(json.dumps(error), flush=True)
                if datetime.now(UTC) >= deadline:
                    page_id = plan.get("notion_page_id")
                    try:
                        if self.verified_page:
                            publish_once(
                                page_id,
                                "deadline:" + plan["deadline"],
                                [
                                    block("heading_2", "운영 마감"),
                                    block(
                                        "paragraph",
                                        "요청 마감 도달. 완료·회수·채점된 결과만 위에 기록. "
                                        "미완료 작업은 성공으로 세지 않음.",
                                    ),
                                    block(
                                        "paragraph",
                                        json.dumps(
                                            self.state.get("counts", {}), ensure_ascii=False
                                        ),
                                    ),
                                ],
                            )
                    except (OSError, ValueError, urllib.error.URLError):
                        pass
                    self.state["observer_status"] = "deadline"
                    atomic_json(self.state_path, self.state)
                    return
                time.sleep(min(interval, max(1, (deadline - datetime.now(UTC)).total_seconds())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--supervisor-state", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Refresh local reports without any Notion API calls",
    )
    args = parser.parse_args()
    observer = Observer(
        args.plan.resolve(),
        args.supervisor_state.resolve(),
        args.state.resolve(),
        args.output.resolve(),
        publish_notion=not args.local_only,
    )
    observer.tick() if args.once else observer.run()


if __name__ == "__main__":
    main()
