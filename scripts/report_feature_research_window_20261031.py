"""Read-only, cached-evidence dashboard for the Oct 31--Nov 1 research window.

This module never imports scientific auditors, allocates kernels, or starts jobs.
FULL means an existing strict auditor accepted a result, not a new audit here.
The watch ends at 17:10 KST; experiment authorization still ends at 17:00 KST.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/analysis/feature_research_20261031")
DEADLINE = datetime(2026, 11, 1, 8, tzinfo=UTC)
REPORT_END = DEADLINE + timedelta(minutes=10)
KST = timezone(timedelta(hours=9))
CAMPAIGNS = {
    "main": {"name": "특징 탐색·고정 후보 검증", "directory": "factorial_mechanism_20261031"},
    "aux": {"name": "문항 표현·추론 행동 pilot", "directory": "trap_readability_aux_20261031"},
}
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-35B-A3B"]
BUSY = {
    "running",
    "launching",
    "collecting",
    "analyzing",
    "analysis_wait",
    "awaiting_remote_completion",
    "awaiting_collection",
}


def read_json(path, warnings):
    try:
        value = json.loads(Path(path).read_bytes())
        if not isinstance(value, dict):
            raise ValueError("object required")
        return value
    except (OSError, ValueError) as exc:
        warnings.append({"path": str(path), "issue": type(exc).__name__})
        return {}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def sha_string(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def job_lookup(plan):
    return {j["id"]: j for j in plan.get("jobs", []) if isinstance(j, dict) and "id" in j}


def hardware_key(value):
    # Separate all recorded fields; main receipts do not include framework versions.
    return digest(value) if isinstance(value, dict) and value else None


def scientific_main(state, plan, reports):
    jobs, found = job_lookup(plan), {}
    reviews = (state.get("model_local_stream") or {}).get("reviews") or {}
    for job_id, receipt in reviews.items():
        job, row = jobs.get(job_id, {}), state.get("jobs", {}).get(job_id, {})
        if not (
            receipt.get("verified") is True
            and receipt.get("result_missing") is False
            and receipt.get("scheduler_status") == row.get("status") == "succeeded"
            and receipt.get("job_id") == job_id
            and receipt.get("phase") == job.get("phase")
            and receipt.get("model_id") == job.get("model_id")
            and receipt.get("dataset_sha256") == job.get("dataset_sha256")
            and sha_string(receipt.get("dataset_sha256"))
            and sha_string(receipt.get("archive_sha256"))
            and hardware_key(receipt.get("hardware_stratum"))
        ):
            continue
        found[job_id] = {
            **receipt,
            "evidence_source": "strict_model_stream_receipt",
            "FULL_verified": True,
        }
    for report in reports:
        for entry in report.get("runs", []):
            if not all(
                entry.get(k) is True for k in ("verified", "FULL_verified", "native_proof_verified")
            ):
                continue
            matches = [
                j
                for j in jobs.values()
                if j.get("model_id") == entry.get("model_id")
                and j.get("dataset_sha256") == entry.get("dataset_sha256")
                and j.get("phase") == entry.get("phase")
            ]
            if len(matches) != 1:
                continue
            job = matches[0]
            if state.get("jobs", {}).get(job["id"], {}).get("status") != "succeeded":
                continue
            if not sha_string(entry.get("archive_sha256")) or not hardware_key(
                entry.get("hardware_stratum")
            ):
                continue
            found.setdefault(
                job["id"], {**entry, "job_id": job["id"], "evidence_source": "strict_cycle_report"}
            )
    unique = {}
    for entry in found.values():
        key = (
            entry["model_id"],
            entry["dataset_sha256"],
            entry.get("phase"),
            hardware_key(entry["hardware_stratum"]),
        )
        unique.setdefault(key, entry)
    output = []
    for entry in unique.values():
        gate = entry.get("policy_gate")
        policy = entry.get("fixed_policy") or entry.get("nominated_policy") or {}
        kind = (gate or {}).get("policy_kind")
        if not kind and policy.get("candidates"):
            kind = policy["candidates"][0].get("kind")
        output.append(
            {
                k: entry.get(k)
                for k in (
                    "job_id",
                    "model_id",
                    "dataset_sha256",
                    "phase",
                    "archive_sha256",
                    "hardware_stratum",
                    "evidence_source",
                )
            }
            | {
                "FULL_verified": True,
                "policy_gate": gate,
                "policy_kind": kind,
                "policy_id": policy.get("policy_id"),
                "fixed_policy_fresh_cohort_review": entry.get("phase") == "mechanism_confirmation"
                and bool(entry.get("fixed_policy")),
                "weak_confirmation_passed": entry.get("weak_confirmation_passed") is True,
                "source_run_dir": entry.get("source_run_dir", entry.get("run_dir")),
                "no_candidate_is_not_zero_intervention_effect": not bool(gate),
            }
        )
    return output


def scientific_aux(state, plan, summaries):
    jobs, found = job_lookup(plan), {}
    for summary in summaries:
        for entry in summary.get("runs", []):
            if not (entry.get("verified") is True and entry.get("FULL_verified") is True):
                continue
            matches = [
                j
                for j in jobs.values()
                if j.get("model_id") == entry.get("model_id")
                and j.get("batch_index") == entry.get("batch_index")
                and j.get("chunk") == entry.get("chunk")
                and j.get("dataset_sha256") == entry.get("cohort_sha256")
            ]
            if len(matches) != 1:
                continue
            job = matches[0]
            if (
                state.get("jobs", {}).get(job["id"], {}).get("status") != "succeeded"
                or not sha_string(entry.get("archive_sha256"))
                or not sha_string(entry.get("cohort_sha256"))
                or not hardware_key(entry.get("hardware_stratum"))
            ):
                continue
            key = (entry["model_id"], entry["cohort_sha256"], entry["chunk"])
            found.setdefault(
                key,
                {
                    k: entry.get(k)
                    for k in (
                        "model_id",
                        "batch_index",
                        "chunk",
                        "cohort_sha256",
                        "archive_sha256",
                        "hardware_stratum",
                        "metrics",
                    )
                }
                | {
                    "job_id": job["id"],
                    "FULL_verified": True,
                    "evidence_source": "strict_behavior_pilot_summary",
                },
            )
    return list(found.values())


def groups(entries, *, pilot=False):
    """Keep every model/cohort/policy/hardware result separate; never pool cohorts."""
    result = []
    buckets = defaultdict(list)
    for entry in entries:
        key = (
            entry["model_id"],
            entry.get("cohort_sha256", entry.get("dataset_sha256")),
            entry.get("policy_id"),
            hardware_key(entry.get("hardware_stratum")),
        )
        buckets[key].append(entry)
    for (model, cohort, policy, hardware), values in buckets.items():
        row = {
            "model_id": model,
            "cohort_sha256": cohort,
            "policy_id": policy,
            "hardware_key": hardware,
            "hardware_stratum": values[0]["hardware_stratum"],
            "jobs": [v["job_id"] for v in values],
        }
        if pilot:
            row["completed_chunks"] = sorted({v["chunk"] for v in values})
            row["complete_same_hardware_batch"] = row["completed_chunks"] == [1, 2]
            keys = ("pairs", "OFF_lure_clean_correct", "ON_recovered_pairs", "truncated", "invalid")
            row["metrics"] = (
                {k: sum((v.get("metrics") or {}).get(k, 0) for v in values) for k in keys}
                if all(isinstance(v.get("metrics"), dict) for v in values)
                else None
            )
        else:
            row["interventions"] = [v["policy_gate"] for v in values if v.get("policy_gate")]
            row["fixed_policy_fresh_cohort_review"] = any(
                v["fixed_policy_fresh_cohort_review"] for v in values
            )
            row["weak_confirmation_passed"] = any(v["weak_confirmation_passed"] for v in values)
        result.append(row)
    return result


def campaign_status(name, state, plan, directory, native):
    jobs = job_lookup(plan)
    rows = state.get("jobs") or {}
    allocations = state.get("transport_preallocations") or {}
    active = state.get("active_sessions") or {}
    waiting_models = sorted(
        {
            j.get("model_id")
            for job_id, j in jobs.items()
            if rows.get(job_id, {}).get("status") in {"pending", "retry_wait"}
            and (
                rows.get(job_id, {}).get("failure_kind") == "allocation_capacity"
                or rows.get(job_id, {}).get("preallocation_failures", 0)
            )
        }
    )
    return {
        "name": name,
        "directory": str(directory),
        "dashboard": f"../{directory.name}/index.html",
        "planned_jobs": len(jobs),
        "planned_models": sorted({j.get("model_id") for j in jobs.values()}),
        "status_counts": dict(Counter(row.get("status", "unknown") for row in rows.values())),
        "supervisor_status": state.get("supervisor_status", "state_missing"),
        "snapshot_updated_at": state.get("updated_at"),
        "launcher_in_progress": [
            {"session": session, "job_id": job_id, "status": rows.get(job_id, {}).get("status")}
            for session, job_id in active.items()
            if rows.get(job_id, {}).get("status") in BUSY
        ],
        "remote_running_confirmed": None,
        "remote_running_note": "원격 추론 증거 JSON 미수집; 런처 진행과 구분",
        "allocation_confirmed_snapshots": [
            {
                "session": s,
                "requested_gpu": a.get("requested_gpu"),
                "observed_at": a.get("updated_at"),
            }
            for s, a in allocations.items()
            if a.get("status") == "verified_idle"
        ],
        "allocation_note": "마지막 할당 확인 기록. 현재 상태를 원격으로 다시 확인한 값이 아님.",
        "quota_waiting_models": waiting_models,
        "quota_denied_slots": [
            {"session": s, "gpu": a.get("requested_gpu")}
            for s, a in allocations.items()
            if a.get("status") == "accelerator_denied_or_unavailable"
        ],
        "failed_or_incomplete_jobs": [
            job_id for job_id, row in rows.items() if row.get("status") == "failed"
        ],
        "stop_requested": (native / "stop_requested.json").exists(),
    }


def add_remote_observations(data, sample, now):
    """A fresh, exact-owned progress observation proves activity, never FULL."""
    if not (
        sample.get("kind") == "read_only_live_progress_sample_not_complete_native_proof"
        and sample.get("method") == "read_only_contents_GET"
        and sample.get("remote_runtime_mutated") is False
        and sample.get("completed_native_proof") is False
    ):
        return
    try:
        observed = datetime.fromisoformat(sample["observed_at_utc"])
        age = (now - observed).total_seconds()
        limit = min(600, float(sample["freshness_limit_seconds"]))
    except (KeyError, TypeError, ValueError):
        return
    if not 0 <= age <= limit:
        return
    for campaign in data.values():
        active = campaign["state"].get("active_sessions") or {}
        jobs, proven = job_lookup(campaign["plan"]), {}
        for entry in sample.get("samples", []):
            job_id, session = entry.get("job_id"), entry.get("session")
            counts = entry.get("count") or {}
            if (
                job_id not in jobs
                or active.get(session) != job_id
                or campaign["state"].get("jobs", {}).get(job_id, {}).get("status") != "running"
                or entry.get("status") != "running"
                or entry.get("failed") is not False
                or entry.get("complete") is not False
                or entry.get("failure") is not None
                or entry.get("stage") not in {"native_OFF", "OFF_behavior", "ON_behavior"}
                or not any(
                    type(counts.get(k)) is int and counts[k] > 0
                    for k in ("completed", "actual_generation_calls", "n_baselines")
                )
            ):
                continue
            proven[job_id] = {
                "job_id": job_id,
                "session": session,
                "stage": entry["stage"],
                "counts": counts,
                "observed_at_utc": observed.isoformat(),
                "age_seconds": age,
                "FULL_verified": False,
            }
        if proven:
            campaign["status"].update(
                remote_running_confirmed=len(proven),
                remote_progress_observations=list(proven.values()),
                remote_running_note="최근 10분 내 읽기 전용 실행 관측. 완료·성과 증거 아님.",
            )


def build_status(root=ROOT, *, native_root=Path("/home/jdj98/mindscopex_supervision"), now=None):
    root, native_root = Path(root), Path(native_root)
    now = now or datetime.now(UTC)
    warnings, data = [], {}
    for key, spec in CAMPAIGNS.items():
        directory = root / "results/analysis" / spec["directory"]
        state = read_json(directory / "state.json", warnings)
        plan = read_json(root / "experiments/queues" / (spec["directory"] + ".json"), warnings)
        data[key] = {
            "state": state,
            "plan": plan,
            "directory": directory,
            "status": campaign_status(
                spec["name"], state, plan, directory, native_root / spec["directory"]
            ),
        }
    remote_sample = root / "results/runtime/feature_remote_progress_20261031.json"
    if remote_sample.exists():
        add_remote_observations(data, read_json(remote_sample, warnings), now)
    main_reports = [
        read_json(p, warnings)
        for p in sorted(data["main"]["directory"].glob("cycles/*/cycle_report.json"))
    ]
    root_report = data["main"]["directory"] / "cycle_report.json"
    if root_report.exists():
        main_reports.append(read_json(root_report, warnings))
    summaries = [
        read_json(p, warnings) for p in sorted(data["aux"]["directory"].glob("b*/summary.json"))
    ]
    main = scientific_main(data["main"]["state"], data["main"]["plan"], main_reports)
    aux = scientific_aux(data["aux"]["state"], data["aux"]["plan"], summaries)
    by_model = []
    for model in MODELS:
        a, b = (
            [r for r in main if r["model_id"] == model],
            [r for r in aux if r["model_id"] == model],
        )
        by_model.append(
            {
                "model_id": model,
                "main_FULL_jobs": len(a),
                "pilot_FULL_chunks": len(b),
                "intervention_effect_status": "verified_counts_available"
                if any(r["policy_gate"] for r in a)
                else "not_measured_or_no_candidate"
                if a
                else "not_executed_or_not_FULL_verified",
                "no_result_is_not_zero_effect": True,
            }
        )
    statuses = {k: v["status"] for k, v in data.items()}
    confirmations = [r for r in main if r["fixed_policy_fresh_cohort_review"]]
    passed = [r for r in confirmations if r["weak_confirmation_passed"]]
    full_gate = [r for r in main if r["policy_gate"]]
    models_completed = len({r["model_id"] for r in main + aux})
    allocated = sum(len(s["allocation_confirmed_snapshots"]) for s in statuses.values())
    launching = sum(len(s["launcher_in_progress"]) for s in statuses.values())
    remote = sum(s["remote_running_confirmed"] or 0 for s in statuses.values())
    remote_note = (
        f"최근 원격 추론 관측 {remote}개(미관측 세션 상태는 미확인)"
        if remote
        else "실제 원격 추론 여부 미확인"
    )
    quota_models = {m for s in statuses.values() for m in s["quota_waiting_models"]}
    failed = sum(len(s["failed_or_incomplete_jobs"]) for s in statuses.values())
    planned_jobs = sum(s["planned_jobs"] for s in statuses.values())
    shared_cohorts = 0
    for campaign in data.values():
        cohort_models = defaultdict(set)
        for job in job_lookup(campaign["plan"]).values():
            if sha_string(job.get("dataset_sha256")):
                cohort_models[job["dataset_sha256"]].add(job.get("model_id"))
        shared_cohorts += sum(set(MODELS) <= models for models in cohort_models.values())
    lines = [
        f"준비된 작업 {planned_jobs}개 · 모델 4종 공통 데이터 {shared_cohorts}묶음 예약 · "
        f"FULL 검증 결과가 있는 모델 {models_completed}/4종.",
        f"할당 확인 기록 {allocated}개 · 런처 진행 {launching}개 · "
        f"{remote_note} · 자원 대기 모델 {len(quota_models)}종.",
        f"본 실험 FULL {len(main)}개 · 개입 효과 수치가 있는 결과 {len(full_gate)}개 · "
        f"실패·불완전 {failed}개는 성과에서 제외.",
        f"동결 후보 새 데이터 검증 {len(confirmations)}개 · 약한 통과 신호 {len(passed)}개 · "
        "SAE와 dense 방향, GPU 조건은 별도 표시.",
        f"표현 개선 DISC pilot FULL {len(aux)}개 chunk · 특징 인과 증거 아님 · "
        "실험 11/1 17:00 종료, 정리 17:10까지(한국시간).",
    ]
    return {
        "schema_version": 1,
        "generated_at_utc": now.isoformat(),
        "generated_at_kst": now.astimezone(KST).isoformat(),
        "chat_push": False,
        "experiment_deadline_utc": DEADLINE.isoformat(),
        "report_deadline_utc": REPORT_END.isoformat(),
        "phase": "final" if now >= REPORT_END else "cleanup" if now >= DEADLINE else "monitoring",
        "refresh_seconds": 60,
        "remote_calls_performed": False,
        "cached_audits_only": True,
        "campaigns": statuses,
        "models": by_model,
        "main_verified_results": main,
        "main_hardware_cohort_groups": groups(main),
        "pilot_verified_results": aux,
        "pilot_hardware_cohort_groups": groups(aux, pilot=True),
        "five_lines": lines,
        "warnings": warnings,
        "limitations": [
            "FULL는 기존 엄격 감사 기록을 재사용한 표시. "
            "이 리포터는 ZIP·가중치·토큰을 새로 검증하지 않음.",
            "실패한 c01의 부분 결과(적격쌍 포함)는 공식 효과·확증 수치에 포함하지 않음.",
            "미실행·대기·후보 없음은 효과 0이 아님. "
            "GPU 종류·수치 모드·모델·cohort는 합산하지 않음.",
            "하드웨어 구분은 저장된 영수증 수준. 본 실험 영수증에는 framework 버전이 없으며, "
            "동일 pilot chunk는 GPU가 달라도 독립 시행으로 중복 집계하지 않음.",
            "새 cohort 재검증은 알려진 규칙의 새 세계 검증. "
            "일반적인 함정 피처나 외부 CRT 일반화의 증명은 아님.",
            "행동 pilot은 DISC 개발용. 표현·가독성 여러 단서가 함께 바뀌며, "
            "SAE나 방향 개입 실험이 아님.",
        ],
        "plan": {
            "main": "함정답→대조문항 정답 쌍 확보 → DISC 후보 선택 → 후보 동결 → "
            "새 cohort CONFIRM·무작위 대조 검증",
            "aux": "짧은 이름·관계 단계·발언 출처·현재 위치를 명확히 한 64문항/배치. "
            "OFF64·ON512, greedy 각 1회.",
            "resource": "2B T4와 대형 모델 G4 역할 분리. 할당 가능한 작업만 실행하며, "
            "4개 모델에는 동일 데이터 예약.",
        },
    }


def render(status):
    def esc(value):
        return html.escape(str(value))

    def model_label(model):
        if model["intervention_effect_status"] == "verified_counts_available":
            return "개입 수치 확인"
        return "효과 미측정 / 검증 대기"

    lines = "".join(f"<li>{esc(line)}</li>" for line in status["five_lines"])
    links = " · ".join(
        f'<a href="{esc(s["dashboard"])}">{esc(s["name"])} 상세</a>'
        for s in status["campaigns"].values()
    )
    rows = "".join(
        f"<tr><td>{esc(m['model_id'])}</td><td>{m['main_FULL_jobs']}</td>"
        f"<td>{m['pilot_FULL_chunks']}</td><td>{model_label(m)}</td></tr>"
        for m in status["models"]
    )
    effects = []
    for entry in status["main_verified_results"]:
        gate = entry.get("policy_gate")
        title = f"{entry['model_id']} · {entry['job_id']}"
        body = (
            (
                f"유형 {entry.get('policy_kind')} · "
                f"지정 함정답→정답 {gate.get('designated_lure_repairs', '미기록')}개 · "
                f"원래 정답→오답 {gate.get('harms', '미기록')}개 · "
                "무작위 대조와 같은 조건으로 비교한 "
                f"순개선 {gate.get('matched_net_gain', '미기록')}개"
            )
            if gate
            else "FULL 회수·감사 완료. 개입 후보/효과 수치 없음 — 개입 효과 0이라는 뜻이 아님."
        )
        effects.append(
            f"<article><h3>{esc(title)}</h3><p>{esc(body)}</p>"
            f"<small>{esc(entry['hardware_stratum'])}</small></article>"
        )
    for group in status["pilot_hardware_cohort_groups"]:
        m = group.get("metrics") or {}
        effects.append(
            f"<article><h3>DISC 행동 pilot · {esc(group['model_id'])}</h3>"
            f"<p>검증 chunk {esc(group['completed_chunks'])} · "
            f"함정답/대조 정답 {esc(m.get('OFF_lure_clean_correct', '미기록'))}쌍 · "
            f"추론으로 교정 {esc(m.get('ON_recovered_pairs', '미기록'))}쌍 · "
            f"잘림 {esc(m.get('truncated', '미기록'))}회</p>"
            f"<small>{esc(group['hardware_stratum'])} · "
            "다른 cohort/GPU와 합산 없음</small></article>"
        )
    limitations = "".join(f"<li>{esc(x)}</li>" for x in status["limitations"])
    plans = "".join(f"<p>{esc(value)}</p>" for value in status["plan"].values())
    evidence = "".join(effects) or "<p>효과를 해석할 FULL 결과 대기. 미실행은 효과 0이 아님.</p>"
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="60"><title>함정 피처 연구 · 통합 현황</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1060px;margin:40px auto;
padding:0 22px;color:#17202b;background:#f7f9fc;line-height:1.7}}
h1{{font-size:27px}}h2{{margin-top:34px}}a{{color:#285fb0}}li{{margin:10px 0}}
table{{border-collapse:collapse;width:100%;background:white}}
td,th{{padding:12px;text-align:left;border-bottom:1px solid #ddd}}
article{{padding:12px 18px;background:white;border-left:4px solid #466cab;margin:16px 0}}
small{{color:#536171}}.note{{color:#5d6774}}</style>
<h1>함정 피처 연구 · 통합 현황</h1>
<p class="note">갱신 {esc(status["generated_at_kst"])} · {esc(status["phase"])}
· 원격 작업 변경 없음</p>
<ol>{lines}</ol><p>{links}</p><h2>모델별 검증 결과</h2>
<table><tr><th>모델</th><th>본 실험 FULL</th><th>pilot FULL chunk</th><th>해석</th></tr>
{rows}</table><h2>검증 완료 근거만 보기</h2>{evidence}
<h2>이번 창의 실험 계획</h2>{plans}<h2>해석 범위</h2><ul>{limitations}</ul>
<p class="note">실험 종료: 2026-11-01 17:00 KST · 최종 회수·정리 표시: 17:10 KST
· 저장된 감사 기록만 읽음 · 채팅 자동 전송 없음</p></html>"""


class ReportLock:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.handle = Path(path).open("a+b")

    def __enter__(self):
        if os.name == "nt":
            import msvcrt

            self.handle.seek(0)
            if not self.handle.read(1):
                self.handle.write(b"\0")
                self.handle.flush()
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *args):
        self.handle.close()


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(content)
        pending = Path(handle.name)
    os.replace(pending, path)


def write_report(status, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with ReportLock(output / "write.lock"):
        atomic_text(output / "status.json", json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        atomic_text(output / "summary_5lines.txt", "\n".join(status["five_lines"]) + "\n")
        atomic_text(output / "index.html", render(status))


def watch(
    root=ROOT,
    *,
    output=None,
    native_root=Path("/home/jdj98/mindscopex_supervision"),
    once=False,
    clock=None,
    sleeper=None,
):
    clock, sleeper = clock or (lambda: datetime.now(UTC)), sleeper or time.sleep
    output = Path(output) if output else Path(root) / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with ReportLock(output / "watch.lock"):
        while True:
            status = build_status(root, native_root=native_root, now=clock())
            both_stopped = all(s["stop_requested"] for s in status["campaigns"].values())
            if both_stopped:
                status["phase"] = "both_campaigns_stop_requested"
            write_report(status, output)
            if once or both_stopped or clock() >= REPORT_END:
                return status
            sleeper(min(60, max(0, (REPORT_END - clock()).total_seconds())))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--native-root", type=Path, default=Path("/home/jdj98/mindscopex_supervision")
    )
    args = parser.parse_args(argv)
    try:
        status = watch(args.root, output=args.output, native_root=args.native_root, once=args.once)
    except (BlockingIOError, PermissionError) as exc:
        print("reporter_already_running_or_write_locked: " + type(exc).__name__, file=sys.stderr)
        return 2
    print("\n".join(status["five_lines"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
