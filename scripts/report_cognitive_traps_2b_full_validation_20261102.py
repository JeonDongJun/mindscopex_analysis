"""Combine preserved pilot and new behavioral runs without loading a model.

The 192 cases form 48 worlds, each with four versions. All planned denominators
are retained; CF persistence errors are never counted as original trap effects.
"""

# Keep embedded authored HTML and JavaScript on readable source lines.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("trap", "clean", "counterfactual", "counterfactual_clean")
OUTCOMES = ("correct", "lure", "other", "truncated", "format_error", "error", "missing")
VALID = {"correct", "lure", "other"}
BRANCHES = {
    "missing": ("미관측", "실행·수집을 완료한 뒤 판단한다."),
    "error": ("실행 오류", "모델의 추론 실패와 구분해 실행 환경을 확인한다."),
    "truncated": ("최종 답 없이 잘림", "반복과 계산 진행을 구분하고 별도 예산 비교를 설계한다."),
    "format_error": ("최종 형식 오류", "정답을 구제하지 않고 출력 형식을 별도 진단한다."),
    "both_correct": (
        "trap·clean 모두 정답",
        "오류를 강요하지 않고 새로운 미끼 구조나 다른 연구 대상을 검토한다.",
    ),
    "eligible": (
        "trap 함정답·clean 정답",
        "개발 후보로 보존하고 새 세계에서 대비를 재현한 뒤 개입 후보를 고정한다.",
    ),
    "non_lure_error": (
        "trap 기타 오답·clean 정답",
        "실제 답을 읽고 사전에 가정한 지름길 답·오류 가설을 수정한다.",
    ),
    "reverse": ("trap 정답·clean 오답", "목록화 대조 자체의 이해 가능성과 표현 효과를 검증한다."),
    "both_wrong": (
        "trap·clean 모두 오답",
        "일반 난도·공통 오독을 먼저 줄이고 쉬운 대조를 검증한다.",
    ),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def visible_answer(text: str, initial_thinking: bool) -> str | None:
    thinking, cursor, visible = initial_thinking, 0, []
    for match in re.finditer(r"</?think>", text, flags=re.IGNORECASE):
        if not thinking:
            visible.append(text[cursor : match.start()])
        opening = not match.group().startswith("</")
        if opening == thinking:
            return None
        thinking, cursor = opening, match.end()
    if thinking:
        return None
    visible.append(text[cursor:])
    match = re.fullmatch(r"\s*(?:(?:[Aa]nswer|정답)\s*:\s*)?([A-D])\s*", "".join(visible))
    return match[1] if match else None


def independently_score(row: dict, case: dict) -> tuple[str, str | None]:
    if row.get("status") == "error":
        return "error", None
    answer = visible_answer(row.get("score_text", ""), row["mode"] == "on")
    ids = row.get("generated_ids", [])
    ended = bool(ids and ids[-1] in row.get("generation_stop_ids", []))
    if len(ids) >= row["max_new_tokens"] and not ended:
        return "truncated", answer
    if answer is None:
        return "format_error", None
    if answer == case["correct_answer"]:
        return "correct", answer
    return ("lure" if answer == case["lure_answer"] else "other"), answer


def classify_pair(trap: str, clean: str) -> str:
    """Mutually exclusive diagnostics, with censoring ahead of wrong answers."""
    if trap not in OUTCOMES or clean not in OUTCOMES:
        raise ValueError("Unknown outcome")
    for outcome in ("missing", "error", "truncated", "format_error"):
        if outcome in (trap, clean):
            return outcome
    if trap == clean == "correct":
        return "both_correct"
    if clean == "correct":
        return "eligible" if trap == "lure" else "non_lure_error"
    return "reverse" if trap == "correct" else "both_wrong"


def load_cases(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return value if isinstance(value, list) else value["cases"]


def counts(rows: list[dict]) -> dict:
    counter = Counter(row["outcome"] for row in rows)
    return {outcome: counter[outcome] for outcome in OUTCOMES}


def build_summary(dataset: Path, pilot: Path, inputs: list[Path], *, allow_partial=False) -> dict:
    cases, pilot_cases = load_cases(dataset), load_cases(pilot)
    by_id = {case["case_id"]: case for case in cases}
    pilot_ids = {case["case_id"] for case in pilot_cases}
    if len(by_id) != len(cases) or not pilot_ids <= by_id.keys():
        raise ValueError("Duplicate cases or pilot is not a subset")
    if any(by_id[c["case_id"]] != c for c in pilot_cases):
        raise ValueError("Pilot case values differ from full authored dataset")
    worlds = defaultdict(dict)
    for case in cases:
        world = worlds[case["scenario_id"]]
        if case["condition"] in world:
            raise ValueError("Duplicate condition within a world")
        world[case["condition"]] = case
    if any(set(world) != set(CONDITIONS) for world in worlds.values()):
        raise ValueError("Every world must have all four conditions")
    if any(
        len({c["case_id"] in pilot_ids for c in world.values()}) != 1 for world in worlds.values()
    ):
        raise ValueError("A world must not be split between pilot and additional cohorts")
    observed, source_files = {}, []
    for path in inputs:
        source_files.append({"path": str(path.resolve()), "sha256": sha(path)})
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["case_id"], row["mode"]
            if key in observed:
                raise ValueError(f"Duplicate input key: {key}")
            if key[0] not in by_id or key[1] not in ("off", "on"):
                raise ValueError(f"Unexpected input key: {key}")
            case = by_id[key[0]]
            if row.get("status") not in {"ok", "error"}:
                raise ValueError(f"Unknown execution status: {key}")
            expected_key = hashlib.sha256(key[0].encode()).hexdigest()[:20] + "_" + key[1]
            if row.get("run_key") != expected_key:
                raise ValueError(f"Run key mismatch: {key}")
            if (
                row.get("scoring_protocol")
                != "strict_visible_final_non_think_special_ids_removed_v2"
            ):
                raise ValueError(f"Scoring protocol mismatch: {key}")
            for field in ("family", "condition", "scenario_id", "correct_answer", "lure_answer"):
                if row.get(field) != case.get(field):
                    raise ValueError(f"Case binding mismatch: {key} {field}")
            expected_budget = 2048 if key[1] == "on" else 64
            prompt = row["prompt"]
            if row["max_new_tokens"] != expected_budget:
                raise ValueError(f"Budget mismatch: {key}")
            if row["enable_thinking"] is not (key[1] == "on") or prompt["initial_thinking"] is not (
                key[1] == "on"
            ):
                raise ValueError(f"Native mode mismatch: {key}")
            if case["question"] not in prompt["text"] or any(
                f"{label}. {text}" not in prompt["text"] for label, text in case["options"].items()
            ):
                raise ValueError(f"Authored text not in prompt: {key}")
            if (
                digest(prompt["input_ids"]) != prompt["ids_sha256"]
                or hashlib.sha256(prompt["text"].encode()).hexdigest() != prompt["text_sha256"]
            ):
                raise ValueError(f"Prompt hash mismatch: {key}")
            outcome, answer = independently_score(row, case)
            if (outcome, answer) != (row["outcome"], row.get("answer")):
                raise ValueError(f"Independent grading mismatch: {key}")
            if row.get("status") == "ok" and (
                digest(row["generated_ids"]) != row["generated_ids_sha256"]
                or len(row["generated_ids"]) != row["generated_tokens"]
            ):
                raise ValueError(f"Generation ID mismatch: {key}")
            observed[key] = row
    planned = {(case_id, mode) for case_id in by_id for mode in ("off", "on")}
    missing = sorted(planned - observed.keys())
    if missing and not allow_partial:
        raise ValueError(f"Incomplete run: {len(missing)} planned sequences missing")
    details = []
    for case in cases:
        for mode in ("off", "on"):
            row = observed.get((case["case_id"], mode), {})
            text = row.get("score_text", "")
            line_counts = Counter(line.strip() for line in text.splitlines() if line.strip())
            details.append(
                {
                    "case_id": case["case_id"],
                    "scenario_id": case["scenario_id"],
                    "family": case["family"],
                    "condition": case["condition"],
                    "mode": mode,
                    "cohort": "pilot" if case["case_id"] in pilot_ids else "additional",
                    "outcome": row.get("outcome", "missing"),
                    "answer": row.get("answer"),
                    "correct_answer": case["correct_answer"],
                    "lure_answer": case["lure_answer"],
                    "generated_tokens": row.get("generated_tokens"),
                    "elapsed_seconds": row.get("elapsed_seconds"),
                    "has_closing_think": "</think>" in text,
                    "max_exact_line_repeats": max(line_counts.values(), default=0),
                    "tail_excerpt": text[-700:],
                    "question": case["question"],
                    "options": case["options"],
                }
            )
    detail_index = {(row["case_id"], row["mode"]): row for row in details}
    pairs = []
    for scenario_id, world in worlds.items():
        for mode in ("off", "on"):
            trap, clean, cf, cfc = (detail_index[world[c]["case_id"], mode] for c in CONDITIONS)
            branch = classify_pair(trap["outcome"], clean["outcome"])
            pairs.append(
                {
                    "scenario_id": scenario_id,
                    "family": trap["family"],
                    "cohort": trap["cohort"],
                    "mode": mode,
                    "branch": branch,
                    "eligible": branch == "eligible",
                    "trap_outcome": trap["outcome"],
                    "clean_outcome": clean["outcome"],
                    "trap_answer": trap["answer"],
                    "clean_answer": clean["answer"],
                    "counterfactual_outcome": cf["outcome"],
                    "counterfactual_clean_outcome": cfc["outcome"],
                    "counterfactual_both_correct": cf["outcome"] == cfc["outcome"] == "correct",
                    "reverse_lure": trap["outcome"] == "correct" and clean["outcome"] == "lure",
                }
            )
    summaries, pair_summaries, cost_summaries = [], [], []
    for cohort in ("all", "pilot", "additional"):
        for mode in ("off", "on"):
            selected = [
                r
                for r in details
                if r["mode"] == mode and (cohort == "all" or r["cohort"] == cohort)
            ]
            selected_pairs = [
                r for r in pairs if r["mode"] == mode and (cohort == "all" or r["cohort"] == cohort)
            ]
            for condition in ("all", *CONDITIONS):
                group = [r for r in selected if condition == "all" or r["condition"] == condition]
                summaries.append(
                    {
                        "cohort": cohort,
                        "mode": mode,
                        "condition": condition,
                        "planned": len(group),
                        **counts(group),
                    }
                )
            tokens = [r["generated_tokens"] for r in selected if r["generated_tokens"] is not None]
            times = [r["elapsed_seconds"] for r in selected if r["elapsed_seconds"] is not None]
            cost_summaries.append(
                {
                    "cohort": cohort,
                    "mode": mode,
                    "planned": len(selected),
                    "token_measurements": len(tokens),
                    "generated_tokens_total": sum(tokens),
                    "generated_tokens_mean": statistics.mean(tokens) if tokens else None,
                    "generated_tokens_median": statistics.median(tokens) if tokens else None,
                    "time_measurements": len(times),
                    "elapsed_seconds_sum": sum(times) if times else None,
                }
            )
            clean_correct = sum(p["clean_outcome"] == "correct" for p in selected_pairs)
            n_eligible = sum(p["eligible"] for p in selected_pairs)
            pair_summaries.append(
                {
                    "cohort": cohort,
                    "mode": mode,
                    "planned_worlds": len(selected_pairs),
                    "eligible_worlds": n_eligible,
                    "eligible_fraction_all_worlds": n_eligible / len(selected_pairs)
                    if selected_pairs
                    else None,
                    "clean_correct_worlds": clean_correct,
                    "eligible_given_clean_correct": n_eligible / clean_correct
                    if clean_correct
                    else None,
                    "reverse_lure_worlds": sum(p["reverse_lure"] for p in selected_pairs),
                    "counterfactual_both_correct_worlds": sum(
                        p["counterfactual_both_correct"] for p in selected_pairs
                    ),
                    "branches": {
                        b: sum(p["branch"] == b for p in selected_pairs) for b in BRANCHES
                    },
                }
            )
    family_summaries = []
    for family in sorted({c["family"] for c in cases}):
        for mode in ("off", "on"):
            group = [p for p in pairs if p["family"] == family and p["mode"] == mode]
            family_summaries.append(
                {
                    "family": family,
                    "mode": mode,
                    "planned_worlds": len(group),
                    "eligible_worlds": sum(p["eligible"] for p in group),
                    **{b: sum(p["branch"] == b for p in group) for b in BRANCHES},
                }
            )
    return {
        "schema_version": 1,
        "coverage": {
            "cases": len(cases),
            "worlds": len(worlds),
            "families": len({c["family"] for c in cases}),
            "planned_sequences": len(planned),
            "observed_sequences": len(observed),
            "missing_keys": missing,
            "complete": not missing,
            "independent_grading_passed": True,
        },
        "inputs": {
            "dataset_path": str(dataset.resolve()),
            "dataset_sha256": sha(dataset),
            "pilot_dataset_sha256": sha(pilot),
            "behavior_files": source_files,
            "reporter_sha256": sha(Path(__file__)),
        },
        "behavior": summaries,
        "pairs": pairs,
        "pair_summaries": pair_summaries,
        "families": family_summaries,
        "costs": cost_summaries,
        "details": details,
        "branch_definitions": {k: {"label": v[0], "followup": v[1]} for k, v in BRANCHES.items()},
        "limitations": [
            "기존 영어 개발 후보 192문항이며 독립 일반화·사람 대상 검증이 아니다.",
            "192문항은 48세계×4조건이고 세계는 12개 생성 규칙 안에 묶여 있다.",
            "파일럿 12세계는 재사용, 추가 36세계는 같은 생성 규칙의 새 실행으로 분리 보고한다.",
            "clean은 목록화 표현 대조이며 쉬운 정답 대조임이 검증된 것은 아니다.",
            "반사실 조건의 lure는 원래 정답 지속 선택이므로 원래 trap 효과로 합산하지 않는다.",
            "잘림·형식·실행 오류를 함정답으로 세지 않고 계획 분모에 남긴다.",
            "단일 greedy 실행이며 모드별 출력 상한은 OFF64/ON2048이다.",
            "추가 실행과 파일럿의 시간은 서로 다른 세션 관측이며 하드웨어 성능 순위로 해석하지 않는다.",
            "반복 문장 횟수는 문자열 진단이며 인지 기전이나 잘림의 원인을 증명하지 않는다.",
            "후속 설계 제안은 현재 자료를 보고 만든 개발 결정이며 새 holdout 전에 후보·개입을 동결해야 한다.",
        ],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            for row in rows
        )


def markdown_report(s: dict) -> str:
    c = s["coverage"]
    lines = [
        "# 영어 192문항 · 2B 전체 행동 검증",
        "",
        f"{c['cases']}문항 / {c['worlds']}세계 / {c['families']}유형, 실행 {c['observed_sequences']}/{c['planned_sequences']}.",
        "",
        "파일럿 48문항×두 모드 96응답은 보존·재사용하고 추가 144문항×두 모드를 별도 실행한다.",
        "",
        "| 범위 | 모드 | 정답/계획 | 지정 오답 | 기타 오답 | 잘림 | 형식/실행/미관측 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    if not c["complete"]:
        lines[2:2] = [
            "**중간 집계: 추가 실행 중이다. 미관측 문항을 오답으로 해석하거나 최종 결론을 내리지 않는다.**",
            "",
        ]
    for row in s["behavior"]:
        if row["condition"] == "all":
            lines.append(
                f"| {row['cohort']} | {row['mode']} | {row['correct']}/{row['planned']} | {row['lure']} | {row['other']} | {row['truncated']} | {row['format_error']}/{row['error']}/{row['missing']} |"
            )
    lines += [
        "",
        "반사실 조건의 지정 오답은 원래 정답을 계속 고른 오류이므로 이 표의 모든 lure를 trap 효과로 해석하지 않는다.",
        "",
        "| 범위 | 모드 | 적격/전체 세계 | clean 정답 세계 | 적격/clean 정답 | 반대 방향(lure) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in s["pair_summaries"]:
        rate = row["eligible_given_clean_correct"]
        lines.append(
            f"| {row['cohort']} | {row['mode']} | {row['eligible_worlds']}/{row['planned_worlds']} | {row['clean_correct_worlds']} | {f'{rate:.1%}' if rate is not None else '미관측'} | {row['reverse_lure_worlds']} |"
        )
    lines += [
        "",
        "적격은 trap에서 지정 함정답, clean에서 정답을 동시에 선택한 세계다. 반대 방향은 trap 정답·clean 지정 함정답이다.",
        "",
        "| 진단 분기 | OFF 세계 | ON 세계 | 다음 확인 |",
        "|---|---:|---:|---|",
    ]
    all_pairs = {r["mode"]: r for r in s["pair_summaries"] if r["cohort"] == "all"}
    for code, (label, followup) in BRANCHES.items():
        lines.append(
            f"| {label} | {all_pairs['off']['branches'][code]} | {all_pairs['on']['branches'][code]} | {followup} |"
        )
    lines += [
        "",
        "이는 관측 답에 따른 진단 분류이며 내부 오류 원인의 확정이 아니다.",
        "",
        "| 유형 | 모드 | 적격/세계 | 둘 다 정답 | 역방향 | 둘 다 오답 | 잘림 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in s["families"]:
        lines.append(
            f"| {row['family']} | {row['mode']} | {row['eligible_worlds']}/{row['planned_worlds']} | {row['both_correct']} | {row['reverse']} | {row['both_wrong']} | {row['truncated']} |"
        )
    lines += ["", *["- " + text for text in s["limitations"]], ""]
    return "\n".join(lines)


def html_report(s: dict) -> str:
    # User-authored and generated text is displayed through textContent; escape
    # the embedded JSON's '<' so response text cannot terminate this script.
    data = json.dumps(s, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    md = html.escape(markdown_report(s))
    return r"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>영어 192문항 · 2B 전체 검증</title>
<style>body{font:15px/1.6 system-ui,sans-serif;background:#f3f6fb;color:#172436;margin:0;padding:32px}main{max-width:1320px;margin:auto}section{background:white;padding:24px;margin:20px 0;border:1px solid #dbe3ee;border-radius:12px}select{padding:8px;margin:5px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:8px;border-bottom:1px solid #dbe3ee;text-align:left}th{background:#f5f7fb}.scroll{overflow:auto}.bar{display:flex;height:25px;min-width:280px}.part{height:25px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 system-ui}#detail{white-space:pre-wrap;padding:16px;background:#f5f7fb}.click{cursor:pointer}small{color:#506277}</style>
<main><h1>영어 192문항 · 2B 전체 행동 검증</h1><p id="coverage"></p>
<p>문항 192개는 48세계 × 네 조건입니다. 파일럿 12세계와 추가 36세계를 분리해 비교할 수 있습니다. 지정 오답이 모두 원래 trap 효과를 뜻하지 않습니다.</p>
<section><label>모드 <select id="mode"><option value="off">reasoning OFF</option><option value="on">reasoning ON</option></select></label>
<label>범위 <select id="cohort"><option value="all">전체 48세계</option><option value="pilot">기존 파일럿 12세계</option><option value="additional">추가 36세계</option></select></label>
<label>유형 <select id="family"><option value="all">모든 유형</option></select></label>
<div id="outcomeCounts"></div><h2>trap / clean 진단</h2><div id="branches"></div><p id="eligible"></p><small>상호배타 분류입니다. 잘림·오류는 완결 오답보다 먼저 분리합니다. 관측 분류 자체는 인과적 진단이 아닙니다.</small></section>
<section><h2>세계별 네 조건</h2><p>셀을 누르면 문항·보기·선택 답·응답 끝부분을 확인할 수 있습니다.</p><div class="scroll"><table><thead><tr><th>유형 / 세계</th><th>trap</th><th>clean</th><th>반사실</th><th>반사실 clean</th><th>진단</th></tr></thead><tbody id="worlds"></tbody></table></div><div id="detail">셀을 선택하세요.</div></section>
<section><h2>전체 요약과 해석 범위</h2><pre>__MARKDOWN__</pre></section></main>
<script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), el=x=>document.getElementById(x);
const colors={correct:'#216e53',lure:'#c44545',other:'#a67422',truncated:'#6c57a7',format_error:'#7f6600',error:'#333',missing:'#abb4c0'};
const labels={correct:'정답',lure:'지정 오답',other:'기타 오답',truncated:'잘림',format_error:'형식 오류',error:'실행 오류',missing:'미관측'};
const E=(tag,text)=>{let n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n};
el('coverage').textContent=`${D.coverage.complete?'완료':'중간 집계 — 최종 결과 아님'} · ${D.coverage.cases}문항 · ${D.coverage.worlds}세계 · 실행 ${D.coverage.observed_sequences}/${D.coverage.planned_sequences} · 관측 응답 독립 재채점 통과`;
[...new Set(D.details.map(r=>r.family))].sort().forEach(f=>{let n=E('option',f);n.value=f;el('family').append(n)});
function draw(){let mode=el('mode').value,cohort=el('cohort').value,family=el('family').value;
let pairs=D.pairs.filter(r=>r.mode===mode&&(cohort==='all'||r.cohort===cohort)&&(family==='all'||r.family===family));
let rows=D.details.filter(r=>r.mode===mode&&(cohort==='all'||r.cohort===cohort)&&(family==='all'||r.family===family)),oc=el('outcomeCounts');oc.replaceChildren();
oc.append(E('p',`문항 정답 ${rows.filter(r=>r.outcome==='correct').length}/${rows.length} · 지정 오답(반사실 포함) ${rows.filter(r=>r.outcome==='lure').length} · 잘림 ${rows.filter(r=>r.outcome==='truncated').length} · 미관측 ${rows.filter(r=>r.outcome==='missing').length}`));
let bar=E('div');bar.className='bar';Object.keys(colors).forEach(o=>{let n=rows.filter(r=>r.outcome===o).length;if(n){let part=E('span');part.className='part';part.style.background=colors[o];part.style.width=(100*n/rows.length)+'%';part.title=labels[o]+': '+n;bar.append(part)}});oc.append(bar);
el('branches').replaceChildren();let tb=E('table');Object.entries(D.branch_definitions).forEach(([code,def])=>{let tr=E('tr');tr.append(E('td',def.label),E('td',pairs.filter(p=>p.branch===code).length+' / '+pairs.length),E('td',def.followup));tb.append(tr)});el('branches').append(tb);
el('eligible').textContent=`적격 세계 ${pairs.filter(p=>p.eligible).length}/${pairs.length}; clean 정답 세계 ${pairs.filter(p=>p.clean_outcome==='correct').length}/${pairs.length}`;
let body=el('worlds');body.replaceChildren();pairs.forEach(p=>{let tr=E('tr');tr.append(E('td',p.family+' / '+p.scenario_id+' ['+p.cohort+']'));
['trap','clean','counterfactual','counterfactual_clean'].forEach(c=>{let r=D.details.find(x=>x.scenario_id===p.scenario_id&&x.mode===mode&&x.condition===c),td=E('td',labels[r.outcome]+' · '+(r.answer??'—'));td.className='click';td.style.color=colors[r.outcome];td.title=r.case_id+'; tokens='+(r.generated_tokens??'unobserved');td.tabIndex=0;const show=()=>el('detail').textContent=r.case_id+' | '+r.mode+' | '+labels[r.outcome]+'\n\n'+r.question+'\n\n'+Object.entries(r.options).map(([k,v])=>k+'. '+v).join('\n')+'\n\n정답 '+r.correct_answer+' / 지정 오답 '+r.lure_answer+' / 선택 '+(r.answer??'없음')+' / 생성 토큰 '+(r.generated_tokens??'미관측')+'\n\n응답 끝부분(중간 추론을 정답으로 구제하지 않음):\n'+r.tail_excerpt;td.addEventListener('click',show);td.addEventListener('keydown',e=>{if(e.key==='Enter')show()});tr.append(td)});tr.append(E('td',D.branch_definitions[p.branch].label));body.append(tr)})}
['mode','cohort','family'].forEach(x=>el(x).addEventListener('change',draw));draw();
</script></html>""".replace("__MARKDOWN__", md).replace("__DATA__", data)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/all.json",
    )
    parser.add_argument(
        "--pilot-dataset",
        type=Path,
        default=ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/pilot.json",
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    summary = build_summary(
        args.dataset, args.pilot_dataset, args.input, allow_partial=args.allow_partial
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "report.md").write_text(markdown_report(summary), encoding="utf-8")
    (args.output / "report.html").write_text(html_report(summary), encoding="utf-8")
    for name, rows in (
        ("world_pairs.csv", summary["pairs"]),
        ("family_summary.csv", summary["families"]),
        ("behavior_summary.csv", summary["behavior"]),
        ("case_results.csv", summary["details"]),
    ):
        write_csv(args.output / name, rows)
    coverage = {key: value for key, value in summary["coverage"].items() if key != "missing_keys"}
    coverage["missing_sequences"] = len(summary["coverage"]["missing_keys"])
    print(json.dumps({"output": str(args.output), "coverage": coverage}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
