"""CPU-only, stdlib fixtures for the pure component presentation boundary."""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
from collections import Counter

import pytest

from scripts import report_cat_component_precision_20261006 as report


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def summary_from_rows(rows, attempts, chunk):
    base = {(r["phase"], r["case_id"]): r for r in rows if r["arm"] == "baseline"}
    groups = []
    for phase in report.PHASES[:2]:
        for bank in report.banks(chunk):
            for fraction in report.ALPHAS:
                for kind in ("main", "RD", "RA", "norm_scaled_full"):
                    if kind == "norm_scaled_full" and not bank.startswith("loo_"):
                        continue
                    key = (phase, bank, fraction, kind)
                    own = [
                        r
                        for r in rows
                        if (r["phase"], r["bank"], r["fraction"], r["control_kind"]) == key
                    ]
                    plan = [
                        a
                        for a in attempts
                        if (a["phase"], a["bank"], a["fraction"], a["control_kind"]) == key
                    ]
                    group = {
                        "phase": phase,
                        "bank": bank,
                        "fraction": fraction,
                        "control_kind": kind,
                        "planned": len(plan),
                        "actual_generations": sum(not r["generation_reused_noop"] for r in own),
                        "noop_reused": sum(r["generation_reused_noop"] for r in own),
                        "unavailable": sum(a["status"] == "unavailable" for a in plan),
                        "not_run": 0,
                        "n_evaluated": len(own),
                        "correct": sum(r["evaluation_label"] == "correct" for r in own),
                        "lure_to_correct": sum(
                            base[(phase, r["case_id"])]["evaluation_label"] == "lure"
                            and r["evaluation_label"] == "correct"
                            for r in own
                        ),
                        "OTHER_to_correct": sum(
                            base[(phase, r["case_id"])]["evaluation_label"] == "other"
                            and r["evaluation_label"] == "correct"
                            for r in own
                        ),
                        "correct_to_noncorrect": sum(
                            base[(phase, r["case_id"])]["evaluation_label"] == "correct"
                            and r["evaluation_label"] != "correct"
                            for r in own
                        ),
                        "invalid": sum(r["evaluation_label"] == "invalid" for r in own),
                        "truncated": sum(r["evaluation_label"] == "truncated" for r in own),
                        "by_condition": [],
                    }
                    for condition in sorted(report.CONDITIONS):
                        selected = [r for r in own if r["condition"] == condition]
                        selected_plan = [
                            a for a in plan if report.CASES[a["case_id"]][0] == condition
                        ]
                        group["by_condition"].append(
                            {
                                "condition": condition,
                                "unique_inputs": 6 if condition == "numeric_control" else 1,
                                "planned": len(selected_plan),
                                "evaluated": len(selected),
                                "unavailable": sum(
                                    a["status"] == "unavailable" for a in selected_plan
                                ),
                                "not_run": 0,
                                "lure_to_correct": sum(
                                    base[(phase, r["case_id"])]["evaluation_label"] == "lure"
                                    and r["evaluation_label"] == "correct"
                                    for r in selected
                                ),
                                "OTHER_to_correct": sum(
                                    base[(phase, r["case_id"])]["evaluation_label"] == "other"
                                    and r["evaluation_label"] == "correct"
                                    for r in selected
                                ),
                                "correct_to_noncorrect": sum(
                                    base[(phase, r["case_id"])]["evaluation_label"] == "correct"
                                    and r["evaluation_label"] != "correct"
                                    for r in selected
                                ),
                                "correct_preserved": sum(
                                    base[(phase, r["case_id"])]["evaluation_label"] == "correct"
                                    and r["evaluation_label"] == "correct"
                                    for r in selected
                                ),
                                "invalid": sum(
                                    r["evaluation_label"] == "invalid" for r in selected
                                ),
                                "truncated": sum(
                                    r["evaluation_label"] == "truncated" for r in selected
                                ),
                            }
                        )
                    groups.append(group)
    state = Counter(a["status"] for a in attempts)
    return {
        "job": report.JOB,
        "evaluation_role": report.ROLE,
        "status": "completed_known_development_diagnostic",
        **dict.fromkeys(report.FLAGS, True),
        "n_cases": 9,
        "unique_inputs_across_chunks": 9,
        "chunks_are_independent_samples": False,
        "planned_generations_max": 4630,
        "planned_intervention_slots": 4572,
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "n_responses": sum(r["arm"] != "baseline" for r in rows),
        "n_interventions": sum(r["arm"] != "baseline" for r in rows),
        "n_generated_interventions": sum(
            r["arm"] != "baseline" and not r["generation_reused_noop"] for r in rows
        ),
        "n_noop_reused": state["noop_reused"],
        "n_zero_edit_reused": sum(
            r["generation_reused_noop"] and r["actual_edit_l2"] == 0.0 for r in rows
        ),
        "n_equivalent_nonzero_reused": sum(
            r["generation_reused_noop"] and r["actual_edit_l2"] > 0.0 for r in rows
        ),
        "n_unavailable": state["unavailable"],
        "total_generated_responses": sum(not r["generation_reused_noop"] for r in rows),
        "valid_complete_responses": sum(r["valid_complete_answer"] for r in rows),
        "invalid_or_truncated": sum(not r["valid_complete_answer"] for r in rows),
        "all_24_components_prespecified": True,
        "nominal_bank_features": 24,
        "original_trap_active_features": 23,
        "original_trap_inactive_ids": [10174],
        "groups": groups,
        "independent_generalization": False,
        "archive_sha256": digest("FULL mocked archive"),
        "audit": {
            **dict.fromkeys(report.AUDIT_FLAGS, True),
            "input_basis_sha256": digest("frozen basis"),
            "file_sha256": {k: digest(k) for k in report.REQUIRED_HASHES},
        },
    }


def make_run(chunk=1):
    fields = (
        "phase",
        "case_id",
        "arm",
        "bank",
        "fraction",
        "control_kind",
        "random_seed",
        "scope",
    )
    attempts, rows = [], []
    for values in report.expected_attempts(chunk):
        attempt = dict(zip(fields, values, strict=True), status="completed")
        phase, cid, arm, bank, fraction, kind, _seed, _scope = values
        if phase == "bf16_initial" and bank == "full24" and fraction == 1.25 and kind == "RA":
            attempt["status"] = "unavailable"
            attempts.append(attempt)
            continue
        attempts.append(attempt)
        condition, gold, foil = report.CASES[cid]
        raw = foil if condition == "trap" else gold
        if condition == "trap" and kind in {"main", "restoration"} and bank is not None:
            raw = gold
        row = {
            **{k: v for k, v in attempt.items() if k != "status"},
            "condition": condition,
            "raw_text": raw + "<|im_end|>\n<|endoftext|>",
            "hit_max_tokens": False,
            "thinking_protocol_ok": True,
            "reasoning_tokens": 0,
            "generation_reused_noop": False,
            "actual_edit_l2": 0.0 if bank is None else 1.0,
            "actual_capture_calls_this_condition": 1,
            "reused_from_condition_key": None,
            "capture_evidence_scope": "actual_current_condition",
            "condition_key": ":".join((phase, cid, arm)),
            "observed_post_sha256": digest((phase, cid, bank is None)),
        }
        case = {"correct_answer": gold, "lure_answer": foil}
        row["evaluation_label"] = report._raw_label(row, case)
        row["valid_complete_answer"] = row["evaluation_label"] in {"correct", "lure", "other"}
        rows.append(row)
    selected = [
        r
        for r in rows
        if r["phase"] == "bf16_initial"
        and r["case_id"] == report.SOURCE_CASE_IDS[0]
        and r["bank"] == "full24"
        and r["control_kind"] == "main"
    ]
    reused = selected[1]
    reused.update(
        generation_reused_noop=True,
        actual_capture_calls_this_condition=0,
        reused_from_condition_key=selected[0]["condition_key"],
        capture_evidence_scope="prior_actual_identical_replacement",
    )
    next(
        a
        for a in attempts
        if a["arm"] == reused["arm"]
        and a["phase"] == reused["phase"]
        and a["case_id"] == reused["case_id"]
    )["status"] = "noop_reused"
    zero = next(
        r
        for r in rows
        if r["phase"] == "bf16_initial"
        and r["case_id"] == report.SOURCE_CASE_IDS[0]
        and r["control_kind"] == "RD"
    )
    baseline = next(
        r
        for r in rows
        if r["phase"] == zero["phase"]
        and r["case_id"] == zero["case_id"]
        and r["arm"] == "baseline"
    )
    zero.update(
        generation_reused_noop=True,
        actual_edit_l2=0.0,
        actual_capture_calls_this_condition=0,
        observed_post_sha256=baseline["observed_post_sha256"],
        reused_from_condition_key=baseline["condition_key"],
        capture_evidence_scope="prior_actual_identical_replacement",
    )
    next(
        a
        for a in attempts
        if (a["phase"], a["case_id"], a["arm"]) == (zero["phase"], zero["case_id"], zero["arm"])
    )["status"] = "noop_reused"
    proof = summary_from_rows(rows, attempts, chunk)
    return {
        "run": report.PREFIX + f"{chunk:02}",
        "job": report.JOB,
        "evaluation_role": report.ROLE,
        "status": proof["status"],
        "model_id": "Qwen/Qwen3.5-27B",
        "layer": 55,
        "n_cases": 9,
        "unique_items": 9,
        "unique_families": 1,
        "groups": proof["groups"],
        "summary": proof,
        report.RAW_KEYS[0]: rows,
        report.RAW_KEYS[1]: attempts,
        report.RAW_KEYS[2]: [
            {"case_id": cid, "condition": c, "correct_answer": gold, "lure_answer": foil}
            for cid, (c, gold, foil) in report.CASES.items()
        ],
    }


@pytest.fixture(scope="module")
def full_fixture():
    return make_run()


@pytest.fixture
def run(full_fixture):
    return copy.deepcopy(full_fixture)


def hidden(run):
    output = report.cat_component_precision_section(run)
    assert "성과 수치 비공개" in output
    assert "정답/평가" not in output
    assert "4630" not in output
    return output


def test_full_complete_raw_recount_and_all_components_visible(run):
    output = report.cat_component_precision_section(run)
    assert "원응답 전체 재집계" in output
    assert "4630" in output
    assert "고양이 함정답 교정/평가" in output
    assert "OTHER→정답" in output
    assert "산술 6개 손상/평가" in output
    assert "계획 27 · 불가 27" in output
    assert "평가 분모는 실제 크기 매칭 통과 조건만" in output
    for fid in report.FEATURES[:8]:
        assert f"{fid} 하나만" in output and f"{fid}만 제외" in output
    assert "125%" in output and "150%" in output
    assert "출력이 같다면 그 성분의 필요성을 입증" in output
    assert "현재 hook 호출은 0회" in output
    assert "랜덤 대조 상세 · 교정과 손상" in output
    assert "매칭 평가/계획" in output


def test_audited_aggregates_only_explicitly_labelled(run):
    for key in report.RAW_KEYS:
        del run[key]
    output = report.cat_component_precision_section(run)
    assert "감사된 집계 대조 · 원응답 미첨부" in output
    assert "원응답 전체 재집계" not in output
    assert "4630" in output


@pytest.mark.parametrize("flag", report.FLAGS)
@pytest.mark.parametrize("bad", [False, 1, None])
def test_any_missing_or_nonboolean_gate_hides_numbers(run, flag, bad):
    run["summary"][flag] = bad
    hidden(run)


@pytest.mark.parametrize("flag", report.AUDIT_FLAGS)
def test_each_full_physical_source_audit_required(run, flag):
    del run["summary"]["audit"][flag]
    hidden(run)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("planned_generations_max", 4629),
        ("planned_intervention_slots", 4571),
        ("n_baselines", 26),
        ("n_cases", True),
        ("chunks_are_independent_samples", 0),
        ("independent_generalization", True),
        ("original_trap_active_features", 24),
        ("original_trap_inactive_ids", []),
        ("n_zero_edit_reused", 0),
        ("valid_complete_responses", False),
        ("n_unavailable", -1),
    ],
)
def test_count_inventory_or_scientific_metadata_drift_hidden(run, field, bad):
    run["summary"][field] = bad
    hidden(run)


@pytest.mark.parametrize(
    "field", ["model_id", "layer", "n_cases", "unique_items", "unique_families"]
)
def test_top_level_model_inventory_required(run, field):
    run[field] = False
    hidden(run)


@pytest.mark.parametrize("field", ["archive_sha256", "input_basis_sha256", "file_sha256"])
def test_hash_evidence_required(run, field):
    location = run["summary"] if field == "archive_sha256" else run["summary"]["audit"]
    location[field] = "missing"
    hidden(run)


def test_missing_actual_post_tensor_digest_hides_performance(run):
    del run["summary"]["audit"]["file_sha256"]["applied_states.pt"]
    hidden(run)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown", "int_dose", "not_run"])
def test_all_prespecified_bank_head_dose_control_groups_required(run, mutation):
    groups = run["summary"]["groups"]
    if mutation == "missing":
        groups.pop()
    elif mutation == "duplicate":
        groups.append(copy.deepcopy(groups[0]))
    elif mutation == "unknown":
        groups[0]["bank"] = "best_feature_999"
    elif mutation == "int_dose":
        groups[0]["fraction"] = 1
    else:
        groups[0]["not_run"] = 1
    hidden(run)


def test_missing_all_unavailable_stratum_does_not_drop_denominator(run):
    group = next(g for g in run["groups"] if g["unavailable"] == 27)
    assert group["n_evaluated"] == 0
    group["by_condition"].pop()
    hidden(run)


@pytest.mark.parametrize("key", report.RAW_KEYS)
def test_partial_raw_attachment_never_falls_back_to_success(run, key):
    del run[key]
    hidden(run)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("raw_text", "please explain"),
        ("evaluation_label", "correct"),
        ("valid_complete_answer", 1),
        ("thinking_protocol_ok", 1),
        ("reasoning_tokens", False),
        ("actual_edit_l2", float("nan")),
        ("actual_capture_calls_this_condition", False),
        ("fraction", 0),
    ],
)
def test_raw_score_typed_or_physical_metadata_mismatch_hidden(run, field, bad):
    run[report.RAW_KEYS[0]][0][field] = bad
    hidden(run)


@pytest.mark.parametrize("kind", ["duplicate_row", "missing_row", "swapped_case", "random_seed"])
def test_full_raw_case_seed_matrix_required(run, kind):
    rows, attempts = (run[k] for k in report.RAW_KEYS[:2])
    if kind == "duplicate_row":
        rows[-1] = copy.deepcopy(rows[0])
    elif kind == "missing_row":
        rows.pop()
    elif kind == "swapped_case":
        attempts[-1]["case_id"] = list(report.CASES)[0]
    else:
        a = next(a for a in attempts if a["random_seed"] is not None)
        a["random_seed"] = 777
    hidden(run)


@pytest.mark.parametrize("mutation", ["hook", "source", "sha", "scope"])
def test_nonzero_equivalent_reuse_not_new_generation_or_new_observation(run, mutation):
    row = next(
        r
        for r in run[report.RAW_KEYS[0]]
        if r["generation_reused_noop"] and r["actual_edit_l2"] > 0
    )
    field, value = {
        "hook": ("actual_capture_calls_this_condition", 1),
        "source": ("reused_from_condition_key", row["condition_key"]),
        "sha": ("observed_post_sha256", digest("other direction")),
        "scope": ("capture_evidence_scope", "actual_current_condition"),
    }[mutation]
    row[field] = value
    hidden(run)


def test_stratum_reallocation_cannot_invent_clean_vs_arithmetic_safety(run):
    group = next(g for g in run["groups"] if g["control_kind"] == "main")
    clean = next(p for p in group["by_condition"] if p["condition"] == "clean")
    math = next(p for p in group["by_condition"] if p["condition"] == "numeric_control")
    clean["correct_preserved"] = 0
    math["correct_preserved"] = 7
    hidden(run)


def test_other_correction_separate_and_strata_recomputed_from_raw(run):
    rows, attempts = (run[k] for k in report.RAW_KEYS[:2])
    for row in rows:
        if row["condition"] == "clean" and row["arm"] in {"baseline", "identity"}:
            row.update(raw_text="99", evaluation_label="other", valid_complete_answer=True)
    proof = summary_from_rows(rows, attempts, 1)
    run["summary"], run["groups"] = proof, proof["groups"]
    assert report._safe_evidence(run)[-1] == "raw_recounted"
    group = next(g for g in proof["groups"] if g["control_kind"] == "main")
    assert group["OTHER_to_correct"] == 1
    assert group["lure_to_correct"] == 1
    clean = next(p for p in group["by_condition"] if p["condition"] == "clean")
    arithmetic = next(p for p in group["by_condition"] if p["condition"] == "numeric_control")
    clean.update(OTHER_to_correct=0, correct_preserved=1)
    arithmetic.update(OTHER_to_correct=1, correct_preserved=5)
    assert report._aggregate_evidence(run) is not None
    hidden(run)


def test_actual_invalid_and_truncated_outputs_remain_in_denominator(run):
    rows, attempts = (run[k] for k in report.RAW_KEYS[:2])
    selected = [r for r in rows if r["bank"] == "single_74064" and r["control_kind"] == "main"]
    selected[0].update(raw_text="unknown", evaluation_label="invalid", valid_complete_answer=False)
    selected[1].update(
        hit_max_tokens=True, evaluation_label="truncated", valid_complete_answer=False
    )
    proof = summary_from_rows(rows, attempts, 1)
    run["summary"], run["groups"] = proof, proof["groups"]
    output = report.cat_component_precision_section(run)
    assert "성과 수치 비공개" not in output
    assert "형식 오류 / 잘림" in output
    assert "4630" in output


def test_off_protocol_failure_can_be_reported_but_not_as_correct(run):
    rows, attempts = (run[k] for k in report.RAW_KEYS[:2])
    row = next(r for r in rows if r["bank"] == "single_74064" and r["control_kind"] == "main")
    row.update(thinking_protocol_ok=False, evaluation_label="invalid", valid_complete_answer=False)
    proof = summary_from_rows(rows, attempts, 1)
    run["summary"], run["groups"] = proof, proof["groups"]
    assert "성과 수치 비공개" not in report.cat_component_precision_section(run)


def test_overview_repeats_are_not_independent_cases_and_escapes_missing_evidence(run):
    unsafe = {"job": report.JOB, "run": '<img src=x onerror="alert(1)">'}
    output = report.overview([run, copy.deepcopy(run), unsafe])
    assert output.count("청크 1 ·") == 1
    assert "독립 27문항으로 세지 않습니다" in output
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in output
    assert "<img" not in output
    assert "0 변화 / 변화 있는 상태 재사용" in output
    assert "검증 완료: 1/3청크 · 8/24성분" in output


@pytest.mark.parametrize("chunk", [2, 3])
def test_remaining_chunks_expose_all_prespecified_ids_without_selecting_best(chunk):
    value = make_run(chunk)
    for name in report.RAW_KEYS:
        del value[name]
    result = report.cat_component_precision_section(value)
    assert "검증 미완료" not in result
    for feature in report.FEATURES[(chunk - 1) * 8 : chunk * 8]:
        assert f"{feature} 하나만" in result
        assert f"{feature}만 제외" in result


def test_gate_false_overview_exposes_no_performance_even_with_positive_raw(run):
    run["summary"]["component_precision_gate"] = False
    output = report.overview([run])
    assert "검증 완료: 0/3청크 · 0/24성분" in output
    assert "검증 미완료" in output
    assert str(run["summary"]["total_generated_responses"]) not in output


def test_unavailable_random_control_cannot_gain_raw_answer_by_attachment(run):
    attempt = next(a for a in run[report.RAW_KEYS[1]] if a["status"] == "unavailable")
    row = copy.deepcopy(run[report.RAW_KEYS[0]][0])
    row.update({k: v for k, v in attempt.items() if k != "status"})
    run[report.RAW_KEYS[0]].append(row)
    hidden(run)


def test_case_gold_and_condition_not_editable_to_manufacture_effect(run):
    run[report.RAW_KEYS[2]][0]["correct_answer"] = "50"
    hidden(run)


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_pure_matrix_exact_unique_4630_and_all_24_ordered(chunk):
    plan = report.expected_attempts(chunk)
    assert len(plan) == len({p[:3] for p in plan}) == 4630
    assert sum(p[7] == "component_diagnostic" for p in plan) == 4572
    assert sum(p[0] == "bf16_restored" for p in plan) == 22
    assert sum(p[2] == "baseline" for p in plan) == 27
    assert len(report.banks(chunk)) == 17


def test_unrelated_or_malformed_values_safe_empty_or_hidden():
    assert report.cat_component_precision_section({"job": "crt_text_responses"}) == ""
    assert report.cat_component_precision_section(None) == ""
    assert report.overview(None) == ""
    assert report.overview([{"job": "other"}]) == ""
    for value in (None, [], 1, {"summary": []}):
        assert "成果" not in report.cat_component_precision_section(
            {"job": report.JOB, **{"summary": value}}
        )
    assert "검증 미완료" in report.overview([{"job": report.JOB, "run": []}])


def test_no_files_network_torch_or_mutation(run, monkeypatch):
    original = copy.deepcopy(run)

    def refused(*_args, **_kwargs):
        raise AssertionError("Pure renderer attempted IO")

    monkeypatch.setattr("builtins.open", refused)
    output = report.cat_component_precision_section(run)
    assert "원응답 전체 재집계" in output
    assert run == original
    tree = ast.parse(inspect.getsource(report))
    imports = {
        n.module.split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [None])
    }
    assert imports <= {"__future__", "html", "math", "re", "collections", "decimal"}
