from __future__ import annotations

import copy
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from scripts import render_overnight_report as report


def diagnostic_run(operation="suppress", *, role="development_direction_diagnostic"):
    groups = []
    for index in range(28):
        if index == 0:
            split, condition, target = "discovery", "trap", "premise"
        elif index == 1:
            split, condition, target = "heldout", "clean", "premise"
        elif index < 10:
            split, condition, target = "control", "numeric_control", "numeric_control"
        elif index < 18:
            split, condition, target = "control", "changed_premise", "premise"
        else:
            split, condition, target = "control", "number_wording_probe", "premise"
        groups.append({
            "phase": split, "case_id": f"case_{index:02}", "source_type": "cat43",
            "target_type": target, "condition": condition, "arm": operation,
            "fraction": 1.0, "n": 1, "baseline_correct": 1, "correct": 1,
            "lure": 0, "invalid_numeric": 0, "truncated": 0,
            "paired_correct_to_lure": 0, "paired_correct_to_other": 0,
            "paired_correct_to_correct": 1, "sae_operation": operation,
        })
    combined = defaultdict(list)
    for group in groups:
        key = tuple(group[field] for field in (
            "phase", "source_type", "target_type", "condition", "arm", "fraction"
        ))
        combined[key].append(group)
    matrix = []
    for key, members in combined.items():
        split, source, target, condition, arm, fraction = key
        matrix.append({
            "split": split, "source_type": source, "target_type": target,
            "condition": condition, "arm": arm, "fraction": fraction,
            "n_cases": len(members), "n_semantic_groups": 1,
            # These preliminary labels must be replaced by audited group counts.
            "n": 999, "baseline_correct": 999, "correct": 999, "lure": 999,
            "invalid": 999, "truncated": 999,
        })
    return {
        "run_name": "fixture", "run_dir": "", "job": "sae_type_intervention",
        "layer": 55, "groups": groups,
        "summary": {
            "sae_operation": operation, "evaluation_role": role,
            "selection_mode": "frozen_confirmation", "n_cases": 28,
            "n_semantic_groups": 2, "transfer_matrix": matrix,
        },
        "feature_sets": {"cat43": {"members": [{"feature_id": 123}]}}
    }


class DirectionDiagnosticReportTests(unittest.TestCase):
    def test_explicit_dev_roles_show_primary_cases_but_do_not_claim_new_families(self):
        for role in ("development", "development_matched_prompt_validation",
                     "exploratory_development_norm_diagnostic"):
            with self.subTest(role=role):
                run = diagnostic_run(role=role)
                self.assertEqual(
                    sum(row["n_cases"] for row in report.scoped_transfer_matrix(run)), 28
                )
                output = report.transfer_section(run)
                self.assertIn("개발 discovery", output)
                self.assertIn("새 독립 문항의 일반화 검증으로 해석하지 않습니다", output)

    def test_fresh_scope_keeps_counterfactual_and_arithmetic_controls(self):
        run = diagnostic_run(role="exploratory_fresh_transfer_from_development")
        matrix = report.scoped_transfer_matrix(run)
        self.assertEqual(sum(row["n_cases"] for row in matrix), 27)
        self.assertEqual({row["split"] for row in matrix}, {"heldout", "control"})
        output = report.transfer_section(run)
        self.assertIn("전제 변경", output)
        self.assertIn("기본 계산", output)
        self.assertIn("유형 공통 특징의 확증이 아니라", output)

    def test_format_diagnostic_has_separate_title_model_and_scoring_columns(self):
        run = {"job": "crt_text_responses", "summary": {
            "evaluation_role": "exploratory_answer_format_loop_conditional_diagnostic",
            "model_ids": ["Qwen/Qwen3.5-9B"], "diagnostic_group_summary": [{
                "diagnostic_group": "previous_loop_failure", "mode": "thinking",
                "n_responses": 6, "completed_final_answers": 6, "correct": 4,
                "currency_auxiliary_correct": 6, "invalid_format": 2, "truncated": 0,
            }],
        }}
        output = report.render({"runs": [run]}, {})
        self.assertIn("<h2>답 표기·종료 진단</h2>", output)
        self.assertIn("Qwen3.5-9B", output)
        self.assertIn("메인 CRT 성능에 합산하지 않습니다", output)
        self.assertIn("숫자만 정답", output)
        self.assertIn("통화 표기 허용 정답", output)
        self.assertIn("<td>6</td><td>6</td><td>4</td><td>6</td><td>2</td><td>0</td>", output)

    def test_generated_and_noop_responses_are_not_independent_questions(self):
        run = diagnostic_run()
        run["summary"].update({"n_interventions": 2481,
                               "n_generated_interventions": 1641, "n_noop_reused": 840})
        output = report.render({"runs": [run]}, {})
        self.assertIn("실제 개입 생성 / 동일 상태 재사용", output)
        self.assertIn("1641 / 840회", output)
        self.assertIn("독립 문항 수가 아닙니다", output)
        self.assertNotIn("응답 횟수는 반복 생성 횟수입니다", output)
        self.assertIn("숫자 형식 불충족(잘림 포함)", output)

    def test_legacy_suppression_keeps_heldout_only_table(self):
        run = diagnostic_run(role="")
        run["summary"].pop("sae_operation")
        matrix = report.scoped_transfer_matrix(run)
        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0]["split"], "heldout")
        self.assertEqual(matrix[0]["n"], 1)
        output = report.transfer_section(run)
        self.assertIn("새 문항에서 유형별 특징 줄이기", output)
        self.assertIn("대조 문항", output)
        self.assertNotIn("기본 계산", output)
        self.assertNotIn("개발 discovery", output)
        self.assertEqual(report.amplification_section(run), "")

    def test_dev_scope_preserves_all_28_cases_without_independent_claim(self):
        run = diagnostic_run()
        original = copy.deepcopy(run)
        matrix = report.scoped_transfer_matrix(run)
        self.assertEqual(sum(row["n_cases"] for row in matrix), 28)
        self.assertEqual({row["split"] for row in matrix}, {"discovery", "heldout", "control"})
        self.assertEqual(sum(row["correct"] for row in matrix), 28)
        self.assertEqual(run, original)
        output = report.transfer_section(run)
        self.assertIn("전체 적용 범위 28문항", output)
        self.assertIn("개발 discovery", output)
        self.assertIn("개발 heldout", output)
        self.assertIn("개발 control", output)
        self.assertIn("새 독립 문항의 일반화 검증으로 해석하지 않습니다", output)
        self.assertNotIn("<h3>새 문항", output)
        self.assertIn("비교 결과 없음", output)

    def test_optional_scope_is_explicit_and_does_not_change_run(self):
        run = diagnostic_run(role="")
        self.assertEqual(len(report.scoped_transfer_matrix(run)), 1)
        output = report.transfer_section(run, role_scope="development_direction_diagnostic")
        self.assertIn("개발 control", output)
        self.assertEqual(run["summary"]["evaluation_role"], "")

    def test_source_component_diagnosis_preserves_discovery_scope(self):
        for scope in ("exploratory_development_component_decomposition",
                      "exploratory_development_source_causal_check"):
            with self.subTest(scope=scope):
                run = diagnostic_run(role=scope)
                matrix = report.scoped_transfer_matrix(run)
                self.assertEqual(len(matrix), len(run["summary"]["transfer_matrix"]))
                self.assertEqual({row["split"] for row in matrix},
                                 {"discovery", "heldout", "control"})
                output = report.transfer_section(run)
                self.assertIn("개발 discovery", output)
                self.assertIn("새 독립 문항의 일반화 검증으로 해석하지 않습니다", output)

    def test_suppression_reports_correct_losses_despite_net_gain_elsewhere(self):
        run = diagnostic_run(role="development")
        clean = run["groups"][1]
        clean.update({
            "n": 4, "baseline_correct": 4, "correct": 1,
            "paired_correct_to_correct": 1, "invalid_numeric": 1, "truncated": 1,
        })
        original = copy.deepcopy(run)
        output = report.transfer_section(run)
        self.assertIn("개입 전 정답 유지", output)
        self.assertIn("정답→오답·미완료", output)
        self.assertIn("4/4 → 1/4회</td><td>1/4회</td><td>3</td>", output)
        self.assertIn("분모가 다를 수 있습니다", output)
        self.assertEqual(run, original)

    def test_suppression_missing_paired_audit_does_not_guess_losses(self):
        run = diagnostic_run(role="development")
        run["groups"][1].pop("paired_correct_to_correct")
        output = report.transfer_section(run)
        self.assertIn("미집계</td><td>미집계", output)

    def test_amplification_is_separate_and_distinguishes_lure_other_invalid(self):
        run = diagnostic_run("amplify")
        clean = run["groups"][1]
        clean.update({
            "n": 4, "baseline_correct": 4, "correct": 0, "lure": 1,
            "paired_correct_to_lure": 1, "paired_correct_to_other": 1,
            "paired_correct_to_correct": 0, "invalid_numeric": 1, "truncated": 1,
        })
        self.assertEqual(report.transfer_section(run), "")
        matrix = report.scoped_transfer_matrix(run)
        scored_clean = next(row for row in matrix if row["condition"] == "clean")
        self.assertEqual(scored_clean["correct"], 0)
        self.assertEqual(scored_clean["paired_correct_to_lure"], 1)
        self.assertEqual(scored_clean["paired_correct_to_other"], 1)
        self.assertEqual(report.preservation(scored_clean), "0/4회")
        output = report.amplification_section(run)
        self.assertIn("특징 강화 진단", output)
        self.assertIn("정답→지정 함정답", output)
        self.assertIn("정답→다른 오답", output)
        self.assertIn("4/4 → 0/4회", output)
        self.assertIn("<td>1</td><td>1</td><td>0/4회</td>", output)
        self.assertIn("정답률 개선 실험이 아닙니다", output)
        self.assertIn("전체 적용 범위 28문항", output)
        self.assertIn("새 독립 문제군이나 최종 일반화 검증이 아닙니다", output)
        self.assertIn("전제 변경", output)
        self.assertIn("기본 계산", output)
        self.assertIn("전체 문항별 강화 결과", output)
        for group in run["groups"]:
            self.assertIn(group["case_id"], output)

    def test_missing_paired_preservation_never_uses_wrong_subtraction(self):
        run = diagnostic_run("amplify")
        clean = run["groups"][1]
        clean.pop("paired_correct_to_correct")
        clean.pop("paired_correct_to_other")
        clean.update({"baseline_correct": 4, "n": 4, "correct": 0, "truncated": 4})
        # Even a preliminary preservation field must not bypass missing strict audit.
        for row in run["summary"]["transfer_matrix"]:
            if row["condition"] == "clean":
                row["paired_correct_to_correct"] = 4
        clean_matrix = next(
            row for row in report.scoped_transfer_matrix(run) if row["condition"] == "clean"
        )
        self.assertNotIn("paired_correct_to_correct", clean_matrix)
        self.assertEqual(report.preservation(clean_matrix), "미집계")
        output = report.amplification_section(run)
        self.assertIn("미집계", output)
        self.assertNotIn("4/4회", output)

    def test_unmatched_random_is_no_comparison_not_zero_effect(self):
        run = diagnostic_run("amplify")
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp)
            audit = [
                {
                    "source_type": "cat43", "case_id": "case_01", "fraction": 1.0,
                    "sae_operation": "amplify", "matched": False,
                    "reason": "bounded_other_active_set_cannot_match_norm",
                },
                {
                    "source_type": "cat43", "case_id": "case_01", "fraction": 1.0,
                    "sae_operation": "amplify", "matched": True, "count_matched": False,
                },
                {
                    "source_type": "cat43", "case_id": "case_01", "fraction": 1.0,
                    "sae_operation": "suppress", "matched": True,
                },
            ]
            (artifacts / "random_active_audit.json").write_text(json.dumps(audit), encoding="utf-8")
            output = report.amplification_section(run, artifacts)
        self.assertIn("비교 결과 없음 · 개수·수정 크기 일치 0/2개; 미일치 2개(제외)", output)
        self.assertNotIn("일치 1/3", output)

    def test_matched_control_shows_its_own_denominator_and_preservation(self):
        run = diagnostic_run("amplify")
        control = copy.deepcopy(run["groups"][1])
        control.update({
            "arm": "random_active_42", "n": 4, "baseline_correct": 4, "correct": 3,
            "paired_correct_to_lure": 0, "paired_correct_to_other": 1,
            "paired_correct_to_correct": 3,
        })
        run["groups"].append(control)
        control_matrix = copy.deepcopy(next(
            row for row in run["summary"]["transfer_matrix"] if row["condition"] == "clean"
        ))
        control_matrix["arm"] = "random_active_42"
        run["summary"]["transfer_matrix"].append(control_matrix)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp)
            (artifacts / "random_active_audit.json").write_text(json.dumps([{
                "source_type": "cat43", "case_id": "case_01", "fraction": 1.0,
                "sae_operation": "amplify", "matched": True, "count_matched": True,
            }]), encoding="utf-8")
            output = report.amplification_section(run, artifacts)
        self.assertIn("42: 4/4 → 3/4회; 정답→함정 0회; 보존 3/4회", output)
        self.assertIn("개수·수정 크기 일치 1/1개; 미일치 0개(제외)", output)

    def test_frozen_candidates_are_not_presented_as_current_discoveries(self):
        run = diagnostic_run()
        output = report.feature_section(run)
        self.assertIn("기존 고정후보", output)
        self.assertIn("이번 평가 문항으로 다시 고르지 않았습니다", output)
        self.assertNotIn("이번 발견 문항에서 선택", output)
        run["summary"]["selection_mode"] = "discovery"
        self.assertIn("이번 발견 문항에서 선택", report.feature_section(run))
        run["feature_sets"]["cat43"]["external_development_candidate"] = True
        self.assertIn("기존 실험 후보", report.feature_section(run))

    def test_render_titles_and_escaped_ids_keep_legacy_reports(self):
        amplifier = diagnostic_run("amplify")
        amplifier["groups"][0]["case_id"] = "<script>bad()</script>"
        output = report.render({"runs": [amplifier]}, {})
        self.assertIn("<h2>특징 강화 진단</h2>", output)
        self.assertIn("&lt;script&gt;bad()&lt;/script&gt;", output)
        self.assertNotIn("<script>bad()</script>", output)
        self.assertNotIn("<h3>새 문항에서 유형별 특징 줄이기", output)
        legacy = diagnostic_run(role="")
        legacy_output = report.render({"runs": [legacy]}, {})
        self.assertIn("<h2>유형별 특징 전이</h2>", legacy_output)
        self.assertIn("<h3>새 문항에서 유형별 특징 줄이기", legacy_output)


if __name__ == "__main__":
    unittest.main()
