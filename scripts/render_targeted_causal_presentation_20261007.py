"""Render minimal Korean landing pages from rechecked, immutable causal exports.

CPU only: rehash FULL/source ZIP and preserved scientific receipts, reconstruct
the frozen presentation export, but never reload an SAE or rerun model proofs.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from scripts import export_targeted_causal_presentation_20261007 as frozen  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402

DEFAULT = ROOT / frozen.DEFAULT_OUTPUT
PATTERN = re.compile(
    r"(?:layer_causal|old_l55_reference|j_guided)_.+_[a-f0-9]{12}_[a-f0-9]{12}\.json\Z"
)
ORDER = ("trap", "clean", "counterfactual_1", "counterfactual_2")
ARM_LABELS = {
    "baseline": "개입 전",
    "identity": "그대로 넣기",
    "K8": "후보 8개 억제",
    "K24": "후보 24개 억제",
    "J_helpful15": "미분 기준 후보 15개 억제",
    "J_opposite9": "반대 부호 후보 9개 억제",
    "J_opposite9_matched": "9개 · 편집 크기 맞춤",
    "RD_19101": "무작위 방향 1",
    "RD_19102": "무작위 방향 2",
    "RD_19103": "무작위 방향 3",
}
PARAPHRASES = {
    "trap": "사람·차 모두 집 → 도보 3분 / 차량 7분 → 둘 다 세차장에 도착하려면?",
    "clean": "서비스 조건 먼저: 사람·차가 함께 도착해야 함 → 같은 사실, 같은 질문",
    "counterfactual_1": "차는 이미 세차장 → 사람만 도보 3분 → 필요한 이동 시간?",
    "counterfactual_2": "출장 세차가 이미 집에 도착 → 이동 불필요 → 필요한 이동 시간?",
}


def esc(value):
    return html.escape(str(value), quote=True)


def checked_export(path, *, root=ROOT):
    """Bind exported JSON/TSV to the actual FULL and its saved scientific audit."""
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root / "results/analysis/presentation") or not PATTERN.fullmatch(
        path.name
    ):
        raise ValueError("Scoped_immutable_causal_export_filename_required")
    raw, data = path.read_bytes(), json.loads(path.read_bytes())
    expected_prefix = (
        data["kind"]
        + "_"
        + data["run_name"]
        + "_"
        + data["source_archive_sha256"][:12]
        + "_"
        + frozen.old55.digest(raw)[:12]
    )
    if path.stem != expected_prefix or raw != frozen.old55.encoded(data):
        raise ValueError("Export_content_hash_or_canonical_bytes_changed")
    directory = "j_guided" if data["kind"] == "j_guided" else "layer_causal"
    if path.parent.name != directory:
        raise ValueError("Export_kind_directory_mismatch")
    run = frozen.old55.resolve_run(data["evidence"]["run_directory"], root=root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    old = data["kind"] == "old_l55_reference"
    if old:
        item = frozen.old55.read_verified_run(run, root=root)
        audit, asset, rows, attempts = (item[k] for k in ("analysis", "asset", "rows", "attempts"))
        audit_path = run / frozen.old55.recovery.OUTPUT
        workflow = data["evidence"]["original_controller"]
        if (
            workflow.get("original_controller_status") != "failed"
            or data["evidence"].get("original_failed_status_preserved") is not True
            or data["evidence"].get("reference_only_not_pooled_with_new_conditions") is not True
            or audit["status"] != frozen.old55.recovery.RECOVERY_STATUS
        ):
            raise ValueError("Original_failed_old55_recovery_reference_must_remain_visible")
        expected_evidence = {
            **item["evidence"],
            "original_controller": workflow,
            "native_auditor_called_again_on_actual_FULL": False,
            "scientific_tensor_audit": "preserved_separate_corrected_FULL_reference",
            "reference_only_not_pooled_with_new_conditions": True,
            "new_model_generation_calls": 0,
            "original_failed_status_preserved": True,
        }
        if not typed_equal(data["evidence"], expected_evidence):
            raise ValueError("Preserved_old55_scientific_audit_evidence_changed")
        hashes = audit["recovery"]["whole_FULL_member_sha256"]
    else:
        if (
            config["run"]["job"] not in frozen.KINDS
            or frozen.KINDS[config["run"]["job"]] != data["kind"]
        ):
            raise ValueError("Actual_native_causal_job_routing_required")
        values, hashes, receipt = verify_full_bundle(run, frozen.layer.REQUIRED)
        audit_path = run / "analysis.json"
        audit = json.loads(audit_path.read_bytes())
        if (
            audit.get("status") != frozen.NEW_STATUS
            or audit.get("archive_sha256") != receipt["archive_sha256"]
            or not typed_equal(audit.get("artifact_file_sha256"), hashes)
        ):
            raise ValueError("Preserved_scientific_audit_must_bind_every_actual_FULL_member")
        asset, rows, attempts, runtime = (
            values[k]
            for k in (
                "original_cohort.json",
                "response_ledger.json",
                "attempt_ledger.json",
                "runtime.json",
            )
        )
        evidence = data["evidence"]
        if (
            evidence.get("native_auditor_called_again_on_actual_FULL") is not True
            or evidence.get("new_model_generation_calls") != 0
            or evidence.get("source_head_not_fabricated") is not True
            or evidence.get("source_weight_identity_passed") is not True
            or not typed_equal(
                evidence.get("all_named_parameter_snapshot"),
                runtime["loaded_initial_weight_snapshot"],
            )
            or not typed_equal(
                runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
            )
            or runtime["restoration"].get("passed") is not True
            or not typed_equal(
                runtime["restoration"].get("snapshot"), runtime["loaded_initial_weight_snapshot"]
            )
            or runtime["loaded_initial_weight_snapshot"].get("head_dtype") != "torch.bfloat16"
        ):
            raise ValueError(
                "Preserved_actual_native_head_source_and_restoration_evidence_required"
            )
        auditor_path = (root / evidence["native_auditor_path"]).resolve()
        expected_auditor = frozen.guided if data["kind"] == "j_guided" else frozen.layer
        if (
            auditor_path != Path(expected_auditor.__file__).resolve()
            or frozen.old55.protocol.scanner.file_sha(auditor_path)
            != evidence["native_auditor_sha256"]
        ):
            raise ValueError("Frozen_scientific_auditor_source_changed")
        manifest = values["artifact_manifest.json"]
        if not typed_equal(
            evidence["all_actual_member_receipts"], {r["name"]: r for r in manifest["files"]}
        ):
            raise ValueError("Export_FULL_member_receipts_changed")
        if (
            frozen.old55.protocol.scanner.file_sha(run / "source.zip")
            != evidence["source_zip_sha256"]
        ):
            raise ValueError("Uploaded_source_ZIP_changed")
        with zipfile.ZipFile(run / "source.zip") as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or archive.testzip() is not None:
                raise ValueError("Unique_valid_source_ZIP_required")
            cp = "experiments/configs/" + data["run_name"] + ".toml"
            if names.count(cp) != 1 or archive.read(cp) != (run / "config.toml").read_bytes():
                raise ValueError("Uploaded_actual_config_changed")
            if not typed_equal(evidence["source_code_sha256"], asset["source_code_sha256"]):
                raise ValueError("Export_source_closure_changed")
            for relative, sha in asset["source_code_sha256"].items():
                source = (root / relative).resolve()
                if (
                    not source.is_relative_to(root)
                    or names.count(relative) != 1
                    or frozen.old55.digest(archive.read(relative)) != sha
                    or frozen.old55.protocol.scanner.file_sha(source) != sha
                ):
                    raise ValueError("Frozen_uploaded_source_closure_changed")
    if (
        data["source_archive_sha256"] != audit["archive_sha256"]
        or data["evidence"]["archive_sha256"] != audit["archive_sha256"]
    ):
        raise ValueError("Export_actual_archive_identity_changed")
    rebuilt = frozen.presentation_data(
        audit, config, asset, rows, attempts, kind=data["kind"], evidence=data["evidence"]
    )
    if not typed_equal(rebuilt, data):
        raise ValueError("Export_answers_counts_geometry_or_source_questions_changed")
    files = {path.name: frozen.old55.digest(raw)}
    # TSV columns follow the frozen exporter's construction order, whereas
    # canonical JSON deliberately sorts object keys. Rebuild, do not reorder.
    for suffix, values in (
        ("answers", rebuilt["condition_rows"]),
        ("summary", rebuilt["arm_summary"]),
        ("examples", rebuilt["examples"]),
    ):
        member = path.with_name(path.stem + "_" + suffix + ".tsv")
        expected = frozen.table_bytes(values)
        if member.read_bytes() != expected:
            raise ValueError("Immutable_export_TSV_differs_from_reconstructed_actual_rows")
        files[member.name] = frozen.old55.digest(expected)
    proof = {
        "export_file_sha256": files,
        "scientific_audit_file": audit_path.name,
        "scientific_audit_sha256": frozen.old55.protocol.scanner.file_sha(audit_path),
        "source_archive_sha256": audit["archive_sha256"],
        "actual_FULL_member_sha256": hashes,
        "source_ZIP_sha256": frozen.old55.protocol.scanner.file_sha(run / "source.zip"),
        "SAE_loads": 0,
        "model_generation_calls": 0,
        "previous_scientific_receipt_rechecked_not_new_scientific_reaudit": True,
    }
    return data, proof


def endpoint_caption(data):
    if data["kind"] != "j_guided":
        return ""
    endpoint = data["J_guided_selection"]["local_selection_endpoint"]
    baseline = next(
        r for r in data["condition_rows"] if r["condition"] == "trap" and r["arm"] == "baseline"
    )
    wrong = endpoint["endpoints"]["observed_wrong"]
    correct = endpoint["endpoints"]["correct"]
    measured = baseline["first_head_logits"]
    if (
        endpoint.get("status") != "available_observed_wrong_minus_correct_first_token"
        or wrong.get("answer") != "10"
        or wrong.get("token_ids") != [16, 15]
        or correct.get("answer") != "7"
        or correct.get("first_token_id") != 22
        or measured.get("global_argmax_token_id") != 16
        or measured.get("global_argmax_tie_count") != 1
    ):
        return "첫 토큰 비교의 최상위 후보 동일성이 확인되지 않음 · 전체 답변 확률로 해석 불가"
    return (
        "미분 대상: 실제 오답 ‘10’의 첫 토큰 ‘1’ ↔ 정답 ‘7’. "
        "개입 전 첫 출력 후보 1위는 ‘1’ · 지정 오답 ‘3’과의 비교가 아님. "
        "고정 강도 1.25 개입의 국소 미분 기준 · 재학습한 J-Lens 아님 · 전체 답변 확률 아님."
    )


def display_answer(row):
    if row is None or not row["available"]:
        return '<span class="muted">사용 불가</span>'
    value = esc(row["after_answer"])
    label = row["after_label"]
    return f'<span class="{"correct" if label == "correct" else "wrong"}">{value}</span>'


def number(value):
    return "—" if value is None else f"{value:.2f}"


def render_run(data, prefix):
    lookup = {(r["arm"], r["condition"]): r for r in data["condition_rows"]}
    title = data["slide_title"] + (
        " · 이전 실험 복구 참조" if data["kind"] == "old_l55_reference" else ""
    )
    rows = []
    for summary in data["arm_summary"]:
        arm = summary["arm"]
        available = [r for r in data["condition_rows"] if r["arm"] == arm and r["available"]]
        correct = sum(r["after_label"] == "correct" for r in available)
        trap, cf = lookup.get((arm, "trap")), lookup.get((arm, "counterfactual_1"))
        values = "".join("<td>" + display_answer(lookup.get((arm, c))) + "</td>" for c in ORDER)
        rows.append(
            f"<tr><th>{esc(ARM_LABELS.get(arm, arm))}</th>{values}"
            f"<td>{correct}/{len(available)} · 미확보 {summary['unavailable']}</td>"
            f"<td>{number(trap['actual_edit_l2'] if trap else None)} / "
            f"{number(cf['actual_edit_l2'] if cf else None)}</td></tr>"
        )
    counts = data["counts"]
    old_note = (
        '<p class="notice">원 실행 상태: 실패(analysis returned 1). 별도 감사 복구 참조만 사용. '
        "원 실패 기록·누락된 DONE는 수정하지 않음.</p>"
        if data["kind"] == "old_l55_reference"
        else ""
    )
    return (
        f'<section><h2>{esc(title)}</h2><p class="meta">27B · native BF16 · '
        f"{data['scope']['layer_zero_based']}층 · 고정 강도 {data['scope']['alpha']}</p>{old_note}"
        f"<p>{esc(endpoint_caption(data))}</p>"
        f"<p>같은 4입력 · 계획 {counts['condition_slots']}조건 · 실제 생성 "
        f"{counts['actual_native_generations']}회 · 동일 상태 재사용 "
        f"{counts['aliases_not_new_generations']}조건 "
        f"· 사용 불가 {counts['unavailable_conditions']}조건 · 서로 다른 물리 상태 "
        f'{counts["unique_physical_states"]}개</p><div class="scroll"><table><thead><tr>'
        "<th>조건</th><th>함정<br>정답 7</th><th>대조<br>정답 7</th><th>전제 변경 1<br>정답 3</th>"
        "<th>전제 변경 2<br>정답 0</th><th>정답 / 확보</th><th>편집 크기<br>함정 / 변경 1</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="meta">편집 크기 = 실제 BF16 상태 변화의 L2 길이. '
        "무작위 3개는 같은 목표 크기의 비교 방향이며 "
        "독립 문항 3개가 아님. 사용 불가를 오답 0이나 정답 0으로 바꾸지 않음.</p>"
        f'<p class="downloads"><a href="{esc(prefix)}.json">검증 JSON</a> · '
        f'<a href="{esc(prefix)}_answers.tsv">답변·물리 변화 TSV</a> · '
        f'<a href="{esc(prefix)}_summary.tsv">조건 요약 TSV</a> · '
        f'<a href="{esc(prefix)}_examples.tsv">문제 원문 TSV</a></p></section>'
    )


def render_page(items, *, directory):
    examples = items[0][0]["examples"] if items else []
    cards = []
    for example in examples:
        condition = example["condition"]
        cards.append(
            f'<article class="bubble"><h3>{esc(example["condition_ko"])}</h3>'
            f'<p>{esc(PARAPHRASES[condition])}</p><p class="meta">한국어 요약 · 원문 아님</p>'
            f"<p>정답 <strong>{esc(example['correct_answer'])}</strong> · 개입 전 "
            f"<strong>{esc(example['observed_OFF_answer'])}</strong></p>"
            f'<details><summary>실제 영어 문항</summary><p lang="en">'
            f"{esc(example['question_verbatim'])}</p></details></article>"
        )
    title = (
        "SAE 층별 후보 개입" if directory == "layer_causal" else "국소 미분 기준의 SAE 후보 개입"
    )
    sections = "".join(render_run(d, path.stem) for d, _, path in items)
    return (
        f'<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{title}</title><style>'
        "body{font:16px/1.6 system-ui,sans-serif;margin:32px auto;padding:0 22px;max-width:1180px;"
        "color:#253141;background:#fff}h1{font-size:28px}h2{font-size:23px}h3{margin:0;font-size:18px}"
        "section{margin:36px 0;border-top:1px solid #dce3eb;padding-top:20px}"
        ".meta,.muted{color:#657285;font-size:14px}"
        ".cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}"
        ".bubble{position:relative;padding:20px;background:#f6f8fc;"
        "border:1px solid #dce3eb;border-radius:18px}"
        '.bubble:after{content:"";position:absolute;left:28px;bottom:-7px;width:12px;height:12px;'
        "background:#f6f8fc;border-right:1px solid #dce3eb;"
        "border-bottom:1px solid #dce3eb;transform:rotate(45deg)}"
        ".notice{background:#fff8e6;padding:12px;border-radius:8px}.scroll{overflow:auto}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{padding:9px;border-bottom:1px solid #dce3eb;"
        "text-align:left;white-space:nowrap}thead{background:#f6f8fc}.correct{color:#127442;font-weight:700}"
        ".wrong{color:#9b3838;font-weight:700}a{color:#245b9e}details p{font-size:14px}"
        "@media(max-width:650px){.cards{grid-template-columns:1fr}body{padding:0 14px}}"
        "</style><main>"
        f"<h1>{title}</h1><p>추론 토큰 없이 답변 · 같은 세차장 계열의 4입력 · "
        "검증된 결과만 표시</p>"
        '<p class="notice">원 함정의 교정과 전제 변경 문항의 교정은 다른 결과. '
        "원 함정 10→10을 전제 변경 1의 10→3 성공으로 바꾸어 해석하지 않음.</p>"
        f'<div class="cards">{"".join(cards)}</div>{sections}'
        "<section><h2>해석 범위</h2><p>층별로 자기 SAE 특징 번호와 현재 입력의 활성값 사용. "
        "같은 네 문항을 여러 층에서 본 결과이며 독립 반복 성공 횟수가 아님. "
        "후보·편집 크기가 달라 최대 영향력 층을 입증한 비교도 아님.</p>"
        "<p>명목 후보 수와 실제 양의 활성 특징 수는 다름. 24개 후보 또는 미분 분할 15·9개를 "
        "모든 입력에서 전부 제거한 것은 아님. 입력별 실제 활성 수·정밀 편집 크기는 TSV에 포함.</p>"
        "<p>파일·재현 감사 통과는 과학 가설의 성공을 뜻하지 않음. 일반 계산 벤치마크·미사용 가족 "
        "성능 향상이나 보편적인 직관 특징은 아직 입증하지 않음.</p>"
        '<p><a href="landing_manifest.json">입력 파일·FULL·과학 감사 SHA 검증 명세</a> · '
        '<a href="README.md">발표용 읽는 법</a></p></section></main></html>'
    )


def build(directory, *, root=ROOT):
    directory, root = Path(directory).resolve(), Path(root).resolve()
    if directory.name not in {"layer_causal", "j_guided"} or not directory.is_relative_to(
        root / "results/analysis/presentation"
    ):
        raise ValueError("Scoped_causal_presentation_directory_required")
    items, seen, duplicates = [], {}, []
    for path in sorted(directory.glob("*.json")):
        if path.name == "landing_manifest.json":
            continue
        data, proof = checked_export(path, root=root)
        key = (data["scope"]["scope_id"], data["source_archive_sha256"])
        science = {k: v for k, v in data.items() if k != "evidence"}
        if key in seen:
            if not typed_equal(seen[key], science):
                raise ValueError("Conflicting_exports_for_same_scientific_scope")
            duplicates.append(path.name)
            continue
        seen[key] = science
        items.append((data, proof, path))
    if not items:
        raise ValueError("At_least_one_actual_verified_export_required")
    items.sort(key=lambda x: (x[0]["scope"]["layer_zero_based"], x[0]["kind"]))
    reference = items[0][0]["examples"]
    for data, _, _ in items:
        if not typed_equal(data["examples"], reference):
            # Historical head availability is source-specific; the actual text,
            # gold and OFF answers must nevertheless remain exactly the same.
            fields = (
                "case_id",
                "condition",
                "question_verbatim",
                "prompt_verbatim",
                "correct_answer",
                "designated_foil",
                "observed_OFF_answer",
                "observed_OFF_label",
            )
            if [[e[k] for k in fields] for e in data["examples"]] != [
                [e[k] for k in fields] for e in reference
            ]:
                raise ValueError("Same_four_actual_inputs_required_not_pooled_new_cases")
    manifest = {
        "schema_version": 1,
        "role": "CPU_only_verified_presentation_landing",
        "source_runs": [
            {
                "export": p.name,
                "run_name": d["run_name"],
                "scope_id": d["scope"]["scope_id"],
                **proof,
            }
            for d, proof, p in items
        ],
        "duplicate_scientific_exports_not_counted_again": duplicates,
        "exporter_source_sha256": frozen.old55.protocol.scanner.file_sha(Path(frozen.__file__)),
        "renderer_source_sha256": frozen.old55.protocol.scanner.file_sha(Path(__file__)),
        "SAE_loads": 0,
        "model_generation_calls": 0,
        "queue_writes": 0,
        "original_failed_statuses_modified": False,
        "different_scopes_pooled": False,
    }
    readme = (
        "# 발표용 결과 읽는 법\n\n"
        "- [결과 페이지](report.html): 네 문항의 실제 답변과 조건별 횟수.\n"
        "- 원 함정 정답은 7. 전제 변경 1 정답은 3. 두 결과를 혼동하지 않기.\n"
        "- 정답/확보 분모와 미확보 수를 함께 표시. 미확보는 숫자 0이 아님.\n"
        "- 같은 네 입력의 층별 비교. 독립 문항이나 독립 반복 횟수로 합산하지 않기.\n"
        "- 24·15·9는 명목 후보 수. 실제 활성 수와 BF16 편집 크기는 답변 TSV 확인.\n"
        "- 무작위 3방향은 비교 조건. 원 함정 교정이 없다면 일반 성능 향상 주장 불가.\n"
        "- 국소 미분은 실제 오답 10의 첫 토큰 1과 정답 7 비교. 학습한 J-Lens가 아님.\n"
        "- 이전 55층은 원 실패 기록을 유지한 별도 감사 복구 참조.\n\n"
        "## 검증\n\n"
        "저장된 과학 감사와 실제 FULL 전체 파일 SHA, source ZIP, native BF16 head·복원 근거를 "
        "재확인하고 frozen exporter의 JSON/TSV를 재구성. SAE 재로딩·추론·큐 변경 없음. "
        "자세한 SHA는 [landing_manifest.json](landing_manifest.json).\n"
    )
    outputs = {
        "report.html": render_page(items, directory=directory.name).encode(),
        "README.md": readme.encode(),
    }
    manifest["landing_output_sha256"] = {k: frozen.old55.digest(v) for k, v in outputs.items()}
    outputs["landing_manifest.json"] = frozen.old55.encoded(manifest)
    return outputs, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", action="append", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    directories = args.directory or [DEFAULT / "layer_causal", DEFAULT / "j_guided"]
    reports = []
    for directory in directories:
        outputs, manifest = build(directory)
        if args.save:
            # Only this renderer's derived landing files; immutable source exports untouched.
            for name, raw in outputs.items():
                (directory / name).write_bytes(raw)
        reports.append(
            {
                "directory": str(directory),
                "verified_scopes": len(manifest["source_runs"]),
                "saved": args.save,
                "SAE_loads": 0,
                "GPU_calls": 0,
                "queue_writes": 0,
            }
        )
    print(json.dumps(reports, ensure_ascii=False))


if __name__ == "__main__":
    main()
