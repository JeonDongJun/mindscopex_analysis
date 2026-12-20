"""Render a pinned, already scientifically audited dose export without Torch/GPU."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = "results/analysis/presentation/2026-10-07/j_guided_dose"
RUN = "results/runs/20261007-022715_research_20261007_targeted_j_guided_disc_dose_421d0ebd5fd7"
PREFIX = (
    "j_guided_dose_research_20261007_targeted_j_guided_disc_dose_421d0ebd5fd7_"
    "0b60f2b3f550_c88ebe755ee2"
)
SPEC = {
    "run": RUN,
    "source_zip_sha256": "a8e1690a749ed3bb400e81bbe29503fbc622db00b35ef4b77e80db7030a8ac09",
    "analysis_sha256": "10f4165e4c7d353d94cacb427afcc4b2bf1ffe11003eadf4ae71be7c1acf5ad7",
    "archive_sha256": "0b60f2b3f5501c7460f79c0164dc02044ff9ca32b132acea00e8a3713fed82b4",
    "export_sha256": {
        PREFIX + ".json": "c88ebe755ee2084cbba60e11ad39462a249e9e098076c1ca68267b9dc19dec81",
        PREFIX + "_conditions.tsv":
            "5b342e6f4b2311ac134f605a6e904b5b781ff98a82be4ed75f03318eccbfa568",
        PREFIX + "_references.tsv":
            "2d4a30d0378c71bd26481e3a19152a2d794c51233d8d9009f848a6df84cf4496",
        PREFIX + "_selection.tsv":
            "bfdb3af37e835f7d6b1ffb3269763f29b0e10e5c9fb951c6c14cd56ed5a945f3",
        PREFIX + "_sealed_receipt.json":
            "e33d29fe12add67269d79fb7d3167e3f038ca76436be838b1341c572b798c3c7",
    },
}
DOSES = (0.25, 0.5, 1.0, 1.5, 2.0)
STATUS = "verified_FULL_native_BF16_DISC_fixed_dose_development"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def typed_equal(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def regular(root, relative):
    path = Path(root) / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(Path(root).resolve()) or path.is_symlink() or not path.is_file():
        raise ValueError("Scoped_regular_file_required")
    return path


def read_json(path):
    value = json.loads(path.read_bytes())
    if type(value) is not dict:
        raise ValueError("JSON_object_required")
    return value


def verify_inputs(*, root=ROOT, output=OUTPUT, spec=None):
    """Rehash stored scientific evidence, not a new tensor/numerical audit."""
    spec = SPEC if spec is None else spec
    root = Path(root).resolve()
    output = (root / output).resolve()
    if not output.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Presentation_output_only")
    run = (root / spec["run"]).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Existing_scoped_run_only")
    exports = {}
    for name, expected in spec["export_sha256"].items():
        path = regular(output, name)
        if digest(path.read_bytes()) != expected:
            raise ValueError("Frozen_export_SHA_changed")
        exports[name] = expected
    data = read_json(output / (PREFIX + ".json"))
    sealed = read_json(output / (PREFIX + "_sealed_receipt.json"))
    analysis_path = regular(run, "analysis.json")
    if digest(analysis_path.read_bytes()) != spec["analysis_sha256"]:
        raise ValueError("Stored_scientific_proof_changed")
    analysis = read_json(analysis_path)
    if (
        analysis.get("status") != STATUS
        or analysis.get("job") != "targeted_j_guided_disc_dose"
        or analysis.get("archive_sha256") != spec["archive_sha256"]
        or data.get("source_archive_sha256") != spec["archive_sha256"]
        or not typed_equal(data.get("sealed_receipt"), sealed)
        or not typed_equal(analysis.get("sealed_receipt"), sealed)
        or not typed_equal(data.get("fixed_grid_selection"), sealed.get("selection"))
    ):
        raise ValueError("Exact_stored_scientific_proof_and_sealed_selection_required")
    for key in (
        "technical_completed", "causal_protocol_gate", "identity_passed", "source_replay_passed",
        "source_weight_identity_passed", "restoration_passed", "FULL_all_member_hashes_verified",
    ):
        if analysis.get(key) is not True:
            raise ValueError("Completed_original_scientific_gate_required")
    archive_path = regular(run, "artifacts.zip")
    archive_raw = archive_path.read_bytes()
    receipt = read_json(regular(run, "collection_receipt.json"))
    if (
        digest(archive_raw) != spec["archive_sha256"]
        or receipt.get("scope") != "full"
        or receipt.get("archive_sha256") != spec["archive_sha256"]
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != len(archive_raw)
    ):
        raise ValueError("Exact_FULL_archive_receipt_required")
    manifest = read_json(regular(run, "artifacts/artifact_manifest.json"))
    if (
        manifest.get("run_name") != analysis["run_name"]
        or manifest.get("job") != analysis["job"]
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
    ):
        raise ValueError("Exact_completed_remote_manifest_identity_required")
    members = {row["name"]: row for row in manifest["files"]}
    if len(members) != len(manifest["files"]) or "artifact_manifest.json" in members:
        raise ValueError("Unique_manifest_inventory_required")
    members["artifact_manifest.json"] = None
    hashes = {}
    with zipfile.ZipFile(archive_path) as archive:
        if (
            archive.testzip() is not None
            or len(archive.namelist()) != len(set(archive.namelist()))
            or set(archive.namelist()) != set(members)
        ):
            raise ValueError("Exact_FULL_CRC_and_member_inventory_required")
        for name, metadata in members.items():
            if Path(name).name != name:
                raise ValueError("Flat_scoped_FULL_member_required")
            packed = archive.read(name)
            if packed != regular(run, "artifacts/" + name).read_bytes():
                raise ValueError("Archived_and_extracted_member_mismatch")
            actual = digest(packed)
            if metadata is not None and (
                type(metadata.get("size")) is not int
                or metadata["size"] != len(packed)
                or metadata.get("sha256") != actual
            ):
                raise ValueError("FULL_member_manifest_SHA_or_size_mismatch")
            hashes[name] = actual
    if not typed_equal(hashes, analysis["artifact_file_sha256"]):
        raise ValueError("Scientific_proof_must_cover_all_current_FULL_members")
    source = regular(run, "source.zip")
    if digest(source.read_bytes()) != spec["source_zip_sha256"]:
        raise ValueError("Frozen_source_archive_changed")
    code = sealed["source_code_sha256"]
    with zipfile.ZipFile(source) as source_zip:
        if source_zip.testzip() is not None:
            raise ValueError("Source_archive_CRC_failure")
        for name, expected in code.items():
            if (
                digest(regular(root, name).read_bytes()) != expected
                or digest(source_zip.read(name)) != expected
            ):
                raise ValueError("Current_frozen_scientific_code_changed")
    if digest(regular(run, "config.toml").read_bytes()) != sealed["config_sha256"]:
        raise ValueError("Frozen_submitted_config_changed")
    if sealed["source_run_directory"] != spec["run"]:
        raise ValueError("Exact_sealed_source_directory_required")
    verify_presentation_rows(data, analysis)
    return data, {
        "source_archive_sha256": spec["archive_sha256"],
        "source_zip_sha256": spec["source_zip_sha256"],
        "stored_scientific_proof_sha256": spec["analysis_sha256"],
        "all_FULL_members_verified": len(hashes),
        "current_frozen_scientific_files_verified": len(code),
        "export_sha256": exports,
        "tensor_audit": "stored_strict_scientific_proof_preserved_not_recomputed",
        "SAE_reload_calls": 0,
        "model_generation_calls": 0,
    }


def verify_presentation_rows(data, analysis):
    expected = {
        "unique_inputs": 2, "known_semantic_families": 1, "condition_slots": 44,
        "actual_native_generations": 44, "aliases_not_new_generations": 0,
        "unavailable_conditions": 0, "older1p25_reference_slots": 8,
        "reference_generation_calls": 0,
    }
    if not typed_equal(data.get("counts"), expected):
        raise ValueError("Exact_TWO_inputs_44_new_8_reference_denominators_required")
    if (
        data["fixed_grid_selection"].get("selected_alpha") is not None
        or data["fixed_grid_selection"].get("DISC_only") is not True
        or data["fixed_grid_selection"].get("CF_math_heldout_used") is not False
        or data["scope"].get("layer_zero_based") != 55
        or data["scope"].get("model_id") != "Qwen/Qwen3.5-27B"
        or data["scope"].get("fixed_alpha_grid") != list(DOSES)
    ):
        raise ValueError("This_pinned_unsuccessful_DISC_only_fixed_grid_scope_required")
    rows, refs = data["condition_rows"], data["reference_rows"]
    if len(rows) != 44 or len(refs) != 8 or any(
        type(r.get("generation_calls")) is not int or r["generation_calls"] != 1 for r in rows
    ):
        raise ValueError("44_actual_conditions_not_repetitions_or_references_required")
    if any(
        type(r.get("generation_calls_in_this_dose_experiment")) is not int
        or r["generation_calls_in_this_dose_experiment"] != 0
        or r["alpha"] != 1.25
        for r in refs
    ):
        raise ValueError("Eight_older_1p25_references_have_zero_new_generation_calls")
    if analysis["n_generated_conditions"] != 44 or analysis["n_reference_conditions"] != 8:
        raise ValueError("Original_science_denominators_required")
    examples = {c["condition"]: c for c in data["examples"]}
    if set(examples) != {"trap", "clean"} or len(data["examples"]) != 2:
        raise ValueError("Exactly_one_DISC_trap_clean_pair_required")
    if any(c["correct_answer"] != "7" for c in examples.values()):
        raise ValueError("Original_same_answer_gold7_required")
    for alpha in DOSES:
        selected = [r for r in rows if r["alpha"] == alpha and r["arm"].startswith("helpful15_")]
        if len(selected) != 2 or {r["condition"] for r in selected} != {"trap", "clean"}:
            raise ValueError("Both_actual_helpful_conditions_per_prespecified_strength_required")
        for r in selected:
            answer, label = ("10", "other") if r["condition"] == "trap" else ("7", "correct")
            if r["observed_answer"] != answer or r["answer_label"] != label:
                raise ValueError("Pinned_report_must_describe_actual_unrescued_answers")


def landing(data, proof):
    def escape(value):
        return html.escape(str(value))
    rows = []
    for alpha in DOSES:
        main = {r["condition"]: r for r in data["condition_rows"]
                if r["alpha"] == alpha and r["arm"].startswith("helpful15_")}
        rows.append((f"{alpha:g}", main["trap"]["observed_answer"],
                     main["clean"]["observed_answer"], "교정 없음"))
    table = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>"
                    for row in rows)
    cards = "".join(
        f"<article><h3>{'함정 문항' if c['condition'] == 'trap' else '대조 문항'}</h3>"
        f"<p class='bubble'>{escape(c['question_verbatim'])}</p>"
        f"<p>정답 <strong>7</strong> · 실제 답 <strong>"
        f"{'10' if c['condition'] == 'trap' else '7'}</strong></p></article>"
        for c in data["examples"]
    )
    files = "".join(f"<li><a href='{escape(name)}'>{escape(name)}</a>"
                    f"<code>{sha}</code></li>" for name, sha in proof["export_sha256"].items())
    document = (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>억제 강도 비교 · 선택 강도 없음</title><style>"
        "body{max-width:1080px;margin:36px auto;padding:0 20px;color:#243042;"
        "font-family:Malgun Gothic,Arial,sans-serif;line-height:1.6;background:#fafbfc}"
        "h1{font-size:28px}h2{margin-top:30px;font-size:22px}"
        ".summary{padding:16px;background:#edf2f7;border-radius:10px}"
        "table{border-collapse:collapse;width:100%;background:white}"
        "td,th{text-align:left;padding:10px;border-bottom:1px solid #e3e8ee}"
        "th{background:#edf2f7}.cases{display:grid;grid-template-columns:"
        "repeat(auto-fit,minmax(320px,1fr));gap:16px}article{background:white;"
        "padding:16px;border:1px solid #e3e8ee;border-radius:12px}"
        ".bubble{padding:14px;background:#eff4fa;border-radius:14px;white-space:pre-wrap}"
        "small{color:#657184}code{display:block;overflow-wrap:anywhere;font-size:11px}"
        "a{color:#235c95}</style><h1>억제 강도 비교</h1>"
        "<p class='summary'><strong>다섯 강도 모두 함정의 답 10 유지 → 선택 강도 없음 → "
        "전이 작업 0개</strong></p><p>Qwen3.5-27B · 55층 · 미분 방향으로 고른 15개 특징 · "
        "설명 없이 답변 · native BF16</p><h2>강도를 바꿨을 때의 실제 답</h2>"
        "<table><thead><tr><th>억제 강도</th><th>함정의 답<br>정답 7</th>"
        "<th>대조의 답<br>정답 7</th><th>결과</th></tr></thead><tbody>"
        + table + "</tbody></table><p>정답 7로 고쳐지는 강도는 없었고, 대조의 정답은 유지됐다. "
        "선택 기준: 함정 교정 + 대조 정답 유지.</p><h2>실험에 넣은 원문</h2>"
        "<div class='cases'>" + cards + "</div><h2>몇 번 계산했나?</h2>"
        "<p>새 실제 생성 <strong>44개 조건</strong>: 원문 2개 × "
        "(기본 답 1 + 그대로 넣기 1 + 강도 5 × 특징 억제·무작위 방향 3).</p>"
        "<p>기존 강도 <strong>1.25</strong>의 <strong>8개 조건은 별도 참조</strong>. "
        "이번 실험에서 다시 생성한 답은 <strong>0개</strong>.</p>"
        "<h2>이 결과가 말하는 범위</h2><p>한 발견용(DISC) 함정·대조 쌍의 진단. "
        "44조건은 44문항이나 독립 반복 44회가 아니다. 전체 성능 개선·유형 공통 특징·"
        "최적 층을 입증한 결과가 아니다. 미분상의 방향과 실제 답 교정은 구분한다.</p>"
        "<details><summary>원본 결과와 검증 근거</summary><p>저장된 과학 검증을 유지한 채 "
        f"FULL ZIP 전멤버 {proof['all_FULL_members_verified']}개와 현재 동결 소스 "
        f"{proof['current_frozen_scientific_files_verified']}개를 다시 해시 확인. "
        "SAE 재로딩·모델 추론·수치 재검증은 수행하지 않음.</p>"
        f"<p>FULL ZIP SHA256<code>{proof['source_archive_sha256']}</code>"
        f"저장 과학 검증 SHA256<code>{proof['stored_scientific_proof_sha256']}</code></p>"
        "<ul>" + files + "</ul></details><p><a href='../report.html'>전체 결과로 돌아가기</a>"
        "</p></html>"
    )
    readme = "\n".join([
        "# 억제 강도 비교", "", "다섯 강도 모두 함정의 답 10 유지. 대조의 정답 7 유지.",
        "선택 강도 없음 → 전이 작업 0개.", "", "[발표용 화면](report.html)", "",
        "| 억제 강도 | 함정의 답 (정답 7) | 대조의 답 (정답 7) |",
        "| --- | --- | --- |", *[f"| {a} | {t} | {c} |" for a, t, c, _ in rows], "",
        "새 실제 생성 44조건. 원문 2개 × 기본 답·그대로 넣기·5강도(특징 억제+무작위3방향).",
        "원 강도 1.25의 8조건은 별도 참조이며 이번 실험의 새 생성은 0개.", "",
        "한 발견용(DISC) 쌍의 진단. 전체 성능 개선·유형 공통 특징·최적 층의 증거가 아님.",
        "미분상의 방향과 실제 답 교정은 별개. 44조건을 44문항·독립 반복으로 세지 않음.", "",
        "## 검증 근거", "", f"FULL ZIP SHA256: {proof['source_archive_sha256']}",
        f"저장 과학 검증 SHA256: {proof['stored_scientific_proof_sha256']}",
        f"전멤버 {proof['all_FULL_members_verified']}개·동결 소스 "
        f"{proof['current_frozen_scientific_files_verified']}개·원 export 5파일 SHA 일치.",
        "SAE 재로딩·모델 추론·수치 재검증 없음. 기존 JSON·TSV·봉인은 수정하지 않음.", "",
        *[f"- [{name}]({name}) — SHA256 {sha}"
          for name, sha in proof["export_sha256"].items()], "",
    ])
    return document, readme


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data, proof = verify_inputs()
    document, readme = landing(data, proof)
    if args.save:
        output = ROOT / OUTPUT
        (output / "report.html").write_text(document, encoding="utf8")
        (output / "README.md").write_text(readme, encoding="utf8")
    print(json.dumps({"verified": True, "selected_alpha": None, "transfer_jobs": 0,
                      "saved": args.save, "model_generation_calls": 0}))


if __name__ == "__main__":
    main()
