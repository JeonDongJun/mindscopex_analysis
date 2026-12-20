"""Describe already audited signed Top50 records; no SAE/tensor recomputation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import (  # noqa: E402
    export_targeted_numeral45_fixed_bank_causal_20261007 as presentation,
)

PRESENTATION_SHA = "cf9603bf0fc2e9a7efe311c280ed5d963edb7f190e460a65469ca525a1e3bcf9"
METRICS = presentation.OUTPUT + "/metrics.json"
OUTPUT = presentation.OUTPUT + "/normal_feature_activations"
FEATURE_IDS = (34956, 10277, 15082, 49043, 26588, 80495, 32918, 5883)
ALGORITHM = "targeted_27b_L63_ownrow_fp64_accum_fp32_preact_stable_topk50_v1"
LIMIT = (
    "저장된 자체 입력 Top50 계수의 사후 설명표입니다. 단일 덧셈 계열 8문항이며 정답 첫 숫자 "
    "4/5뿐 아니라 피연산자와 정답 값도 함께 달라집니다. 유형 공통 특징이나 개별 피처의 "
    "인과적 중요성 증거가 아닙니다. not_retained는 Top50에 없다는 뜻이지 잠재값이 0이라는 "
    "뜻이 아닙니다. alpha1_removed_coefficient는 강도 1 기준 원계수 제거 기록이며, 강도 "
    "1.25 적용 후 재인코딩한 값이나 개별 피처의 실제 BF16 변화량이 아닙니다. 물리 수정 "
    "크기는 8개를 합친 전체 개입의 기록입니다. 피처·문항 재선택, 재인코딩, SAE 로드, "
    "모델 생성, 큐·상태 변경은 하지 않습니다. 기존 fresh SCI 검증 결과를 재사용하고 "
    "FULL·저장 파일의 바이트만 확인합니다."
)


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for raw in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(raw)
    return result.hexdigest()


def object_json(path):
    value = json.loads(Path(path).read_bytes())
    if type(value) is not dict:
        raise ValueError("Object_metadata_required")
    return value


def scoped(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("Explicit_repository_relative_path_required")
    value = PurePosixPath(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Repository_relative_regular_path_required")
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Existing_scoped_regular_file_required")
    return path


def verify_full(run, metrics):
    receipt = object_json(run / "collection_receipt.json")
    expected = metrics["FULL_all_member_sha256"]
    archive = run / "artifacts.zip"
    if (
        receipt.get("scope") != "full"
        or receipt.get("remote_file_manifest_available") is not True
        or receipt.get("not_collected_from_full_manifest") != []
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != archive.stat().st_size
        or receipt.get("archive_sha256") != metrics["scientific_proof"]["archive_sha256"]
        or not presentation.typed(receipt, metrics["FULL_collection_receipt"])
        or file_sha(archive) != receipt["archive_sha256"]
        or not presentation.typed(expected, metrics["scientific_proof"]["artifact_file_sha256"])
    ):
        raise ValueError("Original_fresh_SCI_FULL_archive_and_receipt_required")
    values = {}
    with zipfile.ZipFile(archive) as packed:
        infos = [item for item in packed.infolist() if not item.is_dir()]
        names = [item.filename for item in infos]
        if (
            len(set(names)) != len(names)
            or set(names) != set(expected)
            or packed.testzip() is not None
        ):
            raise ValueError("Exact_FULL_members_and_CRC_required")
        for info in infos:
            path = PurePosixPath(info.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in info.filename
                or (info.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe_FULL_archive_member")
            raw = packed.read(info)
            local = scoped(run, "artifacts/" + info.filename)
            if (
                presentation.sha(raw) != expected[info.filename]
                or file_sha(local) != expected[info.filename]
            ):
                raise ValueError("Original_audited_archive_and_local_member_SHA_required")
            if info.filename.endswith(".json"):
                values[info.filename] = json.loads(raw)
    manifest = values["artifact_manifest.json"]
    declared = {entry["name"]: entry for entry in manifest["files"]}
    if (
        len(declared) != len(manifest["files"])
        or set(declared) | {"artifact_manifest.json"} != set(expected)
        or manifest.get("job") != presentation.JOB
        or manifest.get("run_name") != metrics["scientific_proof"]["run_name"]
        or not presentation.typed(manifest.get("job_returncode"), 0)
    ):
        raise ValueError("Exact_completed_native_manifest_required")
    for name, entry in declared.items():
        if (
            type(entry.get("size")) is not int
            or entry["size"] != (run / "artifacts" / name).stat().st_size
            or entry.get("sha256") != expected[name]
        ):
            raise ValueError("Original_manifest_member_size_and_SHA_required")
    return values, receipt


def feature_table(metrics, asset, sparse, controls, rows):
    """Join frozen saved records only; missing Top50 membership remains null."""
    cases = asset["cases"]
    ids = [case["case_id"] for case in cases]
    expected_ids = [c["case_id"] for c in presentation.dataset.build_asset()["cases"]]
    if (
        ids != expected_ids
        or ids != [c["case_id"] for c in metrics["cases"]]
        or set(sparse) != set(ids)
        or set(controls) != set(ids)
        or asset["fixed_bank"].get("feature_ids") != list(FEATURE_IDS)
        or asset["fixed_bank"].get("bank_id") != "L63_premise_B_OTHER_n8"
        or not presentation.typed(asset.get("alpha"), 1.25)
    ):
        raise ValueError("All8_exact_source_IDs_and_original_fixed8_bank_required")
    baseline = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    if set(baseline) != set(ids):
        raise ValueError("Every_actual_baseline_h0_record_required")
    table, case_table = [], []
    for case, shown in zip(cases, metrics["cases"], strict=True):
        cid, encoding = case["case_id"], sparse[case["case_id"]]
        indices, values = encoding.get("indices"), encoding.get("values")
        if (
            encoding.get("algorithm") != ALGORITHM
            or not presentation.typed(encoding.get("layer_zero_based"), 63)
            or encoding.get("h0_sha256") != baseline[cid]["h0_sha256"]
            or type(indices) is not list
            or type(values) is not list
            or len(indices) != 50
            or len(values) != 50
            or len(set(indices)) != 50
            or any(type(fid) is not int or not 0 <= fid < 81920 for fid in indices)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
        ):
            raise ValueError("Saved_actual_signedTop50_own63_h0_required")
        mapping = dict(zip(indices, values, strict=True))
        fixed = controls[cid]["fixed_bank"]
        active = fixed.get("active_features", [])
        expected_active = [
            dict(feature_id=fid, activation=mapping[fid], removed=mapping[fid])
            for fid in sorted(FEATURE_IDS)
            if fid in mapping and mapping[fid] > 0
        ]
        if (
            not presentation.typed(active, expected_active)
            or fixed.get("nominal_feature_ids") != list(FEATURE_IDS)
            or fixed.get("bank_id") != "L63_premise_B_OTHER_n8"
            or fixed.get("own_recipient_encoding") is not True
            or fixed.get("outcomes_read") is not False
            or not presentation.typed(fixed.get("alpha"), 1.25)
            or shown["case_id"] != cid
            or not presentation.typed(shown["correct_answer"], case["correct_answer"])
        ):
            raise ValueError("Recorded_positive_selection_must_match_signedTop50_no_refit")
        after = shown["outputs"]["fixed_bank"]
        if after["available"] and not presentation.typed(
            fixed["actual_l2"], after["actual_edit_l2"]
        ):
            raise ValueError("Actual_joint_BF16_physical_norm_must_match_verified_output")
        details = dict(
            case_id=cid,
            question=shown["prompt_verbatim"],
            gold=shown["correct_answer"],
            first_decimal_digit=shown["expected_first_decimal_digit"],
            before_answer=shown["outputs"]["baseline"]["actual_final_answer"],
            after_answer=after["actual_final_answer"],
            after_available=after["available"],
            transition=shown["transition"],
            active_features_count=len(active),
            whole_bank_actual_l2=after["actual_edit_l2"],
            alpha1_whole_bank_actual_l2=fixed["alpha1_actual_l2"],
            alpha=1.25,
        )
        case_table.append(details)
        for fid in FEATURE_IDS:
            value = mapping.get(fid)
            status = (
                "not_retained"
                if value is None
                else "retained_positive"
                if value > 0
                else "retained_negative"
                if value < 0
                else "retained_zero"
            )
            table.append(
                dict(
                    **details,
                    feature_id=fid,
                    retained_in_signedTop50=value is not None,
                    signed_top50_coefficient=value,
                    membership_status=status,
                    positive_selected=status == "retained_positive",
                    alpha1_removed_coefficient=value if status == "retained_positive" else None,
                    rank_in_saved_signedTop50=indices.index(fid) + 1 if value is not None else None,
                    h0_sha256=encoding["h0_sha256"],
                    saved_encoding_values_sha256=encoding["values_sha256"],
                    individually_realized_BF16_delta_available=False,
                    post_edit_reencoded_coefficient=None,
                )
            )
    return dict(
        status="verified_saved_signedTop50_descriptive_fixed8_table",
        feature_rows=table,
        cases=case_table,
        unique_inputs=8,
        fixed_features=8,
        long_table_rows=64,
        independent_causal_feature_importance_established=False,
        features_reselected=False,
        own_activation_reencoded=False,
        SAE_loaded=False,
        model_generation_calls=0,
        queue_writes=0,
        state_writes=0,
        fresh_tensor_recompute=False,
        interpretation_limit=LIMIT,
    )


def read_saved(*, root=ROOT):
    root = Path(root).resolve()
    path = root / METRICS
    if not path.exists():
        return dict(
            status="waiting_actual_SCI_and_fresh_presentation_metrics",
            unique_inputs=0,
            feature_rows=[],
            cases=[],
            saved=False,
            SAE_loaded=False,
            model_generation_calls=0,
            queue_writes=0,
            state_writes=0,
        )
    metrics, manifest = object_json(path), object_json(path.parent / "report_manifest.json")
    if (
        file_sha(root / "scripts/export_targeted_numeral45_fixed_bank_causal_20261007.py")
        != PRESENTATION_SHA
        or manifest.get("exporter_source_sha256") != PRESENTATION_SHA
        or manifest.get("fresh_FULL_scientific_audit_required") is not True
        or not presentation.typed(
            manifest.get("scientific_driver_and_auditor_sha256"), presentation.PINS
        )
        or metrics.get("fresh_scientific_audit_performed") is not True
        or metrics.get("fresh_tensor_recompute") is not True
        or metrics.get("authority_scope") != "fresh_frozen_normal8_FULL_numerical_reaudit"
    ):
        raise ValueError("Original_fresh_normal_scientific_presentation_export_required")
    for name, pin in manifest["files"].items():
        if file_sha(scoped(path.parent, name)) != pin:
            raise ValueError("Original_scientific_presentation_file_changed")
    if manifest["files"].get("metrics.json") != file_sha(path):
        raise ValueError("Metrics_must_be_part_of_original_export_manifest")
    for source, pin in presentation.PINS.items():
        if file_sha(scoped(root, source)) != pin:
            raise ValueError("Original_frozen_normal_scientific_source_changed")
    run = (root / metrics["source_run_directory"]).resolve()
    if not run.is_relative_to(root / "results/runs") or run.is_symlink():
        raise ValueError("Repository_result_source_only")
    if file_sha(run / "source.zip") != metrics["source_zip_sha256"]:
        raise ValueError("Original_scientific_source_archive_changed")
    values, receipt = verify_full(run, metrics)
    # Revalidate presentation gates and all48 slots using saved records only, never audit_run.
    recomposed = presentation.presentation_data(
        metrics["scientific_proof"],
        values["original_cohort.json"],
        values["response_ledger.json"],
        values["attempt_ledger.json"],
    )
    for key in recomposed:
        if not presentation.typed(recomposed[key], metrics[key]):
            raise ValueError("Original_presentation_and_saved_scientific_rows_differ")
    result = feature_table(
        metrics,
        values["original_cohort.json"],
        values["sparse_activations.json"],
        values["control_receipts.json"],
        values["response_ledger.json"],
    )
    result.update(
        original_scientific_presentation_metrics_sha256=file_sha(path),
        original_FULL_archive_sha256=receipt["archive_sha256"],
        sparse_activations_member_sha256=metrics["FULL_all_member_sha256"][
            "sparse_activations.json"
        ],
        control_receipts_member_sha256=metrics["FULL_all_member_sha256"]["control_receipts.json"],
        original_scientific_proof_reused=True,
        source_run_directory=metrics["source_run_directory"],
    )
    return result


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def outputs(result):
    if result.get("unique_inputs") != 8 or result.get("long_table_rows") != 64:
        raise ValueError("No_partial_or_waiting_rows_can_be_saved")
    files = {
        "feature_table.csv": csv_bytes(result["feature_rows"]),
        "cases.csv": csv_bytes(result["cases"]),
        "evidence.json": presentation.encoded(result),
        "README.md": (
            "# 정상 산술 · 고정 8개 특징 활성 기록\n\n" + LIMIT + "\n\n"
            "8입력 × 고정 8피처 =64행 설명표입니다. 독립 개입 64회를 뜻하지 않습니다. "
            "null/빈 셀은 미기록이며 latent0로 해석하지 않습니다.\n"
        ).encode("utf8"),
    }
    files["feature_manifest.json"] = presentation.encoded(
        dict(
            exporter_source_sha256=file_sha(__file__),
            files={n: presentation.sha(raw) for n, raw in files.items()},
            original_presentation_source_sha256=PRESENTATION_SHA,
            original_scientific_proof_reused=True,
            fresh_tensor_recompute=False,
            model_generation_calls=0,
            queue_writes=0,
        )
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = read_saved()
    ready = result["unique_inputs"] == 8
    if args.save and ready:
        destination = ROOT / OUTPUT
        destination.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(result).items():
            (destination / name).write_bytes(raw)
    print(
        json.dumps(
            dict(
                status=result["status"],
                unique_inputs=result["unique_inputs"],
                saved=args.save and ready,
                output=OUTPUT,
                SAE_loaded=False,
                model_generation_calls=0,
                queue_writes=0,
                state_writes=0,
            )
        )
    )


if __name__ == "__main__":
    main()
