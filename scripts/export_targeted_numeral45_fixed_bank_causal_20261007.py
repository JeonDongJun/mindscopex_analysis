"""Normal8 presentation export: fresh frozen FULL science audit before publishing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_targeted_numeral45_control_20261007 as dataset  # noqa: E402

OUTPUT = "results/analysis/presentation/2026-10-07/numeral45_fixed_bank_causal"
JOB = "targeted_numeral45_fixed_bank_causal"
PREFIX = "research_20261007_numeral45_L63_K8_"
STATUS = "verified_FULL_sealed_DISC_fixed_bank_native_BF16_transfer_development"
PINS = {
    "experiments/jobs/targeted_numeral45_fixed_bank_causal.py": (
        "fa1c040c60d3d18c8be0d89773819ffe7fa3df33785a3c646c3fc567ca618b91"
    ),
    "scripts/prepare_targeted_numeral45_fixed_bank_causal_20261007.py": (
        "c856e19539e11184d79ca201c2add7df0d664fbc8c18cf4e9952715d96584221"
    ),
}
ARMS = ("baseline", "identity", "fixed_bank", "RD_19101", "RD_19102", "RD_19103")
LIMIT = (
    "보증 문제에서 고른 63층 특징 8개·강도 1.25를 그대로 적용한 사후 안전성 진단입니다. "
    "일반 덧셈 8문항을 전부 포함하며, 새 특징을 고르거나 함정·대조 문항으로 학습하지 않습니다. "
    "63층은 마지막 블록입니다. 처음 입력의 마지막 토큰만 바꾸고 이후 생성은 그대로 둡니다. "
    "정답이 4로 시작할 때도 안전한지 확인하지만, 오른쪽 피연산자와 정답 숫자도 함께 달라져 "
    "첫 숫자만 바꾼 순수 인과 대조는 아닙니다. 실제 첫 출력 토큰 ID는 별도로 기록합니다. "
    "무작위 3방향은 각 문항의 실제 수정 크기에 맞춘 대조입니다. 같은 문항의 여러 조건이나 "
    "동일 물리 개입 재사용은 독립 문항으로 세지 않습니다. 없는 답은 0이 아니라 미확보입니다. "
    "27B만 고정 SAE 은행을 적용하며, 다른 크기의 모델에 같은 특징 번호를 복사하지 않습니다."
)


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def typed(left, right):
    return encoded(left) == encoded(right)


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Typed_nonnegative_actual_count_required")
    return value


def answer(row, attempt):
    if row is None:
        if attempt.get("status") != "unavailable":
            raise ValueError("Unavailable_only_when_no_verified_row")
        return dict(
            available=False,
            actual_final_answer=None,
            correct=None,
            valid_complete_answer=None,
            raw_text=None,
            actual_edit_l2=None,
            physical_post_sha256=None,
            generation_calls=0,
            aliased=False,
            alias_of_condition_key=None,
            status="unavailable",
            first_output_token_id=None,
            first_head_logits=None,
            physically_active=None,
        )
    if (
        type(row.get("valid_complete_answer")) is not bool
        or type(row.get("generation_calls")) is not int
        or row["generation_calls"] != (0 if attempt["status"] == "aliased" else 1)
        or type(row.get("actual_edit_l2")) not in (int, float)
        or row["actual_edit_l2"] < 0
    ):
        raise ValueError("Typed_complete_answer_and_generation_accounting_required")
    tokens, head = row.get("generated_token_ids"), row.get("first_head_logits")
    if (
        type(tokens) is not list
        or any(type(t) is not int or t < 0 for t in tokens)
        or type(head) is not dict
        or head.get("head_logits_dtype") != "torch.bfloat16"
        or not typed(head.get("capture_count"), 1)
        or type(head.get("global_argmax_token_id")) is not int
        or type(head.get("correct_first_token_id")) is not int
    ):
        raise ValueError("Actual_native_BF16_first_head_and_generated_IDs_required")
    valid = row["valid_complete_answer"]
    return dict(
        available=True,
        actual_final_answer=row["answer"] if valid else None,
        parsed_but_incomplete_answer_not_scored=row["answer"] if not valid else None,
        correct=valid and row["answer_label"] == "correct",
        valid_complete_answer=valid,
        raw_text=row["raw_text"],
        actual_edit_l2=row["actual_edit_l2"],
        physical_post_sha256=row["observed_post_sha256"],
        generation_calls=row["generation_calls"],
        aliased=attempt["status"] == "aliased",
        alias_of_condition_key=row.get("alias_of_condition_key"),
        status=attempt["status"],
        actual_generated_tokens=len(tokens),
        generated_token_ids=tokens,
        first_output_token_id=tokens[0] if tokens else None,
        first_head_logits=head,
        physically_active=row["actual_edit_l2"] > 0,
    )


def presentation_data(proof, asset, rows, attempts):
    gates = (
        "technical_completed",
        "causal_protocol_gate",
        "identity_passed",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
        "FULL_all_member_hashes_verified",
    )
    authority = asset.get("bank_authority", {})
    if (
        proof.get("status") != STATUS
        or proof.get("job") != JOB
        or any(proof.get(k) is not True for k in gates)
        or not typed(proof.get("layer"), 63)
        or not typed(asset.get("alpha"), 1.25)
        or asset.get("normal_control_not_reasoning_lure") is not True
        or asset.get("all8_before_outcome_selection") is not True
        or not typed(asset.get("logical_condition_plan"), 48)
        or authority.get("fit_pair_ids") != ["warranty_exclusion_precedence__p01"]
        or authority.get("selected_alpha") != 1.25
        or authority.get("receipt", {}).get("arm") != "K8"
    ):
        raise ValueError("Fresh_frozen_L63K8_all8_normal_FULL_scope_required")
    originals = dataset.build_asset()["cases"]
    cases = asset.get("cases", [])
    metadata = (
        "case_id",
        "question",
        "correct_answer",
        "facts",
        "control_pair_group",
        "expected_first_decimal_digit",
        "normal_control_not_reasoning_lure",
        "feature_fit_allowed",
        "feature_selection_allowed",
    )
    if len(cases) != 8 or any(
        not typed(c.get(k), o.get(k))
        for c, o in zip(cases, originals, strict=True)
        for k in metadata
    ):
        raise ValueError("All8_exact_original_operands_gold_and_order_without_selection")
    planned = [(c["case_id"], arm) for c in cases for arm in ARMS]
    if [(a.get("case_id"), a.get("arm")) for a in attempts] != planned:
        raise ValueError("All48_prespecified_slots_in_original_order_required")
    if any(a.get("status") not in {"completed", "aliased", "unavailable"} for a in attempts):
        raise ValueError("Only_audited_terminal_condition_statuses_allowed")
    available = [(a["case_id"], a["arm"]) for a in attempts if a["status"] != "unavailable"]
    if [(r.get("case_id"), r.get("arm")) for r in rows] != available:
        raise ValueError("Unique_exact_available_verified_rows_required")
    counts = dict(
        planned_logical_conditions=48,
        available_conditions=len(rows),
        unique_inputs=8,
        actual_generations=sum(count(r["generation_calls"]) for r in rows),
        exact_physical_aliases=sum(a["status"] == "aliased" for a in attempts),
        unavailable_conditions=sum(a["status"] == "unavailable" for a in attempts),
    )
    for ours, audited in (
        ("planned_logical_conditions", "planned_conditions"),
        ("actual_generations", "actual_generations"),
        ("exact_physical_aliases", "aliases"),
        ("unavailable_conditions", "unavailable"),
        ("unique_inputs", "cases"),
    ):
        if not typed(counts[ours], proof.get("counts", {}).get(audited)):
            raise ValueError("Fresh_SCI_count_identity_required")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    prior, results, conditions, post_groups = {}, [], [], {}
    for case in cases:
        cid = case["case_id"]
        output = {}
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm, row = attempt["arm"], lookup.get((cid, attempt["arm"]))
            if row is not None:
                key = row["condition_key"]
                if attempt["status"] == "aliased":
                    source = prior.get(row.get("alias_of_condition_key"))
                    same = (
                        "case_id",
                        "observed_post_sha256",
                        "raw_text",
                        "generated_token_ids",
                        "prompt_token_ids",
                        "first_head_logits",
                        "actual_edit_l2",
                    )
                    if (
                        source is None
                        or source["generation_calls"] != 1
                        or attempt.get("alias_of_condition_key") != source["condition_key"]
                        or any(not typed(row[k], source[k]) for k in same)
                    ):
                        raise ValueError("Same_input_exact_post_actual_head_tokens_alias_required")
                prior[key] = row
            value = answer(row, attempt)
            output[arm] = value
            conditions.append(
                dict(
                    case_id=cid,
                    arm=arm,
                    correct_answer=case["correct_answer"],
                    expected_first_decimal_digit=case["expected_first_decimal_digit"],
                    **value,
                )
            )
            if value["available"]:
                post_groups.setdefault((cid, value["physical_post_sha256"]), []).append(arm)
        before, identity, after = output["baseline"], output["identity"], output["fixed_bank"]
        if (
            not before["available"]
            or not identity["available"]
            or before["generation_calls"] != 1
            or identity["generation_calls"] != 1
            or any(
                not typed(before[k], identity[k])
                for k in (
                    "raw_text",
                    "generated_token_ids",
                    "first_head_logits",
                    "physical_post_sha256",
                )
            )
        ):
            raise ValueError("Each_actual_baseline_identity_call_required")
        transition = (
            "unavailable"
            if not after["available"]
            else "harmed"
            if before["correct"] and not after["correct"]
            else "invalid_or_truncated"
            if not after["valid_complete_answer"]
            else "rescued"
            if before["valid_complete_answer"] and not before["correct"] and after["correct"]
            else "invalid_to_correct"
            if after["correct"] and not before["valid_complete_answer"]
            else "preserved_correct"
            if before["correct"]
            else "remained_wrong"
        )
        results.append(
            dict(
                case_id=cid,
                pair_group=case["control_pair_group"],
                prompt_verbatim=case["question"],
                correct_answer=case["correct_answer"],
                expected_first_decimal_digit=case["expected_first_decimal_digit"],
                operands=case["facts"],
                outputs=output,
                transition=transition,
                physically_active=after["physically_active"],
            )
        )
    groups = []
    for digit in ("4", "5"):
        selected = [c for c in results if c["expected_first_decimal_digit"] == digit]
        groups.append(
            dict(
                first_decimal_digit=digit,
                unique_inputs=len(selected),
                baseline_correct=sum(c["outputs"]["baseline"]["correct"] for c in selected),
                K8_available=sum(c["outputs"]["fixed_bank"]["available"] for c in selected),
                K8_correct=sum(c["outputs"]["fixed_bank"]["correct"] is True for c in selected),
                rescues=sum(c["transition"] == "rescued" for c in selected),
                damage=sum(c["transition"] == "harmed" for c in selected),
                active=sum(c["physically_active"] is True for c in selected),
                RD3_available=sum(
                    c["outputs"][arm]["available"] for c in selected for arm in ARMS[3:]
                ),
                RD3_correct=sum(
                    c["outputs"][arm]["correct"] is True for c in selected for arm in ARMS[3:]
                ),
            )
        )
    return dict(
        status="fresh_FULL_normal8_fixed_bank_presentation",
        cases=results,
        conditions=conditions,
        groups=groups,
        counts=counts,
        physical_post_groups=[
            dict(case_id=cid, post_sha256=post, arms=arms)
            for (cid, post), arms in post_groups.items()
        ],
        unique_case_physical_posts=len(post_groups),
        scientific_proof=proof,
        bank_authority=authority,
        recipient_source=asset["recipient_source"],
        independent_final_validation=False,
        source_family_count=1,
        outcomes_used_for_selection=False,
        interpretation_limit=LIMIT,
        new_model_generation_calls=0,
        queue_writes=0,
    )


def read_actual(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """Only this explicit boundary imports the frozen numerical auditor/SAE machinery."""
    root = Path(root).resolve()
    if any(sha((root / path).read_bytes()) != pin for path, pin in PINS.items()):
        raise ValueError("Frozen_executed_normal8_driver_and_auditor_required")
    from scripts import prepare_targeted_numeral45_fixed_bank_causal_20261007 as auditor

    run = auditor.frozen.planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if config["run"]["job"] != JOB:
        raise ValueError("Exact_normal8_native_causal_job_required")
    proof = auditor.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    values, hashes, receipt = auditor.frozen.verify_full_bundle(run, auditor.REQUIRED)
    asset, manifest = values["original_cohort.json"], values["artifact_manifest.json"]
    if (
        proof["archive_sha256"] != receipt["archive_sha256"]
        or not typed(hashes, proof["artifact_file_sha256"])
        or manifest.get("job") != JOB
        or manifest.get("run_name") != config["run"]["name"]
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
        or not typed(manifest.get("job_returncode"), 0)
    ):
        raise ValueError("Unchanged_FULL_collection_and_manifest_required")
    marker = (
        f"DONE fixed-bank native transfer L63: {proof['counts']['actual_generations']}/"
        f"{proof['counts']['planned_conditions']} generated"
    )
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Exact_completed_restored_native_DONE_required")
    result = presentation_data(
        proof, asset, values["response_ledger.json"], values["attempt_ledger.json"]
    )
    result.update(
        source_run_directory=run.relative_to(root).as_posix(),
        authority_scope="fresh_frozen_normal8_FULL_numerical_reaudit",
        fresh_scientific_audit_performed=True,
        fresh_tensor_recompute=True,
        FULL_collection_receipt=receipt,
        FULL_all_member_sha256=hashes,
        source_zip_sha256=sha((run / "source.zip").read_bytes()),
        config_sha256=sha((run / "config.toml").read_bytes()),
        scientific_driver_and_auditor_sha256=PINS,
    )
    return result


def display(value):
    return (
        "미확보"
        if not value["available"]
        else "중단/출력 오류"
        if not value["valid_complete_answer"]
        else str(value["actual_final_answer"])
    )


def tsv(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=columns, delimiter="\t", extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            }
        )
    return stream.getvalue().encode("utf8")


def outputs(result):
    esc, counts = html.escape, result["counts"]
    rows, bubbles, flat = [], [], []
    for case in result["cases"]:
        out = case["outputs"]
        values = (
            case["prompt_verbatim"],
            case["correct_answer"],
            display(out["baseline"]),
            display(out["fixed_bank"]),
            " / ".join(display(out[a]) for a in ARMS[3:]),
            case["transition"],
        )
        rows.append("<tr>" + "".join("<td>" + esc(str(v)) + "</td>" for v in values) + "</tr>")
        bubbles.append(
            '<article class="bubble"><b>'
            + esc(case["prompt_verbatim"])
            + "</b><p>정답 "
            + esc(case["correct_answer"])
            + " · 개입 전 "
            + esc(display(out["baseline"]))
            + " → 특징 억제 "
            + esc(display(out["fixed_bank"]))
            + "</p></article>"
        )
        flat.append(
            dict(
                case_id=case["case_id"],
                question=case["prompt_verbatim"],
                gold=case["correct_answer"],
                first_digit=case["expected_first_decimal_digit"],
                transition=case["transition"],
                physically_active=case["physically_active"],
                **{a: display(out[a]) for a in ARMS},
            )
        )
    summary = (
        f"8문항 · 48개 계획 조건 · 실제 생성 {counts['actual_generations']}회 · "
        f"동일 물리 개입 재사용 {counts['exact_physical_aliases']}개 · "
        f"미확보 {counts['unavailable_conditions']}개"
    )
    document = (
        '<!doctype html><html lang="ko"><meta charset="utf-8">'
        "<title>일반 산술 · 고정 특징 안전성</title><style>"
        "body{font:16px/1.6 system-ui;color:#243347;max-width:1060px;margin:35px auto;"
        "padding:0 20px}.bubble{background:#f1f5fa;padding:18px;border-radius:16px;"
        "margin:14px 0}table{border-collapse:collapse;width:100%}td,th{padding:9px;"
        "border-bottom:1px solid #ddd;text-align:left}</style>"
        "<h1>정상 답도 바뀔까? · 일반 덧셈 안전성</h1><p>"
        + esc(summary)
        + "</p><table><tr><th>실제 문제</th><th>정답</th><th>개입 전</th><th>K8 억제</th>"
        "<th>임의 방향 3개</th><th>변화</th></tr>"
        + "".join(rows)
        + "</table><p>"
        + esc(LIMIT)
        + "</p><h2>실제 예시</h2>"
        + "".join(bubbles)
        + '<p><a href="cases.tsv">문항별 답</a> · <a href="conditions.tsv">전체 조건</a> · '
        '<a href="digit_groups.tsv">4/5 그룹</a> · <a href="metrics.json">FULL 근거</a> · '
        '<a href="README.md">요약</a></p></html>'
    )
    readme = "# 일반 덧셈 8문항 · 고정 L63 K8 안전성\n\n" + summary + "\n\n" + LIMIT + "\n\n"
    for group in result["groups"]:
        readme += (
            f"- 정답 첫 숫자 {group['first_decimal_digit']}: "
            f"기본 {group['baseline_correct']}/{group['unique_inputs']}, "
            f"K8 {group['K8_correct']}/{group['K8_available']} 확보 문항, "
            f"교정 {group['rescues']}, 손상 {group['damage']}.\n"
        )
    readme += (
        "\n임의 방향 3개의 조건별 수는 같은 문항의 반복 대조이며 독립 문항 수가 아닙니다. "
        "첫 숫자 표시는 정답 문자열 기준입니다. 실제 첫 토큰 ID·원문 답은 conditions.tsv에 "
        "따로 남겼습니다. SAE 개입 48개 계획 조건과 네 모델의 행동 비교는 섞지 않습니다.\n"
    )
    files = {
        "metrics.json": encoded(result),
        "README.md": readme.encode("utf8"),
        "report.html": document.encode("utf8"),
        "cases.tsv": tsv(
            flat,
            (
                "case_id",
                "question",
                "gold",
                "first_digit",
                *ARMS,
                "transition",
                "physically_active",
            ),
        ),
        "digit_groups.tsv": tsv(result["groups"], tuple(result["groups"][0])),
        "conditions.tsv": tsv(
            result["conditions"],
            (
                "case_id",
                "arm",
                "correct_answer",
                "expected_first_decimal_digit",
                "status",
                "available",
                "actual_final_answer",
                "valid_complete_answer",
                "correct",
                "generation_calls",
                "aliased",
                "alias_of_condition_key",
                "actual_edit_l2",
                "physical_post_sha256",
                "first_output_token_id",
                "first_head_logits",
                "generated_token_ids",
                "raw_text",
                "parsed_but_incomplete_answer_not_scored",
            ),
        ),
    }
    files["report_manifest.json"] = encoded(
        dict(
            exporter_source_sha256=sha(Path(__file__).read_bytes()),
            files={n: sha(r) for n, r in files.items()},
            scientific_driver_and_auditor_sha256=PINS,
            fresh_FULL_scientific_audit_required=True,
            new_model_generation_calls=0,
            queue_writes=0,
        )
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = read_actual(
        args.run,
        checkpoint=args.checkpoint,
        plan=json.loads(args.queue.read_bytes()),
        state=json.loads(args.state.read_bytes()),
    )
    if args.save:
        destination = ROOT / OUTPUT
        destination.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(result).items():
            (destination / name).write_bytes(raw)
    print(
        json.dumps(
            dict(
                status=result["status"],
                counts=result["counts"],
                saved=args.save,
                output=OUTPUT,
                new_model_generation_calls=0,
                queue_writes=0,
            )
        )
    )


if __name__ == "__main__":
    main()
