"""Read-only own-FULL-audited position30 or posthoc cat pair18 presentation data."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import export_targeted_conditional_sensitivity_20261007 as tables  # noqa: E402
from scripts import prepare_targeted_cat_pair_sufficiency_20261007 as cat  # noqa: E402
from scripts import prepare_targeted_route_decode_position_causal_20261007 as route  # noqa: E402

SCRIPT_PATH = "scripts/export_targeted_position_and_pair_20261007.py"
STATUS = {
    "position": "verified_FULL_fixed_K24_first_vs_later_decode_position_diagnostic",
    "pair": "verified_FULL_native_FP64_cat_context_pair_sufficiency",
}
OUTPUT = {
    "position": "results/analysis/presentation/2026-10-07/route_decode_position",
    "pair": "results/analysis/presentation/2026-10-07/cat_pair",
}


def presentation_data(kind, proof, asset, rows, attempts, traces=None):
    if (
        kind not in STATUS
        or proof.get("status") != STATUS[kind]
        or proof.get("causal_protocol_gate") is not True
        or proof.get("technical_completed") is not True
        or proof.get("FULL_all_member_hashes_verified") is not True
    ):
        raise ValueError("Own_actual_COMPLETE_scientific_FULL_required")
    auditor = route if kind == "position" else cat
    cases = {c["case_id"]: c for c in asset["cases"]}
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    expected_cases, slots = (3, 30) if kind == "position" else (1, 18)
    if (
        len(cases) != expected_cases
        or set(baselines) != set(cases)
        or len(attempts) != slots
        or any(r.get("evaluation_role") != auditor.science.ROLE for r in rows)
    ):
        raise ValueError("Exact_separate_case_denominator_and_ROLE_required")
    conditions = []
    for row in rows:
        baseline = baselines[row["case_id"]]
        condition = {
            "case_id": row["case_id"],
            "condition": cases[row["case_id"]]["condition"],
            "arm": row["arm"],
            "gold": row["correct_answer"],
            "designated_foil": row["lure_answer"],
            "before_answer": baseline["answer"],
            "after_answer": row["answer"],
            "before_raw_text": baseline["raw_text"],
            "after_raw_text": row["raw_text"],
            "after_label": row.get("evaluation_label", row["answer_label"]),
            "valid_complete_answer": row["valid_complete_answer"],
            "hit_max_tokens": row["hit_max_tokens"],
            "generated_token_ids": row["generated_token_ids"],
            "first_head_input_sha256": row["first_head_input_sha256"],
            "native_first_head": row["first_head_logits"],
            "whole_answer_correct": row["valid_complete_answer"]
            and (row.get("evaluation_label", row["answer_label"]) == "correct"),
        }
        if kind == "position":
            events = traces[row["condition_key"]]
            condition.update(
                phase=row["temporal_phase"],
                actual_generation_calls=1,
                native_forward_calls=row["trajectory_forward_calls"],
                first_generated_token_value_used_to_trigger=False,
                nonzero_edit_steps=row["nonzero_edit_steps"],
                zero_edit_steps=row["zero_edit_steps"],
                unmodified_steps=row["unmodified_steps"],
                edited_step_ordinals=[
                    e["step"] for e in events if e["control_geometry"]["applied"]
                ],
                edited_step_actual_l2s=[
                    e["control_geometry"]["actual_l2"]
                    for e in events
                    if e["control_geometry"]["applied"]
                ],
                RD_norm_scope="each_RD_trajectory_own_current_hypothetical_K24",
            )
        else:
            condition.update(
                nominal_feature_ids=list(auditor.science.BANKS.get(row["arm"], ())),
                actual_edit_l2=row["actual_edit_l2"],
                actual_generation_calls=row["actual_capture_calls_this_condition"],
                generation_origin=row["generation_origin"],
                current_exact_alias_from=row["reused_from_condition_key"],
                control_geometry=row.get("control_geometry"),
            )
        conditions.append(condition)
    return {
        "schema_version": 1,
        "kind": kind,
        "run_name": proof.get("run_name", asset["run_name"]),
        "archive_sha256": proof["archive_sha256"],
        "FULL_verified": True,
        "technical_protocol_completed": True,
        "counts": {
            "unique_inputs": expected_cases,
            "known_semantic_families": 1,
            "planned_condition_slots": slots,
            "collected_rows": len(rows),
            "actual_current_generations": sum(c["actual_generation_calls"] for c in conditions),
            "archived_generation_aliases": 0,
            "current_exact_aliases": proof.get("n_current_exact_aliases", 0),
            "unavailable_conditions": proof.get("n_unavailable_conditions", 0),
            "invalid_or_truncated": sum(not r["valid_complete_answer"] for r in rows),
        },
        "examples": [
            {
                "case_id": c["case_id"],
                "condition": c["condition"],
                "question_verbatim": c.get("question", c["prompt"]),
                "prompt_verbatim": c["prompt"],
                "gold": c["correct_answer"],
                "baseline_answer": baselines[c["case_id"]]["answer"],
            }
            for c in cases.values()
        ],
        "conditions": conditions,
        "hypothesis_success_not_inferred_from_technical_completion": True,
        "context_pair_sufficiency_not_global_minimum": kind == "pair",
        "later_edits_cannot_retract_already_emitted_numeric_prefix": kind == "position",
        "source_reference_new_generations": 0,
        "old_FP32_single_feature_efficacy_reused": False,
        "historical_original_v4_missing_head_scope_preserved": kind == "pair",
        "new_GPU_calls_during_export": 0,
        "different_model_dtype_protocols_pooled": False,
        "independent_final_validation": False,
        "semantic_intuition_feature_claimed": False,
        "interpretation_limit": auditor.science.LIMIT,
    }


def read_actual(kind, run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_absolute() or not run.is_relative_to(root / "results/runs"):
        run = (root / run_dir).resolve()
    auditor = route if kind == "position" else cat
    proof = (
        auditor.audit_run(run, root=root, plan=plan, state=state)
        if kind == "position"
        else auditor.audit_run(run, root=root)
    )
    values, _, _ = auditor.frozen.verify_full_bundle(run, auditor.REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = auditor.load_inputs(config, root=root)
    data = presentation_data(
        kind,
        proof,
        asset,
        values["response_ledger.json"],
        values["attempt_ledger.json"],
        values.get("trajectory_ledger.json"),
    )
    data["model_id"], data["dtype"] = config["model"]["id"], config["model"]["dtype"]
    data["source_attestation"] = {
        "actual_fresh_own_FULL_auditor_called": True,
        "auditor_source_sha256": auditor.digest((root / auditor.SCRIPT_PATH).read_bytes()),
        "exporter_source_sha256": auditor.digest((root / SCRIPT_PATH).read_bytes()),
        "config_sha256": auditor.digest((run / "config.toml").read_bytes()),
        "source_zip_sha256": auditor.digest((run / "source.zip").read_bytes()),
        "artifact_file_sha256": proof["artifact_file_sha256"],
    }
    return data


def save(data, *, root=ROOT):
    auditor = route if data["kind"] == "position" else cat
    raw = auditor.encoded(data)
    prefix = data["kind"] + "_" + data["run_name"] + "_" + data["archive_sha256"][:12]
    prefix += "_" + auditor.digest(raw)[:12]
    output = Path(root).resolve() / OUTPUT[data["kind"]]
    files = {
        prefix + ".json": raw,
        prefix + "_conditions.tsv": tables.previous.table_bytes(data["conditions"]),
        prefix + "_examples.tsv": tables.previous.table_bytes(data["examples"]),
    }
    for name, value in files.items():
        cat.save_fixed(output / name, value)
    return [str(output / name) for name in files]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=tuple(STATUS), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = read_actual(
        args.kind,
        args.run_dir,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    print(
        json.dumps(
            {"files": save(result) if args.save else [], "counts": result["counts"]},
            ensure_ascii=False,
        )
    )
