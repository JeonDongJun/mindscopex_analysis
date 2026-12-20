"""Explicit CPU recovery for one frozen native type-bank run lacking stdout DONE.

Original failed state, exec_status, logs, source/config and receipts remain unchanged.
This is NOT a generic completion bypass: the known frozen job/ZIP, successful CLI,
complete FULL member proof and all original scientific gates remain mandatory.
No model execution, GPU, queue writes, tolerance changes or global monkeypatches.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json, fingerprint  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as original  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402

planner, scanner, science = original.planner, original.scanner, original.science
load_inputs, source_cases = original.load_inputs, original.source_cases
verify_source_model, REQUIRED = original.verify_source_model, original.REQUIRED

RECOVERY_ID = "targeted_type_bank_causal_missing_DONE_structured_recovery_v1"
RECOVERY_STATUS = "verified_FULL_native_BF16_type_bank_causal_missing_DONE_recovery"
OUTPUT = "analysis_missing_done_recovery.json"
KNOWN_RUN_NAME = "research_20261007_targeted_type_bank_causal_db43fa26b898_c01"
KNOWN_ARCHIVE_SHA = "750a5078e25a240d9b869472bc7cf30694521eb3084aebfc345fedbdebbe3af4"
FROZEN_JOB_SHA = "9dec9dd849c8061d0dfdfeccbed946c7ec45593e2001bce2676137c93aecda12"
FROZEN_HELPER_SHA = "d8bbdc572349cfca6b6fc89301632c7d2b9c439ee898f8b37e00caa2c4a71e69"
ORIGINAL_FAILURE = "Run must have complete computation and verified permitted collection scope"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def verify_missing_marker_bundle(run, required=REQUIRED):
    """Only the known complete ZIP may substitute structured proof for DONE."""
    run = Path(run)
    receipt = read_json(run / "collection_receipt.json")
    status = read_json(run / "collection_status.json")
    execution = read_json(run / "exec_status.json")
    archive_raw = (run / "artifacts.zip").read_bytes()
    if (
        type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("failure_codes") != []
        or execution.get("done_marker_seen") is not False
        or status.get("status") != "collected"
        or status.get("compute_status") != "validated_complete"
        or receipt.get("scope") != "full"
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != len(archive_raw)
        or receipt.get("archive_sha256") != KNOWN_ARCHIVE_SHA
        or digest(archive_raw) != KNOWN_ARCHIVE_SHA
        or execution.get("archive_sha256") != KNOWN_ARCHIVE_SHA
    ):
        raise ValueError("Only_known_rc0_FULL_missing_marker_archive_is_recoverable")
    values, hashes = {}, {}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError("Recovery_FULL_inventory_and_CRC_required")
        for name in required:
            raw = (run / "artifacts" / name).read_bytes()
            info = receipt.get("json_files", {}).get(name, {})
            if (
                name not in names
                or archive.read(name) != raw
                or info.get("sha256") != digest(raw)
                or type(info.get("size")) is not int
                or info["size"] != len(raw)
            ):
                raise ValueError("Recovery_required_member_receipt_changed")
            values[name], hashes[name] = json.loads(raw), digest(raw)
        manifest = values["artifact_manifest.json"]
        members = {}
        for item in manifest.get("files", []):
            name = item.get("name")
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or name in members
                or type(item.get("size")) is not int
                or item["size"] < 0
                or not isinstance(item.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None
            ):
                raise ValueError("Recovery_remote_manifest_metadata_invalid")
            members[name] = item
        if (
            set(names) != set(members) | {"artifact_manifest.json"}
            or manifest.get("run_name") != KNOWN_RUN_NAME
            or manifest.get("job") != science.JOB
            or type(manifest.get("job_returncode")) is not int
            or manifest["job_returncode"] != 0
        ):
            raise ValueError("Recovery_known_remote_job_and_whole_member_proof_required")
        for name in names:
            raw = (run / "artifacts" / name).read_bytes()
            if archive.read(name) != raw:
                raise ValueError("Recovery_unpacked_artifact_changed")
            hashes[name] = digest(raw)
            if name != "artifact_manifest.json":
                item = members[name]
                if item["size"] != len(raw) or item["sha256"] != hashes[name]:
                    raise ValueError("Recovery_every_remote_member_SHA_required")
    if "job.log" not in hashes:
        raise ValueError("Recovery_actual_remote_job_log_required")
    progress, summary = values["progress.json"], values["summary.json"]
    if (
        progress.get("stage") != "complete"
        or type(progress.get("total")) is not int
        or progress["total"] != 28
        or type(progress.get("completed")) is not int
        or progress["completed"] != 28
        or summary.get("n_unique_inputs") != 4
        or summary.get("n_planned_conditions") != 28
        or summary.get("n_generated_conditions") != 28
        or summary.get("n_unavailable_conditions") != 0
        or len(values["response_ledger.json"]) != 28
        or len(values["attempt_ledger.json"]) != 28
        or len(values["baselines.json"]) != 4
        or len(values["responses.json"]) != 24
        or receipt.get("baseline_rows") != 4
        or receipt.get("intervention_rows") != 24
    ):
        raise ValueError("Recovery_known_28_condition_structured_completion_required")
    for field in (
        "technical_completed",
        "causal_protocol_gate",
        "identity_passed",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
    ):
        if summary.get(field) is not True:
            raise ValueError("Recovery_structured_all_original_gates_required")
    runtime = values["runtime.json"]
    if (
        runtime.get("failure") is not None
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(
            runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
        )
        or not typed_equal(
            runtime["restoration"].get("snapshot"), runtime["loaded_initial_weight_snapshot"]
        )
    ):
        raise ValueError("Recovery_structured_whole_weights_and_hooks_restoration_required")
    return values, hashes, receipt


def assert_unmodified_scientific_body():
    """AST equality restricts changes to two explicit auditor interface bindings."""
    old = ast.parse(Path(original.__file__).read_text(encoding="utf8"))
    new = ast.parse(Path(__file__).read_text(encoding="utf8"))
    old_fn = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == "audit_run")
    new_fn = next(
        n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "scientific_audit"
    )
    old_fn.name = "scientific_audit"
    calls = {"verify_full_bundle": 0, "audit_row": 0}
    substitutions = {
        "verify_full_bundle": "verify_missing_marker_bundle",
        "audit_row": "audit_native_causal_row",
    }
    for node in ast.walk(old_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in substitutions:
                old_name = node.func.id
                node.func.id = substitutions[old_name]
                calls[old_name] += 1
    if calls != {"verify_full_bundle": 1, "audit_row": 1} or ast.dump(
        old_fn, include_attributes=False
    ) != ast.dump(new_fn, include_attributes=False):
        raise ValueError("Recovery_original_scientific_audit_body_must_remain_identical")


def audit_native_causal_row(row, case, config, captured, prompt_map):
    """Source recipe role and present experiment role are distinct provenance.

    The frozen runner intentionally adds its current causal ROLE to each row.
    Source case metadata is already independently byte/typed-checked above;
    only this explicit role expectation changes at the generic row API boundary.
    All prompt/fact/answer/token/native-head/scoring fields remain exact.
    """
    if (
        case.get("evaluation_role") != "posthoc_development_structural_numeric_behavior_screen"
        or row.get("evaluation_role") != science.ROLE
    ):
        raise ValueError("Recovery_original_source_and_current_causal_roles_required")
    audit_row(row, {**case, "evaluation_role": science.ROLE}, config, captured, prompt_map)


def scientific_audit(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, _, receipt = verify_missing_marker_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_causal_remote_job_identity_changed")
    original_cases, original_rows, original_h0s, original_heads = source_cases(
        asset, root=root, plan=plan, state=state
    )
    for case in asset["cases"]:
        cid = case["case_id"]
        if cid in asset["source_OFF_rows"]:
            if (
                not typed_equal(case, original_cases[cid])
                or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
                or not torch.equal(anchors["h0_by_case"][cid], original_h0s[cid])
            ):
                raise ValueError("Original_FULL_recipient_source_changed_after_prepare")
            if cid in anchors["head_input_by_case"] and not torch.equal(
                anchors["head_input_by_case"][cid], original_heads[cid]
            ):
                raise ValueError("Original_FULL_available_head_source_changed")
    saved_anchors = torch.load(
        run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True
    )
    if not tensor_tree_equal(saved_anchors, anchors):
        raise ValueError("Archived_actual_source_anchor_copy_changed")
    if (
        not typed_equal(values["config_snapshot.json"], config)
        or not typed_equal(values["original_cohort.json"], asset)
        or not typed_equal(values["case_metadata.json"], asset["cases"])
    ):
        raise ValueError("Actual_causal_recipe_or_case_inventory_changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if archive.read(path) != (root / path).read_bytes():
                raise ValueError("Exact_submitted_causal_source_DNA_changed")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.planned_attempts(asset["cases"], asset["banks"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [
        (a["case_id"], a["arm"]) for a in expected_attempts
    ]:
        raise ValueError("Exact_causal_condition_matrix_required")
    row_keys = {(r["case_id"], r["arm"]) for r in rows}
    if len(row_keys) != len(rows) or row_keys != {
        (a["case_id"], a["arm"]) for a in attempts if a["status"] == "completed"
    }:
        raise ValueError("Actual_once_per_available_condition_required")
    if not typed_equal(
        values["baselines.json"], [r for r in rows if r["arm"] == "baseline"]
    ) or not typed_equal(values["responses.json"], [r for r in rows if r["arm"] != "baseline"]):
        raise ValueError("Baseline_intervention_ledger_partition_changed")
    tensors = {
        name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("captured_states", "applied_states", "head_inputs", "frozen_posts")
    }
    keys = {r["condition_key"] for r in rows}
    if any(set(tensors[k]) != keys for k in ("captured_states", "applied_states", "head_inputs")):
        raise ValueError("Every_actual_generation_tensor_evidence_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        checkpoint = hf_hub_download(
            scanner.SAE_REPO, "layer55.sae.pt", revision=scanner.SAE_REVISION, local_files_only=True
        )
    sae, sae_receipt = scanner.load_local_pinned_sae(checkpoint)
    if not typed_equal(values["sae_checkpoint_receipt.json"], sae_receipt):
        raise ValueError("Actual_pinned_SAE_receipt_changed")
    directions = {
        fid: anchors["decoder_vectors"][:, i].contiguous()
        for i, fid in enumerate(anchors["feature_ids"].tolist())
    }
    for fid, direction in directions.items():
        if not torch.equal(direction, sae.W_dec[:, fid]):
            raise ValueError("Actual_pinned_SAE_decoder_column_changed")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    cases = {c["case_id"]: c for c in asset["cases"]}
    geometries = values["control_receipts.json"]
    if (
        set(values["sparse_activations.json"]) != set(cases)
        or set(geometries) != set(cases)
        or set(tensors["frozen_posts"]) != set(cases)
    ):
        raise ValueError("Every_recipient_own_encoding_and_physical_geometry_required")
    for cid, case in cases.items():
        baseline = lookup[cid, "baseline"]
        initial = tensors["captured_states"][cid + ":baseline"]
        science.verify_baseline(
            baseline,
            {"h0": initial, "head_input": tensors["head_inputs"][cid + ":baseline"]},
            asset["source_OFF_rows"].get(cid),
            anchors["h0_by_case"].get(cid, initial),
            anchors["head_input_by_case"].get(cid),
        )
        encoding = scanner.canonical_encode(initial, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_own_canonical_encoding_changed")
        actual_posts, actual_receipts = science.make_posts(
            initial, encoding, asset["banks"], directions, anchors["RD_directions"]
        )
        if not tensor_tree_equal(actual_posts, tensors["frozen_posts"][cid]) or not typed_equal(
            actual_receipts, geometries[cid]
        ):
            raise ValueError("Actual_BF16_physical_edits_or_norm_controls_changed")
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm = attempt["arm"]
            expected_status = (
                "completed"
                if arm == "baseline" or actual_receipts[arm]["available"]
                else "unavailable"
            )
            if attempt["status"] != expected_status:
                raise ValueError("Unavailable_and_noop_denominators_cannot_be_dropped")
            if arm != "baseline" and not typed_equal(
                attempt["control_geometry"], actual_receipts[arm]
            ):
                raise ValueError("Actual_attempt_control_geometry_changed")
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        case = cases[cid]
        audit_native_causal_row(
            row,
            case,
            config,
            {"head_input": tensors["head_inputs"][key], "residuals": {}},
            {cid + "::OFF": row["prompt_token_ids"]},
        )
        h0, actual = tensors["captured_states"][key], tensors["applied_states"][key]
        expected = (
            tensors["captured_states"][cid + ":baseline"]
            if arm == "baseline"
            else tensors["frozen_posts"][cid][arm]
        )
        if not torch.equal(h0, tensors["captured_states"][cid + ":baseline"]) or not torch.equal(
            actual, expected
        ):
            raise ValueError("Actual_physical_h0_post_identity_changed")
        for field, wanted in (
            ("h0_sha256", tensor_digest(h0)),
            ("observed_post_sha256", tensor_digest(actual)),
            ("actual_delta_sha256", tensor_digest(actual.float() - h0.float())),
            ("actual_edit_l2", science.physical_norm(actual.float() - h0.float())),
            ("prefill_capture_count", 1),
            ("applied_prefill_capture_count", 1),
        ):
            if not typed_equal(row.get(field), wanted):
                raise ValueError("Actual_physical_tensor_receipt_changed")
        if arm == "identity":
            baseline = lookup[cid, "baseline"]
            if any(
                not typed_equal(row[field], baseline[field])
                for field in (
                    "raw_text",
                    "generated_token_ids",
                    "prompt_token_ids",
                    "first_head_logits",
                )
            ):
                raise ValueError("Actual_identity_generation_changed")
        if arm != "baseline" and not typed_equal(row["control_geometry"], geometries[cid][arm]):
            raise ValueError("Actual_row_control_geometry_changed")
    runtime = values["runtime.json"]
    verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("encoder_algorithm") != scanner.ALGORITHM
        or runtime.get("head_precision_cross_performed") is not False
    ):
        raise ValueError("Actual_native_runtime_model_and_encoder_protocol_changed")
    initial, final = runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
    if not typed_equal(initial, final) or initial.get("head_dtype") != "torch.bfloat16":
        raise ValueError("Native_BF16_whole_named_weight_restoration_failed")
    if asset["source_named_weight_snapshot"] is not None and not typed_equal(
        initial, asset["source_named_weight_snapshot"]
    ):
        raise ValueError("Historical_named_weight_continuity_gate_failed")
    if runtime["restoration"].get("passed") is not True or runtime.get("failure") is not None:
        raise ValueError("Successful_hook_and_tensor_restoration_required")
    if not typed_equal(runtime["restoration"].get("snapshot"), initial):
        raise ValueError("Actual_restoration_snapshot_changed")
    complete = values["progress.json"].get("stage") == "complete"
    recounted = science.evaluate(
        rows,
        attempts,
        asset,
        completed=complete,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if not typed_equal(recounted, values["summary.json"]) or not recounted["causal_protocol_gate"]:
        raise ValueError("FULL_causal_scientific_recount_gate_failed")
    if values["progress.json"].get("completed") != len(attempts) or values["progress.json"].get(
        "total"
    ) != len(attempts):
        raise ValueError("FULL_causal_progress_denominator_changed")
    return {
        **recounted,
        "status": "verified_FULL_native_BF16_type_bank_causal_development",
        "run_directory": run.relative_to(root).as_posix(),
        "run_name": config["run"]["name"],
        "archive_sha256": receipt["archive_sha256"],
        "bundle_id": asset["bundle_id"],
        "DISC_pair_ids_tested": sorted(
            {c["pair_id"] for c in asset["cases"] if c["split"] == "discovery"}
        ),
        "case_ids_tested": sorted(cases),
        "FULL_all_member_hashes_verified": True,
    }


def audit_recovery(
    run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None, original_failure_log=None
):
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    if (
        scanner.file_sha(root / original.JOB_PATH) != FROZEN_JOB_SHA
        or scanner.file_sha(root / original.SCRIPT_PATH) != FROZEN_HELPER_SHA
    ):
        raise ValueError("Recovery_only_exact_frozen_missing_marker_source_allowed")
    assert_unmodified_scientific_body()
    if plan is None or state is None or original_failure_log is None:
        raise ValueError("Recovery_original_failed_controller_and_log_evidence_required")
    entry = next((j for j in plan["jobs"] if j["id"] == KNOWN_RUN_NAME), None)
    prior = state.get("jobs", {}).get(KNOWN_RUN_NAME, {})
    if (
        entry is None
        or prior.get("status") != "failed"
        or prior.get("error") != "analysis returned 1"
        or prior.get("fingerprint") != fingerprint(entry)
        or planner.repository_run(prior.get("run_dir"), root) != run
        or (run / "config.toml").read_bytes() != (root / entry["config"]).read_bytes()
        or (run / "analysis.json").exists()
    ):
        raise ValueError("Recovery_must_preserve_original_failed_job_and_absent_success_receipt")
    failure_raw = Path(original_failure_log).read_bytes()
    failure_text = failure_raw.decode("utf8")
    if (
        not failure_text.rstrip().endswith("ValueError: " + ORIGINAL_FAILURE)
        or original.SCRIPT_PATH.rsplit("/", 1)[-1] not in failure_text
        or "verify_full_bundle" not in failure_text
        or "verified_payloads" not in failure_text
    ):
        raise ValueError("Recovery_exact_original_missing_marker_audit_failure_log_required")
    try:
        original.verify_full_bundle(run, REQUIRED)
    except ValueError as exc:
        if str(exc) != ORIGINAL_FAILURE:
            raise ValueError("Recovery_original_audit_failure_changed") from exc
    else:
        raise ValueError("Recovery_cannot_replace_an_original_pass")
    preserved = {
        name: digest((run / name).read_bytes())
        for name in (
            "exec_status.json",
            "collection_receipt.json",
            "collection_status.json",
            "config.toml",
            "source.zip",
            "artifacts.zip",
        )
    }
    with zipfile.ZipFile(run / "source.zip") as archive:
        members = archive.namelist()
        if len(members) != len(set(members)) or archive.testzip() is not None:
            raise ValueError("Recovery_original_source_ZIP_unique_inventory_and_CRC_required")
    audit_dependencies = {
        path: scanner.file_sha(root / path)
        for path in (
            *original.SOURCE_CLOSURE,
            "scripts/append_targeted_multimodel_behavior_20261007.py",
            "scripts/append_greedy_strength_precision_curve_20261006.py",
            "scripts/append_greedy_cat_norm_diagnostic_20261006.py",
        )
    }
    result = scientific_audit(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    _values, hashes, receipt = verify_missing_marker_bundle(run)
    if preserved != {name: digest((run / name).read_bytes()) for name in preserved}:
        raise ValueError("Recovery_original_evidence_must_not_change_during_audit")
    return {
        **result,
        "status": RECOVERY_STATUS,
        "recovery": {
            "id": RECOVERY_ID,
            "original_status_remains": "failed",
            "original_error": prior["error"],
            "original_failure": ORIGINAL_FAILURE,
            "original_failure_log_sha256": digest(failure_raw),
            "original_done_marker_seen": False,
            "original_receipt_files_sha256": preserved,
            "whole_FULL_member_sha256": hashes,
            "structured_complete_conditions": 28,
            "recovery_auditor_path": Path(__file__).resolve().relative_to(root).as_posix(),
            "recovery_auditor_sha256": scanner.file_sha(Path(__file__)),
            "original_scientific_helper_sha256": FROZEN_HELPER_SHA,
            "audit_dependency_source_sha256": audit_dependencies,
            "scientific_body_AST_identical_except_two_explicit_interface_bindings": True,
            "interface_corrections": [
                "Known missing DONE marker requires stronger complete structured FULL proof",
                "Generic row auditor expects current causal role; frozen source role is preserved",
            ],
            "original_files_and_failed_state_modified": False,
            "GPU_calls": 0,
            "queue_writes": 0,
            "original_archive_sha256": receipt["archive_sha256"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze-run", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--original-failure-log", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = audit_recovery(
        args.analyze_run,
        checkpoint=args.checkpoint,
        plan=read_json(args.queue),
        state=read_json(args.state),
        original_failure_log=args.original_failure_log,
    )
    if args.write:
        run = planner.repository_run(args.analyze_run, ROOT)
        destination = run / OUTPUT
        if destination.exists() and not typed_equal(read_json(destination), result):
            raise ValueError("Recovery_receipt_is_immutable_after_first_write")
        if not destination.exists():
            atomic_json(destination, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
