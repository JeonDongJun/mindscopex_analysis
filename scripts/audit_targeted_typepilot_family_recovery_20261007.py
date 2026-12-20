"""Strict CPU recovery for the pinned V1 typepilot family-name collision only.

The dataset's semantic family stays in the authoritative case metadata. Frozen
V1 generated/scoring rows use primary_type as their family. This adapter verifies
the exact source case first, then excludes ONLY family from the metadata view
passed to the unchanged frozen row auditor. All later scoring/native gates stay.
No source/input/state/queue mutations, model generation, or global monkeypatch.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import re
import sys
import textwrap
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from scripts import append_targeted_multimodel_behavior_20261007 as original  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.prepare_targeted_reasoning_budget_proposals_20261007 import resolve_run  # noqa: E402

native, probe, startup = original.native, original.probe, original.startup
verified_files, REQUIRED = original.verified_files, original.REQUIRED
validate_provenance_assets = original.validate_provenance_assets
ASSET = "experiments/assets/targeted_type_expansion_20261007_v2.json"
ASSET_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
JOB_SHA = "6fcd70382dd7ce3729a1fe878357a2063f1a262f457b76bfdf0839706cd1618a"
HELPER_SHA = "833c5d4fbcb6bb04bf6985b596d3b24f0a5e371abdcf1ce69c7c6c9761e22af1"
OUTPUT = "analysis_family_collision_recovery.json"
RECOVERY_ID = "pinned_typepilot96v2_frozen_V1_semantic_family_metadata_boundary_v1"
NAME = re.compile(r"targeted_20261007_typepilot96v2_(?:2b|9b|27b|35ba3b)_c0[123]\Z")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def exact_cases(config, *, root=ROOT):
    root = Path(root).resolve()
    p = config["provenance"]
    if (
        config["run"]["job"] != probe.JOB
        or not NAME.fullmatch(config["run"]["name"])
        or config["probe"]["cohort_path"] != ASSET
        or p["cohort_path"] != ASSET
        or p["cohort_sha256"] != ASSET_SHA
        or p["job_source_path"] != original.JOB_PATH
        or p["job_source_sha256"] != JOB_SHA
        or p["builder_source_path"] != original.BUILDER_PATH
        or p["builder_source_sha256"] != HELPER_SHA
        or digest((root / original.JOB_PATH).read_bytes()) != JOB_SHA
        or digest((root / original.BUILDER_PATH).read_bytes()) != HELPER_SHA
    ):
        raise ValueError("Only_exact_typepilot96v2_frozen_V1_source_is_recoverable")
    raw = (root / ASSET).read_bytes()
    if digest(raw) != ASSET_SHA:
        raise ValueError("Exact_semantic_family_dataset_SHA_required")
    return {c["case_id"]: c for c in probe.config_contract(config, json.loads(raw))}


def audit_row(row, case, config, captured, prompt_map):
    """Exact source semantic metadata first; one explicit scorer-family boundary."""
    expected = exact_cases(config)
    cid = case.get("case_id")
    if cid not in expected or not native.typed_equal(case, expected[cid]):
        raise ValueError("Authoritative_exact_source_case_including_semantic_family_required")
    if (
        not isinstance(row, dict)
        or type(row.get("family")) is not str
        or not native.typed_equal(row["family"], case["primary_type"])
    ):
        raise ValueError("Actual_frozen_V1_scorer_family_must_equal_primary_type")
    metadata_view = {k: v for k, v in case.items() if k != "family"}
    original.audit_row(row, metadata_view, config, captured, prompt_map)


def _frozen_audit_body(run_dir, root=ROOT):
    root, run = Path(root), Path(run_dir)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verified_files(run, REQUIRED)
    remote_manifest = values["artifact_manifest.json"]
    if (
        remote_manifest.get("run_name") != config["run"]["name"]
        or remote_manifest.get("job") != probe.JOB
        or remote_manifest.get("remote_run_dir")
        != "/content/mindscopex_artifacts/" + config["run"]["name"]
    ):
        raise ValueError("Exact_remote_run_identity_required")
    asset, rows = values["cohort.json"], values["baselines.json"]
    cases = probe.config_contract(config, asset)
    provenance = config["provenance"]
    asset_raw = (root / config["probe"]["cohort_path"]).read_bytes()
    if probe.digest(asset_raw) != provenance["cohort_sha256"] or json.loads(asset_raw) != asset:
        raise ValueError("Exact_dataset_SHA_required")
    validate_provenance_assets(config, root)
    source = {
        config["probe"]["cohort_path"]: asset_raw,
        provenance["model_manifest_path"]: (root / provenance["model_manifest_path"]).read_bytes(),
        "experiments/configs/" + config["run"]["name"] + ".toml": (
            run / "config.toml"
        ).read_bytes(),
    }
    for label in ("job_source", "builder_source"):
        raw = (root / provenance[label + "_path"]).read_bytes()
        if probe.digest(raw) != provenance[label + "_sha256"]:
            raise ValueError("Frozen_scientific_source_changed")
        source[provenance[label + "_path"]] = raw
    if (
        probe.digest(source[provenance["model_manifest_path"]])
        != provenance["model_manifest_sha256"]
    ):
        raise ValueError("Frozen_model_metadata_SHA_changed")
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        if uploaded.testzip() is not None or len(set(uploaded.namelist())) != len(
            uploaded.namelist()
        ):
            raise ValueError("Uploaded_source_archive_invalid")
        if any(uploaded.read(path) != raw for path, raw in source.items()):
            raise ValueError("Actual_uploaded_source_config_asset_changed")
    startup.validate_startup_receipt(values["startup_validation.json"])
    if (
        not native.typed_equal(values["config_snapshot.json"], config)
        or not native.typed_equal(values["case_metadata.json"], cases)
        or values["responses.json"] != []
        or len(rows) != 2 * len(cases)
        or receipt.get("baseline_rows") != len(rows)
        or receipt.get("intervention_rows") != 0
    ):
        raise ValueError("Whole_once_per_input_mode_matrix_required")
    manifest = json.loads(source[provenance["model_manifest_path"]])["models"][
        config["model"]["id"]
    ]
    proof = values["model_proof.json"]
    if (
        values["model_manifest.json"] != manifest
        or proof.get("model_id") != manifest["id"]
        or proof.get("requested_revision") != manifest["revision"]
        or proof.get("config_sha256") != manifest["config_sha256"]
        or proof.get("verified_snapshot_shards") != manifest["shards"]
        or proof.get("head_dtype") != "torch.bfloat16"
        or proof.get("quantization_applied") is not False
        or proof.get("model_eval") is not True
        or proof.get("parameters_frozen") is not True
        or proof.get("SAE_loaded") is not False
    ):
        raise ValueError("Native_pinned_model_proof_required")
    runtime = {
        "model_id": config["model"]["id"],
        "model_revision": config["model"]["revision"],
        "dataset_sha256": config["provenance"]["cohort_sha256"],
        "source_generation_helper": "native strict_chat_inputs + one model.generate",
        "system_prompt": probe.SYSTEM,
        "runtime_suffix": probe.SUFFIX,
        "generation": config["generation"],
        "model_proof": proof,
        "generation_retries": 0,
        "feature_selection_performed": False,
    }
    if not native.typed_equal(values["runtime.json"], runtime):
        raise ValueError("Actual_runtime_configuration_mismatch")
    states = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    lookup = {case["case_id"]: case for case in cases}
    expected = {(cid, mode) for cid in lookup for mode in (False, True)}
    keys = [(row.get("case_id"), row.get("enable_thinking")) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Duplicate_or_missing_input_mode_rows")
    string_keys = {cid + ("::ON" if mode else "::OFF") for cid, mode in expected}
    if set(states) != string_keys or set(values["prompt_token_ids.json"]) != string_keys:
        raise ValueError("Whole_actual_prefill_and_prompt_inventory_required")
    for row in rows:
        key = row["case_id"] + ("::ON" if row["enable_thinking"] else "::OFF")
        audit_row(row, lookup[row["case_id"]], config, states[key], values["prompt_token_ids.json"])
        if states[key]["head_input"].shape != (manifest["hidden_size"],):
            raise ValueError("Model_specific_native_hidden_width_mismatch")
    summary = probe.behavior_summary(rows, cases, True)
    if not native.typed_equal(summary, values["summary.json"]):
        raise ValueError("Complete_summary_recount_mismatch")
    progress = values["progress.json"]
    if (
        progress.get("stage") != "complete"
        or progress.get("complete") is not True
        or progress.get("failed") is not False
        or progress.get("completed") != len(rows)
        or progress.get("total") != len(rows)
    ):
        raise ValueError("Actual_complete_progress_required")
    marker = f"DONE targeted multimodel behavior: {len(rows)} actual generations"
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Remote_DONE_required")
    return {
        "status": "verified_complete_multimodel_behavior",
        "run_name": config["run"]["name"],
        "model_id": config["model"]["id"],
        "model_revision": config["model"]["revision"],
        "dataset_sha256": provenance["cohort_sha256"],
        "summary": summary,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "feature_selection_allowed": False,
        "independent_final_test": False,
    }


def verify_AST_identity():
    def body(function):
        node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        return ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False)

    if body(original.audit_run) != body(_frozen_audit_body):
        raise ValueError("Original_FULL_auditor_body_AST_must_be_identical")
    return True


def audit_run(run_dir, root=ROOT):
    root, run = Path(root).resolve(), resolve_run(str(run_dir), root=root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    cases = exact_cases(config, root=root)
    verify_AST_identity()
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    if not native.typed_equal(values["case_metadata.json"], list(cases.values())):
        raise ValueError("Exact_original_semantic_family_case_metadata_required")
    diffs = []
    for row in values["baselines.json"]:
        case = cases.get(row.get("case_id"))
        if case is None:
            raise ValueError("Exact_source_case_ID_required")
        fields = [k for k, v in case.items() if not native.typed_equal(row.get(k), v)]
        if (
            fields != ["family"]
            or type(row.get("family")) is not str
            or row["family"] != case["primary_type"]
        ):
            raise ValueError("Only_known_family_collision_all_other_metadata_exact_required")
        diffs.append(
            {
                "case_id": case["case_id"],
                "enable_thinking": row["enable_thinking"],
                "source_semantic_family": case["family"],
                "primary_type": case["primary_type"],
                "row_scorer_family": row["family"],
                "metadata_difference_fields": fields,
            }
        )
    # Demonstrate the unchanged original rejects this actual row for exactly the
    # known boundary. This is not a guessed historical workflow status.
    row = values["baselines.json"][0]
    states = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    key = row["case_id"] + ("::ON" if row["enable_thinking"] else "::OFF")
    try:
        original.audit_row(
            row, cases[row["case_id"]], config, states[key], values["prompt_token_ids.json"]
        )
    except ValueError as exc:
        if str(exc) != "Frozen_case_metadata_mismatch":
            raise ValueError("Original_failure_must_be_exact_known_metadata_boundary") from exc
    else:
        raise ValueError("Known_original_metadata_collision_must_be_demonstrated")
    audit = _frozen_audit_body(run, root=root)
    # The frozen result reports its required JSON hashes. The stricter outer
    # FULL verifier also includes every tensor/log member; preserve the original
    # API shape and record the complete additional map in the recovery proof.
    if (
        any(hashes.get(k) != sha for k, sha in audit["file_sha256"].items())
        or audit["archive_sha256"] != receipt["archive_sha256"]
    ):
        raise ValueError("Corrected_scientific_body_must_bind_all_actual_FULL_members")
    return {
        **audit,
        "family_collision_recovery": {
            "id": RECOVERY_ID,
            "status": "scientific_audit_passed_original_workflow_not_modified",
            "original_row_auditor_failure_demonstrated": "Frozen_case_metadata_mismatch",
            "original_workflow_status": "not_inferred_by_scientific_auditor",
            "original_workflow_state_modified": False,
            "original_helper_and_runner_modified": False,
            "source_semantic_family_preserved_in_case_metadata": True,
            "row_scorer_family_strictly_primary_type": True,
            "metadata_view_excluded_fields": ["family"],
            "all_other_metadata_exact": True,
            "original_FULL_audit_body_AST_identical": True,
            "all_original_later_row_gates_called_unchanged": True,
            "rows_checked": len(diffs),
            "metadata_collision_rows": diffs,
            "FULL_all_member_sha256": hashes,
            "source_zip_sha256": digest((run / "source.zip").read_bytes()),
            "frozen_asset_sha256": ASSET_SHA,
            "frozen_job_sha256": JOB_SHA,
            "frozen_helper_sha256": HELPER_SHA,
            "recovery_auditor_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
            "recovery_auditor_sha256": digest(Path(__file__).read_bytes()),
            "GPU_calls": 0,
            "queue_writes": 0,
            "state_writes": 0,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit-run", type=Path)
    action.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    run = resolve_run(str(args.audit_run or args.analyze_run))
    audit = audit_run(run)
    if args.analyze_run:
        target, raw = run / OUTPUT, original.encoded(audit)
        if target.exists() and target.read_bytes() != raw:
            raise ValueError("Separate_recovery_receipt_is_immutable")
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(raw)
    print(
        json.dumps(
            {
                "run_name": audit["run_name"],
                "status": audit["status"],
                "recovery_id": RECOVERY_ID,
                "archive_sha256": audit["archive_sha256"],
                "rows_checked": audit["family_collision_recovery"]["rows_checked"],
                "sidecar_written_requested": args.analyze_run is not None,
                "GPU_calls": 0,
                "queue_writes": 0,
                "state_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
