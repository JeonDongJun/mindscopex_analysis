"""Recompute frozen Opus-cohort audits with one proven metadata projection.

The original generator stored its scoring family (the primary type) over the
dataset family (the template ID). No raw artifact, original audit, job, or state
is repaired. A private audit-module instance checks every original condition;
only its temporary per-row case argument projects family to primary_type.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = "experiments/assets/opus_type_expansion_20261007_v2.json"
DATASET_SHA256 = "a86dbbe675aeaed408f93de748f57de0399cb5185c895c40279a8c6b42022d67"
BUILDER_PATH = "scripts/append_targeted_multimodel_behavior_v2_20261007.py"
BUILDER_SHA256 = "3b64a10edbb2027331b4225acbe4333664c38c3c94a6650f080a5c736d437734"
JOB_PATH = "experiments/jobs/targeted_multimodel_behavior_v2.py"
JOB_SHA256 = "d241af1538a1ee69db075b2ad19d6fa8556a3093beaa068e2c1d57178ca3704c"
WRAPPER_PATH = "scripts/recover_opus_behavior_family_audit_20261007.py"
STATE_PATH = "results/analysis/opus_type_behavior_20261007/state.json"
OUTPUT_PATH = "results/analysis/opus_type_behavior_20261007/recovery/audits"
MODEL_IDS = {
    "2b": "Qwen/Qwen3.5-2B",
    "9b": "Qwen/Qwen3.5-9B",
    "27b": "Qwen/Qwen3.5-27B",
    "35ba3b": "Qwen/Qwen3.5-35B-A3B",
}
APPROVED_JOBS = {
    f"targeted_20261007_opus_type_v1_{key}_c{chunk:02d}": (model, chunk)
    for key, model in MODEL_IDS.items()
    for chunk in (1, 2)
}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def typed_equal(first, second):
    """JSON equality without bool/int coercion or missing/null equivalence."""
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            typed_equal(first[key], second[key]) for key in first
        )
    if isinstance(first, list):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def project_case_family(row, case):
    """Return a detached temporary case, accepting exactly the known override."""
    if not isinstance(row, dict) or not isinstance(case, dict):
        raise ValueError("Mapping_row_and_case_required")
    family, template, primary = (case.get(key) for key in ("family", "template_id", "primary_type"))
    if (
        not isinstance(family, str)
        or not family
        or family != template
        or primary not in ("relation", "premise", "role", "familiar")
        or family == primary
        or row.get("family") != primary
    ):
        raise ValueError("Exact_template_to_primary_family_override_required")
    for key, value in case.items():
        if key != "family" and (key not in row or not typed_equal(row[key], value)):
            raise ValueError("Nonfamily_frozen_case_metadata_mismatch_" + key)
    projected = copy.deepcopy(case)
    projected["family"] = primary
    return projected


def make_projection_audit_row(original_audit_row, witnesses):
    """Hook only a private module; do not alter canonical imports or raw rows."""

    def projected_audit_row(row, case, config, captured, prompt_map):
        projected = project_case_family(row, case)
        result = original_audit_row(copy.deepcopy(row), projected, config, captured, prompt_map)
        witnesses.append(
            {
                "case_id": case["case_id"],
                "enable_thinking": row["enable_thinking"],
                "original_dataset_family": case["family"],
                "actual_scoring_family": row["family"],
                "projected_field": "family",
                "other_original_fields_exact": True,
            }
        )
        return result

    return projected_audit_row


def validate_projection_witnesses(receipt, rows, cases):
    """Recheck the precise saved projection against unchanged original records."""
    lookup = {case["case_id"]: case for case in cases}
    expected = []
    if len(lookup) != len(cases) or len(rows) != 2 * len(cases):
        raise ValueError("Saved_projection_original_inventory_mismatch")
    for row in rows:
        case = lookup[row["case_id"]]
        project_case_family(row, case)
        expected.append(
            {
                "case_id": case["case_id"],
                "enable_thinking": row["enable_thinking"],
                "original_dataset_family": case["family"],
                "actual_scoring_family": row["family"],
                "projected_field": "family",
                "other_original_fields_exact": True,
            }
        )
    projection = receipt.get("projection", {})
    if (
        projection.get("scope") != "temporary_audit_case_argument_only"
        or projection.get("only_projected_field") != "family"
        or projection.get("other_original_metadata_exact") is not True
        or projection.get("row_count") != len(rows)
        or not typed_equal(projection.get("witnesses"), expected)
    ):
        raise ValueError("Saved_projection_witnesses_mismatch")


def source_hashes(root=ROOT):
    root = Path(root)
    expected = {
        DATASET_PATH: DATASET_SHA256,
        BUILDER_PATH: BUILDER_SHA256,
        JOB_PATH: JOB_SHA256,
    }
    for path, value in expected.items():
        if sha256((root / path).read_bytes()) != value:
            raise ValueError("Pinned_recovery_source_changed_" + path)
    return {
        "dataset_sha256": DATASET_SHA256,
        "original_builder_sha256": BUILDER_SHA256,
        "original_job_sha256": JOB_SHA256,
        "wrapper_source_sha256": sha256((root / WRAPPER_PATH).read_bytes()),
    }


def frozen_state(root=ROOT):
    raw = (Path(root) / STATE_PATH).read_bytes()
    state = json.loads(raw)
    if (
        set(state.get("jobs", {})) != set(APPROVED_JOBS)
        or state.get("supervisor_status") != "queue_exhausted"
        or state.get("active_sessions")
        or state.get("cpu_analysis_active_job_ids")
        or state.get("cpu_analysis_waiting_job_ids")
    ):
        raise ValueError("Exact_finished_eight_job_original_state_required")
    for job in state["jobs"].values():
        if job.get("status") != "failed" or job.get("error") != "analysis returned 1":
            raise ValueError("Original_analysis_failed_history_required")
    return state, sha256(raw)


def resolve_run(job, root=ROOT):
    """Translate the recorded WSL repo path without accepting outside targets."""
    root = Path(root).resolve()
    recorded = job.get("run_dir", "")
    prefix = "/mnt/d/dev/colab/"
    if not isinstance(recorded, str) or not recorded.startswith(prefix):
        raise ValueError("Recorded_repo_run_path_required")
    relative = Path(recorded[len(prefix) :])
    run = (root / relative).resolve()
    if not run.is_relative_to(root / "results/runs") or run.parent != root / "results/runs":
        raise ValueError("Scoped_original_run_directory_required")
    return run


def validate_run_contract(job_id, job, run):
    if job_id not in APPROVED_JOBS:
        raise ValueError("Approved_Opus_job_required")
    model_id, chunk = APPROVED_JOBS[job_id]
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    expected_cases = 32 if chunk == 1 else 13
    if (
        config["run"]["name"] != job_id
        or job.get("config") != f"experiments/configs/{job_id}.toml"
        or config["model"]["id"] != model_id
        or type(config["probe"].get("chunk")) is not int
        or config["probe"]["chunk"] != chunk
        or config["probe"].get("cohort_path") != DATASET_PATH
        or config["probe"].get("global_case_count") != 45
        or config["probe"].get("chunk_case_count") != expected_cases
        or config["provenance"].get("cohort_sha256") != DATASET_SHA256
        or config["provenance"].get("job_source_sha256") != JOB_SHA256
        or config["provenance"].get("builder_source_sha256") != BUILDER_SHA256
    ):
        raise ValueError("Exact_Opus_model_chunk_and_source_contract_required")
    return model_id, 2 * expected_cases


def import_private_builder(root=ROOT):
    """Load the pinned file under a private name, preserving canonical modules."""
    root = Path(root)
    path = root / BUILDER_PATH
    if sha256(path.read_bytes()) != BUILDER_SHA256:
        raise ValueError("Pinned_original_builder_changed")
    name = "_opus_20261007_family_recovery_private_builder"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Private_original_builder_import_failed")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def audit_one(job_id, job, state_sha256, *, root=ROOT):
    root = Path(root)
    sources = source_hashes(root)
    run = resolve_run(job, root)
    model_id, expected_rows = validate_run_contract(job_id, job, run)
    private = import_private_builder(root)
    witnesses = []
    private.audit_row = make_projection_audit_row(private.audit_row, witnesses)
    native_result = private.audit_run(run, root=root)
    summary = native_result["summary"]
    if (
        native_result.get("status") != "verified_complete_multimodel_behavior"
        or native_result.get("run_name") != job_id
        or native_result.get("model_id") != model_id
        or native_result.get("dataset_sha256") != DATASET_SHA256
        or summary.get("n_baselines") != expected_rows
        or summary.get("all_conditions_complete") is not True
        or len(witnesses) != expected_rows
        or len({(w["case_id"], w["enable_thinking"]) for w in witnesses}) != expected_rows
    ):
        raise ValueError("Whole_native_audit_and_projection_witnesses_required")
    return {
        "recovery_status": "verified_complete_family_projection_audit",
        "job_id": job_id,
        "original_run_path": run.relative_to(root.resolve()).as_posix(),
        "original_job_status": job["status"],
        "original_job_error": job["error"],
        "source_hashes": {**sources, "original_state_sha256": state_sha256},
        "projection": {
            "scope": "temporary_audit_case_argument_only",
            "only_projected_field": "family",
            "original_value": "dataset_template_id",
            "projected_value": "primary_type_matching_actual_scoring_family",
            "other_original_metadata_exact": True,
            "row_count": len(witnesses),
            "witnesses": witnesses,
        },
        "no_model_calls": True,
        "native_cpu_audit_recomputed": True,
        "original_artifacts_modified": False,
        "original_state_modified": False,
        "native_audit_result": native_result,
    }


def save_receipt(receipt, *, root=ROOT):
    root = Path(root)
    run_name = Path(receipt["original_run_path"]).name
    target = root / OUTPUT_PATH / (run_name + ".json")
    raw = (
        json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf8")
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError("Existing_recovery_sidecar_is_frozen")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(raw)
    return target


def load_recovery_receipt(job_id, *, root=ROOT):
    """Validate saved proof before a report uses the recovered native result."""
    root = Path(root)
    state, state_sha = frozen_state(root)
    if job_id not in APPROVED_JOBS:
        raise ValueError("Approved_Opus_job_required")
    run = resolve_run(state["jobs"][job_id], root)
    receipt = json.loads((root / OUTPUT_PATH / (run.name + ".json")).read_bytes())
    if (
        receipt.get("recovery_status") != "verified_complete_family_projection_audit"
        or receipt.get("job_id") != job_id
        or receipt.get("source_hashes")
        != {**source_hashes(root), "original_state_sha256": state_sha}
        or receipt.get("original_job_status") != "failed"
        or receipt.get("original_job_error") != "analysis returned 1"
        or receipt.get("original_run_path") != run.relative_to(root.resolve()).as_posix()
        or receipt.get("no_model_calls") is not True
        or receipt.get("native_cpu_audit_recomputed") is not True
        or receipt.get("original_artifacts_modified") is not False
        or receipt.get("original_state_modified") is not False
    ):
        raise ValueError("Frozen_recovery_sidecar_provenance_mismatch")
    model_id, expected_rows = validate_run_contract(job_id, state["jobs"][job_id], run)
    result = receipt["native_audit_result"]
    if (
        result.get("status") != "verified_complete_multimodel_behavior"
        or result.get("model_id") != model_id
        or result.get("dataset_sha256") != DATASET_SHA256
        or result.get("summary", {}).get("n_baselines") != expected_rows
        or receipt.get("projection", {}).get("only_projected_field") != "family"
        or receipt["projection"].get("row_count") != expected_rows
    ):
        raise ValueError("Frozen_recovery_sidecar_inventory_mismatch")
    original_receipt = json.loads((run / "collection_receipt.json").read_bytes())
    if sha256((run / "artifacts.zip").read_bytes()) != result.get(
        "archive_sha256"
    ) or original_receipt.get("archive_sha256") != result.get("archive_sha256"):
        raise ValueError("Recovered_source_archive_changed")
    file_hashes = result.get("file_sha256", {})
    if not isinstance(file_hashes, dict) or not {
        "baselines.json",
        "case_metadata.json",
        "summary.json",
    }.issubset(file_hashes):
        raise ValueError("Recovered_source_file_proofs_required")
    for filename, expected_hash in file_hashes.items():
        if Path(filename).name != filename or "\\" in filename:
            raise ValueError("Scoped_recovered_file_proof_required")
        if sha256((run / "artifacts" / filename).read_bytes()) != expected_hash:
            raise ValueError("Recovered_source_file_changed_" + filename)
    validate_projection_witnesses(
        receipt,
        json.loads((run / "artifacts/baselines.json").read_bytes()),
        json.loads((run / "artifacts/case_metadata.json").read_bytes()),
    )
    return receipt


def audit_all(*, save=False, root=ROOT):
    root = Path(root)
    state, state_sha = frozen_state(root)
    source_hashes(root)
    receipts = []
    for job_id in APPROVED_JOBS:
        receipt = audit_one(job_id, state["jobs"][job_id], state_sha, root=root)
        if sha256((root / STATE_PATH).read_bytes()) != state_sha:
            raise ValueError("Original_state_changed_during_recovery")
        if save:
            save_receipt(receipt, root=root)
        receipts.append(receipt)
        print(
            json.dumps(
                {
                    "job_id": job_id,
                    "recovery_status": receipt["recovery_status"],
                    "actual_generations": receipt["projection"]["row_count"],
                    "original_job_status": "failed",
                    "saved": save,
                }
            ),
            flush=True,
        )
    if sum(r["projection"]["row_count"] for r in receipts) != 360:
        raise ValueError("Whole_four_model_360_generation_recovery_required")
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-all", action="store_true", required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    audit_all(save=args.save)


if __name__ == "__main__":
    main()
