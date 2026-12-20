"""Supplemental read-only CPU tensor checks, after a fresh FULL/native FINAL audit.

This independently hashes safely loaded BF16 vectors and compares saved receiving
states with the actual-edit ledger. It does not rerun a model, prove a semantic
mechanism, or change a FULL receipt. Only an explicit --save writes a new report.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import pickle
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_jlens_generalization_20261010 import (  # noqa: E402
    audit_job,
    canonical_run,
    read_json,
    sha_file,
)

MAX_STATE_BYTES = 64 * 1024 * 1024
NORM_REL_TOL = 2e-5
NORM_ABS_TOL = 1e-6


def require(test, code):
    if not test:
        raise ValueError(code)


def independent_tensor_digest(value):
    """Reimplement the source's shape/dtype-plus-raw-byte SHA on CPU only."""
    require(
        type(value) is torch.Tensor
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.is_contiguous(),
        "Regular_contiguous_CPU_tensor_required",
    )
    header = json.dumps(
        {"shape": list(value.shape), "dtype": str(value.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    digest = hashlib.sha256(header)
    digest.update(value.detach().view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def check_vector(value, width):
    require(
        type(value) is torch.Tensor
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.is_contiguous()
        and value.dtype == torch.bfloat16
        and tuple(value.shape) == (width,)
        and bool(torch.isfinite(value).all()),
        "Finite_native_BF16_model_width_vector_required",
    )
    return independent_tensor_digest(value)


def check_tensor_ledger(states, rows, case_ids, width, identity_checks, candidate, policy):
    """Pure CPU checks; inputs must already be fresh FULL/native verified."""
    identity_only = policy.get("chosen") is None
    require(
        type(states) is dict and set(states) == set(case_ids), "Exact_saved_34_case_set_required"
    )
    require(len(case_ids) == 34 and len(set(case_ids)) == 34, "Exactly34_unique_cases_required")
    require(
        (candidate is None) == identity_only,
        "Frozen_candidate_payload_must_match_identity_policy",
    )
    if not identity_only:
        require(
            type(candidate) is dict
            and candidate.get("candidate_id") == policy["chosen"].get("candidate_id")
            and candidate.get("layer") == policy["chosen"].get("layer"),
            "Frozen_candidate_identity_must_match_policy",
        )
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    require(len(lookup) == len(rows), "Unique_case_arm_ledger_required")
    checks = {r["case_id"]: r for r in identity_checks["checks"]}
    require(
        len(checks) == 34 and set(checks) == set(case_ids), "Exact_34_identity_receipts_required"
    )
    checked_vectors = checked_edits = unavailable_random = 0
    maximum_norm_error = 0.0
    digests = []
    for case_id in sorted(case_ids):
        saved = states[case_id]
        require(type(saved) is dict and "prefill" in saved, "Saved_prefill_dictionary_required")
        h = saved["prefill"]
        pre_digest = check_vector(h, width)
        checked_vectors += 1
        expected_saved = {"prefill"}
        require((case_id, "baseline") in lookup, "Each_case_needs_native_baseline")
        for (cid, arm), row in lookup.items():
            if cid != case_id or arm == "baseline":
                continue
            if row.get("status") == "unavailable":
                require(
                    arm.startswith("random_direction_seed"),
                    "Only_random_control_may_be_unavailable",
                )
                require(arm not in saved, "Unavailable_control_must_not_have_saved_post")
                unavailable_random += 1
                continue
            if arm == "identity":
                post, post_digest = h, pre_digest
            else:
                require(arm in saved, "Every_available_edit_needs_saved_post")
                post = saved[arm]
                post_digest = check_vector(post, width)
                checked_vectors += 1
                expected_saved.add(arm)
            require(
                row.get("actual_pre_sha256") == pre_digest
                and row.get("requested_post_sha256") == post_digest
                and row.get("observed_post_sha256") == post_digest,
                "Independent_saved_tensor_SHA_must_match_actual_edit_ledger",
            )
            actual_norm = float((post.float() - h.float()).norm())
            ledger_norm = row.get("actual_BF16_edit_l2")
            require(
                type(ledger_norm) in {float, int}
                and math.isfinite(ledger_norm)
                and math.isclose(
                    actual_norm, ledger_norm, rel_tol=NORM_REL_TOL, abs_tol=NORM_ABS_TOL
                ),
                "Independent_CPU_delta_norm_must_match_observed_native_edit",
            )
            noop = torch.equal(post, h)
            require(row.get("edit_noop") is noop, "Saved_tensor_noop_must_match_ledger")
            require(
                row.get("actual_BF16_replacement_verified") is True
                and row.get("hooks_restored") is True,
                "Verified_actual_post_observer_and_hook_cleanup_required",
            )
            if arm == "identity":
                require(actual_norm == 0 and noop, "Physical_identity_must_be_zero_edit")
                check = checks[case_id]
                require(
                    check.get("actual_pre_sha256") == pre_digest
                    and check.get("observed_post_sha256") == post_digest
                    and check.get("passed") is True,
                    "Independent_identity_receipt_digest_must_match",
                )
            elif arm.startswith("random_direction_seed"):
                target = float((saved["frozen_policy"].float() - h.float()).norm())
                require(
                    target > 0 and abs(actual_norm - target) / target <= 0.02 + NORM_REL_TOL,
                    "Independent_random_control_physical_norm_match_required",
                )
            maximum_norm_error = max(maximum_norm_error, abs(actual_norm - ledger_norm))
            checked_edits += 1
            digests.append({"case_id": case_id, "arm": arm, "pre": pre_digest, "post": post_digest})
        require(set(saved) == expected_saved, "Saved_state_arms_must_match_available_edit_ledger")
        require((case_id, "identity") in lookup, "Every_case_requires_actual_identity_row")
        if identity_only:
            require(
                {arm for cid, arm in lookup if cid == case_id} == {"baseline", "identity"},
                "Identity_policy_must_not_claim_steering_arms",
            )
    return {
        "fresh_tensor_audit_performed": True,
        "fresh_tensor_audit_passed": True,
        "identity_only": identity_only,
        "candidate_payload_is_None": candidate is None,
        "cases_checked": len(case_ids),
        "model_hidden_width": width,
        "finite_BF16_vectors_checked": checked_vectors,
        "physical_edit_rows_checked": checked_edits,
        "unavailable_random_controls": unavailable_random,
        "maximum_CPU_vs_ledger_norm_absolute_error": maximum_norm_error,
        "norm_relative_tolerance": NORM_REL_TOL,
        "norm_absolute_tolerance": NORM_ABS_TOL,
        "independent_digest_records_sha256": hashlib.sha256(
            json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "steering_finding": False if identity_only else "not_determined_by_tensor_audit",
        "semantic_feature_mechanism_proven": False,
        "model_rerun_performed": False,
        "GPU_calls_performed": False,
        "receipts_or_frozen_science_modified": False,
    }


def audit_run(job_id, job, state):
    started = time.perf_counter()
    verified = audit_job(job_id, job, state, root=ROOT)
    require(
        verified.get("FULL_verified") is True
        and verified.get("native_proof_verified") is True
        and verified.get("scope") == "FINAL_TEST",
        "Fresh_complete_FULL_native_FINAL_verification_required_before_tensor_load",
    )
    run = canonical_run(verified["run_dir"], root=ROOT)
    artifact = run / "artifacts"
    tensor_path = artifact / "final_states.pt"
    expected = verified["artifact_sha256"].get("final_states.pt")
    require(
        isinstance(expected, str)
        and tensor_path.is_file()
        and not tensor_path.is_symlink()
        and 0 < tensor_path.stat().st_size <= MAX_STATE_BYTES
        and sha_file(tensor_path) == expected,
        "FULL_hashed_bounded_regular_final_states_file_required",
    )
    states = torch.load(tensor_path, map_location="cpu", weights_only=True)
    freeze = verified["verified_global_freeze"]
    own = freeze["models"][verified["model_id"]]
    with zipfile.ZipFile(run / "source.zip") as archive:
        member = own["candidate_path"]
        require(archive.namelist().count(member) == 1, "One_uploaded_frozen_candidate_required")
        require(
            archive.getinfo(member).file_size <= MAX_STATE_BYTES, "Bounded_candidate_file_required"
        )
        raw = archive.read(member)
        require(
            hashlib.sha256(raw).hexdigest() == own["candidate_sha256"],
            "Uploaded_frozen_candidate_SHA_must_match",
        )
        candidate = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    manifest = read_json(artifact / "model_manifest.json")
    cases = read_json(artifact / "case_metadata.json")
    result = check_tensor_ledger(
        states,
        read_json(artifact / "final.json"),
        [c["case_id"] for c in cases],
        manifest["hidden_size"],
        read_json(artifact / "identity_checks.json"),
        candidate,
        verified["policy"],
    )
    result.update(
        job_id=job_id,
        model_id=verified["model_id"],
        run_dir=verified["run_dir"],
        FULL_verified=True,
        native_proof_verified=True,
        archive_sha256=verified["archive_sha256"],
        final_states_sha256=expected,
        frozen_candidate_sha256=own["candidate_sha256"],
        elapsed_seconds=time.perf_counter() - started,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--audit-run")
    selection.add_argument("--state", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args(argv)
    if args.audit_run:
        state = {}
        jobs = {"explicit_single_run_tensor_audit": {"run_dir": args.audit_run}}
    else:
        state = read_json(args.state)
        jobs = {
            key: job
            for key, job in state.get("jobs", {}).items()
            if isinstance(job, dict) and "jgen_bridge_final_" in key
        }
    results = []
    for job_id, job in jobs.items():
        try:
            result = audit_run(job_id, job, state)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            EOFError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
        ) as exc:
            result = {
                "job_id": job_id,
                "fresh_tensor_audit_passed": False,
                "error_class": type(exc).__name__,
                "error_code": str(exc)
                if str(exc).replace("_", "").isalnum() and len(str(exc)) <= 180
                else "tensor_validation_failed_or_FULL_pending",
                "GPU_calls_performed": False,
            }
        results.append(result)
    passed = bool(results) and all(r.get("fresh_tensor_audit_passed") is True for r in results)
    output = {
        "schema_version": 1,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "status": "supplemental_CPU_tensor_audit_passed" if passed else "pending_or_failed",
        "models_checked": len(results),
        "all_requested_passed": passed,
        "results": results,
    }
    if args.save:
        target = args.save.resolve()
        require(
            target.is_relative_to(ROOT / "results/analysis")
            and not target.exists()
            and not any(p.is_symlink() for p in (target, *target.parents)),
            "Only_new_analysis_report_may_be_saved",
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
