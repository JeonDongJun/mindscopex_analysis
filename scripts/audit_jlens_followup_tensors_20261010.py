"""Fresh CPU checks of collected follow-up vectors, after a complete FULL audit.

Inspect real saved BF16 prefill tensors. Expected identity/donor posts can be
checked against saved tensors, paired-direction posts against a saved bank, and
random posts against the recorded seed/amplitude. Observer post vectors and
head input vectors are NOT saved by this worker: receipt-hash agreement is not
misrepresented as an independent reload of those missing tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import report_jlens_followup_20261010 as reports  # noqa: E402

MAX_TENSOR_FILE_BYTES = 1024 * 1024 * 1024
NORM_REL_TOL, NORM_ABS_TOL = 2e-5, 1e-6


def require(ok, code):
    if not ok:
        raise ValueError(code)


def independent_digest(value):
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
    result = hashlib.sha256(header)
    result.update(value.detach().view(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def check_vector(value, width):
    require(
        type(value) is torch.Tensor
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.is_contiguous()
        and value.dtype == torch.bfloat16
        and tuple(value.shape) == (width,)
        and bool(torch.isfinite(value).all()),
        "Finite_contiguous_native_BF16_model_width_vector_required",
    )
    return independent_digest(value)


def read_hashed_tensor(artifact, member, hashes):
    target = artifact / member
    require(
        member in hashes
        and target.is_file()
        and not target.is_symlink()
        and 0 < target.stat().st_size <= MAX_TENSOR_FILE_BYTES
        and reports.previous.sha_file(target) == hashes[member],
        "Bounded_FULL_hashed_regular_tensor_file_required",
    )
    return torch.load(target, map_location="cpu", weights_only=True)


def inspect_saved_states(states, positions, cases, behavior, layers, width, n_layers):
    ids = {c["case_id"] for c in cases}
    require(
        type(states) is dict and set(states) == ids, "Exact_saved_logical_cohort_case_set_required"
    )
    require(
        type(positions) is dict and set(positions) == ids,
        "Exact_recorded_position_case_set_required",
    )
    require(
        type(layers) is list
        and layers
        and len(layers) == len(set(layers))
        and all(type(i) is int and 0 <= i < n_layers for i in layers),
        "Exact_declared_model_valid_capture_layers_required",
    )
    baseline = {r["case_id"]: r for r in behavior}
    require(
        set(baseline) == ids and len(baseline) == len(behavior),
        "Exact_logical_OFF_case_inventory_required",
    )
    digest_index, vector_count, region_counts = {}, 0, {}
    aggregate = hashlib.sha256()
    for cid in sorted(ids):
        require(
            type(states[cid]) is dict and set(states[cid]) == set(layers),
            "Every_case_needs_declared_layer_set",
        )
        pos = positions[cid]
        require(
            type(pos) is dict and "last_prefill" in pos, "Actual_last_prefill_position_required"
        )
        length = len(baseline[cid]["prompt_token_ids"])
        require(
            all(
                name in {"last_prefill", "decisive_premise", "salient_cue", "question_target"}
                and type(value) is int
                and 0 <= value < length
                for name, value in pos.items()
            )
            and pos["last_prefill"] == length - 1,
            "Recorded_native_semantic_positions_must_be_in_actual_prompt",
        )
        for layer in sorted(layers):
            site = states[cid][layer]
            require(
                type(site) is dict and set(site) == set(pos),
                "Exact_saved_recorded_semantic_region_set_required",
            )
            for region in sorted(site):
                digest = check_vector(site[region], width)
                digest_index[(cid, layer, region)] = digest
                aggregate.update(
                    json.dumps([cid, layer, region, digest], separators=(",", ":")).encode()
                )
                vector_count += 1
                region_counts[region] = region_counts.get(region, 0) + 1
    return digest_index, {
        "logical_cases_checked": len(ids),
        "model_hidden_width": width,
        "captured_layers_checked": layers,
        "finite_BF16_vectors_checked": vector_count,
        "region_vector_counts": region_counts,
        "independent_vector_digest_index_sha256": aggregate.hexdigest(),
        "semantic_offset_alignment_independently_retokenized": False,
        "position_check_scope": "recorded_GPU_positions_and_actual_prompt_bounds_only",
    }


def inspect_edit_receipts(states, digests, identities, interventions, banks, width):
    bank_lookup = {}
    require(type(banks) is list, "Plain_saved_candidate_bank_list_required")
    for candidate in banks:
        require(
            type(candidate) is dict and isinstance(candidate.get("candidate_id"), str),
            "Saved_candidate_identifier_required",
        )
        cid = candidate["candidate_id"]
        require(cid not in bank_lookup, "Unique_saved_candidate_ids_required")
        if candidate.get("kind") == "shared_paired_direction":
            direction = candidate.get("direction")
            require(
                type(direction) is torch.Tensor
                and direction.device.type == "cpu"
                and direction.dtype == torch.float32
                and tuple(direction.shape) == (width,)
                and bool(torch.isfinite(direction).all()),
                "Finite_saved_CPU_FP32_direction_of_model_width_required",
            )
        bank_lookup[cid] = candidate
    slots = set()
    pre_checked = expected_posts = unavailable = unmeasured_posts = 0
    kinds = {}
    maximum_norm_error = 0.0
    for identity, rows in ((True, identities), (False, interventions)):
        for row in rows:
            slot = row.get("slot_id")
            require(isinstance(slot, str) and slot not in slots, "Unique_actual_edit_slot_required")
            slots.add(slot)
            if row.get("status") == "unavailable":
                require(
                    not identity and row.get("generation_calls") == 0,
                    "Unavailable_slot_must_not_claim_native_generation",
                )
                unavailable += 1
                continue
            cid, layer, region = row["case_id"], row["layer"], row["region"]
            require(
                (cid, layer, region) in digests, "Edit_recipient_must_have_saved_native_prefill"
            )
            h = states[cid][layer][region]
            require(
                row.get("actual_pre_sha256") == digests[(cid, layer, region)],
                "Independent_saved_pre_tensor_SHA_must_match_actual_receipt",
            )
            require(
                row.get("requested_post_sha256") == row.get("observed_post_sha256"),
                "Requested_and_observed_post_receipt_SHA_must_agree",
            )
            require(
                row.get("actual_BF16_replacement_verified") is True
                and row.get("hooks_restored") is True,
                "Actual_observer_and_hook_cleanup_receipts_required",
            )
            pre_checked += 1
            post, kind = None, None
            if identity:
                post, kind = h, "saved_identity_expected_post"
            elif row.get("arm") in {"clean_to_trap_donor", "trap_to_clean_donor"}:
                donor = row.get("donor_case_id")
                require(
                    (donor, layer, region) in digests, "Actual_donor_must_have_saved_native_vector"
                )
                post, kind = states[donor][layer][region], "saved_donor_expected_post"
            elif row.get("arm") == "fixed_candidate":
                candidate = bank_lookup.get(row.get("candidate_id"))
                require(candidate is not None, "Fixed_candidate_must_have_saved_frozen_bank_entry")
                if candidate.get("kind") == "shared_paired_direction":
                    post = (
                        (h.float() + row["alpha"] * candidate["direction"])
                        .to(torch.bfloat16)
                        .contiguous()
                    )
                    kind = "reconstructed_saved_direction_expected_post"
                else:
                    unmeasured_posts += 1
                    continue
            elif row.get("arm") == "random_direction":
                match = row.get("norm_match", {})
                seed, amplitude = row.get("random_direction_seed"), match.get("amplitude")
                require(
                    type(seed) is int
                    and type(amplitude) in {int, float}
                    and math.isfinite(amplitude)
                    and amplitude >= 0,
                    "Actual_random_seed_and_finite_recorded_amplitude_required",
                )
                generator = torch.Generator(device="cpu").manual_seed(seed)
                unit = torch.randn(h.shape, generator=generator)
                unit /= unit.norm()
                post = (h.float() + amplitude * unit).to(torch.bfloat16).contiguous()
                kind = "reconstructed_seed_amplitude_expected_post"
            else:
                unmeasured_posts += 1
                continue
            post_sha = check_vector(post, width)
            require(
                row.get("requested_post_sha256") == post_sha
                and row.get("observed_post_sha256") == post_sha,
                "Independent_saved_or_reconstructed_expected_post_SHA_must_match_receipt",
            )
            norm = float((post.float() - h.float()).norm())
            observed_norm = row.get("actual_BF16_edit_l2")
            require(
                type(observed_norm) in {int, float}
                and math.isfinite(observed_norm)
                and math.isclose(norm, observed_norm, rel_tol=NORM_REL_TOL, abs_tol=NORM_ABS_TOL),
                "Independent_CPU_expected_delta_norm_must_match_native_receipt",
            )
            require(
                row.get("edit_noop") is torch.equal(post, h),
                "Expected_BF16_noop_must_match_receipt",
            )
            if identity:
                require(
                    norm == 0 and post_sha == digests[(cid, layer, region)],
                    "Actual_identity_must_be_exact_zero_edit",
                )
            if row.get("arm") == "random_direction":
                target = row["norm_match"].get("target_actual_BF16_edit_l2")
                require(
                    type(target) in {int, float}
                    and target > 0
                    and abs(norm - target) / target <= 0.02 + NORM_REL_TOL,
                    "Reconstructed_random_post_must_match_own_candidate_physical_norm",
                )
            maximum_norm_error = max(maximum_norm_error, abs(norm - observed_norm))
            expected_posts += 1
            kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "saved_pre_vectors_crosschecked_against_actual_receipts": pre_checked,
        "expected_post_vectors_crosschecked_against_observer_receipt_hashes": expected_posts,
        "expected_post_check_kinds": kinds,
        "unavailable_no_generation_slots": unavailable,
        "expected_post_reconstruction_unmeasured_slots": unmeasured_posts,
        "maximum_expected_CPU_vs_receipt_norm_absolute_error": maximum_norm_error,
        "observed_post_tensor_reaudit_performed": False,
        "observed_post_limitation": "no_raw_observer_post_saved_receipt_agreement_only",
        "independent_head_input_tensor_audit_performed": False,
        "head_input_limitation": "worker_does_not_save_raw_head_input_vectors",
        "SAE_post_reconstruction_limitation": "pinned_SAE_weights_not_in_collected_bank",
    }


def audit_run(run_dir):
    started = time.perf_counter()
    verified = reports.audit_run(run_dir, root=ROOT)
    require(
        verified.get("FULL_verified") is True
        and verified.get("native_proof_verified") is True
        and verified.get("verified") is True,
        "Fresh_complete_FULL_native_followup_required_before_tensor_load",
    )
    run = reports.previous.canonical_run(verified["run_dir"], root=ROOT)
    artifact, hashes = run / "artifacts", verified["artifact_sha256"]
    states = read_hashed_tensor(artifact, "captured_states.pt", hashes)
    require("region_token_positions.json" in hashes, "FULL_hashed_actual_position_record_required")
    read = reports.previous.read_json
    ledger = read(artifact / "followup.json")
    require(
        ledger.get("captured_states_sha256") == hashes["captured_states.pt"],
        "Ledger_state_file_SHA_must_match_FULL",
    )
    model = read(artifact / "model_manifest.json")
    digests, result = inspect_saved_states(
        states,
        read(artifact / "region_token_positions.json"),
        read(artifact / "case_metadata.json"),
        read(artifact / "behavior.json"),
        ledger["captured_layers"],
        model["hidden_size"],
        model["num_hidden_layers"],
    )
    banks = (
        read_hashed_tensor(artifact, "candidate_bank.pt", hashes)
        if "candidate_bank.pt" in hashes
        else []
    )
    identities = read(artifact / "identity_checks.json")["checks"]
    result.update(
        inspect_edit_receipts(
            states,
            digests,
            identities,
            read(artifact / "interventions.json"),
            banks,
            model["hidden_size"],
        )
    )
    result.update(
        status="supplemental_saved_tensor_audit_passed",
        fresh_tensor_audit_performed=True,
        fresh_saved_tensor_audit_passed=True,
        FULL_verified=True,
        native_proof_verified=True,
        run_dir=verified["run_dir"],
        run_name=verified["run_name"],
        model_id=verified["model_id"],
        phase=verified["phase"],
        round=verified["round"],
        dataset_sha256=verified["dataset_sha256"],
        archive_sha256=verified["archive_sha256"],
        captured_states_sha256=hashes["captured_states.pt"],
        source_job_sha256=verified["source_job_sha256"],
        auditor_source_sha256=reports.previous.sha_file(__file__),
        audited_at_utc=datetime.now(UTC).isoformat(),
        elapsed_seconds=time.perf_counter() - started,
        GPU_calls_performed=False,
        model_rerun_performed=False,
        frozen_science_or_receipts_modified=False,
        broad_generalization_proven=False,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-run", required=True)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit_run(args.audit_run)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        message = str(exc)
        result = {
            "status": "pending_or_failed",
            "fresh_saved_tensor_audit_passed": False,
            "error_class": type(exc).__name__,
            "error_code": message if re_safe_code(message) else "validation_details_not_public",
            "GPU_calls_performed": False,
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
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("fresh_saved_tensor_audit_passed") else 1


def re_safe_code(message):
    return 0 < len(message) <= 180 and message.replace("_", "").isalnum()


if __name__ == "__main__":
    raise SystemExit(main())
