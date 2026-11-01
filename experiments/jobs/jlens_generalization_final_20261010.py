"""Evaluate one globally frozen policy on 34 previously unopened family-test inputs.

All four policy/candidate byte identities must verify before this job reads the
separate FINAL_TEST asset. No donor, answer-directed editing, refitting, or tuning
is permitted. Random controls match this candidate's physical BF16 edit norm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import jlens_generalization_20261010 as development  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as behavior  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest, weight_snapshot  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402
from mindscopex_analysis.native_local_jacobian import hook_inventory  # noqa: E402

JOB = "jlens_generalization_final_20261010"
MODELS = tuple("Qwen/Qwen3.5-" + size for size in ("2B", "9B", "27B", "35B-A3B"))
RD_SEEDS = (19101, 19102, 19103, 19104, 19105)
SHA = re.compile(r"[0-9a-f]{64}")


def sha(path):
    return behavior.file_digest(path)


def own_path(relative, root=ROOT):
    """Inputs must resolve inside the uploaded source workspace, including symlinks."""
    path = Path(relative)
    if path.is_absolute():
        raise ValueError("Frozen_input_paths_must_be_source_workspace_relative")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Frozen_input_path_escapes_source_workspace")
    return resolved


def checked_bytes(relative, expected, *, root=ROOT):
    if not isinstance(expected, str) or SHA.fullmatch(expected) is None:
        raise ValueError("Explicit_SHA256_required_for_every_frozen_input")
    path = own_path(relative, root)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Frozen_input_byte_identity_mismatch:" + str(relative))
    return raw


def verify_global_freeze(probe, model_id, *, root=ROOT):
    """Do not read even one TEST byte until all four policy/candidate pairs verify."""
    raw = checked_bytes(probe["global_freeze_path"], probe["global_freeze_sha256"], root=root)
    freeze = json.loads(raw)
    timestamp = freeze.get("frozen_at_utc")
    if not isinstance(timestamp, str):
        raise ValueError("Global_freeze_UTC_timestamp_required")
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError("Global_freeze_timestamp_must_be_UTC")
    entries = freeze.get("models")
    if (
        freeze.get("passed") is not True
        or not isinstance(entries, dict)
        or set(entries) != set(MODELS)
    ):
        raise ValueError("Global_freeze_requires_exactly_four_completed_model_policies")
    if model_id not in entries:
        raise ValueError("Own_model_missing_from_global_freeze")
    policies, records = {}, []
    for key in MODELS:
        entry = entries[key]
        policy = json.loads(checked_bytes(entry["policy_path"], entry["policy_sha256"], root=root))
        checked_bytes(entry["candidate_path"], entry["candidate_sha256"], root=root)
        if (
            policy.get("model_id") != key
            or policy.get("FINAL_TEST_opened") is not False
            or policy.get("recipient_condition_routing") is not False
            or policy.get("gold_directed_recipient_rule") is not False
            or policy.get("token_rule") != "last_actual_native_prefill_only"
            or policy.get("frozen_candidate_sha256") != entry["candidate_sha256"]
            or policy.get("status")
            not in {"frozen_safe_development_policy", "frozen_identity_no_safe_candidate"}
        ):
            raise ValueError("All_four_policies_must_be_development_frozen_without_TEST_access")
        if (policy.get("chosen") is None) != (
            policy["status"] == "frozen_identity_no_safe_candidate"
        ):
            raise ValueError("Frozen_policy_status_and_chosen_candidate_disagree")
        policies[key] = policy
        records.append(
            {
                "model_id": key,
                **entry,
                "policy_sha256_verified": True,
                "candidate_sha256_verified": True,
                "FINAL_TEST_opened": False,
            }
        )
    candidate = torch.load(
        own_path(entries[model_id]["candidate_path"], root), map_location="cpu", weights_only=True
    )
    return (
        policies[model_id],
        candidate,
        {
            "passed": True,
            "global_freeze_path": probe["global_freeze_path"],
            "global_freeze_sha256": probe["global_freeze_sha256"],
            "freeze_manifest_sha256": probe["global_freeze_sha256"],
            "verified_before_FINAL_TEST": True,
            "frozen_at_utc": timestamp,
            "models": records,
            "files": [
                {
                    "model_id": record["model_id"],
                    "kind": kind,
                    "path": record[kind + "_path"],
                    "sha256": record[kind + "_sha256"],
                    "verified": True,
                }
                for record in records
                for kind in ("policy", "candidate")
            ],
            "all_four_policy_and_candidate_files_verified_before_TEST_asset_read": True,
        },
    )


def validate_candidate(policy, candidate, model_manifest):
    chosen = policy.get("chosen")
    if chosen is None:
        if candidate is not None:
            raise ValueError("Identity_policy_must_have_None_candidate_payload")
        return int(model_manifest["num_hidden_layers"]) - 1
    if (
        not isinstance(candidate, dict)
        or chosen.get("eligible") is not True
        or candidate.get("candidate_id") != chosen.get("candidate_id")
        or candidate.get("layer") != chosen.get("layer")
        or candidate.get("kind")
        not in {"shared_paired_direction", "shared_SAE_positive_suppression"}
        or type(chosen.get("alpha")) not in (int, float)
        or chosen["alpha"] not in development.ALPHAS
        or type(candidate.get("layer")) is not int
        or not 0 <= candidate["layer"] < model_manifest["num_hidden_layers"]
        or len(set(candidate.get("families", []))) < 2
        or candidate.get("semantic_feature_interpretation_proven") is not False
    ):
        raise ValueError("One_development_frozen_supported_candidate_required")
    if candidate["kind"] == "shared_paired_direction":
        vector = candidate.get("direction")
        if (
            not torch.is_tensor(vector)
            or vector.shape != (model_manifest["hidden_size"],)
            or vector.dtype != torch.float32
            or not bool(torch.isfinite(vector).all())
            or float(vector.norm()) <= 0
        ):
            raise ValueError("Frozen_direction_must_be_finite_nonzero_FP32_own_model_vector")
    else:
        ids = candidate.get("feature_ids")
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 8
            or len(set(ids)) != len(ids)
            or any(type(index) is not int or index < 0 for index in ids)
        ):
            raise ValueError("Frozen_SAE_ids_must_be_unique_nonnegative_bank_at_most_eight")
    return candidate["layer"]


def load_frozen_sae(model_id, candidate, width):
    """Load the already selected dictionary only; never call a DISC fitting API."""
    from huggingface_hub import hf_hub_download

    from mindscopex_analysis.qwen_scope import QwenScopeSAE

    entry = development.sae_checkpoint_entry(model_id, candidate["layer"])
    if (
        candidate["repo_id"] != entry["repo_id"]
        or candidate["revision"] != entry["revision"]
        or candidate["checkpoint_sha256"] != entry["lfs_sha256"]
    ):
        raise ValueError("Frozen_SAE_candidate_must_match_own_model_pinned_dictionary")
    path = hf_hub_download(candidate["repo_id"], entry["filename"], revision=candidate["revision"])
    if (
        Path(path).stat().st_size != entry["file_bytes"]
        or sha(path) != candidate["checkpoint_sha256"]
    ):
        raise ValueError("Frozen_SAE_whole_checkpoint_byte_identity_failed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    keys = ("W_enc", "W_dec", "b_enc", "b_dec")
    if not isinstance(state, dict) or not set(keys).issubset(state):
        raise ValueError("Frozen_SAE_required_tensors_missing")
    enc, dec, benc, bdec = (state[key] for key in keys)
    if (
        any(
            v.dtype != torch.float32 or not bool(torch.isfinite(v).all())
            for v in (enc, dec, benc, bdec)
        )
        or enc.ndim != 2
        or enc.shape[1] != width
        or dec.shape != (width, enc.shape[0])
        or benc.shape != (enc.shape[0],)
        or bdec.shape != (width,)
        or max(candidate["feature_ids"]) >= enc.shape[0]
    ):
        raise ValueError("Frozen_SAE_dtype_shape_finite_feature_namespace_mismatch")
    # Preserve the development SAE computation regime; no CPU/precision fallback.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return QwenScopeSAE(
        candidate["repo_id"],
        candidate["layer"],
        *(tensor.to(device) for tensor in (enc, dec, benc, bdec)),
        50,
    )


def match_random_physical_edit(h, target_norm, seed, *, tolerance=0.02, max_steps=80):
    """Return an own-seed edit matching the candidate's *rounded* BF16 norm."""
    if h.dtype != torch.bfloat16 or h.ndim != 1 or not bool(torch.isfinite(h).all()):
        raise ValueError("Random_control_requires_actual_finite_BF16_recipient")
    if not math.isfinite(target_norm) or target_norm <= 0:
        return None, {
            "available": False,
            "reason": "candidate_BF16_noop_no_nonzero_norm_to_match",
            "target_actual_BF16_edit_l2": target_norm,
            "random_direction_seed": seed,
        }
    base = h.cpu().float()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    unit = torch.randn(base.shape, generator=generator)
    unit /= unit.norm()

    def evaluate(amplitude):
        post = (base + amplitude * unit).to(torch.bfloat16).contiguous()
        norm = float((post.float() - base).norm())
        return post, norm

    low, high = 0.0, target_norm
    best, best_error = None, float("inf")
    trials = 0
    for _ in range(32):
        post, actual = evaluate(high)
        trials += 1
        error = abs(actual - target_norm) / target_norm
        if error < best_error:
            best, best_error = (post, actual, high), error
        if error <= tolerance or actual >= target_norm:
            break
        high *= 2
    for _ in range(max_steps):
        if best_error <= tolerance:
            break
        amplitude = (low + high) / 2
        post, actual = evaluate(amplitude)
        trials += 1
        error = abs(actual - target_norm) / target_norm
        if error < best_error:
            best, best_error = (post, actual, amplitude), error
        if actual < target_norm:
            low = amplitude
        else:
            high = amplitude
    info = {
        "available": best_error <= tolerance,
        "reason": None if best_error <= tolerance else "no_BF16_norm_match_within_two_percent",
        "random_direction_seed": seed,
        "target_actual_BF16_edit_l2": target_norm,
        "matched_actual_BF16_edit_l2": best[1],
        "relative_norm_error": best_error,
        "amplitude": best[2],
        "norm_match_search_trials": trials,
        "norm_match_tolerance": tolerance,
    }
    return (best[0] if info["available"] else None), info


def row_available(row):
    return row.get("status") != "unavailable" and row.get("generation_calls") == 1


def aggregate_final(rows, cases):
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    lookup = {c["case_id"]: c for c in cases}
    if len(baselines) != len(cases):
        return {"status": "baseline_incomplete", "baseline_rows": len(baselines), "effects": None}
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    groups = []
    for arm, arm_rows in sorted(by_arm.items()):
        if len({r["case_id"] for r in arm_rows}) != len(arm_rows):
            raise ValueError("One_ledger_slot_per_arm_and_case_required")
        partitions = {("all", "all"): arm_rows}
        for field in ("condition", "semantic_lineage"):
            for value in sorted({lookup[r["case_id"]][field] for r in arm_rows}):
                partitions[(field, value)] = [
                    r for r in arm_rows if lookup[r["case_id"]][field] == value
                ]
        for (field, value), selected in partitions.items():
            available = [r for r in selected if row_available(r)]
            errors = [r for r in available if not development.correct(baselines[r["case_id"]])]
            correct = [r for r in available if development.correct(baselines[r["case_id"]])]
            repair_ids = [r["case_id"] for r in errors if development.correct(r)]
            harm_ids = [r["case_id"] for r in correct if not development.correct(r)]
            labels = Counter(r.get("answer_label", "invalid") for r in available)
            groups.append(
                {
                    "arm": arm,
                    "group_field": field,
                    "group_value": value,
                    "planned": len(selected),
                    "available": len(available),
                    "unavailable": len(selected) - len(available),
                    "correct": sum(development.correct(r) for r in available)
                    if available
                    else None,
                    "baseline_correct_on_available": len(correct),
                    "repairs": len(repair_ids) if available else None,
                    "harms": len(harm_ids) if available else None,
                    "baseline_error_opportunities_available": len(errors),
                    "baseline_correct_opportunities_available": len(correct),
                    "baseline_error_opportunities_planned": sum(
                        not development.correct(baselines[r["case_id"]]) for r in selected
                    ),
                    "baseline_correct_opportunities_planned": sum(
                        development.correct(baselines[r["case_id"]]) for r in selected
                    ),
                    "repair_case_ids": repair_ids,
                    "harm_case_ids": harm_ids,
                    "invalid": sum(
                        r.get("valid_complete_answer") is not True and not r.get("hit_max_tokens")
                        for r in available
                    ),
                    "truncated": sum(r.get("hit_max_tokens") is True for r in available),
                    "designated_lure": labels["lure"],
                    "OTHER": labels["other"],
                    "edit_noop": sum(r.get("edit_noop") is True for r in available),
                    "source_error_strata": dict(
                        Counter(
                            baselines[r["case_id"]].get("answer_label", "invalid") for r in errors
                        )
                    ),
                }
            )
    families = sorted({c["semantic_lineage"] for c in cases if c["condition"] != "ordinary"})
    family_effects = []
    for family in families:
        selected = [
            r
            for r in by_arm.get("frozen_policy", [])
            if lookup[r["case_id"]]["semantic_lineage"] == family
        ]
        denominator = sum(c["semantic_lineage"] == family for c in cases)
        complete = len(selected) == denominator and all(row_available(r) for r in selected)
        before = sum(
            development.correct(baselines[c["case_id"]])
            for c in cases
            if c["semantic_lineage"] == family
        )
        after = sum(development.correct(r) for r in selected) if complete else None
        family_effects.append(
            {
                "semantic_lineage": family,
                "n": denominator,
                "baseline_correct": before,
                "policy_correct": after,
                "accuracy_delta": (after - before) / denominator if complete else None,
            }
        )
    effects = [r["accuracy_delta"] for r in family_effects]
    macro = statistics.mean(effects) if effects and all(v is not None for v in effects) else None
    return {
        "status": "complete_full_family_policy"
        if macro is not None
        else "identity_policy_or_incomplete_interventions",
        "groups": groups,
        "family_effects": family_effects,
        "family_macro_accuracy_delta": macro,
        "primary_scope": (
            "two_held_out_lineages_all_triplet_conditions_equal_family_weight_ordinary_separate"
        ),
        "independent_families": len(families),
        "broad_generalization_proven": False,
    }


def assert_receiving_state(row, h, post):
    if (
        row.get("actual_pre_sha256") != tensor_digest(h)
        or row.get("observed_post_sha256") != tensor_digest(post)
        or row.get("requested_post_sha256") != tensor_digest(post)
        or row.get("actual_BF16_replacement_verified") is not True
        or row.get("hooks_restored") is not True
    ):
        raise ValueError("Own_native_recipient_and_actual_post_edit_proof_failed")


def run(config_path, output_root):
    config = load_toml(config_path)
    probe, requested = config["probe"], config["model"]
    if config["run"]["job"] != JOB or probe.get("phase") != "FINAL_TEST":
        raise ValueError("Dedicated_frozen_FINAL_TEST_job_required")
    model_id = requested["id"]
    if (
        model_id not in MODELS
        or requested.get("dtype") != "bfloat16"
        or requested.get("device_map") != "auto"
        or requested.get("attn_implementation") != "sdpa"
    ):
        raise ValueError("Pinned_native_BF16_SDPA_model_required")
    # Source and all four freeze receipts are checked before the separate TEST asset.
    provenance = config.get("provenance", {})
    if provenance.get("job_source_sha256") != sha(Path(__file__)):
        raise ValueError("Final_job_source_SHA_required")
    if provenance.get("development_job_source_sha256") != sha(
        ROOT / "experiments/jobs/jlens_generalization_20261010.py"
    ):
        raise ValueError("Shared_native_edit_API_source_SHA_required")
    policy, candidate, freeze_receipt = verify_global_freeze(probe, model_id)
    manifest_path = probe.get("model_manifest_path", provenance.get("model_manifest_path"))
    manifest_sha = probe.get("model_manifest_sha256", provenance.get("model_manifest_sha256"))
    manifest_raw = checked_bytes(manifest_path, manifest_sha)
    manifest = json.loads(manifest_raw)["models"][model_id]
    if requested["revision"] != manifest["revision"]:
        raise ValueError("Frozen_model_revision_mismatch")
    layer = validate_candidate(policy, candidate, manifest)
    # No function above accesses probe.dataset_path. This is the seal-opening boundary.
    dataset_raw = checked_bytes(probe["dataset_path"], probe["dataset_sha256"])
    asset = json.loads(dataset_raw)
    cases = asset["cases"]
    if (
        len(cases) != 34
        or asset.get("n_cases") != 34
        or any(c.get("split") != "FINAL_TEST" for c in cases)
        or len({c["case_id"] for c in cases}) != 34
        or Counter(c["condition"] for c in cases)
        != {"trap": 10, "clean": 10, "counterfactual": 10, "ordinary": 4}
    ):
        raise ValueError("Exactly34_unmodified_FINAL_TEST_inputs_required")
    cases = [{**c, "prompt": c["question"] + behavior.SUFFIX} for c in cases]
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" for p in destination.iterdir()):
        raise ValueError("Fresh_final_output_directory_required")
    write = development.write
    for filename, value in (
        ("config_snapshot.json", config),
        ("case_metadata.json", cases),
        ("model_manifest.json", manifest),
        ("global_freeze_receipt.json", freeze_receipt),
        ("policy.json", policy),
        ("test_dataset.json", asset),
    ):
        write(destination / filename, value)
    rows, identities, states, timings = [], [], {}, {}
    started, stage = time.perf_counter(), "model_load"
    planned = 68 if candidate is None else 272
    model = None

    def publish(status="running", failure=None):
        write(destination / "final.json", rows)
        write(
            destination / "identity_checks.json",
            {"passed": len(identities) == 34, "checks": identities, "planned": 34},
        )
        write(destination / "timings.json", timings)
        summary = {
            "job": JOB,
            "phase": "FINAL_TEST",
            "status": status,
            "stage": stage,
            "model_id": model_id,
            "dataset_sha256": probe["dataset_sha256"],
            "n_cases": 34,
            "planned_condition_slots": planned,
            "ledger_slots": len(rows),
            "actual_generations": sum(r.get("generation_calls", 0) for r in rows),
            "unavailable_slots": sum(r.get("status") == "unavailable" for r in rows),
            "aliased_generations": 0,
            "FINAL_TEST_opened": True,
            "global_freeze_sha256": probe["global_freeze_sha256"],
            "global_freeze_barrier_passed": True,
            "frozen_policy_is_identity": candidate is None,
            "steering_evidence_available": candidate is not None,
            "identity_policy_interpretation": (
                "no_safe_development_candidate_not_positive_steering_result"
            )
            if candidate is None
            else None,
            "layer": layer,
            "token_rule": "last_actual_native_prefill_only",
            "recipient_condition_routing": False,
            "gold_directed_recipient_rule": False,
            "native_BF16_head_preserved": True,
            "failure": failure,
            "runtime_seconds": time.perf_counter() - started,
            "effects": aggregate_final(rows, cases),
            "random_control_rule": (
                "five_fixed_seeds_each_own_candidate_physical_BF16_"
                "norm_within_two_percent_or_unavailable"
            ),
            "JLens_semantic_mechanism_claim_allowed": False,
            "broad_generalization_proven": False,
        }
        write(destination / "summary.json", summary)
        write(destination / "progress.json", summary)

    try:
        publish()
        model, processor, proof = behavior.load_model(config, manifest)
        if proof["CPU_or_disk_offload"]:
            raise ValueError("GPU_capacity_insufficient_no_silent_offload")
        initial = weight_snapshot(model, model.get_output_embeddings())
        initial_hooks = hook_inventory(model)
        proof.update(
            initial_weight_snapshot=initial,
            whole_weight_continuity_checked=False,
            global_policy_freeze_verified_before_TEST=True,
        )
        write(destination / "native_proof.json", proof)
        timings["model_load_and_weight_verification_seconds"] = time.perf_counter() - started
        stage = "FINAL_TEST_native_OFF_baselines"
        for case in cases:
            inputs, _, _ = behavior.native.strict_chat_inputs(processor, case["prompt"], False)
            length = int(inputs["input_ids"].shape[1])
            with development.capture_regions(
                model, [layer], {"last_prefill": length - 1}, length
            ) as captured:
                row, _ = development.native_generate(model, processor, case, model_id)
            row.update(
                arm="baseline",
                status="available",
                generation_reused_noop=False,
                answer_first_token_diagnostic_available=row["first_head_logits"][
                    "correct_first_token_id"
                ]
                != row["first_head_logits"]["lure_first_token_id"],
            )
            rows.append(row)
            states[case["case_id"]] = {"prefill": captured[layer]["last_prefill"]}
            publish()
        baselines = {r["case_id"]: r for r in rows}
        timings["baseline_OFF_seconds"] = sum(r["elapsed_seconds"] for r in rows)
        sae = (
            load_frozen_sae(model_id, candidate, manifest["hidden_size"])
            if candidate and candidate["kind"] == "shared_SAE_positive_suppression"
            else None
        )
        stage = "FINAL_TEST_frozen_policy_and_matched_controls"
        for case in cases:
            case_id = case["case_id"]
            h = states[case_id]["prefill"]
            identity = development.generate_edit(model, processor, case, model_id, layer, h)
            assert_receiving_state(identity, h, h)
            development.verify_identity(identity, baselines[case_id])
            if identity["first_head_input_sha256"] != baselines[case_id]["first_head_input_sha256"]:
                raise ValueError("Physical_identity_head_input_must_replay_exactly")
            identity.update(arm="identity", layer=layer, status="available")
            rows.append(identity)
            identities.append(
                {
                    "case_id": case_id,
                    "layer": layer,
                    "passed": True,
                    "actual_pre_sha256": identity["actual_pre_sha256"],
                    "observed_post_sha256": identity["observed_post_sha256"],
                    "head_input_sha256": identity["first_head_input_sha256"],
                    "raw_output_and_head_logits_exact": True,
                }
            )
            if candidate is None:
                publish()
                continue
            # Only h, the already frozen candidate and its frozen dose enter the edit.
            alpha = policy["chosen"]["alpha"]
            post = development.post_for(h, candidate, alpha, sae)
            states[case_id]["frozen_policy"] = post
            intervention = development.generate_edit(model, processor, case, model_id, layer, post)
            assert_receiving_state(intervention, h, post)
            intervention.update(
                arm="frozen_policy",
                layer=layer,
                candidate_id=candidate["candidate_id"],
                alpha=alpha,
                status="available",
            )
            rows.append(intervention)
            target_norm = float((post.float() - h.float()).norm())
            for seed in RD_SEEDS:
                arm = f"random_direction_seed{seed}"
                rdpost, match = match_random_physical_edit(h, target_norm, seed)
                if rdpost is None:
                    rows.append(
                        {
                            **case,
                            "arm": arm,
                            "layer": layer,
                            "status": "unavailable",
                            "reason": match["reason"],
                            "generation_calls": 0,
                            "valid_complete_answer": False,
                            "answer_label": "unavailable",
                            "candidate_id": candidate["candidate_id"],
                            "alpha": alpha,
                            "norm_match": match,
                            "generation_reused_noop": False,
                        }
                    )
                    continue
                states[case_id][arm] = rdpost
                random_row = development.generate_edit(
                    model, processor, case, model_id, layer, rdpost
                )
                assert_receiving_state(random_row, h, rdpost)
                actual_error = abs(random_row["actual_BF16_edit_l2"] - target_norm) / target_norm
                if actual_error > 0.02:
                    raise ValueError("Observed_RD_delta_norm_exceeds_frozen_two_percent_tolerance")
                random_row.update(
                    arm=arm,
                    layer=layer,
                    status="available",
                    random_direction_seed=seed,
                    candidate_id=candidate["candidate_id"],
                    alpha=alpha,
                    norm_match=match,
                )
                rows.append(random_row)
            publish()
        if len(rows) != planned or len(identities) != 34 or hook_inventory(model) != initial_hooks:
            raise ValueError("Complete_final_ledger_identity_and_hook_continuity_required")
        final_snapshot = weight_snapshot(model, model.get_output_embeddings())
        if initial != final_snapshot:
            raise ValueError("Native_whole_weight_continuity_failed")
        proof.update(
            final_weight_snapshot=final_snapshot,
            whole_weight_continuity_checked=True,
            whole_weight_continuity_passed=True,
            identity_check_count=34,
            hooks_restored=True,
            weights_unchanged=True,
            all_identity_checks_passed=True,
            hooks_unchanged=True,
            SAE_loaded=sae is not None,
        )
        write(destination / "native_proof.json", proof)
        torch.save(states, destination / "final_states.pt")
        timings["total_seconds"] = time.perf_counter() - started
        timings["generation_seconds"] = sum(r.get("elapsed_seconds", 0) for r in rows)
        timings["OFF_per_case_seconds"] = [
            r["elapsed_seconds"] for r in rows if r["arm"] == "baseline"
        ]
        timings["intervention_per_arm_seconds"] = {
            arm: sum(r.get("elapsed_seconds", 0) for r in rows if r["arm"] == arm)
            for arm in sorted({r["arm"] for r in rows})
        }
        stage = "complete"
        publish(
            "completed_FINAL_TEST_identity_only"
            if candidate is None
            else "completed_FINAL_TEST_frozen_policy"
        )
    except Exception as exc:
        publish("failed", type(exc).__name__ + ":" + str(exc)[:240])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
