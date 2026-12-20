"""Pure precommitted cat-v4 LOFO proposal and native FULL audit; source remains frozen."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_cat_v4_leave_one_out as science  # noqa: E402
from mindscopex_analysis.qwen_scope import split_qwen_thinking  # noqa: E402
from scripts import prepare_cat_bank_generalization_v4_20261007 as original  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as causal  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import remote_config, render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

SOURCE_RUN = (
    "results/runs/20261007-004337_research_20261007_greedy_cat_bank_generalization_v4_smoke"
)
SOURCE_FULL_SHA = "8d32d7a7c5e6f4aea16d1530edda818d4c6f78398b2de959ac49dc6596d13ca4"
SOURCE_AUDIT_SHA = "fb948241ffc2232f0c2924069ea94bd0b184f5d7b27d1be23d6ab677229d642d"
JOB_PATH = "experiments/jobs/targeted_cat_v4_leave_one_out.py"
SCRIPT_PATH = "scripts/prepare_targeted_cat_v4_leave_one_out_20261007.py"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            original.JOB_PATH,
            original.SCRIPT_PATH,
            "scripts/append_greedy_cat_component_precision_20261006.py",
            "experiments/jobs/greedy_cat_component_precision.py",
            "experiments/jobs/greedy_structural_numeric_screen_27b.py",
            *causal.SOURCE_CLOSURE,
        )
    )
)
REQUIRED = (
    "artifact_manifest.json",
    "config_snapshot.json",
    "original_cohort.json",
    "provenance_validation.json",
    "control_receipts.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "baselines.json",
    "responses.json",
    "runtime.json",
    "summary.json",
    "progress.json",
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def read_source(*, root=ROOT):
    """Fresh source/full/physical replay, with a pinned past complete encoder audit.

    No retrospective head receipt and no large-checkpoint reload is implied.
    Frozen full SAE CPU audit provenance is preserved under its pinned byte hash.
    """
    root = Path(root).resolve()
    run = root / SOURCE_RUN
    values, hashes, receipt = verify_full_bundle(run, original.REQUIRED)
    proof_raw = (run / "analysis.json").read_bytes()
    proof = json.loads(proof_raw)
    if (
        receipt["archive_sha256"] != SOURCE_FULL_SHA
        or digest(proof_raw) != SOURCE_AUDIT_SHA
        or proof.get("FULL_archive_sha256") != SOURCE_FULL_SHA
        or any(
            proof.get(k) is not True
            for k in (
                "technical_completed",
                "new_context_gate",
                "identity_passed",
                "source_bridge_passed",
                "source_weight_identity_passed",
                "restoration_passed",
                "FULL_all_member_hashes_verified",
            )
        )
    ):
        raise ValueError("Pinned_complete_native_v4_and_original_encoder_audit_required")
    files, jobs = original.build_inputs(root)
    entry = next(j for j in jobs if j["id"] == original.science.PREFIX + "smoke")
    config_raw = (run / "config.toml").read_bytes()
    config = tomllib.loads(config_raw.decode())
    if config_raw != files[entry["config"]]:
        raise ValueError("Frozen_original_v4_smoke_definition_changed")
    global_asset = json.loads(files[original.ASSET_PATH])
    source_anchors = torch.load(
        io.BytesIO(files[original.ANCHOR_PATH]), weights_only=True, map_location="cpu"
    )
    original.validate_inputs(config, global_asset, source_anchors, root=root)
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (
            entry["config"],
            original.ASSET_PATH,
            original.ANCHOR_PATH,
            original.JOB_PATH,
            original.SCRIPT_PATH,
        ):
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Exact_uploaded_original_v4_source_and_inputs_required")
    cases = original.cases_for_part(global_asset, "smoke")
    source_asset = {**global_asset, "cases": cases, "part": "smoke"}
    if (
        not science.v4.typed_equal(values["original_cohort.json"], source_asset)
        or not science.v4.typed_equal(values["config_snapshot.json"], config)
        or tuple(c["case_id"] for c in cases) != science.v4.CASE_IDS
    ):
        raise ValueError("All_four_exact_original_bridge_cases_required")
    tensors = {
        name: torch.load(run / ("artifacts/" + name + ".pt"), map_location="cpu", weights_only=True)
        for name in (
            "states",
            "frozen_posts",
            "decoder_directions",
            "captured_states",
            "applied_states",
        )
    }
    states, directions = tensors["states"], tensors["decoder_directions"]
    sparse = {
        cid: {int(f): float(a) for f, a in v.items()}
        for cid, v in values["sparse_activations.json"].items()
    }
    ids = set(science.v4.CASE_IDS)
    if (
        set(states) != ids
        or set(sparse) != ids
        or set(directions) != set(science.FEATURES)
        or not tensor_tree_equal(
            source_anchors,
            torch.load(run / "artifacts/source_anchors.pt", weights_only=True, map_location="cpu"),
        )
    ):
        raise ValueError("Archived_recipient_own_v4_coordinates_and_14row_geometry_required")
    for cid in ids:
        recreated, geometry = science.v4.make_posts(
            states[cid], sparse[cid], directions, source_anchors["RD_directions"]
        )
        if not tensor_tree_equal(
            recreated, tensors["frozen_posts"][cid]
        ) or not science.v4.typed_equal(geometry, values["control_receipts.json"][cid]):
            raise ValueError("Literal_canonical_v4_physical_posts_or_controls_changed")
    source_rows = {}
    for row in values["response_ledger.json"]:
        key, cid = row["condition_key"], row["case_id"]
        pre, post = tensors["captured_states"][key], tensors["applied_states"][key]
        expected_post = (
            states[cid] if row["arm"] == "baseline" else tensors["frozen_posts"][cid][row["arm"]]
        )
        if (
            not torch.equal(pre, states[cid])
            or not torch.equal(post, expected_post)
            or row["h0_sha256"] != science.v4.tensor_digest(pre)
            or row["observed_post_sha256"] != science.v4.tensor_digest(post)
            or row["actual_delta_sha256"] != science.v4.tensor_digest(post.float() - pre.float())
            or row["actual_edit_l2"] != science.v4.physical_norm(post.float() - pre.float())
        ):
            raise ValueError("Actual_archived_v4_prefill_and_physical_edit_identity_changed")
        if row["phase"] == science.v4.PHASES[0]:
            token_key = key
            if token_key not in values["prompt_token_ids.json"]:
                if row.get("generation_reused_noop") is not True:
                    raise ValueError("Actual_source_generation_missing_prompt_token_receipt")
                token_key = row["reused_from_condition_key"]
            source_rows[(cid, row["arm"])] = {
                **row,
                "prompt_token_ids": values["prompt_token_ids.json"][token_key],
            }
    snapshot = source_asset["source_weight_snapshot"]
    runtime = values["runtime.json"]
    if (
        runtime.get("source_weight_identity_passed") is not True
        or runtime.get("restoration", {}).get("passed") is not True
        or not science.v4.typed_equal(runtime["restoration"]["snapshot"], snapshot)
        or runtime.get("failure") is not None
        or values["progress.json"]["stage"] != "complete"
        or values["summary.json"] != {k: proof[k] for k in values["summary.json"]}
    ):
        raise ValueError("Original_scientific_completion_and_whole_named_restoration_required")
    anchors = {
        "states": states,
        "directions": directions,
        "RD_directions": source_anchors["RD_directions"],
        "encoding_reference_case_ids": source_anchors["encoding_reference_case_ids"],
        "encoding_reference_states": source_anchors["encoding_reference_states"],
        "archive_posts": tensors["frozen_posts"][science.TRAP],
    }
    # The original source identity slot was an actual call, not an imputed baseline.
    for cid in ids:
        for arm in ("baseline", "identity"):
            row = source_rows[cid, arm]
            if row["actual_capture_calls_this_condition"] != 1 or row["generation_reused_noop"]:
                raise ValueError("Original_physical_source_baseline_and_identity_required")
    evidence = {
        "run_directory": SOURCE_RUN,
        "FULL_archive_sha256": SOURCE_FULL_SHA,
        "FULL_all_member_sha256": hashes,
        "source_zip_sha256": digest((run / "source.zip").read_bytes()),
        "config_sha256": digest(config_raw),
        "past_complete_encoder_audit_sha256": SOURCE_AUDIT_SHA,
        "past_encoder_audit_reexecuted_now": False,
        "fresh_source_and_physical_replay": True,
        "historical_head_inputs_or_logits_available": False,
        "source_canonical_encoder_protocol": runtime["SAE_encoding_protocol"],
        "source_SAE_receipt": values["sae_checkpoint_receipt.json"],
        "source_code_sha256": {
            p: digest((root / p).read_bytes()) for p in (original.JOB_PATH, original.SCRIPT_PATH)
        },
    }
    return cases, source_rows, sparse, snapshot, anchors, evidence


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    return {
        "run": {"name": asset["run_name"], "job": science.JOB},
        "model": {"id": science.v4.MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {
            "system_prompt": science.v4.SYSTEM,
            "seeds": [42],
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 64,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": asset_path,
            "anchor_path": anchor_path,
            "evaluation_role": science.ROLE,
            "feature_selection_allowed": False,
        },
        "causal": {
            "alpha": science.ALPHA,
            "ordered_feature_ids": list(science.FEATURES),
            "native_BF16_only": True,
            "logical_slots": len(asset["planned_execution"]),
            "max_actual_current_generations": asset["max_actual_current_generations"],
        },
        "provenance": {
            "cohort_path": asset_path,
            "cohort_sha256": digest(raw_asset),
            "anchor_path": anchor_path,
            "anchor_sha256": digest(raw_anchors),
            "source_FULL_archive_sha256": SOURCE_FULL_SHA,
            "source_code_inventory_sha256": digest(encoded(asset["source_code_sha256"])),
        },
        **remote_config(),
    }


def build_inputs(*, root=ROOT):
    root = Path(root).resolve()
    cases, rows, sparse, snapshot, anchors, evidence = read_source(root=root)
    posts, receipts = science.make_posts(
        anchors["states"][science.TRAP],
        sparse[science.TRAP],
        anchors["directions"],
        anchors["RD_directions"],
    )
    plan = science.scheduling_plan(cases, posts, receipts, anchors["archive_posts"])
    stem = digest(
        encoded(
            {
                "source": evidence,
                "plan": plan,
                "alpha": science.ALPHA,
                "features": list(science.FEATURES),
            }
        )
    )[:12]
    name = science.PREFIX + stem
    path = "experiments/assets/" + name + ".json"
    anchor_path = "experiments/assets/" + name + ".pt"
    asset = {
        "evaluation_role": science.ROLE,
        "run_name": name,
        "cases": cases,
        "source_baselines": {cid: rows[cid, "baseline"] for cid in science.v4.CASE_IDS},
        "source_archive_rows": {arm: r for (cid, arm), r in rows.items() if cid == science.TRAP},
        "own_positive_sparse": {
            cid: {str(f): a for f, a in row.items()} for cid, row in sparse.items()
        },
        "source_named_weight_snapshot": snapshot,
        "source_evidence": evidence,
        "ordered_feature_ids": list(science.FEATURES),
        "alpha": science.ALPHA,
        "random_seeds": list(science.SEEDS),
        "planned_execution": plan,
        "max_actual_current_generations": sum(
            s["planned_execution"] == "actual_current_generation" for s in plan
        ),
        "planned_archived_references": sum(
            s["planned_execution"] == "archived_reference" for s in plan
        ),
        "planned_current_exact_aliases": sum(
            s["planned_execution"] == "current_exact_alias" for s in plan
        ),
        "planned_unavailable": sum(s["planned_execution"] == "unavailable" for s in plan),
        "feature_selection_allowed": False,
        "minimum_set_claim_allowed": False,
        "independent_final_validation": False,
        "normal_condition_effects_tested": False,
        "source_code_sha256": {p: digest((root / p).read_bytes()) for p in SOURCE_CLOSURE},
        "interpretation_limit": science.LIMIT,
    }
    asset_raw, stream = encoded(asset), io.BytesIO()
    torch.save(anchors, stream)
    anchor_raw = stream.getvalue()
    existing = root / anchor_path
    if existing.exists():
        if not tensor_tree_equal(
            torch.load(existing, map_location="cpu", weights_only=True), anchors
        ):
            raise ValueError("Frozen_LOFO_anchors_changed")
        anchor_raw = existing.read_bytes()
    config = config_for(asset, path, asset_raw, anchor_path, anchor_raw)
    config_path = "experiments/configs/" + name + ".toml"
    files = {path: asset_raw, anchor_path: anchor_raw, config_path: render_toml(config).encode()}
    entry = job(name, config_path, science.LIMIT, timeout=5400, dependencies=[])
    entry.update(
        evaluation_role=science.ROLE,
        expected_unique_inputs=4,
        independent_causal_inputs=1,
        expected_condition_slots=len(plan),
        expected_actual_current_generations=asset["max_actual_current_generations"],
        feature_selection_allowed=False,
        independent_final_validation=False,
        analysis=[
            {
                "argv": [original.NATIVE_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 600,
            }
        ],
    )
    return files, [entry], asset


def load_inputs(config, *, root=ROOT):
    root = Path(root).resolve()
    asset_path, anchor_path = (config["probe"][k] for k in ("cohort_path", "anchor_path"))
    raw_asset, raw_anchor = (root / asset_path).read_bytes(), (root / anchor_path).read_bytes()
    asset = json.loads(raw_asset)
    anchors = torch.load(io.BytesIO(raw_anchor), weights_only=True, map_location="cpu")
    files, jobs, expected = build_inputs(root=root)
    if (
        not science.v4.typed_equal(asset, expected)
        or raw_asset != files[asset_path]
        or raw_anchor != files[anchor_path]
        or not science.v4.typed_equal(
            config, config_for(asset, asset_path, raw_asset, anchor_path, raw_anchor)
        )
        or jobs[0]["id"] != asset["run_name"]
    ):
        raise ValueError("Exact_prospective_LOFO_definition_and_source_authority_required")
    return asset, anchors


def audit_run(run, *, root=ROOT):
    run, root = Path(run).resolve(), Path(root).resolve()
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, anchors = load_inputs(config, root=root)
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    config_path = "experiments/configs/" + asset["run_name"] + ".toml"
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (
            *asset["source_code_sha256"],
            config_path,
            config["probe"]["cohort_path"],
            config["probe"]["anchor_path"],
        ):
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Actual_uploaded_scientific_closure_or_frozen_inputs_changed")
    for filename, expected in (("original_cohort.json", asset), ("config_snapshot.json", config)):
        if not science.v4.typed_equal(values[filename], expected):
            raise ValueError("Actual_LOFO_metadata_or_policy_changed")
    states = {
        name: torch.load(run / ("artifacts/" + name + ".pt"), weights_only=True, map_location="cpu")
        for name in (
            "source_anchors",
            "frozen_posts",
            "captured_states",
            "applied_states",
            "head_inputs",
        )
    }
    if not tensor_tree_equal(states["source_anchors"], anchors):
        raise ValueError("Actual_original_v4_own_states_14row_or_directions_changed")
    posts, geometry = science.make_posts(
        anchors["states"][science.TRAP],
        science.own_sparse(asset, science.TRAP),
        anchors["directions"],
        anchors["RD_directions"],
    )
    if not tensor_tree_equal(posts, states["frozen_posts"]) or not science.v4.typed_equal(
        geometry, values["control_receipts.json"]
    ):
        raise ValueError("Canonical_bankwise_BF16_delta_or_norm_controls_changed")
    plan, attempts, rows = (
        asset["planned_execution"],
        values["attempt_ledger.json"],
        values["response_ledger.json"],
    )
    expected_attempts = science.planned_attempts(asset["cases"])
    if len(attempts) != len(expected_attempts) or [
        (a.get("case_id"), a.get("arm")) for a in attempts
    ] != [(a["case_id"], a["arm"]) for a in expected_attempts]:
        raise ValueError("All_prespecified_LOFO_conditions_in_original_order_required")
    lookup = {}
    pre, applied, heads = (states[k] for k in ("captured_states", "applied_states", "head_inputs"))
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        case = next(c for c in asset["cases"] if c["case_id"] == cid)
        slot = next(s for s in plan if s["case_id"] == cid and s["arm"] == arm)
        target = anchors["states"][cid] if arm == "baseline" else posts[arm]
        if (
            key != cid + ":" + arm
            or key in lookup
            or any(
                not science.v4.typed_equal(row.get(k), case[k])
                for k in ("prompt", "correct_answer", "lure_answer")
            )
            or not science.v4.typed_equal(row.get("effective_generation_policy"), science.v4.POLICY)
            or row.get("enable_thinking") is not False
            or row.get("evaluation_role") != science.ROLE
            or row.get("historical_source_head_inputs_available") is not False
            or row.get("reasoning_tokens") != 0
            or row.get("seed") != 42
            or not torch.equal(pre[key], anchors["states"][cid])
            or not torch.equal(applied[key], target)
            or row["h0_sha256"] != science.v4.tensor_digest(pre[key])
            or row["observed_post_sha256"] != science.v4.tensor_digest(target)
            or row["actual_delta_sha256"]
            != science.v4.tensor_digest(target.float() - pre[key].float())
            or row["actual_edit_l2"] != science.v4.physical_norm(target.float() - pre[key].float())
            or row.get("prompt_token_ids") != asset["source_baselines"][cid]["prompt_token_ids"]
            or row.get("output_tokens") != len(row.get("generated_token_ids", []))
        ):
            raise ValueError("Actual_row_policy_output_own_h0_or_physical_post_changed")
        valid = bool(
            science.v4.strict_numeric_output(row["raw_text"])
            and not row["hit_max_tokens"]
            and row["thinking_protocol_ok"]
            and row["reasoning_tokens"] == 0
        )
        thinking, answer = split_qwen_thinking(row["raw_text"])
        if row.get("thinking") != thinking or row.get("answer") != answer:
            raise ValueError("Actual_raw_text_and_reported_answer_or_thinking_changed")
        for field, expected in (
            ("reasoning_tokens", 0),
            ("seed", 42),
            ("prefill_capture_count", 1),
            ("applied_prefill_capture_count", 1),
            ("output_tokens", len(row["generated_token_ids"])),
        ):
            if not science.v4.typed_equal(row.get(field), expected):
                raise ValueError("Typed_actual_native_policy_and_capture_counts_required")
        label = (
            science.v4.strict_numeric_label(
                row["raw_text"], case["correct_answer"], case["lure_answer"]
            )
            if valid
            else "truncated"
            if row["hit_max_tokens"]
            else "invalid"
        )
        if (
            row["valid_complete_answer"] is not valid
            or row["evaluation_label"] != label
            or row["answer_label"]
            != science.v4.strict_numeric_label(
                row["raw_text"], case["correct_answer"], case["lure_answer"]
            )
        ):
            raise ValueError("Actual_whole_answer_score_or_complete_status_changed")
        if arm != "baseline" and not science.v4.typed_equal(
            row.get("control_geometry"), geometry[arm]
        ):
            raise ValueError("Actual_per_LOFO_available_geometry_required")
        origin = slot["planned_execution"]
        if row.get("generation_origin") != origin:
            raise ValueError("Actual_vs_archived_vs_exact_alias_origin_mismatch")
        if origin == "archived_reference":
            reference = slot["reference_arm"]
            old = asset["source_archive_rows"][reference]
            if (
                any(
                    not science.v4.typed_equal(row[k], old[k])
                    for k in ("raw_text", "generated_token_ids", "answer", "valid_complete_answer")
                )
                or row.get("first_head_logits") is not None
                or row.get("first_head_input_sha256") is not None
                or key in heads
                or row.get("actual_capture_calls_this_condition") != 0
                or row.get("archive_reference_arm") != reference
                or not torch.equal(target, anchors["archive_posts"][reference])
                or row.get("reused_from_condition_key") != old["condition_key"]
                or row.get("generation_reused_noop") is not True
                or not science.v4.typed_equal(row.get("first_head_input_capture_count"), 0)
            ):
                raise ValueError("Exact_archive_reference_or_missing_historical_head_changed")
        else:
            head = science.v4.checked_vector(heads[key], torch.bfloat16)
            logits = row.get("first_head_logits")
            if not isinstance(logits, dict):
                raise ValueError("Actual_current_native_BF16_first_head_evidence_required")
            if (
                row.get("first_head_input_sha256") != science.v4.tensor_digest(head)
                or row.get("first_head_input_capture_count") != 1
                or logits.get("capture_count") != 1
                or logits.get("head_logits_dtype") != "torch.bfloat16"
                or logits.get("global_argmax_token_id") != row["generated_token_ids"][0]
                or not science.v4.typed_equal(logits.get("capture_count"), 1)
                or not science.v4.typed_equal(row.get("first_head_input_capture_count"), 1)
            ):
                raise ValueError("Actual_current_native_BF16_first_head_evidence_required")
            if origin == "current_exact_alias":
                old_key = science.TRAP + ":" + slot["reference_arm"]
                old = lookup.get(old_key)
                if (
                    old is None
                    or old["generation_origin"] != "actual_current_generation"
                    or not torch.equal(applied[key], applied[old_key])
                    or not torch.equal(head, heads[old_key])
                    or any(
                        not science.v4.typed_equal(row[k], old[k])
                        for k in ("raw_text", "generated_token_ids", "first_head_logits")
                    )
                    or row.get("actual_capture_calls_this_condition") != 0
                    or row.get("reused_from_condition_key") != old_key
                    or row.get("generation_reused_noop") is not True
                ):
                    raise ValueError("Exact_current_post_and_first_head_alias_required")
            elif (
                row.get("actual_capture_calls_this_condition") != 1
                or row.get("generation_reused_noop") is not False
                or row.get("prefill_capture_count") != 1
                or row.get("applied_prefill_capture_count") != 1
            ):
                raise ValueError("Single_actual_current_native_generation_required")
        if arm == "baseline":
            science.verify_source_baseline(
                row,
                {"h0": pre[key], "post": applied[key]},
                asset["source_baselines"][cid],
                anchors["states"][cid],
            )
        if arm == "identity":
            old_key = science.TRAP + ":baseline"
            if any(
                not science.v4.typed_equal(row[k], lookup[old_key][k])
                for k in ("raw_text", "generated_token_ids", "first_head_logits")
            ) or not torch.equal(heads[key], heads[old_key]):
                raise ValueError("Actual_current_identity_head_and_output_changed")
        if arm in {"bridge_full24", "bridge_without35159"}:
            old = asset["source_archive_rows"][
                "full24" if arm == "bridge_full24" else "without35159"
            ]
            if any(
                not science.v4.typed_equal(row[k], old[k])
                for k in ("raw_text", "generated_token_ids")
            ):
                raise ValueError("Actual_full_and_without35159_native_bridge_changed")
        lookup[key] = row
    expected_keys = set()
    for slot, attempt in zip(plan, attempts, strict=True):
        key = slot["case_id"] + ":" + slot["arm"]
        origin = slot["planned_execution"]
        expected_status = "completed" if origin == "actual_current_generation" else origin
        if attempt["status"] != expected_status:
            raise ValueError("All_available_unavailable_and_reused_ledger_states_required")
        if origin == "unavailable":
            if key in lookup or geometry[slot["arm"]]["available"] is not False:
                raise ValueError("Unavailable_never_scored_as_zero_or_generated")
        else:
            expected_keys.add(key)
    if set(lookup) != expected_keys or set(pre) != expected_keys or set(applied) != expected_keys:
        raise ValueError("Whole_actual_and_archived_tensor_inventory_required")
    expected_head_keys = {
        key for key, row in lookup.items() if row["generation_origin"] != "archived_reference"
    }
    if set(heads) != expected_head_keys:
        raise ValueError("Historical_unavailable_head_never_imputed")
    runtime = values["runtime.json"]
    snapshot = asset["source_named_weight_snapshot"]
    if (
        runtime.get("failure") is not None
        or runtime.get("SAE_loaded") is not False
        or runtime.get("hook_inventory_restored") is not True
        or runtime.get("historical_source_head_available") is not False
        or runtime.get("source_weight_identity_passed") is not True
        or runtime.get("restoration", {}).get("passed") is not True
        or any(
            not science.v4.typed_equal(v, snapshot)
            for v in (
                runtime.get("initial_weight_snapshot"),
                runtime.get("final_weight_snapshot"),
                runtime.get("restoration", {}).get("snapshot"),
            )
        )
    ):
        raise ValueError("Actual_whole_native_named_weight_head_and_hooks_restoration_required")
    summary = science.evaluate(
        rows,
        attempts,
        asset,
        complete=True,
        source=True,
        identity=True,
        weights=True,
        restored=True,
    )
    if (
        not science.v4.typed_equal(summary, values["summary.json"])
        or summary["causal_protocol_gate"] is not True
        or values["progress.json"].get("stage") != "complete"
        or values["progress.json"].get("total") != len(plan)
        or values["progress.json"].get("completed") != len(plan)
        or values["baselines.json"] != [r for r in rows if r["arm"] == "baseline"]
        or values["responses.json"] != [r for r in rows if r["arm"] != "baseline"]
    ):
        raise ValueError("Complete_native_LOFO_count_and_summary_replay_required")
    return {
        **summary,
        "status": "verified_FULL_native_cat_v4_prospective_LOFO24",
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "FULL_all_member_hashes_verified": True,
        "source_FULL_archive_sha256": SOURCE_FULL_SHA,
        "source_historical_head_available": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.analyze_run:
        result = audit_run(args.analyze_run)
        save_fixed(args.analyze_run / "analysis.json", encoded(result))
        print(json.dumps(result, ensure_ascii=False))
        return
    files, jobs, asset = build_inputs()
    proposal_path = "experiments/plans/" + asset["run_name"] + ".json"
    proposal = {
        "version": 1,
        "jobs": jobs,
        "queue_writes": 0,
        "model_generation_calls": 0,
        "all24_prespecified": True,
        "same_DISC_only": True,
        "logical_slots": len(asset["planned_execution"]),
        "actual_current_generations": asset["max_actual_current_generations"],
        "archived_reference_slots": asset["planned_archived_references"],
        "current_exact_alias_slots": asset["planned_current_exact_aliases"],
        "unavailable_slots": asset["planned_unavailable"],
    }
    if args.prepare:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal_path, encoded(proposal))
    print(
        json.dumps(
            {
                **proposal,
                "prepared": args.prepare,
                "proposal_path": proposal_path,
                "files": list(files),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
