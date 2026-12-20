"""Fixed cat-v4 LOFO24, native only, prospective physical controls and exact aliases."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_cat_bank_generalization_v4 as v4  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as native  # noqa: E402
from experiments.jobs import targeted_type_bank_causal as causal  # noqa: E402
from experiments.jobs.sae_precision_bridge import first_head_logits  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402

JOB = "targeted_cat_v4_leave_one_out"
PREFIX = "research_20261007_cat_v4_lofo_"
ROLE = "posthoc_same_DISC_cat_v4_bank_composition_necessity_development"
ALPHA = 1.25
FEATURES = v4.FEATURES
SEEDS = v4.SEEDS
TRAP = v4.CASE_IDS[0]
LIMIT = (
    "One previously seen cat DISC input, all 24 original IDs left out one at a time. "
    "Not feature discovery, independent validation, a minimal set, global necessity, "
    "intuition semantics or greedy adaptive pruning. Alpha1.25 scales each bank's own "
    "realized BF16 unit delta using the literal frozen v4 FP64 arithmetic recipe. "
    "Canonical coefficients are archived recipient-own signed-positive retained TopK50, "
    "usable only after current h0, prompt IDs, output and whole named weights exactly "
    "match that source. SAE error and bias are not replaced. The fourteen-row v4 encoder "
    "geometry and past full pinned-SAE audit are retained, not refit or converted to "
    "a new encoder protocol. RD3 and full-bank norm controls match realized physical "
    "norm, not semantics or active count. Unavailable controls remain explicit. Only "
    "exact physical-post aliases reuse outputs; similar norms do not justify reuse. "
    "Four original baselines, one actual identity, full24 and without35159 are current "
    "bridge calls, not independent scientific repetitions. Historical source head "
    "inputs/logits were not archived and are not fabricated; current baseline/identity "
    "and bridge head values are freshly captured. Archived outputs retain their own "
    "date/provenance and missing-head limitation. Native BF16 only, no FP32 head cross, "
    "no new normal-condition efficacy claim and no original source rows modified."
)


def source_key(arm):
    return v4.row_key(v4.PHASES[0], TRAP, arm)


def load_generation_model():
    return v4.load_qwen_text_generation_model(v4.MODEL, dtype="bfloat16", device_map="auto")


def own_sparse(asset, cid):
    raw = asset["own_positive_sparse"][cid]
    if any(not isinstance(f, str) or str(int(f)) != f for f in raw):
        raise ValueError("Canonical_JSON_feature_ID_keys_required")
    return {int(f): float(a) for f, a in raw.items()}


def make_posts(h0, sparse, directions, random_directions):
    """Outcome-free all-24 omission matrix and a full-direction norm control for each."""
    v4.checked_vector(h0, torch.bfloat16)
    unit_full, _ = v4.canonical_unit(h0, sparse, directions, FEATURES)
    full_delta = (unit_full.float() - h0.float()).contiguous()
    posts = {"identity": h0.clone(), "bridge_full24": v4.scaled_post(h0, full_delta, ALPHA)}
    receipts = {
        "identity": {"available": True, "actual_l2": 0.0},
        "bridge_full24": {
            "available": True,
            "actual_l2": v4.physical_norm(posts["bridge_full24"].float() - h0.float()),
        },
    }
    unit_loo, _ = v4.canonical_unit(h0, sparse, directions, [f for f in FEATURES if f != 35159])
    posts["bridge_without35159"] = v4.scaled_post(
        h0, (unit_loo.float() - h0.float()).contiguous(), ALPHA
    )
    receipts["bridge_without35159"] = {
        "available": True,
        "actual_l2": v4.physical_norm(posts["bridge_without35159"].float() - h0.float()),
    }
    for fid in FEATURES:
        omitted = [f for f in FEATURES if f != fid]
        unit, active = v4.canonical_unit(h0, sparse, directions, omitted)
        delta = (unit.float() - h0.float()).contiguous()
        arm = f"omit_{fid}"
        posts[arm] = v4.scaled_post(h0, delta, ALPHA)
        target = v4.physical_norm(posts[arm].float() - h0.float())
        receipts[arm] = {
            "available": True,
            "omitted_feature_id": fid,
            "nominal_feature_ids": omitted,
            "active_features": active,
            "alpha": ALPHA,
            "alpha1_actual_delta_sha256": v4.tensor_digest(delta),
            "alpha1_actual_l2": v4.physical_norm(delta),
            "actual_l2": target,
            "outcomes_read_for_selection": False,
        }
        full_arm = arm + "__matched_full"
        posts[full_arm], receipts[full_arm] = v4.match_norm(h0, full_delta, target, max_scale=ALPHA)
        receipts[full_arm].update(
            target_arm=arm, active_count_matched=False, outcomes_read_for_selection=False
        )
        for seed in SEEDS:
            rd_arm = arm + f"__RD_{seed}"
            direction = v4.checked_vector(random_directions[seed], torch.float32)
            posts[rd_arm], receipts[rd_arm] = v4.match_norm(
                h0, direction, target, max_scale=float(max(1.0, 2.0 * target))
            )
            receipts[rd_arm].update(
                target_arm=arm,
                random_seed=seed,
                direction_sha256=v4.tensor_digest(direction),
                outcomes_read_for_selection=False,
            )
    return posts, receipts


def planned_attempts(cases):
    if tuple(c["case_id"] for c in cases) != v4.CASE_IDS:
        raise ValueError("All_four_original_source_baseline_bridges_required")
    attempts = [{"case_id": c["case_id"], "arm": "baseline", "status": "not_run"} for c in cases]
    attempts += [
        {"case_id": TRAP, "arm": arm, "status": "not_run"}
        for arm in ("identity", "bridge_full24", "bridge_without35159")
    ]
    for fid in FEATURES:
        attempts.extend(
            {"case_id": TRAP, "arm": arm, "status": "not_run"}
            for arm in (
                f"omit_{fid}",
                f"omit_{fid}__matched_full",
                *(f"omit_{fid}__RD_{seed}" for seed in SEEDS),
            )
        )
    return attempts


def scheduling_plan(cases, posts, receipts, archive_posts):
    """Exact SHA plus tensor equality; same norms never authorize output reuse."""
    cache, result = {}, []
    mandatory = {"baseline", "identity", "bridge_full24", "bridge_without35159"}
    for arm, post in archive_posts.items():
        cache.setdefault(v4.tensor_digest(post), ("archived_reference", arm, post))
    for slot in planned_attempts(cases):
        arm = slot["arm"]
        if arm in mandatory:
            result.append({**slot, "planned_execution": "actual_current_generation"})
            if arm != "baseline":
                cache[v4.tensor_digest(posts[arm])] = ("current_exact_alias", arm, posts[arm])
            continue
        if not receipts[arm]["available"]:
            result.append({**slot, "planned_execution": "unavailable"})
            continue
        post, digest = posts[arm], v4.tensor_digest(posts[arm])
        prior = cache.get(digest)
        if prior is not None and torch.equal(post, prior[2]):
            result.append({**slot, "planned_execution": prior[0], "reference_arm": prior[1]})
        else:
            result.append({**slot, "planned_execution": "actual_current_generation"})
            cache[digest] = ("current_exact_alias", arm, post)
    return result


def generate_actual(model, processor, case, arm, replacement=None):
    """Literal v4 native generation, augmented by current first-head observations."""
    item = v4.LureCase(
        case["case_id"],
        case["condition"],
        case["prompt"],
        case["correct_answer"],
        case["lure_answer"],
    )
    prepared = v4.prepare_qwen_inputs(
        processor,
        item.prompt,
        system_prompt=v4.SYSTEM,
        enable_thinking=False,
        use_chat_template=True,
    )
    ids = prepared["input_ids"][0].tolist()
    backend, head = getattr(processor, "tokenizer", processor), model.get_output_embeddings()
    correct = backend.encode(case["correct_answer"], add_special_tokens=False)[0]
    foil = backend.encode(case["lure_answer"], add_special_tokens=False)[0]
    with (
        torch.inference_mode(),
        v4.prefill_state_hook(
            model,
            [55],
            prompt_length=len(ids),
            replacements=None if replacement is None else {55: replacement},
        ) as trace,
        v4.observe_applied_prefill(model, prompt_length=len(ids)) as applied,
        v4.observe_generate(model, ids, False) as generated,
        native.first_head_input(head) as head_input,
        first_head_logits(head, correct, foil) as logits,
    ):
        row = v4.numeric_response_row(
            v4.generate_qwen_text_response(
                model,
                processor,
                item,
                model_id=v4.MODEL,
                enable_thinking=False,
                system_prompt=v4.SYSTEM,
                max_new_tokens=64,
                do_sample=False,
                seed=42,
                generation_kwargs=v4.native_generation_kwargs(),
            )
        )
    pre = v4.checked_vector(trace.vectors[55], torch.bfloat16)
    post = v4.checked_vector(applied["state"], torch.bfloat16)
    if (
        not torch.equal(post, pre if replacement is None else replacement)
        or trace.calls[55] != 1
        or applied["calls"] != 1
    ):
        raise ValueError("Actual_single_prefill_and_BF16_replacement_identity_required")
    valid = bool(
        v4.strict_numeric_output(row["raw_text"])
        and not row["hit_max_tokens"]
        and row["thinking_protocol_ok"]
        and row["reasoning_tokens"] == 0
    )
    row.update(
        arm=arm,
        condition_key=case["case_id"] + ":" + arm,
        evaluation_role=ROLE,
        effective_generation_policy=v4.POLICY,
        prompt_token_ids=ids,
        generated_token_ids=generated["generated_token_ids"],
        valid_complete_answer=valid,
        evaluation_label=(
            v4.strict_numeric_label(row["raw_text"], case["correct_answer"], case["lure_answer"])
            if valid
            else "truncated"
            if row["hit_max_tokens"]
            else "invalid"
        ),
        h0_sha256=v4.tensor_digest(pre),
        observed_post_sha256=v4.tensor_digest(post),
        actual_delta_sha256=v4.tensor_digest(post.float() - pre.float()),
        actual_edit_l2=v4.physical_norm(post.float() - pre.float()),
        first_head_logits=logits,
        first_head_input_sha256=v4.tensor_digest(head_input["vector"]),
        first_head_input_capture_count=1,
        prefill_capture_count=1,
        applied_prefill_capture_count=1,
        generation_origin="actual_current_generation",
        actual_capture_calls_this_condition=1,
        generation_reused_noop=False,
        reused_from_condition_key=None,
        historical_source_head_inputs_available=False,
    )
    return row, {"h0": pre, "post": post, "head_input": head_input["vector"]}


def verify_source_baseline(row, captured, archived, h0):
    if (
        not torch.equal(captured["h0"], h0)
        or not torch.equal(captured["post"], h0)
        or any(
            not v4.typed_equal(row.get(f), archived.get(f))
            for f in ("raw_text", "generated_token_ids", "prompt", "correct_answer", "lure_answer")
        )
        or row["prompt_token_ids"] != archived["prompt_token_ids"]
    ):
        raise ValueError("Native_source_whole_answer_prompt_tokens_and_own_h0_changed")


def evaluate(rows, attempts, asset, *, complete, source, identity, weights, restored):
    lookup = {r["arm"]: r for r in rows if r["case_id"] == TRAP}
    results = []
    for fid in FEATURES:
        result = {"omitted_feature_id": fid, "candidate_arm": f"omit_{fid}"}
        for label, arm in (
            ("LOFO", f"omit_{fid}"),
            ("matched_full", f"omit_{fid}__matched_full"),
            *((f"RD_{s}", f"omit_{fid}__RD_{s}") for s in SEEDS),
        ):
            row = lookup.get(arm)
            result[label] = {
                "available": row is not None,
                "answer": row["answer"] if row else None,
                "label": row["evaluation_label"] if row else None,
                "origin": row["generation_origin"] if row else None,
                "actual_edit_l2": row["actual_edit_l2"] if row else None,
            }
        results.append(result)
    technical = bool(
        complete
        and all(
            a["status"] in {"completed", "current_exact_alias", "archived_reference", "unavailable"}
            for a in attempts
        )
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "causal_protocol_gate": bool(technical and source and identity and weights and restored),
        "source_replay_passed": source,
        "identity_passed": identity,
        "source_weight_identity_passed": weights,
        "restoration_passed": restored,
        "n_planned_conditions": len(attempts),
        "n_actual_current_generations": sum(a["status"] == "completed" for a in attempts),
        "n_archived_references": sum(a["status"] == "archived_reference" for a in attempts),
        "n_current_exact_aliases": sum(a["status"] == "current_exact_alias" for a in attempts),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "independent_causal_inputs": 1,
        "source_baseline_bridge_inputs": 4,
        "all24_ids_left_out": True,
        "minimum_bank_established": False,
        "SAE_loaded_in_current_generation": False,
        "results": results,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import prepare_targeted_cat_v4_leave_one_out_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / asset["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_LOFO_execution_overwrite_forbidden")
    rows, attempts, pre, applied, heads = [], planned_attempts(asset["cases"]), {}, {}, {}
    posts, receipts = make_posts(
        anchors["states"][TRAP],
        own_sparse(asset, TRAP),
        anchors["directions"],
        anchors["RD_directions"],
    )
    plan = scheduling_plan(asset["cases"], posts, receipts, anchors["archive_posts"])
    if not v4.typed_equal(plan, asset["planned_execution"]):
        raise ValueError("Prospective_physical_dedup_plan_changed")
    runtime = {
        "restoration": {"passed": False},
        "historical_source_head_available": False,
        "SAE_loaded": False,
        "evaluation_role": ROLE,
    }
    model, controller, complete = None, None, False
    source, identity, weights, failure = False, False, False, None
    started = time.perf_counter()
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("provenance_validation.json", provenance),
        ("control_receipts.json", receipts),
    ):
        atomic_json(destination / name, value)
    for name, value in (("source_anchors.pt", anchors), ("frozen_posts.pt", posts)):
        v4.save_tensor(value, destination / name)

    def checkpoint(stage):
        summary = evaluate(
            rows,
            attempts,
            asset,
            complete=complete,
            source=source,
            identity=identity,
            weights=weights,
            restored=runtime["restoration"]["passed"],
        )
        for name, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
            ("runtime.json", runtime),
            ("summary.json", summary),
            (
                "progress.json",
                {
                    "stage": stage,
                    "total": len(attempts),
                    "completed": sum(a["status"] != "not_run" for a in attempts),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            ),
        ):
            atomic_json(destination / name, value)
        for name, value in (
            ("captured_states.pt", pre),
            ("applied_states.pt", applied),
            ("head_inputs.pt", heads),
        ):
            v4.save_tensor(value, destination / name)

    def actual(case, arm, replacement=None):
        row, captured = generate_actual(model, processor, case, arm, replacement)
        key = row["condition_key"]
        pre[key], applied[key], heads[key] = (
            captured["h0"],
            captured["post"],
            captured["head_input"],
        )
        return row, captured

    checkpoint("model_load")
    try:
        model, processor = load_generation_model()
        model.eval()
        model.requires_grad_(False)
        controller = v4.PrecisionController(model)
        initial, hooks = controller.snapshot(), causal.hook_inventory(model)
        if not v4.typed_equal(initial, asset["source_named_weight_snapshot"]):
            raise ValueError("Actual_native_head_and_whole_named_weights_changed")
        runtime.update(
            initial_weight_snapshot=initial,
            source_weight_identity_passed=True,
            model_revision=None,
            historical_HF_metadata_not_fabricated=True,
        )
        weights = True
        for case in asset["cases"]:
            cid = case["case_id"]
            row, captured = actual(case, "baseline")
            verify_source_baseline(
                row, captured, asset["source_baselines"][cid], anchors["states"][cid]
            )
            rows.append(row)
            next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, "baseline"))["status"] = (
                "completed"
            )
            checkpoint("four_source_baseline_bridges_before_intervention")
        source = True
        trap_case = next(c for c in asset["cases"] if c["case_id"] == TRAP)
        lookup = {r["arm"]: r for r in rows if r["case_id"] == TRAP}
        for slot, attempt in zip(plan[4:], attempts[4:], strict=True):
            arm, execution = slot["arm"], slot["planned_execution"]
            if execution == "unavailable":
                attempt["status"] = "unavailable"
                checkpoint("LOFO_matrix")
                continue
            if execution == "actual_current_generation":
                row, captured = actual(trap_case, arm, posts[arm])
                if not torch.equal(captured["h0"], anchors["states"][TRAP]):
                    raise ValueError("Current_LOFO_recipient_own_h0_changed")
                if arm == "identity":
                    baseline = lookup["baseline"]
                    if any(
                        not v4.typed_equal(row[f], baseline[f])
                        for f in (
                            "raw_text",
                            "generated_token_ids",
                            "prompt_token_ids",
                            "first_head_logits",
                        )
                    ) or not torch.equal(captured["head_input"], heads[TRAP + ":baseline"]):
                        raise ValueError("Actual_current_identity_head_or_output_changed")
                    identity = True
                if arm.startswith("bridge_"):
                    old_arm = "full24" if arm == "bridge_full24" else "without35159"
                    old = asset["source_archive_rows"][old_arm]
                    if any(
                        not v4.typed_equal(row[f], old[f])
                        for f in ("raw_text", "generated_token_ids")
                    ):
                        raise ValueError(
                            "Actual_current_full_or_without35159_source_replay_changed"
                        )
                attempt["status"] = "completed"
            else:
                reference = slot["reference_arm"]
                if execution == "archived_reference":
                    old = asset["source_archive_rows"][reference]
                    row = {
                        **old,
                        "arm": arm,
                        "condition_key": TRAP + ":" + arm,
                        "evaluation_role": ROLE,
                        "first_head_logits": None,
                        "first_head_input_sha256": None,
                        "first_head_input_capture_count": 0,
                        "generation_origin": "archived_reference",
                        "actual_capture_calls_this_condition": 0,
                        "generation_reused_noop": True,
                        "reused_from_condition_key": old["condition_key"],
                        "archive_reference_arm": reference,
                        "historical_source_head_inputs_available": False,
                        "prompt_token_ids": old["prompt_token_ids"],
                    }
                    pre[row["condition_key"]], applied[row["condition_key"]] = (
                        anchors["states"][TRAP].clone(),
                        posts[arm].clone(),
                    )
                else:
                    old = lookup[reference]
                    key = TRAP + ":" + arm
                    row = {
                        **old,
                        "arm": arm,
                        "condition_key": key,
                        "generation_origin": "current_exact_alias",
                        "generation_reused_noop": True,
                        "actual_capture_calls_this_condition": 0,
                        "reused_from_condition_key": old["condition_key"],
                    }
                    old_key = old["condition_key"]
                    pre[key], applied[key] = pre[old_key].clone(), applied[old_key].clone()
                    heads[key] = heads[old_key].clone()
                attempt["status"] = execution
            row["control_geometry"] = receipts[arm]
            row["actual_edit_l2"] = v4.physical_norm(
                posts[arm].float() - anchors["states"][TRAP].float()
            )
            row["observed_post_sha256"] = v4.tensor_digest(posts[arm])
            row["actual_delta_sha256"] = v4.tensor_digest(
                posts[arm].float() - anchors["states"][TRAP].float()
            )
            rows.append(row)
            lookup[arm] = row
            checkpoint("LOFO_matrix")
        if causal.hook_inventory(model) != hooks or not v4.typed_equal(
            controller.snapshot(), initial
        ):
            raise ValueError("Actual_final_hooks_or_whole_weights_changed")
        runtime["hook_inventory_restored"] = True
        complete = True
    except BaseException as error:
        failure = {
            "details": v4.safe_failure_details(error),
            "source_traceback": v4.safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime["restoration"] = controller.restoration
            runtime["final_weight_snapshot"] = controller.snapshot()
        runtime.update(failure=failure, elapsed_seconds=time.perf_counter() - started)
        checkpoint("complete" if complete else "failed")
        if model is not None:
            del model
        v4.clear_device_cache()
    summary = evaluate(
        rows,
        attempts,
        asset,
        complete=complete,
        source=source,
        identity=identity,
        weights=weights,
        restored=runtime["restoration"]["passed"],
    )
    if not summary["causal_protocol_gate"]:
        raise ValueError("All_native_LOFO_gates_required_before_DONE")
    print(f"DONE native cat-v4 LOFO24: {len(rows)} collected conditions", flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
