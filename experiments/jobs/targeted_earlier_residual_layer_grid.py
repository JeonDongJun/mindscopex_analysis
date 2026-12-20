"""One-load, paired last-token residual grid; no SAE or replay of completed sites."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_whole_clean_residual_patch as frozen  # noqa: E402
from experiments.jobs.sae_precision_bridge import PrecisionController, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402

base = frozen.base
JOB = "targeted_earlier_residual_layer_grid"
PREFIX = "research_20261007_earlier_residual_layer_grid_"
ROLE = "DISC_transport02_earlier_last_prompt_residual_grid_alpha1"
LAYERS = (0, 7, 15, 23, 31, 39)
HISTORICAL = (47, 55, 63)
CAPTURE = (*LAYERS, *HISTORICAL)
ARMS = frozen.ARMS[1:]
LIMIT = frozen.LIMIT + (
    " New sites are prospectively fixed to 0/7/15/23/31/39 after earlier negative "
    "47/55 results and a direct L63 readout control. The completed 47/55/63 "
    "interventions are references only: zero new calls at those sites. Two shared "
    "actual baselines capture all nine sites once. Site/arm views are not new "
    "questions. Each site's identity hook is tested by an actual call; subsequent "
    "identical BF16 posts at that same site are aliases, not repeated generations. "
    "A donor-identical layer0 state is a no-op, not a rescued case. This is a sampled "
    "single-last-token causal grid, not all-layer maximum influence or feature discovery."
)


def checked_layer(layer):
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("Prespecified_earlier_integer_layer_required")
    return layer


def isolated_function(function, bindings):
    result = FunctionType(
        function.__code__,
        {**function.__globals__, **bindings},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    result.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    return result


observe_applied = contextmanager(
    isolated_function(
        frozen.own.observe_own_applied_prefill.__wrapped__, {"checked_layer": checked_layer}
    )
)
native_single = isolated_function(
    frozen.own.generate_native,
    {
        "checked_layer": checked_layer,
        "observe_own_applied_prefill": observe_applied,
        "ROLE": ROLE,
    },
)


def arm_key(layer, arm):
    checked_layer(layer)
    if arm not in ARMS:
        raise ValueError("Fixed_alpha1_identity_donor_RD3_arm_required")
    return f"L{layer:02}_{arm}"


def planned_attempts(cases):
    return [
        {"case_id": c["case_id"], "arm": "shared_baseline", "status": "not_run"} for c in cases
    ] + [
        {
            "case_id": c["case_id"],
            "arm": arm_key(layer, arm),
            "site_arm": arm,
            "layer_zero_based": layer,
            "status": "not_run",
        }
        for layer in LAYERS
        for c in cases
        for arm in ARMS
    ]


def generate_baseline(model, processor, case):
    before = base.hook_inventory(model)
    inputs, _, _ = base.native.native.strict_chat_inputs(processor, case["prompt"], False)
    with prefill_state_hook(
        model,
        CAPTURE,
        prompt_length=len(inputs["input_ids"][0]),
        block_path_template=base.native.native.BLOCK,
    ) as trace:
        row, captured = base.native.generate_case(model, processor, case, False, base.MODEL)
    if trace.calls != {layer: 1 for layer in CAPTURE} or base.hook_inventory(model) != before:
        raise ValueError("Every_new_and_historical_site_exactly_once_with_hook_cleanup_required")
    states = {layer: base.checked_vector(trace.vectors[layer], torch.bfloat16) for layer in CAPTURE}
    row.update(
        arm="shared_baseline",
        condition_key=case["case_id"] + ":shared_baseline",
        evaluation_role=ROLE,
        shared_baseline_layers=list(CAPTURE),
        shared_prefill_calls={str(k): v for k, v in trace.calls.items()},
        shared_h0_sha256={str(k): tensor_digest(v) for k, v in states.items()},
    )
    return row, {"states": states, "head_input": captured["head_input"]}


def generate_site(model, processor, case, *, layer, arm, replacement):
    key = arm_key(layer, arm)
    row, captured = native_single(
        model, processor, case, layer=layer, arm=key, replacement=replacement
    )
    row["site_arm"] = arm
    return row, captured


def baseline_view(row, states, layer):
    h0 = states[layer]
    return {**row, "h0_sha256": tensor_digest(h0), "observed_post_sha256": tensor_digest(h0)}


def alias_row(source, *, layer, arm, geometry):
    if source["generation_calls"] != 1:
        raise ValueError("Alias_must_point_directly_to_actual_same_site_generation")
    row = copy.deepcopy(source)
    row.update(
        arm=arm_key(layer, arm),
        site_arm=arm,
        condition_key=source["case_id"] + ":" + arm_key(layer, arm),
        generation_calls=0,
        alias_of_condition_key=source["condition_key"],
        control_geometry=geometry,
    )
    return row


def evaluate(rows, attempts, *, complete, identity, source, weights, restoration):
    available = {r["condition_key"]: r for r in rows}
    strata = []
    for attempt in attempts:
        if attempt["arm"] == "shared_baseline":
            continue
        row = available.get(attempt["case_id"] + ":" + attempt["arm"])
        strata.append(
            {
                "case_id": attempt["case_id"],
                "layer_zero_based": attempt["layer_zero_based"],
                "arm": attempt["site_arm"],
                "status": attempt["status"],
                "answer": row["answer"] if row else None,
                "answer_label": row["answer_label"] if row else "unavailable",
                "actual_edit_l2": row["actual_edit_l2"] if row else None,
                "quantized_noop": row["actual_edit_l2"] == 0 if row else None,
                "actual_generation_calls": row["generation_calls"] if row else 0,
            }
        )
    technical = bool(
        complete
        and len(attempts) == 62
        and all(a["status"] in {"completed", "aliased", "unavailable"} for a in attempts)
    )
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "causal_protocol_gate": bool(technical and identity and source and weights and restoration),
        "identity_passed": bool(identity),
        "source_replay_passed": bool(source),
        "source_weight_identity_passed": bool(weights),
        "restoration_passed": bool(restoration),
        "n_unique_inputs": 2,
        "n_shared_baselines": 2,
        "n_site_views": 12,
        "n_planned_conditions": 62,
        "n_generated_conditions": sum(r["generation_calls"] for r in rows),
        "n_aliased_conditions": sum(a["status"] == "aliased" for a in attempts),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "layers_zero_based": list(LAYERS),
        "completed_reference_sites": list(HISTORICAL),
        "completed_site_regeneration_calls": 0,
        "alpha": 1.0,
        "SAE_loaded": False,
        "feature_selection_allowed": False,
        "maximum_layer_influence_established": False,
        "independent_final_validation": False,
        "strata": strata,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import prepare_targeted_earlier_residual_layer_grid_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / asset["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_grid_output_overwrite_forbidden")
    rows, attempts = [], planned_attempts(asset["cases"])
    states, heads, pre, post, frozen_posts, receipts = {}, {}, {}, {}, {}, {}
    model, controller = None, None
    completed, identity, source, weights = False, True, False, False
    runtime = {"evaluation_role": ROLE, "SAE_loaded": False, "restoration": {"passed": False}}
    started = time.perf_counter()
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
        ("provenance_validation.json", provenance),
    ):
        atomic_json(destination / name, value)
    save_tensor(anchors, destination / "source_anchors.pt")

    def checkpoint(stage):
        values = {
            "response_ledger.json": rows,
            "attempt_ledger.json": attempts,
            "baselines.json": [r for r in rows if r["arm"] == "shared_baseline"],
            "responses.json": [r for r in rows if r["arm"] != "shared_baseline"],
            "runtime.json": runtime,
            "control_receipts.json": receipts,
            "summary.json": evaluate(
                rows,
                attempts,
                complete=completed,
                identity=identity,
                source=source,
                weights=weights,
                restoration=runtime["restoration"]["passed"],
            ),
            "progress.json": {
                "stage": stage,
                "total": 62,
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "elapsed_seconds": time.perf_counter() - started,
            },
        }
        for name, value in values.items():
            atomic_json(destination / name, value)
        for name, value in (
            ("baseline_states.pt", states),
            ("head_inputs.pt", heads),
            ("captured_states.pt", pre),
            ("applied_states.pt", post),
            ("frozen_posts.pt", frozen_posts),
        ):
            save_tensor(value, destination / name)

    checkpoint("model_load")
    try:
        model, processor, proof = base.native.load_model(config, asset["model_manifest"])
        controller = PrecisionController(model)
        initial, hooks = controller.snapshot(), base.hook_inventory(model)
        if not typed_equal(initial, asset["source_named_weight_snapshot"]):
            raise ValueError("Exact_whole_named_source_weights_required")
        builder.frozen.old.verify_source_model(proof, asset)
        weights = True
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            head_precision_cross_performed=False,
            source_weight_identity_passed=True,
        )
        atomic_json(destination / "model_proof.json", proof)
        for case in asset["cases"]:
            cid = case["case_id"]
            row, captured = generate_baseline(model, processor, case)
            builder.verify_shared_baseline(row, captured, asset, anchors)
            rows.append(row)
            states[cid] = captured["states"]
            heads[row["condition_key"]] = captured["head_input"]
            next(a for a in attempts if a["case_id"] == cid and a["arm"] == "shared_baseline")[
                "status"
            ] = "completed"
            checkpoint("two_shared_baselines_before_edits")
        source = True
        baselines = {r["case_id"]: r for r in rows}
        for layer in LAYERS:
            frozen_posts[layer], receipts[layer] = {}, {}
            for case in asset["cases"]:
                cid = case["case_id"]
                donor = asset["donor_case_ids"][cid]
                frozen_posts[layer][cid], receipts[layer][cid] = frozen.make_posts(
                    states[cid][layer],
                    states[donor][layer],
                    anchors["RD_directions"],
                    donor_case_id=donor,
                )
        checkpoint("all_physical_posts_fixed_before_grid")
        for layer in LAYERS:
            for case in asset["cases"]:
                cid = case["case_id"]
                actual_at_site = []
                for arm in ARMS:
                    attempt = next(
                        a
                        for a in attempts
                        if a.get("layer_zero_based") == layer
                        and a["case_id"] == cid
                        and a["site_arm"] == arm
                    )
                    geometry = receipts[layer][cid][arm]
                    replacement = frozen_posts[layer][cid][arm]
                    attempt["control_geometry"] = geometry
                    if not geometry["available"]:
                        attempt["status"] = "unavailable"
                        checkpoint("grid")
                        continue
                    equal_source = next(
                        (
                            r
                            for r in actual_at_site
                            if torch.equal(post[r["condition_key"]], replacement)
                        ),
                        None,
                    )
                    if arm != "identity" and equal_source is not None:
                        row = alias_row(equal_source, layer=layer, arm=arm, geometry=geometry)
                        captured = {
                            "h0": pre[equal_source["condition_key"]],
                            "actual": post[equal_source["condition_key"]],
                            "head_input": heads[equal_source["condition_key"]],
                        }
                        attempt["status"] = "aliased"
                    else:
                        row, captured = generate_site(
                            model, processor, case, layer=layer, arm=arm, replacement=replacement
                        )
                        row["control_geometry"] = geometry
                        actual_at_site.append(row)
                        attempt["status"] = "completed"
                    if not torch.equal(captured["h0"], states[cid][layer]):
                        source = False
                        raise ValueError("Current_recipient_own_site_h0_changed")
                    if arm == "identity":
                        frozen.verify_identity(
                            row,
                            captured,
                            baseline_view(baselines[cid], states[cid], layer),
                            heads[cid + ":shared_baseline"],
                        )
                    key = row["condition_key"]
                    pre[key], post[key], heads[key] = (
                        captured["h0"],
                        captured["actual"],
                        captured["head_input"],
                    )
                    rows.append(row)
                    checkpoint("grid")
        if base.hook_inventory(model) != hooks or not typed_equal(controller.snapshot(), initial):
            raise ValueError("Final_hooks_or_named_weights_changed")
        completed = True
    except BaseException as error:
        runtime["failure"] = {
            "details": base.safe_failure_details(error),
            "source_traceback": base.safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime["restoration"] = controller.restoration
            runtime["final_weight_snapshot"] = controller.snapshot()
        runtime.update(elapsed_seconds=time.perf_counter() - started)
        checkpoint("complete" if completed else "failed")
        if model is not None:
            del model
        clear_device_cache()
    summary = evaluate(
        rows,
        attempts,
        complete=completed,
        identity=identity,
        source=source,
        weights=weights,
        restoration=runtime["restoration"]["passed"],
    )
    if summary["causal_protocol_gate"] is not True:
        raise ValueError("Complete_grid_protocol_required_before_DONE")
    print(
        f"DONE earlier residual grid: {summary['n_generated_conditions']}/62 actual; "
        f"{summary['n_aliased_conditions']} aliases; "
        f"{summary['n_unavailable_conditions']} unavailable",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
