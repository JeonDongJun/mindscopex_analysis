"""Common OFF behavior and a prespecified paired-state layer grid, never SAE steering."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_earlier_residual_layer_grid as support  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as native  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest, weight_snapshot  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.models import clear_device_cache, find_output_head  # noqa: E402

JOB = "layer_data_causal_screen_20261007"
PREFIX = "research_20261007_layer_data_"
ROLE = "posthoc_known_probes_and_formula_synthetic_paired_state_layer_grid"
LAYERS = (0, 7, 15, 23, 31, 39, 47, 55, 63)
CAPTURE = tuple(range(64))
ARMS = ("identity", "paired_state", *(f"RD_{seed}" for seed in support.frozen.SEEDS))
LIMIT = (
    "Common question bytes for four pinned Qwen3.5 sizes. Native BF16 OFF64 greedy42 once; "
    "no reasoning-solvability claim, sampled retries, SAE, J-Lens fit or optimal-layer claim. "
    "27B captures all64 last-prompt states once and intervenes at nine fixed sites, not all64. "
    "Known probes were selected posthoc; fresh same-family parameter variants are not "
    "independent semantic families. All fixed grid members run regardless of baseline outcome. "
    "Trap receives exact clean BF16 last-token state; clean receives trap state as a reverse "
    "sensitivity test, not a claimed corrective policy. CF receives the paired clean-minus-trap "
    "delta on its own state; numeric controls receive that same delta per selected unit. "
    "Only one layer/last prompt token is edited; earlier tokens and attention/recurrent history "
    "are not transferred. RD3 match the realized recipient physical edit norm, not semantics. "
    "L63 is a direct-readout control. An upstream rescue does not identify a trap feature. "
    "Inactive, wrong, invalid, unavailable, truncated and preserved-correct outcomes stay visible. "
    "Equal BF16 states may alias only actual same-case same-layer calls. Initial/final named "
    "weights prove continuity of this run, not historical consumed-file identity."
)


def checked_layer(layer):
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("Exact_prespecified_coarse_layer_required")
    return layer


observe_applied = support.contextmanager(
    support.isolated_function(
        support.frozen.own.observe_own_applied_prefill.__wrapped__,
        {"checked_layer": checked_layer},
    )
)
generate_site = support.isolated_function(
    support.frozen.own.generate_native,
    {"checked_layer": checked_layer, "observe_own_applied_prefill": observe_applied, "ROLE": ROLE},
)


def grid_units(cases):
    units = {}
    for case in cases:
        if case.get("coarse_grid_member") is True:
            unit = units.setdefault(case["pair_id"], {})
            if case["condition"] in unit:
                raise ValueError("Duplicate_paired_condition")
            unit[case["condition"]] = case
    if any(
        set(unit) not in ({"trap", "clean"}, {"trap", "clean", "counterfactual"})
        for unit in units.values()
    ):
        raise ValueError("Complete_literal_paired_grid_units_required")
    return units


def control_cases(cases):
    controls = [c for c in cases if c["condition"] == "numeric_control"]
    result = []
    for gold in ("5", "10"):
        found = next((c for c in controls if c["correct_answer"] == gold), None)
        if found is None:
            raise ValueError("Numeric_5_and_10_controls_required")
        result.append(found)
    return result


def planned_attempts(cases, model_id):
    attempts = [
        {
            "case_id": c["case_id"],
            "arm": "baseline",
            "key": c["case_id"] + ":baseline",
            "status": "not_run",
        }
        for c in cases
    ]
    if model_id != native.MODELS["27B"]:
        return attempts
    controls = control_cases(cases)
    for unit_id, unit in grid_units(cases).items():
        recipients = [*unit.values(), *controls]
        for layer in LAYERS:
            for case in recipients:
                for arm in ARMS:
                    attempts.append(
                        {
                            "unit_id": unit_id,
                            "case_id": case["case_id"],
                            "layer_zero_based": layer,
                            "arm": arm,
                            "key": f"{unit_id}|{case['case_id']}|L{layer:02}|{arm}",
                            "status": "not_run",
                        }
                    )
    return attempts


def desired_post(case, unit, layer, baselines):
    own = baselines[case["case_id"]]["residuals"][layer]
    trap = baselines[unit["trap"]["case_id"]]["residuals"][layer]
    clean = baselines[unit["clean"]["case_id"]]["residuals"][layer]
    if case["case_id"] == unit["trap"]["case_id"]:
        return clean.clone(), "exact_clean_state"
    if case["case_id"] == unit["clean"]["case_id"]:
        return trap.clone(), "reverse_exact_trap_state"
    return (own.float() + (clean.float() - trap.float())).to(
        torch.bfloat16
    ), "paired_delta_transfer"


def evaluate(rows, attempts, *, complete, identity, restoration):
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "technical_completed": bool(
            complete
            and all(a["status"] in ("completed", "aliased", "unavailable") for a in attempts)
        ),
        "causal_protocol_gate": bool(
            complete
            and identity
            and restoration
            and all(a["status"] in ("completed", "aliased", "unavailable") for a in attempts)
        ),
        "n_planned_conditions": len(attempts),
        "n_response_conditions": len(rows),
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "n_responses": sum(r["arm"] != "baseline" for r in rows),
        "n_actual_generations": sum(r["generation_calls"] for r in rows),
        "n_aliases": sum(a["status"] == "aliased" for a in attempts),
        "n_unavailable": sum(a["status"] == "unavailable" for a in attempts),
        "identity_passed": identity,
        "restoration_passed": restoration,
        "layers_zero_based": list(LAYERS),
        "SAE_loaded": False,
        "reasoning_solvability_verified": False,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    from scripts import prepare_layer_data_causal_screen_20261007 as builder

    config = load_toml(config_path)
    asset, cases, manifest = builder.load_inputs(config, root=ROOT)
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    startup_receipt = native.startup.validate_startup_directory(destination)
    atomic_json(destination / "startup_validation.json", startup_receipt)
    model_id = config["model"]["id"]
    capture = CAPTURE if model_id == native.MODELS["27B"] else ()
    attempts = planned_attempts(cases, model_id)
    rows, baselines, edited, receipts = [], {}, {}, {}
    runtime = {
        "SAE_loaded": False,
        "head_precision_cross_performed": False,
        "restoration": {"passed": False},
    }
    model = head = initial = hooks = None
    complete, identity = False, True
    started = time.perf_counter()
    for name, value in (
        ("config_snapshot.json", config),
        ("cohort.json", asset),
        ("case_metadata.json", cases),
        ("model_manifest.json", manifest),
    ):
        atomic_json(destination / name, value)

    def publish(stage, force=False):
        atomic_json(
            destination / "progress.json",
            {
                "stage": stage,
                "total": len(attempts),
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        # Bound I/O: FULL tensors every 20 slots and on failure/completion.
        if not force and len(rows) % 20:
            return
        public_receipts = {
            "|".join(map(str, k)): {"geometry": v["geometry"], "kind": v["kind"]}
            for k, v in receipts.items()
        }
        for name, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("control_receipts.json", public_receipts),
            ("runtime.json", runtime),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
            (
                "summary.json",
                evaluate(
                    rows,
                    attempts,
                    complete=complete,
                    identity=identity,
                    restoration=runtime["restoration"]["passed"],
                ),
            ),
        ):
            atomic_json(destination / name, value)
        save_tensor(baselines, destination / "prefill_states.pt")
        save_tensor(edited, destination / "edited_states.pt")

    publish("model_load", True)
    try:
        model, processor, proof = native.load_model(config, manifest)
        _, head = find_output_head(model)
        initial = weight_snapshot(model, head)
        hooks = support.base.hook_inventory(model)
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            initial_hook_inventory=hooks,
            head_dtype_modified=False,
        )
        atomic_json(destination / "model_proof.json", proof)
        for case in cases:
            row, state = native.generate_case(model, processor, case, False, model_id, capture)
            row.update(
                arm="baseline", condition_key=case["case_id"] + ":baseline", evaluation_role=ROLE
            )
            baselines[case["case_id"]] = state
            rows.append(row)
            next(a for a in attempts if a["key"] == row["condition_key"])["status"] = "completed"
            publish("OFF_baselines")
        publish("OFF_baselines_complete", True)
        lookup = {c["case_id"]: c for c in cases}
        baseline_rows = {r["case_id"]: r for r in rows}
        units = grid_units(cases)
        directions = builder.random_directions(manifest["hidden_size"])
        actual, actual_identity = {}, {}
        for attempt in attempts:
            if attempt["arm"] == "baseline":
                continue
            cid, layer, arm, uid = (
                attempt[k] for k in ("case_id", "layer_zero_based", "arm", "unit_id")
            )
            case, unit = lookup[cid], units[uid]
            h0 = baselines[cid]["residuals"][layer]
            desired, kind = desired_post(case, unit, layer, baselines)
            cache_key = uid, cid, layer
            if cache_key not in receipts:
                posts, geometry = support.frozen.make_posts(
                    h0, desired, directions, donor_case_id=uid + ":" + kind
                )
                receipts[cache_key] = {"posts": posts, "geometry": geometry, "kind": kind}
            entry = receipts[cache_key]
            source_arm = "opposite_pair_state" if arm == "paired_state" else arm
            replacement = entry["posts"][source_arm]
            geometry = entry["geometry"][source_arm]
            attempt["control_geometry"] = geometry
            if not geometry["available"]:
                attempt["status"] = "unavailable"
                publish("coarse_grid")
                continue
            signature = cid, layer, tensor_digest(replacement)
            parent = (actual_identity if arm == "identity" else actual).get(signature)
            if parent is not None:
                row = copy.deepcopy(parent)
                row.update(generation_calls=0, alias_of_condition_key=parent["condition_key"])
                state = edited[parent["condition_key"]]
                attempt["status"] = "aliased"
            else:
                row, state = generate_site(
                    model, processor, case, layer=layer, arm=arm, replacement=replacement
                )
                if not torch.equal(state["h0"], h0):
                    raise ValueError("Recipient_own_prefill_changed_before_edit")
                attempt["status"] = "completed"
            if arm == "identity":
                before = baseline_rows[cid]
                if any(
                    not typed_equal(row[k], before[k])
                    for k in (
                        "raw_text",
                        "generated_token_ids",
                        "prompt_token_ids",
                        "first_head_logits",
                    )
                ) or not torch.equal(state["head_input"], baselines[cid]["head_input"]):
                    identity = False
                    raise ValueError("Actual_identity_did_not_reproduce_baseline")
            row.update(
                arm=arm,
                unit_id=uid,
                condition_key=attempt["key"],
                layer_zero_based=layer,
                intervention_kind=entry["kind"],
                control_geometry=geometry,
                evaluation_role=ROLE,
            )
            edited[attempt["key"]] = state
            rows.append(row)
            if row["generation_calls"] == 1:
                actual[signature] = row
                if arm == "identity":
                    actual_identity[signature] = row
            publish("coarse_grid")
        if support.base.hook_inventory(model) != hooks:
            raise ValueError("Model_hook_inventory_changed")
        complete = True
    except BaseException as error:
        runtime["failure"] = {
            "type": type(error).__name__,
            "details": support.base.safe_failure_details(error),
        }
        raise
    finally:
        if initial is not None:
            try:
                final = weight_snapshot(model, head)
                final_hooks = support.base.hook_inventory(model)
                runtime["final_weight_snapshot"] = final
                runtime["final_hook_inventory"] = final_hooks
                runtime["restoration"] = {
                    "attempted": False,
                    "weight_modification_performed": False,
                    "passed": typed_equal(initial, final) and typed_equal(hooks, final_hooks),
                    "snapshot": final,
                }
            except BaseException as error:
                # Preserve generation/checkpoint evidence even if the final device
                # audit fails; this must never be converted into a successful DONE.
                runtime["continuity_audit_failure"] = {
                    "type": type(error).__name__,
                    "details": support.base.safe_failure_details(error),
                }
        runtime["elapsed_seconds"] = time.perf_counter() - started
        publish("complete" if complete else "failed", True)
        if model is not None:
            del model
        clear_device_cache()
    summary = evaluate(
        rows,
        attempts,
        complete=complete,
        identity=identity,
        restoration=runtime["restoration"]["passed"],
    )
    if summary["causal_protocol_gate"] is not True:
        raise ValueError("Complete_native_protocol_required_before_DONE")
    print(
        f"DONE layer data screen: {summary['n_actual_generations']}/{len(attempts)} actual; "
        f"{summary['n_aliases']} aliases; {summary['n_unavailable']} unavailable",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
