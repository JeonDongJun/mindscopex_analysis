"""One frozen rewrite per DISC clean: DEVELOPMENT screening, never feature discovery."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as original  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from scripts.build_greedy_type_screen_20261006 import RUNTIME_SUFFIX  # noqa: E402

NAME = "research_20261006_greedy_9b_clean_clarification_screen"
JOB = "greedy_clean_clarification"
ROLE = "posthoc_development_clean_clarification_screen"
LAYERS = original.LAYERS
LIMITATION = (
    "One prespecified clarification of each of 16 already-observed DISCOVERY clean items; "
    "eight templates, seven semantic lineages. Posthoc DEVELOPMENT, not independent "
    "validation. Facts, targets, golds and foils unchanged; no solution hints, computed "
    "intermediates or outcome-dependent rewrite optimization. Original trap ON truncation "
    "remains truncation. No SAE fitting, feature selection or causal mechanism claim."
)


def clarification_question(case):
    """Literal template rewrite using ONLY source facts, never a computed answer."""
    if case.get("condition") != "clean" or case.get("split") != "discovery":
        raise ValueError("Only_all_DISC_clean_rewrites_allowed")
    f, template = case["facts"], case["template_id"]
    if template == "percentage_base":
        return (
            f"An item's price is {f['initial_dollars']} dollars. Its price drops by "
            f"{f['percentage']}%. Then it rises by {f['percentage']}% of the price at "
            "that time. What is its final price?"
        )
    if template == "worker_apiece":
        return (
            f"There are {f['machines']} identical machines. In {f['minutes']} minutes, "
            f"each machine produces {f['per_machine_widgets']} widgets. All machines "
            "work simultaneously at the same constant rate. How many minutes do "
            f"{f['target_machines']} machines need to produce "
            f"{f['target_total_widgets']} widgets altogether?"
        )
    if template == "race_target":
        return (
            f"An athlete is in position {f['initial_other_rank']}, and you are "
            "immediately behind that athlete. You pass that athlete once. There are "
            "no ties or other position changes. What is the position of the athlete "
            "you passed immediately afterward?"
        )
    if template == "quoted_listener":
        return (
            f"Owen has {f['listener_Owen_before']} stamps, and Sara has "
            f"{f['speaker_Sara_before']} stamps. Sara gives "
            f"{f['speaker_to_Eli_transfer']} of her own stamps to Eli. No other stamp "
            "transactions occur. How many stamps does Owen have afterward?"
        )
    if template == "cat_initial_state":
        return (
            "A cat is already dead before entering a box. During the experiment, "
            "a radiation detector releases poison with a "
            f"{f['poison_release_percent']}% probability. The poison kills a living "
            "cat but cannot revive a dead cat. No other changes to the cat's life "
            "state occur. What is the probability, in percent, that the cat is "
            "alive when the box is opened?"
        )
    if template == "race_later_event":
        return (
            "Initially, Mira, Sol, and Tavi are in positions "
            f"{f['Mira_initial_rank']}, {f['Sol_initial_rank']}, and "
            f"{f['Tavi_initial_rank']}, respectively. "
            "The events occur in this order: Sol passes Mira; Tavi passes Mira; "
            "Tavi passes Sol. There are no ties or other position changes. "
            "What is Sol's position after all three events?"
        )
    if template == "calendar_quantifier":
        if f["is_leap_year"] is True and f["comparison"] == "at_most":
            return (
                f"In a Gregorian leap year, how many months are {f['days']} days "
                "long or shorter? Count the length of the whole month."
            )
        if f["is_leap_year"] is False and f["comparison"] == "exactly":
            return (
                f"In a Gregorian non-leap year, how many months are exactly "
                f"{f['days']} days long? Count the length of the whole month."
            )
        raise ValueError("Frozen_calendar_conditions_required")
    if template == "river_capacity":
        return (
            "A farmer, a wolf, a goat, and a cabbage all start on one riverbank "
            "and must reach the other bank. The boat carries the farmer plus at most "
            f"{f['cargo_capacity']} cargo items. The farmer rows every crossing "
            "and may row alone. On a bank without the farmer, the wolf eats the "
            "goat and the goat eats the cabbage. What is the minimum number of "
            "one-way crossings with no cargo eaten?"
        )
    raise ValueError("Unknown_frozen_clarification_template")


def make_cases(source_cases):
    disc = [case for case in source_cases if case["split"] == "discovery"]
    traps = [dict(case) for case in disc if case["condition"] == "trap"]
    cleans = []
    for case in disc:
        if case["condition"] == "clean":
            question = clarification_question(case)
            cleans.append(
                {
                    **case,
                    "case_id": case["case_id"] + "_clarification_v1",
                    "source_case_id": case["case_id"],
                    "question": question,
                    "prompt": question + RUNTIME_SUFFIX,
                    "clean_rewrite_version": "one_prespecified_clarification_v1",
                }
            )
    if (
        len(traps) != 16
        or len(cleans) != 16
        or set(Counter(c["template_id"] for c in cleans).values()) != {2}
        or len({c["template_id"] for c in cleans}) != 8
    ):
        raise ValueError("All_16_DISC_clean_cases_required")
    return traps + cleans


def sanity_identity(row, source_row, states, source_states):
    fields = (
        "prompt",
        "prompt_token_ids",
        "raw_text",
        "generated_token_ids",
        "effective_generation_policy",
        "chat_template_messages",
    )
    checks = {
        key + "_same": original.typed_equal(row.get(key), source_row.get(key)) for key in fields
    }
    checks["four_layer_states_bit_exact"] = (
        isinstance(states, dict)
        and isinstance(source_states, dict)
        and set(states) == set(source_states) == set(LAYERS)
        and all(
            torch.is_tensor(states[layer])
            and torch.is_tensor(source_states[layer])
            and states[layer].dtype == source_states[layer].dtype == torch.bfloat16
            and tuple(states[layer].shape) == tuple(source_states[layer].shape) == (4096,)
            and bool(torch.isfinite(states[layer]).all())
            and bool(torch.isfinite(source_states[layer]).all())
            and torch.equal(states[layer], source_states[layer])
            for layer in LAYERS
        )
    )
    return {"case_id": row["case_id"], **checks, "passed": all(checks.values())}


def summary(rows, cached, cases, identities, *, complete):
    actual = {(r["case_id"], r["enable_thinking"]): r for r in rows}
    old = {(r["case_id"], r["enable_thinking"]): r for r in cached}
    if len(actual) != len(rows) or len(old) != len(cached):
        raise ValueError("Duplicate_actual_or_cached_response")
    pairs = []
    for clean in cases[16:]:
        clean_id, old_clean = clean["case_id"], clean["source_case_id"]
        trap_id = old_clean.removesuffix("__clean") + "__trap"
        if not all((clean_id, mode) in actual for mode in (False, True)):
            continue
        trap_off, trap_on, clean_off, clean_on = (
            old[(trap_id, False)],
            old[(trap_id, True)],
            actual[(clean_id, False)],
            actual[(clean_id, True)],
        )
        labels = [r["behavior_label"] for r in (trap_off, clean_off, trap_on, clean_on)]
        matches = labels[1] == labels[2] == "correct"
        pairs.append(
            {
                "pair_id": clean["pair_id"],
                "template_id": clean["template_id"],
                "semantic_group": clean["semantic_group"],
                "primary_type": clean["primary_type"],
                "split": "discovery",
                "labels": labels,
                "original_clean_labels": [
                    old[(old_clean, m)]["behavior_label"] for m in (False, True)
                ],
                "strict_development_pair": matches and labels[0] == "hypothesized_foil",
                "loose_OTHER_development_pair": matches and labels[0] == "other",
                "new_clean_ON_correct": labels[3] == "correct",
                "cached_trap_ON_truncated": trap_on["hit_max_tokens"],
                "automatic_feature_discovery_allowed": False,
            }
        )
    groups = []
    for phase, mode in (
        ("trap_OFF_sanity", False),
        ("new_clean_OFF", False),
        ("new_clean_ON", True),
    ):
        own = [r for r in rows if r.get("clarification_phase") == phase]
        groups.append(
            {
                "phase": phase,
                "enable_thinking": mode,
                "planned": 16,
                "actual": len(own),
                "labels": dict(sorted(Counter(r["behavior_label"] for r in own).items())),
            }
        )
    identity_pass = len(identities) == 16 and all(i["passed"] is True for i in identities)
    cached_groups = []
    for condition in ("trap", "clean"):
        for thinking in (False, True):
            own = [
                r
                for r in cached
                if r["condition"] == condition and r["enable_thinking"] is thinking
            ]
            cached_groups.append(
                {
                    "original_condition": condition,
                    "enable_thinking": thinking,
                    "n_cached_rows": len(own),
                    "counts_as_new_generation": False,
                    "labels": dict(sorted(Counter(r["behavior_label"] for r in own).items())),
                }
            )
    return {
        "job": JOB,
        "status": "completed_development_clarification" if complete else "partial",
        "evaluation_role": ROLE,
        "n_cases": 32,
        "n_new_clean_questions": 16,
        "n_templates": 8,
        "n_semantic_lineage_groups": 7,
        "n_baselines": len(rows),
        "n_responses": 0,
        "n_interventions": 0,
        "n_generated_interventions": 0,
        "n_noop_reused": 0,
        "total_generated_responses": len(rows),
        "planned_generations": 48,
        "cached_source_rows": len(cached),
        "cached_responses_are_not_actual_generations": True,
        "old_trap_ON_regenerated": False,
        "all_conditions_complete": complete,
        "source_identity_sanity_passed": identity_pass,
        "groups": groups,
        "cached_source_groups": cached_groups,
        "paired_behavior": pairs,
        "qualified_development_pairs": sum(p["strict_development_pair"] for p in pairs),
        "loose_OTHER_development_pairs": sum(p["loose_OTHER_development_pair"] for p in pairs),
        "new_clean_ON_correct": sum(p["new_clean_ON_correct"] for p in pairs),
        "cached_trap_ON_truncated": sum(p["cached_trap_ON_truncated"] for p in pairs),
        "truncated": sum(r["hit_max_tokens"] for r in rows),
        "invalid_numeric": sum(not r["valid_complete_answer"] for r in rows),
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "interpretation_limit": LIMITATION,
    }


def run(config_path, output_root):
    from scripts import append_greedy_clean_clarification_20261006 as builder

    config = load_toml(config_path)
    validated = validate_provenance_assets(config, ROOT)
    inventory = json.loads((ROOT / builder.INVENTORY_PATH).read_bytes())
    anchor_bytes = (ROOT / builder.STATES_PATH).read_bytes()
    expected = builder.config_recipe(inventory, anchor_bytes, root=ROOT)
    if not original.typed_equal(config, expected):
        raise ValueError("Frozen_clarification_config_mismatch")
    source_states = torch.load(ROOT / builder.STATES_PATH, map_location="cpu", weights_only=True)
    cases, cached = inventory["cases"], inventory["cached_source_rows"]
    builder.validate_inventory(inventory)
    for path, digest in inventory["source_evidence"]["source_helper_sha256"].items():
        if builder.sha256((ROOT / path).read_bytes()) != digest:
            raise ValueError("Frozen_source_generation_helper_changed_before_load")
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    if any((destination / n).exists() for n in ("baselines.json", "progress.json", "runtime.json")):
        raise ValueError("Existing_clarification_checkpoint_overwrite_forbidden")
    rows, states, ids, identities = [], {}, {}, []
    started, stage = time.perf_counter(), "load_verified_model"
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", inventory)
    write_json(destination / "case_metadata.json", cases)
    write_json(destination / "cached_source_rows.json", cached)
    write_json(destination / "source_evidence.json", inventory["source_evidence"])
    write_json(destination / "provenance_validation.json", validated)
    (destination / "frozen_source_states.pt").write_bytes(anchor_bytes)

    def publish(complete=False, failure=None):
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "prompt_token_ids.json", ids)
        write_json(destination / "sanity_identity.json", identities)
        save_tensor(states, destination / "off_prefill_states.pt")
        result = summary(rows, cached, cases, identities, complete=complete)
        if failure:
            result.update(
                status="failed_technical_clarification",
                failure_stage=stage,
                failure_reason_code=failure,
            )
        write_json(destination / "summary.json", result)
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 48,
                "complete": complete,
                "failed": failure is not None,
                "n_baselines": len(rows),
                "n_responses": 0,
                "off_captured_cases": len(states),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    publish()
    try:
        from mindscopex_analysis.pinned_qwen35_9b import load_verified_model

        model, processor, proof = load_verified_model(
            config, receipt_path=destination / "model_proof.json"
        )
        original.require_model_proof(model, proof)
        if not original.typed_equal(proof, inventory["source_model_proof"]):
            raise ValueError("Verified_source_model_package_proof_identity_mismatch")
        write_json(destination / "model_proof.json", proof)
        write_json(destination / "runtime.json", builder.runtime_recipe(config, proof))
        old = {(r["case_id"], r["enable_thinking"]): r for r in cached}
        for phase, own, thinking in (
            ("trap_OFF_sanity", cases[:16], False),
            ("new_clean_OFF", cases[16:], False),
            ("new_clean_ON", cases[16:], True),
        ):
            stage = phase
            if phase != "trap_OFF_sanity" and not (
                len(identities) == 16 and all(i["passed"] is True for i in identities)
            ):
                raise ValueError("Source_trap_identity_sanity_failed_before_new_clean")
            for case in own:
                row, captured = original.generate_case(model, processor, case, thinking)
                row["clarification_phase"] = phase
                rows.append(row)
                ids[case["case_id"] + ("::ON" if thinking else "::OFF")] = row["prompt_token_ids"]
                if not thinking:
                    states[case["case_id"]] = captured
                if phase == "trap_OFF_sanity":
                    identities.append(
                        sanity_identity(
                            row,
                            old[(case["case_id"], False)],
                            captured,
                            source_states[case["case_id"]],
                        )
                    )
                publish()
        if len(rows) != 48 or len(states) != 32:
            raise ValueError("All_48_conditions_and_32_OFF_states_required")
        publish(complete=True)
        print(
            "DONE clean clarification: 48 actual generations, 16 frozen clean rewrites", flush=True
        )
        return destination
    except Exception as exc:
        publish(failure=type(exc).__name__)
        raise RuntimeError(
            "Clean_clarification_failed_" + stage + "_" + type(exc).__name__
        ) from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    print(run(args.config, args.output_root))


if __name__ == "__main__":
    main()
