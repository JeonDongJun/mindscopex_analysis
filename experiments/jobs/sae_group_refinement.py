"""Refine a frozen SAE suppression group with single and leave-one-out tests.

The fixed contrast contains source clean information. Confirmation seeds are
disjoint, but the source and diagnostic paraphrases are development examples.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.free_generation_layer_patching import load_pairs, write_json  # noqa: E402
from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_controls,
    numeric_response_row,
    strict_numeric_output,
)
from experiments.jobs.sae_causal_screen import transfer_probes  # noqa: E402
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import (  # noqa: E402
    norm_matched_random_state,
    prefill_state_hook,
)
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
)
from mindscopex_analysis.qwen_scope import load_qwen_scope_sae  # noqa: E402


def refinement_vectors(members, decoder):
    """Use exactly the same individual amplitude in group, single and LOO arms."""
    if not members or len({int(m["feature_id"]) for m in members}) != len(members):
        raise ValueError("Nonempty unique frozen members required")
    vectors = {}
    for member in members:
        feature, delta = int(member["feature_id"]), float(member["activation_delta"])
        if delta >= 0 or not torch.isfinite(torch.tensor(delta)):
            raise ValueError("Frozen suppression deltas must be finite and negative")
        vectors[feature] = delta * decoder[:, feature].float()
    group = torch.stack(list(vectors.values())).sum(0)
    arms = {"group_full": group, "group_half": group * 0.5}
    for feature, delta in vectors.items():
        arms[f"single_{feature}"] = delta
        arms[f"leave_out_{feature}"] = group - delta
    ranked = sorted(vectors, key=lambda f: (-float(vectors[f].norm()), f))
    for k in (1, 2, 4, 8, 16, 24, 32):
        if k < len(ranked):
            arms[f"magnitude_top_{k}"] = torch.stack([vectors[f] for f in ranked[:k]]).sum(0)
    mid = len(ranked) // 2
    arms["magnitude_upper_half"] = torch.stack([vectors[f] for f in ranked[:mid]]).sum(0)
    arms["magnitude_lower_half"] = torch.stack([vectors[f] for f in ranked[mid:]]).sum(0)
    return arms, vectors


def select_refinements(rows, members, limit):
    """Rank discovery-only causal changes, retaining unpromising null results."""
    discovery = [r for r in rows if r["phase"] == "discovery"]
    full_correct = sum(
        r["answer_label"] == "correct" for r in discovery if r["arm"] == "group_full"
    )
    scored = []
    for member in members:
        feature = int(member["feature_id"])
        singles = [r for r in discovery if r["arm"] == f"single_{feature}"]
        omitted = [r for r in discovery if r["arm"] == f"leave_out_{feature}"]
        rescue = sum(
            (r["answer_label"] == "correct") - (r["baseline_label"] == "correct") for r in singles
        )
        necessity = full_correct - sum(r["answer_label"] == "correct" for r in omitted)
        scored.append(
            {
                "feature_id": feature,
                "single_correct_gain": rescue,
                "group_correct_lost_when_omitted": necessity,
                "score": max(rescue, necessity),
                "activation_delta": member["activation_delta"],
            }
        )
    scored.sort(key=lambda x: (-x["score"], -x["single_correct_gain"], x["feature_id"]))
    selected = [x for x in scored if x["score"] > 0][:limit]
    return selected, scored


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phase"], row["case_id"], row["arm"])].append(row)
    return [
        {
            "phase": phase,
            "case_id": case,
            "arm": arm,
            "n": len(group),
            "baseline_correct": sum(r["baseline_label"] == "correct" for r in group),
            "correct": sum(r["answer_label"] == "correct" for r in group),
            "lure": sum(r["answer_label"] == "lure" for r in group),
            "lure_to_correct": sum(
                r["baseline_label"] == "lure" and r["answer_label"] == "correct" for r in group
            ),
            "correct_to_wrong": sum(
                r["baseline_label"] == "correct" and r["answer_label"] != "correct" for r in group
            ),
            "invalid_numeric": sum(not r["strict_numeric_output"] for r in group),
            "raw_think_tags": sum(
                "<think>" in r["raw_text"] or "</think>" in r["raw_text"] for r in group
            ),
            "truncated": sum(r["hit_max_tokens"] for r in group),
            "elapsed_seconds": sum(r["elapsed_seconds"] for r in group),
        }
        for (phase, case, arm), group in groups.items()
    ]


def run(config_path, output_root):
    config = load_toml(config_path)
    pairs = load_pairs(config)
    cfg, gen, sae_cfg = (table(config, name) for name in ("model", "generation", "sae"))
    frozen = json.loads((ROOT / str(sae_cfg["frozen_members_path"])).read_text(encoding="utf-8"))
    layer = int(cfg["layer"])
    if (
        layer != frozen["layer"]
        or cfg["id"] != frozen["model_id"]
        or sae_cfg["repo_id"] != frozen["sae_repo_id"]
    ):
        raise ValueError("Frozen features must match model, layer and SAE")
    source = next((trap for trap, _ in pairs if trap.case_id == frozen["source_case"]), None)
    if source is None:
        raise ValueError("Frozen source case missing from configured pairs")
    discovery_seeds = list(gen["discovery_seeds"])
    confirmation_seeds = list(gen["confirmation_seeds"])
    seeds = discovery_seeds + confirmation_seeds
    if not discovery_seeds or not confirmation_seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Unique disjoint nonempty discovery and confirmation seeds required")
    cases = [case for pair in pairs for case in pair] + transfer_probes()[0] + numeric_controls()
    destination = output_root / run_name(config)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "frozen_group.json", frozen)
    started = time.perf_counter()
    dtype = str(cfg.get("dtype", "auto"))
    model, tokenizer = load_qwen_text_generation_model(
        str(cfg["id"]),
        dtype=recommended_dtype_name() if dtype == "auto" else dtype,
        device_map=cfg.get("device_map", "auto"),
    )
    load_seconds = time.perf_counter() - started
    states, lengths, baseline, rows = {}, {}, {}, []
    block = str(cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    try:
        model.eval()
        write_json(
            destination / "runtime.json",
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "model_revision": getattr(model.config, "_commit_hash", None),
            },
        )

        def generate(case, seed):
            return numeric_response_row(
                generate_qwen_text_response(
                    model,
                    tokenizer,
                    case,
                    model_id=str(cfg["id"]),
                    enable_thinking=False,
                    system_prompt=str(gen["system_prompt"]),
                    max_new_tokens=int(gen["max_new_tokens"]),
                    do_sample=True,
                    seed=seed,
                )
            )

        for case in cases:
            inputs = prepare_qwen_inputs(
                tokenizer,
                case.prompt,
                system_prompt=str(gen["system_prompt"]),
                enable_thinking=False,
                use_chat_template=True,
            )
            lengths[case.case_id] = inputs["input_ids"].shape[1]
            for seed in seeds:
                if seed == seeds[0]:
                    with prefill_state_hook(
                        model,
                        [layer],
                        prompt_length=lengths[case.case_id],
                        block_path_template=block,
                    ) as trace:
                        baseline[(case.case_id, seed)] = generate(case, seed)
                    states[case.case_id] = trace.vectors[layer]
                else:
                    baseline[(case.case_id, seed)] = generate(case, seed)
            write_json(destination / "baselines.json", list(baseline.values()))
        torch.save(states, destination / "states.pt")
        sae = load_qwen_scope_sae(str(sae_cfg["repo_id"]), layer, device="cpu", dtype=torch.float32)
        arms, individual = refinement_vectors(frozen["members"], sae.W_dec)
        sae = None
        torch.save(arms, destination / "refinement_vectors.pt")

        def evaluate(case, phase, name, delta, chosen_seeds):
            replacement = (states[case.case_id].float() + delta).to(states[case.case_id].dtype)
            for seed in chosen_seeds:
                with prefill_state_hook(
                    model,
                    [layer],
                    prompt_length=lengths[case.case_id],
                    replacements={layer: replacement},
                    block_path_template=block,
                ) as trace:
                    response = generate(case, seed)
                original = baseline[(case.case_id, seed)]
                rows.append(
                    {
                        **response,
                        "phase": phase,
                        "arm": name,
                        "layer": layer,
                        "condition": case.condition,
                        "baseline_label": original["answer_label"],
                        "baseline_raw_text": original["raw_text"],
                        "prefill_patch_count": trace.calls[layer],
                        "strict_numeric_output": strict_numeric_output(response["raw_text"]),
                        "edit_l2": float(
                            (replacement.float() - states[case.case_id].float()).norm()
                        ),
                    }
                )

        zero = torch.zeros_like(states[source.case_id].float())
        for case in cases:
            evaluate(case, "identity", "self", zero, seeds)
        mismatches = sum(row["raw_text"] != row["baseline_raw_text"] for row in rows)
        write_json(destination / "responses.json", rows)
        if mismatches:
            raise RuntimeError(f"Identity mismatches: {mismatches}")
        for name, delta in arms.items():
            evaluate(source, "discovery", name, delta, discovery_seeds)
            write_json(destination / "responses.json", rows)
            print(f"[discovery] L{layer} {name}: {len(rows)} rows", flush=True)
        selected, scored = select_refinements(
            rows, frozen["members"], int(sae_cfg.get("confirmation_features", 8))
        )
        write_json(destination / "selected_features.json", selected)
        write_json(destination / "all_feature_scores.json", scored)
        confirm = {
            name: delta
            for name, delta in arms.items()
            if name.startswith("group_") or name.startswith("magnitude_")
        }
        for member in selected:
            feature = member["feature_id"]
            confirm[f"single_{feature}"] = individual[feature]
            confirm[f"leave_out_{feature}"] = arms[f"leave_out_{feature}"]
        if selected:
            ranked = [m["feature_id"] for m in selected]
            for k in sorted({1, 2, 4, len(ranked)}):
                if k <= len(ranked):
                    confirm[f"discovery_selected_{k}"] = torch.stack(
                        [individual[f] for f in ranked[:k]]
                    ).sum(0)
        for case in cases:
            for name, delta in confirm.items():
                evaluate(case, "confirmation", name, delta, confirmation_seeds)
            for random_seed in sae_cfg["random_seeds"]:
                target = states[case.case_id].float() + arms["group_full"]
                random_state = norm_matched_random_state(
                    states[case.case_id].float(), target, seed=int(random_seed)
                )
                evaluate(
                    case,
                    "confirmation",
                    f"random_{random_seed}",
                    random_state - states[case.case_id].float(),
                    confirmation_seeds,
                )
            write_json(destination / "responses.json", rows)
            print(f"[confirmation] {case.case_id}: {len(rows)} rows", flush=True)
        summary = {
            "layer": layer,
            "n_members": len(frozen["members"]),
            "n_cases": len(cases),
            "n_baselines": len(baseline),
            "n_interventions": len(rows),
            "identity_mismatches": mismatches,
            "selected": selected,
            "elapsed_seconds": time.perf_counter() - started,
            "model_load_seconds": load_seconds,
            "generation_seconds": sum(r["elapsed_seconds"] for r in rows)
            + sum(r["elapsed_seconds"] for r in baseline.values()),
            "groups": summarize(rows),
            "interpretation_limit": (
                "Frozen source clean-minus-trap coefficients. Discovery and confirmation"
                " seeds differ"
                " but source/variants are development probes; fixed source suppression can drive"
                " recipient coefficients below zero. Feature labels remain provisional;"
                " effects interact."
            ),
        }
        write_json(destination / "summary.json", summary)
        print(f"DONE L{layer}: {len(rows)} interventions", flush=True)
        return destination
    finally:
        model = tokenizer = None
        clear_device_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)
