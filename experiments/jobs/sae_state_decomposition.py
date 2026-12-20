"""Split a paired state-transfer effect into SAE reconstruction and error deltas.

This is a diagnostic of SAE coverage, not a deployable feature steering claim:
the source difference includes the clean answer information.
"""

from __future__ import annotations

import argparse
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
from mindscopex_analysis.qwen_scope import encode_qwen_scope_topk, load_qwen_scope_sae  # noqa: E402


def decomposed_edits(own, full_delta, sae_delta, random_seeds):
    """Keep all non-target state intact, matching random controls per component."""
    components = {
        "full": full_delta.float(),
        "sae": sae_delta.float(),
        "error": full_delta.float() - sae_delta.float(),
    }
    return component_edits(own, components, random_seeds)


def component_edits(own, components, random_seeds):
    """Apply fixed source components, each with its own norm-matched controls."""
    edits = {}
    for name, delta in components.items():
        edits[name + "_half"] = own.float() + 0.5 * delta
        edits[name + "_full"] = own.float() + delta
        for seed in random_seeds:
            edits[f"{name}_random_{seed}"] = norm_matched_random_state(
                own.float(), own.float() + delta, seed=seed
            )
    return {name: value.to(own.dtype) for name, value in edits.items()}


def partition_contrast(trap_sparse, clean_sparse, decoder):
    """Split clean-minus-trap SAE delta by activation sign, not observed effect."""
    vectors = {
        name: torch.zeros(decoder.shape[0], dtype=torch.float32)
        for name in ("decrease", "increase")
    }
    members = {name: [] for name in vectors}
    for feature in sorted(set(trap_sparse) | set(clean_sparse)):
        delta = clean_sparse.get(feature, 0.0) - trap_sparse.get(feature, 0.0)
        if not delta:
            continue
        name = "decrease" if delta < 0 else "increase"
        vectors[name] += delta * decoder[:, feature].float()
        members[name].append({"feature_id": feature, "activation_delta": delta})
    return vectors, members


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source_case"], row["case_id"], row["arm"])].append(row)
    return [
        {
            "source_case": source,
            "case_id": case,
            "arm": arm,
            "n": len(group),
            "condition": group[0]["condition"],
            "baseline_correct": sum(r["baseline_label"] == "correct" for r in group),
            "correct": sum(r["answer_label"] == "correct" for r in group),
            "lure": sum(r["answer_label"] == "lure" for r in group),
            "correct_to_wrong": sum(
                r["baseline_label"] == "correct" and r["answer_label"] != "correct" for r in group
            ),
            "edit_l2": group[0]["edit_l2"],
        }
        for (source, case, arm), group in groups.items()
    ]


def run(config_path, output_root):
    config = load_toml(config_path)
    pairs = load_pairs(config)
    cases = [c for pair in pairs for c in pair] + transfer_probes()[0] + numeric_controls()
    cfg, gen, sae_cfg = (table(config, k) for k in ("model", "generation", "sae"))
    layer, seeds = int(cfg["layer"]), list(gen["seeds"])
    partition_only = bool(sae_cfg.get("partition_only", False))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Unique nonempty seeds required")
    destination = output_root / run_name(config)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config_snapshot.json", config)
    started = time.perf_counter()
    dtype = str(cfg.get("dtype", "auto"))
    model, tokenizer = load_qwen_text_generation_model(
        str(cfg["id"]),
        dtype=recommended_dtype_name() if dtype == "auto" else dtype,
        device_map=cfg.get("device_map", "auto"),
    )
    load_seconds = time.perf_counter() - started
    block = str(cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    states, baseline, lengths, inputs_by_case, rows = {}, {}, {}, {}, []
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
            inputs_by_case[case.case_id] = inputs["input_ids"][0].tolist()
            lengths[case.case_id] = len(inputs_by_case[case.case_id])
            with prefill_state_hook(
                model, [layer], prompt_length=lengths[case.case_id], block_path_template=block
            ) as trace:
                baseline[(case.case_id, seeds[0])] = generate(case, seeds[0])
            states[case.case_id] = trace.vectors[layer]
            for seed in seeds[1:]:
                baseline[(case.case_id, seed)] = generate(case, seed)
        write_json(destination / "baselines.json", list(baseline.values()))
        write_json(destination / "prompt_token_ids.json", inputs_by_case)
        torch.save(states, destination / "states.pt")
        sae = load_qwen_scope_sae(str(sae_cfg["repo_id"]), layer, device="cpu", dtype=torch.float32)
        with torch.inference_mode():
            values, indices = encode_qwen_scope_topk(
                torch.stack([states[c.case_id].float() for c in cases]), sae
            )
        reconstructions = {
            case.case_id: sae.W_dec[:, idx].float() @ val.float() + sae.b_dec.float()
            for case, idx, val in zip(cases, indices, values, strict=True)
        }
        write_json(
            destination / "sparse_activations.json",
            {
                c.case_id: dict(zip(idx.tolist(), val.tolist(), strict=True))
                for c, idx, val in zip(cases, indices, values, strict=True)
            },
        )
        sparse = {
            c.case_id: dict(zip(idx.tolist(), val.tolist(), strict=True))
            for c, idx, val in zip(cases, indices, values, strict=True)
        }
        deltas = {}
        partitions = {}
        members = {}
        for trap, clean in pairs:
            full_delta = states[clean.case_id].float() - states[trap.case_id].float()
            sae_delta = reconstructions[clean.case_id] - reconstructions[trap.case_id]
            deltas[trap.case_id] = {"full": full_delta, "sae": sae_delta}
            if partition_only:
                parts, member = partition_contrast(
                    sparse[trap.case_id], sparse[clean.case_id], sae.W_dec
                )
                torch.testing.assert_close(
                    parts["decrease"] + parts["increase"], sae_delta, atol=2e-4, rtol=1e-4
                )
                partitions[trap.case_id] = parts
                members[trap.case_id] = member
        sae = None
        if partition_only:
            torch.save(partitions, destination / "partition_vectors.pt")
            write_json(destination / "partition_members.json", members)
        torch.save(
            {"reconstructions": reconstructions, "deltas": deltas}, destination / "decomposition.pt"
        )
        write_json(
            destination / "decomposition_norms.json",
            {
                source: {
                    "full_l2": float(d["full"].norm()),
                    "sae_l2": float(d["sae"].norm()),
                    "error_l2": float((d["full"] - d["sae"]).norm()),
                    "sae_error_cosine": float(
                        torch.nn.functional.cosine_similarity(d["sae"], d["full"] - d["sae"], dim=0)
                    ),
                    "note": "Components need not be orthogonal; norms are not explained fractions.",
                }
                for source, d in deltas.items()
            },
        )

        def evaluate(case, source, arm, replacement):
            for seed in seeds:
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
                        "source_case": source,
                        "arm": arm,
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

        for case in cases:
            evaluate(case, "identity", "self", states[case.case_id])
        mismatches = sum(r["raw_text"] != r["baseline_raw_text"] for r in rows)
        write_json(destination / "responses.json", rows)
        if mismatches:
            raise RuntimeError(f"Identity mismatches: {mismatches}")
        for source, delta in deltas.items():
            for case in cases:
                edits = (
                    component_edits(
                        states[case.case_id], partitions[source], list(sae_cfg["random_seeds"])
                    )
                    if partition_only
                    else decomposed_edits(
                        states[case.case_id],
                        delta["full"],
                        delta["sae"],
                        list(sae_cfg["random_seeds"]),
                    )
                )
                for arm, replacement in edits.items():
                    evaluate(case, source, arm, replacement)
                write_json(destination / "responses.json", rows)
                print(f"[case] L{layer} {case.case_id}: {len(rows)} responses", flush=True)
            print(f"[decomposition] L{layer} {source}: done", flush=True)
        summary = {
            "layer": layer,
            "components": ["decrease", "increase"] if partition_only else ["full", "sae", "error"],
            "n_cases": len(cases),
            "n_baselines": len(baseline),
            "n_interventions": len(rows),
            "identity_mismatches": mismatches,
            "elapsed_seconds": time.perf_counter() - started,
            "model_load_seconds": load_seconds,
            "generation_seconds": sum(r["elapsed_seconds"] for r in baseline.values())
            + sum(r["elapsed_seconds"] for r in rows),
            "strict_numeric_errors": sum(not r["strict_numeric_output"] for r in rows),
            "truncated": sum(r["hit_max_tokens"] for r in rows),
            "groups": aggregate(rows),
            "interpretation_limit": "Paired clean-minus-trap diagnostic. Source deltas contain "
            "answer information; this is not discovered trap-feature suppression. Variants are "
            "development probes, not independent semantic families. Effects are nonlinear "
            "and need not add.",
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
