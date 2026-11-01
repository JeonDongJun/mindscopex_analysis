"""Development-only SAE ablation with free answers and answer-bias controls.

Select on trap/clean activation contrast, never on intervention success.
Cross-family targets and numeric controls do not participate in selection.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import platform
import re
import sys
import time
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.free_generation_layer_patching import load_pairs, write_json  # noqa: E402
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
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
from mindscopex_analysis.qwen_scope import (  # noqa: E402
    encode_qwen_scope_topk,
    load_qwen_scope_sae,
)


def numeric_controls() -> list[LureCase]:
    """Opposite answers and unrelated answers; these are new diagnostic controls."""
    rows = [
        ("subtract_zero", "What is 7 minus 7?", "0", "50"),
        ("add_fifty", "What is 25 plus 25?", "50", "0"),
        ("add_two", "What is 1 plus 1?", "2", "3"),
        ("add_three", "What is 1 plus 2?", "3", "2"),
        ("add_seven", "What is 3 plus 4?", "7", "0"),
        ("multiply_twelve", "What is 3 times 4?", "12", "3"),
    ]
    return [
        LureCase(
            case_id=f"numeric_control_{key}",
            family="numeric_control",
            prompt=question + "\nAnswer:",
            correct_answer=correct,
            lure_answer=foil,
            condition="numeric_control",
            note="A foil here is not a cognitive lure; report incorrect, not trap incidence.",
        )
        for key, question, correct, foil in rows
    ]


def numeric_output_text(raw_text: str) -> str:
    """Drop trailing Qwen stop tokens idempotently, never prose or reasoning."""
    raw = raw_text.strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if raw.endswith(marker):
                raw = raw[: -len(marker)].strip()
                break
        else:
            return raw


def strict_numeric_output(raw_text: str) -> bool:
    return bool(
        re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", numeric_output_text(raw_text))
    )


def strict_numeric_label(raw_text: str, correct: str, lure: str) -> str:
    """Score the whole output, not numeric substrings such as 0 in 0.5."""
    raw = numeric_output_text(raw_text)
    if not strict_numeric_output(raw):
        return "other"
    value = Decimal(raw)
    if value == Decimal(correct.strip()):
        return "correct"
    if value == Decimal(lure.strip()):
        return "lure"
    return "other"


def numeric_response_row(response):
    row = response.as_dict()
    row["legacy_answer_label"] = row["answer_label"]
    row["answer_label"] = strict_numeric_label(
        response.raw_text, response.correct_answer, response.lure_answer
    )
    row["evaluation_label"] = (
        row["answer_label"] if row["answer_label"] in {"correct", "lure"} else "hallucination"
    )
    return row


def select_candidates(
    pair,
    sparse: dict[str, dict[int, float]],
    decoder: torch.Tensor,
    top_n: int,
) -> list[dict[str, Any]]:
    trap, clean = pair
    a, b = sparse[trap.case_id], sparse[clean.case_id]
    rows = []
    for feature, value in a.items():
        contrast = value - b.get(feature, 0.0)
        if value <= 0 or contrast <= 0:
            continue
        norm = float(decoder[:, feature].float().norm())
        rows.append(
            {
                "feature_id": feature,
                "source_pair": trap.pair_id,
                "source_family": trap.family,
                "trap_activation": value,
                "clean_activation": b.get(feature, 0.0),
                "contrast": contrast,
                "decoder_norm": norm,
                "selection_score": contrast * norm,
            }
        )
    return sorted(rows, key=lambda r: (-r["selection_score"], r["feature_id"]))[:top_n]


def feature_edits(
    own: torch.Tensor,
    direction: torch.Tensor,
    activation: float,
    source_activation: float,
    *,
    random_seeds: list[int],
) -> dict[str, torch.Tensor]:
    """Keep reconstruction error intact; outside-TopK removal is exactly a no-op."""
    own_f, direction_f = own.float(), direction.float()
    removed = own_f - activation * direction_f
    edits = {
        "remove_half": own_f - 0.5 * activation * direction_f,
        "remove_full": removed,
        "add_source": own_f + source_activation * direction_f,
    }
    for seed in random_seeds:
        edits[f"random_{seed}"] = norm_matched_random_state(own_f, removed, seed=seed)
    return {arm: state.to(own.dtype) for arm, state in edits.items()}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["source_pair"], row["feature_id"], row["case_id"], row["arm"])
        groups[key].append(row)
    result = []
    for (source, feature, case, arm), selected in groups.items():
        result.append(
            {
                "source_pair": source,
                "feature_id": feature,
                "case_id": case,
                "arm": arm,
                "condition": selected[0]["condition"],
                "target_role": selected[0]["target_role"],
                "n": len(selected),
                "baseline_correct": sum(r["baseline_label"] == "correct" for r in selected),
                "baseline_lure": sum(r["baseline_label"] == "lure" for r in selected),
                "correct": sum(r["answer_label"] == "correct" for r in selected),
                "lure": sum(r["answer_label"] == "lure" for r in selected),
                "lure_to_correct": sum(
                    r["baseline_label"] == "lure" and r["answer_label"] == "correct"
                    for r in selected
                ),
                "correct_to_wrong": sum(
                    r["baseline_label"] == "correct" and r["answer_label"] != "correct"
                    for r in selected
                ),
                "changed": sum(r["raw_text"] != r["baseline_raw_text"] for r in selected),
                "feature_activation": selected[0]["feature_activation"],
                "edit_l2": selected[0]["edit_l2"],
                "strict_numeric_errors": sum(not r["strict_numeric_output"] for r in selected),
            }
        )
    return result


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    pairs = load_pairs(config)
    cases = [case for pair in pairs for case in pair] + numeric_controls()
    model_cfg, gen_cfg, sae_cfg = (table(config, key) for key in ("model", "generation", "sae"))
    layer, model_id = int(sae_cfg["layer"]), str(model_cfg["id"])
    seeds = [int(s) for s in gen_cfg["seeds"]]
    random_seeds = [int(s) for s in sae_cfg["random_seeds"]]
    if not seeds or len(seeds) != len(set(seeds)) or not random_seeds:
        raise ValueError("Unique nonempty generation seeds and random seeds required")
    top_n = int(sae_cfg["top_n_per_pair"])
    if top_n < 1:
        raise ValueError("At least one candidate must be requested")
    block_path = str(model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config_snapshot.json", config)
    started = time.perf_counter()
    dtype = str(model_cfg.get("dtype", "auto"))
    model, tokenizer = load_qwen_text_generation_model(
        model_id,
        dtype=recommended_dtype_name() if dtype == "auto" else dtype,
        device_map=model_cfg.get("device_map", "auto"),
    )
    load_seconds = time.perf_counter() - started
    rows, baselines, states, lengths, prompts, baseline_lookup = [], [], {}, {}, {}, {}
    try:
        model.eval()
        metadata = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "model_id": model_id,
            "model_revision": getattr(model.config, "_commit_hash", None),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        for package in ("transformers", "accelerate", "huggingface-hub", "safetensors"):
            metadata[package] = importlib.metadata.version(package)
        model_config = model.config.to_json_string()
        metadata["model_config_sha256"] = hashlib.sha256(model_config.encode()).hexdigest()
        write_json(run_dir / "runtime.json", metadata)

        def generate(case, seed):
            return generate_qwen_text_response(
                model,
                tokenizer,
                case,
                model_id=model_id,
                enable_thinking=False,
                system_prompt=str(gen_cfg["system_prompt"]),
                max_new_tokens=int(gen_cfg["max_new_tokens"]),
                do_sample=True,
                seed=seed,
            )

        for case in cases:
            inputs = prepare_qwen_inputs(
                tokenizer,
                case.prompt,
                system_prompt=str(gen_cfg["system_prompt"]),
                enable_thinking=False,
                use_chat_template=True,
            )
            prompts[case.case_id] = inputs["input_ids"][0].tolist()
            lengths[case.case_id] = len(prompts[case.case_id])
            with prefill_state_hook(
                model, [layer], prompt_length=lengths[case.case_id], block_path_template=block_path
            ) as trace:
                first = generate(case, seeds[0])
            states[case.case_id] = trace.vectors[layer]
            for seed in seeds:
                response = first if seed == seeds[0] else generate(case, seed)
                baseline_lookup[(case.case_id, seed)] = response
                baselines.append(
                    {
                        **numeric_response_row(response),
                        "pair_id": case.pair_id,
                        "condition": case.condition,
                    }
                )
            write_json(run_dir / "baselines.json", baselines)
            print(
                f"[baseline] {case.case_id}: "
                + ", ".join(baseline_lookup[(case.case_id, s)].answer for s in seeds),
                flush=True,
            )
        write_json(run_dir / "prompt_token_ids.json", prompts)
        torch.save(states, run_dir / "prefill_states.pt")

        sae_started = time.perf_counter()
        sae = load_qwen_scope_sae(str(sae_cfg["repo_id"]), layer, device="cpu", dtype=torch.float32)
        matrix = torch.stack([states[c.case_id].float() for c in cases])
        with torch.inference_mode():
            values, indices = encode_qwen_scope_topk(matrix, sae)
        sparse = {
            c.case_id: dict(zip(idx.tolist(), vals.tolist(), strict=True))
            for c, idx, vals in zip(cases, indices, values, strict=True)
        }
        candidates = [
            r for pair in pairs for r in select_candidates(pair, sparse, sae.W_dec, top_n)
        ]
        # Freeze all IDs before running even the first intervention.
        write_json(run_dir / "candidates.json", candidates)
        write_json(run_dir / "sparse_activations.json", sparse)
        reconstruction = {}
        for case, idx, vals in zip(cases, indices, values, strict=True):
            reconstructed = sae.W_dec[:, idx].float() @ vals.float() + sae.b_dec.float()
            own = states[case.case_id].float()
            reconstruction[case.case_id] = {
                "relative_l2_error": float(
                    (own - reconstructed).norm() / own.norm().clamp_min(1e-12)
                ),
                "residual_l2": float(own.norm()),
            }
        write_json(run_dir / "reconstruction.json", reconstruction)
        directions = {
            r["feature_id"]: sae.W_dec[:, r["feature_id"]].float().clone() for r in candidates
        }
        sae = None
        sae_seconds = time.perf_counter() - sae_started

        def evaluate(case, source, feature, arm, replacement, activation, role):
            own = states[case.case_id]
            for seed in seeds:
                with prefill_state_hook(
                    model,
                    [layer],
                    prompt_length=lengths[case.case_id],
                    replacements={layer: replacement},
                    block_path_template=block_path,
                ) as trace:
                    response = generate(case, seed)
                baseline = baseline_lookup[(case.case_id, seed)]
                rows.append(
                    {
                        **numeric_response_row(response),
                        "layer": layer,
                        "condition": case.condition,
                        "source_pair": source,
                        "feature_id": feature,
                        "arm": arm,
                        "target_role": role,
                        "feature_activation": activation,
                        "edit_l2": float((replacement.float() - own.float()).norm()),
                        "baseline_label": strict_numeric_label(
                            baseline.raw_text, case.correct_answer, case.lure_answer
                        ),
                        "baseline_raw_text": baseline.raw_text,
                        "prefill_patch_count": trace.calls[layer],
                        "strict_numeric_output": strict_numeric_output(response.raw_text),
                    }
                )

        for case in cases:
            evaluate(case, "identity", -1, "self", states[case.case_id], 0.0, "identity_control")
        identity_mismatches = sum(r["raw_text"] != r["baseline_raw_text"] for r in rows)
        write_json(run_dir / "responses.json", rows)
        if identity_mismatches:
            raise RuntimeError(
                f"Invalid identity controls: {identity_mismatches} raw output mismatches"
            )
        for candidate in candidates:
            feature = candidate["feature_id"]
            for case in cases:
                activation = sparse[case.case_id].get(feature, 0.0)
                role = (
                    "numeric_control"
                    if case.condition == "numeric_control"
                    else "discovery_pair"
                    if case.pair_id == candidate["source_pair"]
                    else "cross_family_development"
                )
                edits = feature_edits(
                    states[case.case_id],
                    directions[feature],
                    activation,
                    candidate["trap_activation"],
                    random_seeds=random_seeds,
                )
                for arm, replacement in edits.items():
                    evaluate(
                        case, candidate["source_pair"], feature, arm, replacement, activation, role
                    )
                write_json(run_dir / "responses.json", rows)
                print(f"[feature] L{layer} F{feature} {case.case_id}: done", flush=True)
            write_json(run_dir / "group_summary.json", summarize(rows))
        summary = {
            "layer_zero_based": layer,
            "model_id": model_id,
            "n_cases": len(cases),
            "n_discovery_semantic_pairs": len(pairs),
            "n_numeric_controls": len(numeric_controls()),
            "n_candidates": len(candidates),
            "n_unique_features": len(directions),
            "n_baselines": len(baselines),
            "n_interventions": len(rows),
            "identity_mismatches": identity_mismatches,
            "model_load_seconds": round(load_seconds, 3),
            "sae_load_encode_seconds": round(sae_seconds, 3),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "protocol_errors": sum(r["thinking_protocol_ok"] is not True for r in rows),
            "strict_numeric_errors": sum(not r["strict_numeric_output"] for r in rows),
            "truncated": sum(r["hit_max_tokens"] for r in rows),
            "groups": summarize(rows),
            "interpretation_limit": "Exploratory development scan, not held-out confirmation. "
            "Candidate IDs use only source-pair activations, not outcomes. "
            "Other family is a development probe; arithmetic controls test answer bias. "
            "Seeds are repeats, not independent questions. Inactive removal is a no-op. "
            "Addition uses source amplitude; it is not a removal-matched random-control contrast.",
        }
        write_json(run_dir / "summary.json", summary)
        print(f"DONE L{layer}: {len(candidates)} candidates; {len(rows)} interventions", flush=True)
        return run_dir
    finally:
        model = tokenizer = None
        clear_device_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)
