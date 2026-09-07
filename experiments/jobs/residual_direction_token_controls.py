"""Test whether a residual direction merely biases the shared answer tokens."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from experiments.jobs.residual_direction_transfer import (  # noqa: E402
    _alphas,
    _layers,
    _load_pair,
    _model_id,
)
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activation_patching import (  # noqa: E402
    capture_layer_vectors,
    logits_with_layer_patch,
)
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.choice_scoring import (  # noqa: E402
    ConstrainedChoiceMargin,
    constrained_choice_from_logits,
    prepare_constrained_choice_inputs,
)
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402

CONTROL_COLUMNS = [
    "case_id",
    "correct_answer",
    "lure_answer",
    "layer",
    "signed_alpha",
    "alpha",
    "direction_sign",
    "baseline_margin",
    "patched_margin",
    "margin_delta",
    "baseline_preferred",
    "patched_preferred",
    "flip_from_baseline",
    "baseline_zero_minus_fifty_logit",
    "patched_zero_minus_fifty_logit",
    "zero_minus_fifty_delta",
    "source_direction_norm",
    "recipient_residual_norm",
    "perturbation_to_residual_ratio",
]


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONTROL_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in CONTROL_COLUMNS} for row in rows)
    return path


def _input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, TypeError):
        return next(model.parameters()).device


def _control_cases(config: dict[str, Any]) -> list[LureCase]:
    raw = config.get("controls")
    if not isinstance(raw, list) or not raw:
        raise ValueError("[[controls]] must define at least one neutral prompt")
    cases: list[LureCase] = []
    seen: set[str] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise TypeError(f"control #{index} must be a table")
        case_id = str(item.get("case_id", "")).strip()
        question = str(item.get("question", "")).strip()
        correct = str(item.get("correct_answer", "")).strip()
        lure = str(item.get("lure_answer", "")).strip()
        if not case_id or not question:
            raise ValueError(f"control #{index} needs case_id and question")
        if case_id in seen:
            raise ValueError(f"duplicate control case_id={case_id!r}")
        if {correct, lure} != {"0", "50"}:
            raise ValueError(f"control {case_id!r} must contrast exactly 0 and 50")
        seen.add(case_id)
        cases.append(
            LureCase(
                case_id=case_id,
                family="neutral_0_50_control",
                prompt=question + "\nAnswer:",
                correct_answer=" " + correct,
                lure_answer=" " + lure,
                condition="neutral_control",
            )
        )
    if {case.correct_answer.strip() for case in cases} != {"0", "50"}:
        raise ValueError("controls must include both 0-correct and 50-correct cases")
    return cases


def _zero_minus_fifty(score: ConstrainedChoiceMargin) -> float:
    if score.correct_answer == "0" and score.lure_answer == "50":
        return score.correct_branch_logit - score.lure_branch_logit
    if score.correct_answer == "50" and score.lure_answer == "0":
        return score.lure_branch_logit - score.correct_branch_logit
    raise ValueError("score must contrast exactly 0 and 50")


def _sweep(
    model: Any,
    tokenizer: Any,
    source_trap: LureCase,
    source_clean: LureCase,
    controls: list[LureCase],
    layers: tuple[int, ...],
    alphas: tuple[float, ...],
    *,
    system_prompt: str,
    block_path_template: str,
) -> dict[str, Any]:
    device = _input_device(model)

    def prepare(case: LureCase) -> dict[str, Any]:
        inputs, spec, input_tokens = prepare_constrained_choice_inputs(
            tokenizer,
            case,
            device=device,
            system_prompt=system_prompt,
            enable_thinking=False,
            use_chat_template=True,
        )
        if spec.common_prefix_ids:
            raise ValueError(f"case {case.case_id!r} unexpectedly has shared answer-prefix tokens")
        patch_index = input_tokens - 1
        logits, vectors = capture_layer_vectors(
            model,
            inputs,
            layers,
            token_index=patch_index,
            block_path_template=block_path_template,
        )
        score = constrained_choice_from_logits(
            case.case_id,
            spec,
            logits,
            input_tokens=input_tokens,
        )
        return {
            "case": case,
            "inputs": inputs,
            "spec": spec,
            "input_tokens": input_tokens,
            "patch_index": patch_index,
            "vectors": vectors,
            "score": score,
        }

    source_trap_data = prepare(source_trap)
    source_clean_data = prepare(source_clean)
    control_data = [prepare(case) for case in controls]
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for layer in layers:
        direction = (
            source_clean_data["vectors"][layer] - source_trap_data["vectors"][layer]
        )
        direction_norm = float(direction.norm().item())
        diagnostics.append({"layer": layer, "source_direction_norm": direction_norm})
        for prepared in control_data:
            baseline: ConstrainedChoiceMargin = prepared["score"]
            vector = prepared["vectors"][layer]
            vector_norm = float(vector.norm().item())
            signed_alphas = (0.0,) + tuple(
                sign * alpha for alpha in alphas for sign in (-1.0, 1.0)
            )
            for signed_alpha in signed_alphas:
                logits = logits_with_layer_patch(
                    model,
                    prepared["inputs"],
                    layer=layer,
                    token_index=prepared["patch_index"],
                    replacement=vector + signed_alpha * direction,
                    block_path_template=block_path_template,
                )
                score = constrained_choice_from_logits(
                    prepared["case"].case_id,
                    prepared["spec"],
                    logits,
                    input_tokens=prepared["input_tokens"],
                )
                baseline_zero = _zero_minus_fifty(baseline)
                patched_zero = _zero_minus_fifty(score)
                rows.append(
                    {
                        "case_id": prepared["case"].case_id,
                        "correct_answer": baseline.correct_answer,
                        "lure_answer": baseline.lure_answer,
                        "layer": layer,
                        "signed_alpha": signed_alpha,
                        "alpha": abs(signed_alpha),
                        "direction_sign": (
                            0 if signed_alpha == 0.0 else (1 if signed_alpha > 0 else -1)
                        ),
                        "baseline_margin": baseline.margin,
                        "patched_margin": score.margin,
                        "margin_delta": score.margin - baseline.margin,
                        "baseline_preferred": baseline.preferred_answer,
                        "patched_preferred": score.preferred_answer,
                        "flip_from_baseline": (
                            score.preferred_answer != baseline.preferred_answer
                        ),
                        "baseline_zero_minus_fifty_logit": baseline_zero,
                        "patched_zero_minus_fifty_logit": patched_zero,
                        "zero_minus_fifty_delta": patched_zero - baseline_zero,
                        "source_direction_norm": direction_norm,
                        "recipient_residual_norm": vector_norm,
                        "perturbation_to_residual_ratio": (
                            abs(signed_alpha) * direction_norm / vector_norm
                            if vector_norm
                            else 0.0
                        ),
                    }
                )
    return {"layer_diagnostics": diagnostics, "rows": rows}


def _summary(
    result: dict[str, Any],
    *,
    primary_layer: int,
    primary_alpha: float,
) -> dict[str, Any]:
    rows = result["rows"]
    primary_plus = [
        row
        for row in rows
        if row["layer"] == primary_layer
        and row["signed_alpha"] == primary_alpha
    ]
    primary_minus = [
        row
        for row in rows
        if row["layer"] == primary_layer
        and row["signed_alpha"] == -primary_alpha
    ]
    identity = [row for row in rows if row["direction_sign"] == 0]

    def mean(items: list[float]) -> float:
        return sum(items) / len(items) if items else 0.0

    plus_zero_deltas = [float(row["zero_minus_fifty_delta"]) for row in primary_plus]
    minus_zero_deltas = [float(row["zero_minus_fifty_delta"]) for row in primary_minus]
    return {
        "primary_layer": primary_layer,
        "primary_alpha": primary_alpha,
        "n_controls": len(primary_plus),
        "n_zero_correct": sum(row["correct_answer"] == "0" for row in primary_plus),
        "n_fifty_correct": sum(row["correct_answer"] == "50" for row in primary_plus),
        "baseline_correct": sum(row["baseline_preferred"] == "correct" for row in primary_plus),
        "plus_direction_correct": sum(
            row["patched_preferred"] == "correct" for row in primary_plus
        ),
        "minus_direction_correct": sum(
            row["patched_preferred"] == "correct" for row in primary_minus
        ),
        "plus_direction_zero_minus_fifty_delta_mean": mean(plus_zero_deltas),
        "plus_direction_zero_minus_fifty_delta_min": min(plus_zero_deltas),
        "plus_direction_zero_minus_fifty_delta_max": max(plus_zero_deltas),
        "plus_direction_zero_push_all_controls": all(delta > 0 for delta in plus_zero_deltas),
        "minus_direction_zero_minus_fifty_delta_mean": mean(minus_zero_deltas),
        "minus_direction_fifty_push_all_controls": all(delta < 0 for delta in minus_zero_deltas),
        "plus_direction_fifty_correct_damaged": sum(
            row["correct_answer"] == "50"
            and row["baseline_preferred"] == "correct"
            and row["patched_preferred"] != "correct"
            for row in primary_plus
        ),
        "identity_max_abs_margin_error": max(
            (abs(float(row["margin_delta"])) for row in identity),
            default=0.0,
        ),
        "layer_diagnostics": result["layer_diagnostics"],
        "interpretation": "answer_token_bias_control_not_benchmark_transfer",
    }


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    source_dataset, source_trap, source_clean = _load_pair(config, "source_dataset")
    controls = _control_cases(config)
    layers = _layers(config)
    alphas = _alphas(config)
    intervention_cfg = table(config, "intervention")
    primary_layer = int(intervention_cfg["primary_layer"])
    primary_alpha = float(intervention_cfg["primary_alpha"])
    if primary_layer not in layers or primary_alpha not in alphas:
        raise ValueError("primary layer/alpha must be included in the sweep")

    model_cfg = table(config, "model")
    prompt_cfg = table(config, "prompt")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    block_path_template = str(
        model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE)
    ).strip()
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))
    if bool(prompt_cfg.get("enable_thinking", False)):
        raise ValueError("token controls are defined only for thinking OFF")

    manifest = {
        "run_name": name,
        "job": "residual_direction_token_controls",
        "started_at": _timestamp(),
        "source_dataset": source_dataset,
        "source_pair_id": source_trap.pair_id,
        "n_controls": len(controls),
        "layers": list(layers),
        "alphas": list(alphas),
        "primary_layer": primary_layer,
        "primary_alpha": primary_alpha,
        "model_id": model_id,
        "dtype": dtype,
        "device_map": device_map,
        "prompt_protocol": "qwen_chat_template_thinking_off",
        "control_protocol": "balanced_neutral_zero_vs_fifty",
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    _write_json(run_dir / "manifest.json", manifest)

    started = time.time()
    model, tokenizer = load_qwen_text_generation_model(
        model_id,
        device_map=device_map,
        dtype=dtype,
    )
    try:
        model.eval()
        head_status = use_fp32_output_head(model)
        print(f"[token-controls] fp32 output head: {head_status}", flush=True)
        result = _sweep(
            model,
            tokenizer,
            source_trap,
            source_clean,
            controls,
            layers,
            alphas,
            system_prompt=system_prompt,
            block_path_template=block_path_template,
        )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    summary = _summary(
        result,
        primary_layer=primary_layer,
        primary_alpha=primary_alpha,
    )
    _write_csv(run_dir / "token_controls.csv", result["rows"])
    _write_json(run_dir / "token_controls.json", result)
    _write_json(run_dir / "summary.json", summary)
    manifest.update(
        {
            "finished_at": _timestamp(),
            "elapsed_seconds": round(time.time() - started, 3),
            "fp32_output_head": head_status,
            "summary": summary,
        }
    )
    _write_json(run_dir / "manifest.json", manifest)
    print(
        f"[primary] +d zero-vs-50 delta mean="
        f"{summary['plus_direction_zero_minus_fifty_delta_mean']:+.4f}; "
        f"all_push_zero={summary['plus_direction_zero_push_all_controls']}; "
        f"accuracy {summary['baseline_correct']}/{summary['n_controls']} -> "
        f"{summary['plus_direction_correct']}/{summary['n_controls']}",
        flush=True,
    )
    print(f"ARTIFACT_DIR={run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", default=Path("outputs/experiments"), type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
