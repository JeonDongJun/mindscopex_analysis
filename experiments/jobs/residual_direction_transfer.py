"""Pilot a calibration clean-minus-trap residual direction on another wording."""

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

from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activation_patching import (  # noqa: E402
    residual_choice_direction_transfer,
)
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402

TRANSFER_COLUMNS = [
    "layer",
    "recipient",
    "signed_alpha",
    "alpha",
    "direction_sign",
    "is_target_direction",
    "baseline_margin",
    "patched_margin",
    "margin_delta",
    "baseline_preferred",
    "patched_preferred",
    "flip_from_baseline",
    "target_flip",
    "source_direction_norm",
    "recipient_residual_norm",
    "perturbation_norm",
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
        writer = csv.DictWriter(handle, fieldnames=TRANSFER_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in TRANSFER_COLUMNS} for row in rows)
    return path


def _model_id(config: dict[str, Any]) -> str:
    raw = table(config, "model").get("ids")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        return raw[0]
    raise ValueError("[model].ids must name exactly one model")


def _layers(config: dict[str, Any]) -> tuple[int, ...]:
    raw = table(config, "model").get("layers")
    if not isinstance(raw, list) or not raw:
        raise ValueError("[model].layers must be a non-empty list")
    if not all(isinstance(layer, int) and not isinstance(layer, bool) for layer in raw):
        raise TypeError("[model].layers must contain only integers")
    layers = tuple(int(layer) for layer in raw)
    if any(layer < 0 for layer in layers) or len(layers) != len(set(layers)):
        raise ValueError("[model].layers must contain unique non-negative indices")
    return layers


def _alphas(config: dict[str, Any]) -> tuple[float, ...]:
    raw = table(config, "intervention").get("alphas")
    if not isinstance(raw, list) or not raw:
        raise ValueError("[intervention].alphas must be a non-empty list")
    if not all(isinstance(alpha, (int, float)) and not isinstance(alpha, bool) for alpha in raw):
        raise TypeError("[intervention].alphas must contain only numbers")
    alphas = tuple(float(alpha) for alpha in raw)
    if any(not 0.0 < alpha <= 1.0 for alpha in alphas) or len(alphas) != len(set(alphas)):
        raise ValueError("[intervention].alphas must be unique values in (0, 1]")
    return alphas


def _load_pair(config: dict[str, Any], section: str) -> tuple[str, Any, Any]:
    dataset_cfg = table(config, section)
    dataset_id = str(dataset_cfg.get("id") or "").strip()
    pair_id = str(dataset_cfg.get("pair_id") or "").strip()
    if not dataset_id or not pair_id:
        raise ValueError(f"[{section}].id and pair_id are required")
    trap_condition = str(dataset_cfg.get("trap_condition", "trap")).strip()
    clean_condition = str(dataset_cfg.get("clean_condition", "clean_twin")).strip()
    cases = [case for case in lure_dataset_cases(dataset_id) if case.pair_id == pair_id]

    def one(condition: str) -> Any:
        matches = [case for case in cases if case.condition == condition]
        if len(matches) != 1:
            raise ValueError(
                f"[{section}] pair {pair_id!r} needs exactly one {condition!r} case; "
                f"found {len(matches)}"
            )
        return matches[0]

    return dataset_id, one(trap_condition), one(clean_condition)


def _summary(
    result: dict[str, Any],
    *,
    source_dataset: str,
    evaluation_dataset: str,
    model_id: str,
    primary_layer: int,
    primary_alpha: float,
) -> dict[str, Any]:
    rows = result["rows"]

    def primary(recipient: str, sign: int) -> dict[str, Any]:
        matches = [
            row
            for row in rows
            if row["layer"] == primary_layer
            and row["recipient"] == recipient
            and row["direction_sign"] == sign
            and row["alpha"] == primary_alpha
        ]
        if len(matches) != 1:
            raise RuntimeError(f"missing primary result for {recipient}, sign={sign}")
        return matches[0]

    trap_target = primary("evaluation_trap", 1)
    clean_target = primary("evaluation_clean", -1)
    identity_errors = [abs(row["margin_delta"]) for row in rows if row["direction_sign"] == 0]
    identical_trap = result["source_trap_equals_evaluation_trap"]
    return {
        "source_dataset": source_dataset,
        "evaluation_dataset": evaluation_dataset,
        "model_id": model_id,
        "interpretation": "exploratory_same_family_wording_pilot_not_sealed_transfer",
        "source_trap_equals_evaluation_trap": identical_trap,
        "source_behavior_pair_valid": (
            result["source_trap"]["baseline"]["preferred_answer"] == "lure"
            and result["source_clean"]["baseline"]["preferred_answer"] == "correct"
        ),
        "evaluation_behavior_pair_valid": (
            result["evaluation_trap"]["baseline"]["preferred_answer"] == "lure"
            and result["evaluation_clean"]["baseline"]["preferred_answer"] == "correct"
        ),
        "primary_layer": primary_layer,
        "primary_alpha": primary_alpha,
        "primary_trap_target": trap_target,
        "primary_clean_target": clean_target,
        "primary_bidirectional_target_flip": (
            trap_target["target_flip"] and clean_target["target_flip"]
        ),
        "primary_trap_arm_is_transfer": not identical_trap,
        "primary_clean_wording_arm_target_flip": clean_target["target_flip"],
        "primary_bidirectional_result_is_transfer_evidence": (
            not identical_trap and trap_target["target_flip"] and clean_target["target_flip"]
        ),
        "identity_max_abs_margin_error": max(identity_errors, default=0.0),
        "layer_diagnostics": result["layer_diagnostics"],
    }


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    source_dataset, source_trap, source_clean = _load_pair(config, "source_dataset")
    evaluation_dataset, evaluation_trap, evaluation_clean = _load_pair(
        config,
        "evaluation_dataset",
    )
    layers = _layers(config)
    alphas = _alphas(config)
    intervention_cfg = table(config, "intervention")
    primary_layer = int(intervention_cfg.get("primary_layer"))
    primary_alpha = float(intervention_cfg.get("primary_alpha"))
    if primary_layer not in layers or primary_alpha not in alphas:
        raise ValueError("primary_layer/primary_alpha must occur in configured layers/alphas")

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
        raise ValueError("residual direction transfer is defined only for thinking OFF")

    manifest = {
        "run_name": name,
        "job": "residual_direction_transfer",
        "started_at": _timestamp(),
        "source_dataset": source_dataset,
        "evaluation_dataset": evaluation_dataset,
        "source_pair_id": source_trap.pair_id,
        "evaluation_pair_id": evaluation_trap.pair_id,
        "layers": list(layers),
        "alphas": list(alphas),
        "primary_layer": primary_layer,
        "primary_alpha": primary_alpha,
        "model_id": model_id,
        "dtype": dtype,
        "device_map": device_map,
        "block_path_template": block_path_template,
        "prompt_protocol": "qwen_chat_template_thinking_off",
        "intervention_protocol": "add_source_clean_minus_trap_at_last_prompt_token",
        "interpretation": "exploratory_same_family_wording_pilot_not_sealed_transfer",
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
        print(f"[direction-transfer] fp32 output head: {head_status}", flush=True)
        result = residual_choice_direction_transfer(
            model,
            tokenizer,
            source_trap,
            source_clean,
            evaluation_trap,
            evaluation_clean,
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
        source_dataset=source_dataset,
        evaluation_dataset=evaluation_dataset,
        model_id=model_id,
        primary_layer=primary_layer,
        primary_alpha=primary_alpha,
    )
    _write_csv(run_dir / "direction_transfer.csv", result["rows"])
    _write_json(run_dir / "direction_transfer.json", result)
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

    for diagnostic in result["layer_diagnostics"]:
        print(
            f"[layer {diagnostic['layer']}] direction cosine="
            f"{diagnostic['source_evaluation_direction_cosine']:+.4f} "
            f"source_norm={diagnostic['source_direction_norm']:.3f}",
            flush=True,
        )
    print(
        f"[primary] layer={primary_layer} alpha={primary_alpha:.2f} "
        f"trap={summary['primary_trap_target']['patched_margin']:+.4f} "
        f"clean={summary['primary_clean_target']['patched_margin']:+.4f} "
        f"bidirectional_flip={summary['primary_bidirectional_target_flip']}",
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
