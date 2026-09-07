"""Locate causal decoder layers with bidirectional whole-residual patching.

The job compares one validated trap/clean-twin pair under the same thinking-off
constrained-choice protocol used by ``crt_choice_margins``.  At each configured
decoder layer it replaces the last prompt token's complete residual vector in
both directions (clean -> trap and trap -> clean), then records the resulting
lure-minus-correct choice margins.
"""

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
    bidirectional_choice_layer_patch,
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

PATCH_COLUMNS = [
    "layer",
    "trap_case_id",
    "clean_case_id",
    "trap_baseline_margin",
    "clean_baseline_margin",
    "clean_to_trap_margin",
    "trap_to_clean_margin",
    "clean_to_trap_delta",
    "trap_to_clean_delta",
    "clean_to_trap_preferred",
    "trap_to_clean_preferred",
    "clean_to_trap_flip",
    "trap_to_clean_flip",
    "residual_cosine",
    "residual_l2_distance",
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
        writer = csv.DictWriter(handle, fieldnames=PATCH_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in PATCH_COLUMNS} for row in rows)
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
        raise ValueError("[model].layers must be a non-empty list of decoder layer indices")
    if not all(isinstance(layer, int) and not isinstance(layer, bool) for layer in raw):
        raise TypeError("[model].layers must contain only integers")
    layers = tuple(int(layer) for layer in raw)
    if any(layer < 0 for layer in layers):
        raise ValueError("[model].layers must contain only non-negative indices")
    if len(layers) != len(set(layers)):
        raise ValueError("[model].layers must not contain duplicates")
    return layers


def _load_pair(config: dict[str, Any]) -> tuple[str, Any, Any]:
    dataset_cfg = table(config, "dataset")
    dataset_id = str(dataset_cfg.get("id") or dataset_cfg.get("preset") or "").strip()
    pair_id = str(dataset_cfg.get("pair_id") or "").strip()
    if not dataset_id:
        raise ValueError("[dataset].id or [dataset].preset is required")
    if not pair_id:
        raise ValueError("[dataset].pair_id is required")

    trap_condition = str(dataset_cfg.get("trap_condition", "trap")).strip()
    clean_condition = str(dataset_cfg.get("clean_condition", "clean_twin")).strip()
    if not trap_condition or not clean_condition:
        raise ValueError("trap_condition and clean_condition must be non-empty")
    if trap_condition == clean_condition:
        raise ValueError("trap_condition and clean_condition must differ")

    paired = [case for case in lure_dataset_cases(dataset_id) if case.pair_id == pair_id]
    if not paired:
        raise ValueError(f"dataset {dataset_id!r} has no pair_id {pair_id!r}")

    def one(condition: str) -> Any:
        matched = [case for case in paired if case.condition == condition]
        if len(matched) != 1:
            raise ValueError(
                f"pair {pair_id!r} must have exactly one {condition!r} case; "
                f"found {len(matched)}"
            )
        return matched[0]

    trap_case = one(trap_condition)
    clean_case = one(clean_condition)
    return dataset_id, trap_case, clean_case


def _summary(result: dict[str, Any], *, dataset_id: str, model_id: str) -> dict[str, Any]:
    rows = result["layers"]
    trap_preferred = result["trap_baseline"]["preferred_answer"]
    clean_preferred = result["clean_baseline"]["preferred_answer"]
    return {
        "dataset": dataset_id,
        "model_id": model_id,
        "trap_case_id": result["trap_case_id"],
        "clean_case_id": result["clean_case_id"],
        "layers_probed": [row["layer"] for row in rows],
        "trap_baseline_margin": result["trap_baseline"]["choice_margin"],
        "clean_baseline_margin": result["clean_baseline"]["choice_margin"],
        "trap_baseline_preferred": trap_preferred,
        "clean_baseline_preferred": clean_preferred,
        "behavior_pair_valid": trap_preferred == "lure" and clean_preferred == "correct",
        "trap_common_prefix_tokens": result["trap_common_prefix_tokens"],
        "clean_common_prefix_tokens": result["clean_common_prefix_tokens"],
        "trap_patch_token_index": result["trap_patch_token_index"],
        "clean_patch_token_index": result["clean_patch_token_index"],
        "clean_to_trap_flip_layers": [
            row["layer"] for row in rows if row["clean_to_trap_flip"]
        ],
        "trap_to_clean_flip_layers": [
            row["layer"] for row in rows if row["trap_to_clean_flip"]
        ],
        "bidirectional_flip_layers": [
            row["layer"]
            for row in rows
            if row["clean_to_trap_flip"] and row["trap_to_clean_flip"]
        ],
    }


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_id, trap_case, clean_case = _load_pair(config)
    layers = _layers(config)
    model_cfg = table(config, "model")
    prompt_cfg = table(config, "prompt")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    block_path_template = str(
        model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE)
    ).strip()
    if not block_path_template:
        raise ValueError("[model].block_path_template must be non-empty")
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))
    enable_thinking = bool(prompt_cfg.get("enable_thinking", False))
    if enable_thinking:
        raise ValueError("choice-layer patching is defined only for thinking OFF")

    manifest = {
        "run_name": name,
        "job": "choice_layer_patching",
        "started_at": _timestamp(),
        "dataset": dataset_id,
        "pair_id": trap_case.pair_id,
        "trap_case_id": trap_case.case_id,
        "clean_case_id": clean_case.case_id,
        "layers": list(layers),
        "model_id": model_id,
        "dtype": dtype,
        "device_map": device_map,
        "block_path_template": block_path_template,
        "prompt_protocol": "qwen_chat_template_thinking_off",
        "patch_protocol": "post_block_full_residual_last_prompt_token_bidirectional",
        "system_prompt": system_prompt,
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
        print(f"[choice-layer-patch] fp32 output head: {head_status}", flush=True)
        result = bidirectional_choice_layer_patch(
            model,
            tokenizer,
            trap_case,
            clean_case,
            layers,
            system_prompt=system_prompt,
            block_path_template=block_path_template,
        )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    rows = [
        {
            **row,
            "trap_case_id": result["trap_case_id"],
            "clean_case_id": result["clean_case_id"],
        }
        for row in result["layers"]
    ]
    summary = _summary(result, dataset_id=dataset_id, model_id=model_id)
    _write_csv(run_dir / "layer_patches.csv", rows)
    _write_json(run_dir / "layer_patches.json", result)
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

    for row in rows:
        print(
            f"[layer {row['layer']}] clean->trap {row['clean_to_trap_margin']:+.4f} "
            f"(delta {row['clean_to_trap_delta']:+.4f}, "
            f"flip={row['clean_to_trap_flip']}) | "
            f"trap->clean {row['trap_to_clean_margin']:+.4f} "
            f"(delta {row['trap_to_clean_delta']:+.4f}, "
            f"flip={row['trap_to_clean_flip']})",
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
