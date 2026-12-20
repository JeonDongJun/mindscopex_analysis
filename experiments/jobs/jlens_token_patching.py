"""Test whether J-lens-readable CRT sites are causally sufficient by state patching."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import replace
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
    capture_layer_vectors,
    find_text_token_anchor,
    logits_with_layer_patch,
)
from mindscopex_analysis.choice_scoring import (  # noqa: E402
    constrained_choice_from_logits,
    prepare_constrained_choice_inputs,
)
from mindscopex_analysis.j_lens_analysis import stratified_j_lens_split  # noqa: E402
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _ints(raw: Any, *, field: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{field} must be a non-empty list")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in raw):
        raise TypeError(f"{field} must contain integers")
    values = tuple(int(value) for value in raw)
    if len(values) != len(set(values)):
        raise ValueError(f"{field} must not contain duplicates")
    return values


def _model_id(config: dict[str, Any]) -> str:
    raw = table(config, "model").get("ids")
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        return raw[0]
    raise ValueError("[model].ids must contain exactly one model")


def _prepare(
    model: Any,
    tokenizer: Any,
    case: Any,
    *,
    condition: str,
    layers: tuple[int, ...],
    position: int,
    anchor_mode: str,
    system_prompt: str,
    block_path_template: str,
) -> dict[str, Any]:
    condition_case = case if condition == "hostile" else replace(case, prompt=case.control_prompt)
    device = model.get_input_embeddings().weight.device
    inputs, spec, input_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        condition_case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )
    if anchor_mode == "answer":
        anchor_index = find_text_token_anchor(
            tokenizer, inputs["input_ids"], "Answer:"
        ).token_index
    elif anchor_mode == "last_prompt":
        anchor_index = int(inputs["input_ids"].shape[-1]) - 1
    else:
        raise ValueError(f"unknown anchor_mode {anchor_mode!r}")
    token_index = anchor_index + position
    logits, vectors = capture_layer_vectors(
        model,
        inputs,
        layers,
        token_index=token_index,
        block_path_template=block_path_template,
    )
    baseline = constrained_choice_from_logits(
        case.case_id, spec, logits, input_tokens=input_tokens
    )
    return {
        "case": case,
        "condition": condition,
        "inputs": inputs,
        "spec": spec,
        "input_tokens": input_tokens,
        "token_index": token_index,
        "vectors": vectors,
        "baseline": baseline,
    }


def summarize_patch_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["layer"]), int(row["position"]))].append(row)
    summaries: list[dict[str, Any]] = []
    for (layer, position), group in sorted(grouped.items()):
        valid = [row for row in group if row["behavior_valid"]]
        use = valid or group
        summaries.append(
            {
                "layer": layer,
                "position": position,
                "n": len(group),
                "n_behavior_valid": len(valid),
                "mean_control_to_hostile_delta": sum(
                    float(row["control_to_hostile_delta"]) for row in use
                )
                / len(use),
                "mean_hostile_to_control_delta": sum(
                    float(row["hostile_to_control_delta"]) for row in use
                )
                / len(use),
                "control_to_hostile_flips": sum(
                    bool(row["control_to_hostile_flip"]) for row in valid
                ),
                "hostile_to_control_flips": sum(
                    bool(row["hostile_to_control_flip"]) for row in valid
                ),
                "bidirectional_flips": sum(bool(row["bidirectional_flip"]) for row in valid),
                "mean_patch_distance": sum(float(row["residual_l2_distance"]) for row in group)
                / len(group),
            }
        )
    return summaries


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_cfg = table(config, "dataset")
    cases = lure_dataset_cases(
        str(dataset_cfg["id"]), families=tuple(dataset_cfg["families"])
    )
    split = stratified_j_lens_split(
        cases,
        fit_per_family=int(dataset_cfg["skip_per_family"]),
        eval_per_family=int(dataset_cfg["eval_per_family"]),
        seed=int(dataset_cfg["split_seed"]),
    )
    site_cfg = table(config, "sites")
    layers = _ints(site_cfg["layers"], field="[sites].layers")
    positions = _ints(site_cfg["positions"], field="[sites].positions")
    anchor_mode = str(site_cfg.get("anchor", "answer"))
    model_cfg = table(config, "model")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    block_path_template = str(
        model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE)
    )
    prompt_cfg = table(config, "prompt")
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))

    manifest = {
        "run_name": name,
        "job": "jlens_token_patching",
        "started_at": _timestamp(),
        "model_id": model_id,
        "dataset": dataset_cfg["id"],
        "split_seed": dataset_cfg["split_seed"],
        "skipped_case_ids": [case.case_id for case in split.fit],
        "eval_case_ids": [case.case_id for case in split.evaluate],
        "layers": list(layers),
        "positions": list(positions),
        "anchor": anchor_mode,
        "protocol": "matched_control_full_residual_bidirectional_layer_by_token_patch",
        "python": sys.version,
        "platform": platform.platform(),
    }
    _write_json(run_dir / "manifest.json", manifest)

    started = time.time()
    model, tokenizer = load_qwen_text_generation_model(
        model_id, device_map=device_map, dtype=dtype
    )
    rows: list[dict[str, Any]] = []
    try:
        model.eval()
        head_status = use_fp32_output_head(model)
        for case_index, case in enumerate(split.evaluate, start=1):
            for position in positions:
                hostile = _prepare(
                    model,
                    tokenizer,
                    case,
                    condition="hostile",
                    layers=layers,
                    position=position,
                    anchor_mode=anchor_mode,
                    system_prompt=system_prompt,
                    block_path_template=block_path_template,
                )
                control = _prepare(
                    model,
                    tokenizer,
                    case,
                    condition="control",
                    layers=layers,
                    position=position,
                    anchor_mode=anchor_mode,
                    system_prompt=system_prompt,
                    block_path_template=block_path_template,
                )
                hostile_baseline = hostile["baseline"].margin
                control_baseline = control["baseline"].margin
                behavior_valid = hostile_baseline > 0 and control_baseline > 0
                for layer in layers:
                    control_to_hostile_logits = logits_with_layer_patch(
                        model,
                        hostile["inputs"],
                        layer=layer,
                        token_index=hostile["token_index"],
                        replacement=control["vectors"][layer],
                        block_path_template=block_path_template,
                    )
                    hostile_to_control_logits = logits_with_layer_patch(
                        model,
                        control["inputs"],
                        layer=layer,
                        token_index=control["token_index"],
                        replacement=hostile["vectors"][layer],
                        block_path_template=block_path_template,
                    )
                    control_to_hostile = constrained_choice_from_logits(
                        case.case_id,
                        hostile["spec"],
                        control_to_hostile_logits,
                        input_tokens=hostile["input_tokens"],
                    )
                    hostile_to_control = constrained_choice_from_logits(
                        case.case_id,
                        control["spec"],
                        hostile_to_control_logits,
                        input_tokens=control["input_tokens"],
                    )
                    first_flip = hostile_baseline > 0 and control_to_hostile.margin < 0
                    second_flip = control_baseline > 0 and hostile_to_control.margin < 0
                    rows.append(
                        {
                            "case_id": case.case_id,
                            "family": case.family,
                            "layer": layer,
                            "position": position,
                            "hostile_token_index": hostile["token_index"],
                            "control_token_index": control["token_index"],
                            "hostile_baseline_margin": hostile_baseline,
                            "control_baseline_margin": control_baseline,
                            "control_to_hostile_margin": control_to_hostile.margin,
                            "hostile_to_control_margin": hostile_to_control.margin,
                            "control_to_hostile_delta": (
                                control_to_hostile.margin - hostile_baseline
                            ),
                            "hostile_to_control_delta": (
                                hostile_to_control.margin - control_baseline
                            ),
                            "behavior_valid": behavior_valid,
                            "control_to_hostile_flip": first_flip,
                            "hostile_to_control_flip": second_flip,
                            "bidirectional_flip": first_flip and second_flip,
                            "residual_l2_distance": float(
                                (
                                    hostile["vectors"][layer]
                                    - control["vectors"][layer]
                                )
                                .norm()
                                .item()
                            ),
                        }
                    )
            print(f"[patch {case_index}/{len(split.evaluate)}] {case.case_id}", flush=True)
    finally:
        del model
        del tokenizer
        clear_device_cache()

    site_summary = summarize_patch_rows(rows)
    best = min(
        site_summary,
        key=lambda item: (
            -item["control_to_hostile_flips"],
            -item["bidirectional_flips"],
            item["mean_control_to_hostile_delta"],
        ),
    )
    summary = {
        "model_id": model_id,
        "n_eval": len(split.evaluate),
        "n_behavior_valid": best["n_behavior_valid"],
        "best_site": best,
        "sites": site_summary,
        "interpretation": (
            "A readable J-lens site is causally useful only if matched-control state "
            "replacement reduces hostile lure margins and preferably flips held-out choices."
        ),
    }
    _write_csv(run_dir / "token_patching_rows.csv", rows)
    _write_json(run_dir / "summary.json", summary)
    manifest.update(
        {
            "finished_at": _timestamp(),
            "elapsed_seconds": round(time.time() - started, 3),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "fp32_output_head": head_status,
            "summary": summary,
        }
    )
    _write_json(run_dir / "manifest.json", manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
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
