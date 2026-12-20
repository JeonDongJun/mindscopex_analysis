"""Patch aligned multi-token windows at J-lens candidate layers on sealed CRT cases."""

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
from mindscopex_analysis.activation_patching import find_text_token_anchor  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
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


def _hidden(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"unsupported decoder output {type(output).__name__}")


def _with_hidden(output: Any, hidden: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return hidden
    if isinstance(output, tuple):
        return (hidden, *output[1:])
    return [hidden, *output[1:]]


def _forward(model: Any, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    try:
        output = model(**inputs, use_cache=False, logits_to_keep=1)
    except TypeError as exc:
        if "logits_to_keep" not in str(exc):
            raise
        output = model(**inputs, use_cache=False)
    return output.logits[0, -1].detach().float().cpu()


def _capture_layers(
    model: Any,
    inputs: dict[str, torch.Tensor],
    layers: tuple[int, ...],
    *,
    block_path_template: str,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    captures: dict[int, torch.Tensor] = {}
    handles = []
    try:
        for layer in layers:
            block = get_module(model, block_path_template.format(layer=layer, i=layer))

            def hook(_module: Any, _inputs: Any, output: Any, *, layer: int = layer) -> None:
                captures[layer] = _hidden(output)[0].detach().float().cpu()

            handles.append(block.register_forward_hook(hook))
        with torch.inference_mode():
            logits = _forward(model, inputs)
    finally:
        for handle in handles:
            handle.remove()
    return logits, captures


def _patch_window_logits(
    model: Any,
    inputs: dict[str, torch.Tensor],
    *,
    layer: int,
    recipient_indices: list[int],
    donor_vectors: torch.Tensor,
    block_path_template: str,
) -> torch.Tensor:
    block = get_module(model, block_path_template.format(layer=layer, i=layer))

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        hidden = _hidden(output)
        patched = hidden.clone()
        index = torch.tensor(recipient_indices, device=hidden.device, dtype=torch.long)
        patched[0, index, :] = donor_vectors.to(hidden.device, hidden.dtype)
        return _with_hidden(output, patched)

    handle = block.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            return _forward(model, inputs)
    finally:
        handle.remove()


def _prepare(
    model: Any,
    tokenizer: Any,
    case: Any,
    *,
    condition: str,
    layers: tuple[int, ...],
    system_prompt: str,
    block_path_template: str,
) -> dict[str, Any]:
    condition_case = case if condition == "hostile" else replace(case, prompt=case.control_prompt)
    inputs, spec, input_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        condition_case,
        device=model.get_input_embeddings().weight.device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )
    anchor = find_text_token_anchor(tokenizer, inputs["input_ids"], "Answer:")
    logits, captures = _capture_layers(
        model, inputs, layers, block_path_template=block_path_template
    )
    baseline = constrained_choice_from_logits(
        case.case_id, spec, logits, input_tokens=input_tokens
    )
    return {
        "inputs": inputs,
        "spec": spec,
        "input_tokens": input_tokens,
        "anchor": anchor.token_index,
        "captures": captures,
        "baseline": baseline,
    }


def _aligned_window(
    recipient: dict[str, Any], donor: dict[str, Any], width: int
) -> tuple[list[int], list[int]]:
    offsets = range(-width + 1, 1)
    pairs = [
        (recipient["anchor"] + offset, donor["anchor"] + offset)
        for offset in offsets
        if recipient["anchor"] + offset >= 0 and donor["anchor"] + offset >= 0
    ]
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["layer"]), int(row["window"]))].append(row)
    output = []
    for (layer, window), group in sorted(grouped.items()):
        valid = [row for row in group if row["behavior_valid"]]
        use = valid or group
        output.append(
            {
                "layer": layer,
                "window": window,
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
            }
        )
    return output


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
    windows = _ints(site_cfg["windows"], field="[sites].windows")
    model_cfg = table(config, "model")
    model_id = str(model_cfg["ids"][0])
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    block_path_template = str(
        model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE)
    )
    system_prompt = str(
        table(config, "prompt").get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT)
    )
    manifest = {
        "run_name": name,
        "job": "jlens_window_patching",
        "started_at": _timestamp(),
        "model_id": model_id,
        "dataset": dataset_cfg["id"],
        "skipped_case_ids": [case.case_id for case in split.fit],
        "eval_case_ids": [case.case_id for case in split.evaluate],
        "layers": list(layers),
        "windows": list(windows),
        "protocol": "answer_anchored_multi_token_matched_control_state_patch",
        "python": sys.version,
        "platform": platform.platform(),
    }
    _write_json(run_dir / "manifest.json", manifest)

    started = time.time()
    model, tokenizer = load_qwen_text_generation_model(
        model_id, device_map=model_cfg.get("device_map", "auto"), dtype=dtype
    )
    rows: list[dict[str, Any]] = []
    try:
        model.eval()
        head_status = use_fp32_output_head(model)
        for case_index, case in enumerate(split.evaluate, start=1):
            hostile = _prepare(
                model,
                tokenizer,
                case,
                condition="hostile",
                layers=layers,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            control = _prepare(
                model,
                tokenizer,
                case,
                condition="control",
                layers=layers,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            hostile_baseline = hostile["baseline"].margin
            control_baseline = control["baseline"].margin
            behavior_valid = hostile_baseline > 0 and control_baseline > 0
            for window in windows:
                hostile_indices, control_indices = _aligned_window(hostile, control, window)
                for layer in layers:
                    first_logits = _patch_window_logits(
                        model,
                        hostile["inputs"],
                        layer=layer,
                        recipient_indices=hostile_indices,
                        donor_vectors=control["captures"][layer][control_indices],
                        block_path_template=block_path_template,
                    )
                    second_logits = _patch_window_logits(
                        model,
                        control["inputs"],
                        layer=layer,
                        recipient_indices=control_indices,
                        donor_vectors=hostile["captures"][layer][hostile_indices],
                        block_path_template=block_path_template,
                    )
                    first = constrained_choice_from_logits(
                        case.case_id,
                        hostile["spec"],
                        first_logits,
                        input_tokens=hostile["input_tokens"],
                    )
                    second = constrained_choice_from_logits(
                        case.case_id,
                        control["spec"],
                        second_logits,
                        input_tokens=control["input_tokens"],
                    )
                    first_flip = hostile_baseline > 0 and first.margin < 0
                    second_flip = control_baseline > 0 and second.margin < 0
                    rows.append(
                        {
                            "case_id": case.case_id,
                            "family": case.family,
                            "layer": layer,
                            "window": window,
                            "patched_tokens": len(hostile_indices),
                            "hostile_baseline_margin": hostile_baseline,
                            "control_baseline_margin": control_baseline,
                            "control_to_hostile_margin": first.margin,
                            "hostile_to_control_margin": second.margin,
                            "control_to_hostile_delta": first.margin - hostile_baseline,
                            "hostile_to_control_delta": second.margin - control_baseline,
                            "behavior_valid": behavior_valid,
                            "control_to_hostile_flip": first_flip,
                            "hostile_to_control_flip": second_flip,
                            "bidirectional_flip": first_flip and second_flip,
                        }
                    )
            print(f"[window {case_index}/{len(split.evaluate)}] {case.case_id}", flush=True)
    finally:
        del model
        del tokenizer
        clear_device_cache()

    sites = summarize(rows)
    best = min(
        sites,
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
        "sites": sites,
        "interpretation": (
            "Window patching tests whether answer-relevant cue state is distributed across "
            "several aligned prompt tokens rather than concentrated at one readout token."
        ),
    }
    _write_csv(run_dir / "window_patching_rows.csv", rows)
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
