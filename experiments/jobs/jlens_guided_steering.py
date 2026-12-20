"""Causally test a J-lens-localized CRT cue direction on held-out prompts."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import shutil
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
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
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.choice_scoring import (  # noqa: E402
    constrained_choice_from_logits,
    prepare_constrained_choice_inputs,
)
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.j_lens_analysis import stratified_j_lens_split  # noqa: E402
from mindscopex_analysis.jlens_steering import (  # noqa: E402
    robust_paired_direction,
    select_calibration_alpha,
    summarize_steering_rows,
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


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _model_id(config: dict[str, Any]) -> str:
    raw = table(config, "model").get("ids")
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        return raw[0]
    if isinstance(raw, str):
        return raw
    raise ValueError("[model].ids must name exactly one model")


def _numbers(raw: Any, *, field: str) -> tuple[float, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{field} must be a non-empty list")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in raw):
        raise TypeError(f"{field} must contain only numbers")
    values = tuple(float(value) for value in raw)
    if any(value <= 0 for value in values) or len(values) != len(set(values)):
        raise ValueError(f"{field} must contain unique positive numbers")
    return values


def _condition_case(case: Any, condition: str) -> Any:
    if condition == "hostile":
        return case
    if condition == "control" and case.control_prompt:
        return replace(case, prompt=case.control_prompt)
    raise ValueError(f"case {case.case_id!r} has no {condition!r} condition")


def _prepare_case(
    model: Any,
    tokenizer: Any,
    case: Any,
    *,
    condition: str,
    layer: int,
    position: int,
    anchor_mode: str,
    system_prompt: str,
    block_path_template: str,
) -> dict[str, Any]:
    condition_case = _condition_case(case, condition)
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
        answer_anchor = find_text_token_anchor(tokenizer, inputs["input_ids"], "Answer:")
        anchor = answer_anchor.as_row()
    elif anchor_mode == "last_prompt":
        anchor = {
            "token_index": int(inputs["input_ids"].shape[-1]) - 1,
            "text": "<last_prompt>",
        }
    else:
        raise ValueError(f"unknown anchor mode {anchor_mode!r}")
    token_index = int(anchor["token_index"]) + position
    if token_index < 0 or token_index >= inputs["input_ids"].shape[-1]:
        raise ValueError(f"position {position} is outside case {case.case_id}")
    logits, vectors = capture_layer_vectors(
        model,
        inputs,
        [layer],
        token_index=token_index,
        block_path_template=block_path_template,
    )
    score = constrained_choice_from_logits(
        case.case_id,
        spec,
        logits,
        input_tokens=input_tokens,
    )
    task_correct = score.margin < 0 if condition == "hostile" else score.margin > 0
    return {
        "case": case,
        "condition_case": condition_case,
        "condition": condition,
        "inputs": inputs,
        "spec": spec,
        "input_tokens": input_tokens,
        "token_index": token_index,
        "anchor": anchor,
        "vector": vectors[layer],
        "baseline": score,
        "baseline_task_correct": task_correct,
    }


def _edit_row(
    model: Any,
    prepared: dict[str, Any],
    *,
    layer: int,
    delta: torch.Tensor,
    arm: str,
    alpha: float,
    draw: int = -1,
    block_path_template: str,
) -> dict[str, Any]:
    replacement = prepared["vector"] + delta
    logits = logits_with_layer_patch(
        model,
        prepared["inputs"],
        layer=layer,
        token_index=prepared["token_index"],
        replacement=replacement,
        block_path_template=block_path_template,
    )
    edited = constrained_choice_from_logits(
        prepared["case"].case_id,
        prepared["spec"],
        logits,
        input_tokens=prepared["input_tokens"],
    )
    baseline = prepared["baseline"]
    edited_task_correct = (
        edited.margin < 0 if prepared["condition"] == "hostile" else edited.margin > 0
    )
    return {
        "case_id": prepared["case"].case_id,
        "family": prepared["case"].family,
        "condition": prepared["condition"],
        "arm": arm,
        "alpha": alpha,
        "draw": draw,
        "layer": layer,
        "position": prepared["token_index"] - prepared["anchor"]["token_index"],
        "absolute_position": prepared["token_index"],
        "baseline_margin": baseline.margin,
        "edited_margin": edited.margin,
        "margin_delta": edited.margin - baseline.margin,
        "baseline_task_correct": prepared["baseline_task_correct"],
        "edited_task_correct": edited_task_correct,
        "task_flip": edited_task_correct != prepared["baseline_task_correct"],
    }


def _random_directions(direction: torch.Tensor, *, draws: int, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    norm = direction.norm()
    output: list[torch.Tensor] = []
    for _ in range(draws):
        vector = torch.randn(direction.shape, generator=generator)
        output.append(vector / vector.norm().clamp_min(1e-12) * norm)
    return output


def _stratified_sample(cases: list[Any], *, per_family: int, seed: int) -> list[Any]:
    grouped: dict[str, list[Any]] = defaultdict(list)
    for case in cases:
        grouped[case.family].append(case)
    selected: list[Any] = []
    for family, group in sorted(grouped.items()):
        shuffled = list(group)
        random.Random(f"{seed}:{family}:transfer").shuffle(shuffled)
        if len(shuffled) < per_family:
            raise ValueError(f"transfer family {family!r} has fewer than {per_family} cases")
        selected.extend(shuffled[:per_family])
    return selected


def _null_test(rows: list[dict[str, Any]], *, alpha: float) -> dict[str, Any]:
    target = [
        row
        for row in rows
        if row["arm"] == "target" and float(row["alpha"]) == alpha
    ]
    random_rows = [row for row in rows if row["arm"] == "random"]
    target_mean = sum(float(row["margin_delta"]) for row in target) / len(target)
    by_draw: dict[int, list[float]] = defaultdict(list)
    for row in random_rows:
        by_draw[int(row["draw"])].append(float(row["margin_delta"]))
    null_means = [sum(values) / len(values) for _, values in sorted(by_draw.items())]
    return {
        "target_mean_margin_delta": target_mean,
        "random_mean_margin_deltas": null_means,
        "one_sided_empirical_p": (
            (1 + sum(value <= target_mean for value in null_means)) / (1 + len(null_means))
            if null_means
            else None
        ),
        "target_better_than_all_random": bool(null_means)
        and target_mean < min(null_means),
    }


def _replace_output_delta(output: Any, token_index: int, delta: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        hidden = output
    elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        hidden = output[0]
    else:
        raise TypeError(f"unsupported decoder output {type(output).__name__}")
    # Cached generation steps contain only the newly generated token.
    if hidden.ndim != 3 or token_index >= hidden.shape[1]:
        return output
    patched = hidden.clone()
    patched[:, token_index, :] += delta.to(hidden.device, hidden.dtype)
    if isinstance(output, torch.Tensor):
        return patched
    if isinstance(output, tuple):
        return (patched, *output[1:])
    return [patched, *output[1:]]


@contextmanager
def _generation_steering_hook(
    model: Any,
    *,
    layer: int,
    token_index: int,
    delta: torch.Tensor,
    block_path_template: str,
):
    block = get_module(model, block_path_template.format(layer=layer, i=layer))

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        return _replace_output_delta(output, token_index, delta)

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _free_generation_rows(
    model: Any,
    tokenizer: Any,
    prepared_eval: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    model_id: str,
    layer: int,
    anchor_mode: str,
    direction: torch.Tensor,
    alpha: float,
    max_new_tokens: int,
    system_prompt: str,
    block_path_template: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    valid = [
        hostile
        for hostile, control in prepared_eval
        if hostile["baseline"].margin > 0 and control["baseline"].margin > 0
    ]
    for index, hostile in enumerate(valid, start=1):
        case = hostile["case"]
        baseline = generate_qwen_text_response(
            model,
            tokenizer,
            case,
            model_id=model_id,
            enable_thinking=False,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        # Confirm the generation path resolves the same prompt position used for scoring.
        generation_inputs = prepare_qwen_inputs(
            tokenizer,
            case.prompt,
            system_prompt=system_prompt,
            enable_thinking=False,
            use_chat_template=True,
        )
        if anchor_mode == "answer":
            generation_anchor_index = find_text_token_anchor(
                tokenizer, generation_inputs["input_ids"], "Answer:"
            ).token_index
        elif anchor_mode == "last_prompt":
            generation_anchor_index = int(generation_inputs["input_ids"].shape[-1]) - 1
        else:
            raise ValueError(f"unknown anchor mode {anchor_mode!r}")
        token_index = generation_anchor_index + (
            hostile["token_index"] - int(hostile["anchor"]["token_index"])
        )
        with _generation_steering_hook(
            model,
            layer=layer,
            token_index=token_index,
            delta=-alpha * direction,
            block_path_template=block_path_template,
        ):
            edited = generate_qwen_text_response(
                model,
                tokenizer,
                case,
                model_id=model_id,
                enable_thinking=False,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        rows.append(
            {
                "case_id": case.case_id,
                "family": case.family,
                "baseline_label": baseline.answer_label,
                "baseline_answer": baseline.answer,
                "baseline_raw_text": baseline.raw_text,
                "baseline_reasoning_tokens": baseline.reasoning_tokens,
                "edited_label": edited.answer_label,
                "edited_answer": edited.answer,
                "edited_raw_text": edited.raw_text,
                "edited_reasoning_tokens": edited.reasoning_tokens,
            }
        )
        print(
            f"[freegen {index}/{len(valid)}] {case.case_id} "
            f"{baseline.answer_label}->{edited.answer_label}",
            flush=True,
        )
    return rows


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_cfg = table(config, "dataset")
    families = tuple(dataset_cfg["families"])
    cases = lure_dataset_cases(str(dataset_cfg["id"]), families=families)
    split = stratified_j_lens_split(
        cases,
        fit_per_family=int(dataset_cfg["fit_per_family"]),
        eval_per_family=int(dataset_cfg["eval_per_family"]),
        seed=int(dataset_cfg["split_seed"]),
    )
    localization = table(config, "localization")
    layer = int(localization["layer"])
    position = int(localization["position"])
    anchor_mode = str(localization.get("anchor", "answer"))
    intervention = table(config, "intervention")
    alphas = _numbers(intervention["alphas"], field="[intervention].alphas")
    random_draws = int(intervention.get("random_draws", 10))
    intervention_seed = int(intervention.get("seed", 1234))
    max_control_drop = float(intervention.get("max_control_accuracy_drop", 0.05))
    transfer_cfg = table(config, "transfer_dataset")
    transfer_cases = _stratified_sample(
        lure_dataset_cases(str(transfer_cfg["id"]), families=families),
        per_family=int(transfer_cfg["per_family"]),
        seed=int(transfer_cfg.get("seed", 31415)),
    )

    model_cfg = table(config, "model")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    block_path_template = str(
        model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE)
    )
    prompt_cfg = table(config, "prompt")
    if bool(prompt_cfg.get("enable_thinking", False)):
        raise ValueError("J-lens-guided steering requires thinking OFF")
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))
    free_cfg = table(config, "free_generation")

    manifest = {
        "run_name": name,
        "job": "jlens_guided_steering",
        "started_at": _timestamp(),
        "model_id": model_id,
        "dataset": dataset_cfg["id"],
        "transfer_dataset": transfer_cfg["id"],
        "fit_case_ids": [case.case_id for case in split.fit],
        "eval_case_ids": [case.case_id for case in split.evaluate],
        "transfer_case_ids": [case.case_id for case in transfer_cases],
        "localization": {
            "layer": layer,
            "position": position,
            "anchor": anchor_mode,
            "source": "2B Hagendorff J-lens pilot best correlation advantage",
        },
        "alphas": list(alphas),
        "random_draws": random_draws,
        "intervention_seed": intervention_seed,
        "direction_protocol": "robust_mean_unit(hostile_minus_matched_control)",
        "edit_protocol": "subtract_alpha_times_typical_pair_direction_at_one_token",
        "python": sys.version,
        "platform": platform.platform(),
    }
    _write_json(run_dir / "manifest.json", manifest)

    started = time.time()
    model, tokenizer = load_qwen_text_generation_model(
        model_id, device_map=device_map, dtype=dtype
    )
    try:
        model.eval()
        head_status = use_fp32_output_head(model)
        print(f"[steering] fp32 output head: {head_status}", flush=True)

        fit_prepared: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for index, case in enumerate(split.fit, start=1):
            hostile = _prepare_case(
                model,
                tokenizer,
                case,
                condition="hostile",
                layer=layer,
                position=position,
                anchor_mode=anchor_mode,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            control = _prepare_case(
                model,
                tokenizer,
                case,
                condition="control",
                layer=layer,
                position=position,
                anchor_mode=anchor_mode,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            fit_prepared.append((hostile, control))
            print(f"[direction {index}/{len(split.fit)}] {case.case_id}", flush=True)

        direction, direction_diagnostics = robust_paired_direction(
            [hostile["vector"] for hostile, _ in fit_prepared],
            [control["vector"] for _, control in fit_prepared],
        )
        torch.save(direction, run_dir / "intuition_direction.pt")

        calibration_rows: list[dict[str, Any]] = []
        for alpha in alphas:
            for hostile, control in fit_prepared:
                for prepared in (hostile, control):
                    calibration_rows.append(
                        _edit_row(
                            model,
                            prepared,
                            layer=layer,
                            delta=-alpha * direction,
                            arm="target",
                            alpha=alpha,
                            block_path_template=block_path_template,
                        )
                    )
        selected_alpha, calibration_summary = select_calibration_alpha(
            calibration_rows, max_control_accuracy_drop=max_control_drop
        )
        print(f"[steering] selected alpha={selected_alpha:.3f}", flush=True)

        prepared_eval: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for index, case in enumerate(split.evaluate, start=1):
            hostile = _prepare_case(
                model,
                tokenizer,
                case,
                condition="hostile",
                layer=layer,
                position=position,
                anchor_mode=anchor_mode,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            control = _prepare_case(
                model,
                tokenizer,
                case,
                condition="control",
                layer=layer,
                position=position,
                anchor_mode=anchor_mode,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            prepared_eval.append((hostile, control))
            print(f"[eval capture {index}/{len(split.evaluate)}] {case.case_id}", flush=True)

        eval_rows: list[dict[str, Any]] = []
        for alpha in alphas:
            for hostile, _ in prepared_eval:
                eval_rows.append(
                    _edit_row(
                        model,
                        hostile,
                        layer=layer,
                        delta=-alpha * direction,
                        arm="target",
                        alpha=alpha,
                        block_path_template=block_path_template,
                    )
                )
                eval_rows.append(
                    _edit_row(
                        model,
                        hostile,
                        layer=layer,
                        delta=alpha * direction,
                        arm="reverse",
                        alpha=alpha,
                        block_path_template=block_path_template,
                    )
                )
        for _, control in prepared_eval:
            eval_rows.append(
                _edit_row(
                    model,
                    control,
                    layer=layer,
                    delta=-selected_alpha * direction,
                    arm="control_target",
                    alpha=selected_alpha,
                    block_path_template=block_path_template,
                )
            )
        random_directions = _random_directions(
            direction, draws=random_draws, seed=intervention_seed
        )
        for draw, random_direction in enumerate(random_directions):
            for hostile, _ in prepared_eval:
                eval_rows.append(
                    _edit_row(
                        model,
                        hostile,
                        layer=layer,
                        delta=-selected_alpha * random_direction,
                        arm="random",
                        alpha=selected_alpha,
                        draw=draw,
                        block_path_template=block_path_template,
                    )
                )

        prepared_transfer: list[tuple[dict[str, Any], dict[str, Any]]] = []
        transfer_rows: list[dict[str, Any]] = []
        for index, case in enumerate(transfer_cases, start=1):
            hostile = _prepare_case(
                model,
                tokenizer,
                case,
                condition="hostile",
                layer=layer,
                position=position,
                anchor_mode=anchor_mode,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            control = _prepare_case(
                model,
                tokenizer,
                case,
                condition="control",
                layer=layer,
                position=position,
                anchor_mode=anchor_mode,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            prepared_transfer.append((hostile, control))
            for prepared, arm in ((hostile, "target"), (control, "control_target")):
                transfer_rows.append(
                    _edit_row(
                        model,
                        prepared,
                        layer=layer,
                        delta=-selected_alpha * direction,
                        arm=arm,
                        alpha=selected_alpha,
                        block_path_template=block_path_template,
                    )
                )
            print(f"[transfer {index}/{len(transfer_cases)}] {case.case_id}", flush=True)
        for draw, random_direction in enumerate(random_directions):
            for hostile, _ in prepared_transfer:
                transfer_rows.append(
                    _edit_row(
                        model,
                        hostile,
                        layer=layer,
                        delta=-selected_alpha * random_direction,
                        arm="random",
                        alpha=selected_alpha,
                        draw=draw,
                        block_path_template=block_path_template,
                    )
                )

        free_rows = (
            _free_generation_rows(
                model,
                tokenizer,
                prepared_eval,
                model_id=model_id,
                layer=layer,
                anchor_mode=anchor_mode,
                direction=direction,
                alpha=selected_alpha,
                max_new_tokens=int(free_cfg.get("max_new_tokens", 64)),
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            if bool(free_cfg.get("enabled", True))
            else []
        )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    eval_summary = summarize_steering_rows(eval_rows)
    transfer_summary = summarize_steering_rows(transfer_rows)
    selected_eval = [
        item
        for item in eval_summary
        if item["arm"] in {"target", "control_target"}
        and item["alpha"] == selected_alpha
    ]
    summary = {
        "model_id": model_id,
        "localization": {
            "layer": layer,
            "position": position,
            "anchor": anchor_mode,
        },
        "direction_diagnostics": direction_diagnostics,
        "selected_alpha": selected_alpha,
        "calibration": calibration_summary,
        "n_eval": len(prepared_eval),
        "n_behavior_valid": sum(
            hostile["baseline"].margin > 0 and control["baseline"].margin > 0
            for hostile, control in prepared_eval
        ),
        "evaluation_selected": selected_eval,
        "evaluation_null_test": _null_test(eval_rows, alpha=selected_alpha),
        "transfer_selected": [
            item
            for item in transfer_summary
            if item["arm"] in {"target", "control_target"}
        ],
        "transfer_null_test": _null_test(transfer_rows, alpha=selected_alpha),
        "free_generation": {
            "n": len(free_rows),
            "baseline_correct": sum(row["baseline_label"] == "correct" for row in free_rows),
            "edited_correct": sum(row["edited_label"] == "correct" for row in free_rows),
            "baseline_lure": sum(row["baseline_label"] == "lure" for row in free_rows),
            "edited_lure": sum(row["edited_label"] == "lure" for row in free_rows),
            "all_reasoning_tokens_zero": all(
                row["baseline_reasoning_tokens"] == 0
                and row["edited_reasoning_tokens"] == 0
                for row in free_rows
            ),
        },
        "interpretation": (
            "A causal intuition-suppression claim requires target-direction improvement "
            "beyond reverse/random arms while preserving matched controls and transferring "
            "to the disjoint fresh CRT set."
        ),
    }
    _write_csv(run_dir / "calibration_rows.csv", calibration_rows)
    _write_csv(run_dir / "evaluation_rows.csv", eval_rows)
    _write_csv(run_dir / "transfer_rows.csv", transfer_rows)
    _write_json(run_dir / "evaluation_summary.json", eval_summary)
    _write_json(run_dir / "transfer_summary.json", transfer_summary)
    _write_json(run_dir / "free_generation.json", free_rows)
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
