"""Pilot a direct J-Lens answer-contrast edit on repeated 9B CRT lures.

This is an exploratory, answer-aware steering test.  The per-case direction
can force answer tokens and is not by itself a reusable intuition feature.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from experiments.jobs.jlens_guided_steering import (  # noqa: E402
    _edit_row,
    _generation_steering_hook,
    _prepare_case,
)
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activation_patching import find_text_token_anchor  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.choice_scoring import constrained_choice_from_logits  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.jlens_steering import (  # noqa: E402
    add_delta_at_positions,
    answer_contrast_gradient,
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


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / vector.norm().clamp_min(1e-12)


@contextmanager
def _window_hook(
    model: Any, *, layer: int, positions: tuple[int, ...],
    delta: torch.Tensor, block_path_template: str,
):
    block = get_module(model, block_path_template.format(layer=layer, i=layer))

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        return add_delta_at_positions(output, positions, delta)

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _edit_window_row(
    model: Any, prepared: dict[str, Any], *, layer: int,
    positions: tuple[int, ...], delta: torch.Tensor, arm: str,
    alpha: float, block_path_template: str,
) -> dict[str, Any]:
    with _window_hook(
        model, layer=layer, positions=positions, delta=delta,
        block_path_template=block_path_template,
    ), torch.inference_mode():
        try:
            output = model(**prepared["inputs"], use_cache=False, logits_to_keep=1)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            output = model(**prepared["inputs"], use_cache=False)
    edited = constrained_choice_from_logits(
        prepared["case"].case_id, prepared["spec"],
        output.logits[0, -1].detach().float().cpu(),
        input_tokens=prepared["input_tokens"],
    )
    baseline = prepared["baseline"]
    is_hostile = prepared["condition"] == "hostile"
    return {
        "case_id": prepared["case"].case_id,
        "condition": prepared["condition"], "arm": arm, "alpha": alpha,
        "layer": layer, "position": prepared["token_index"] - prepared["anchor"]["token_index"],
        "window_token_count": len(positions),
        "baseline_margin": baseline.margin, "edited_margin": edited.margin,
        "margin_delta": edited.margin - baseline.margin,
        "baseline_task_correct": baseline.margin < 0 if is_hostile else baseline.margin > 0,
        "edited_task_correct": edited.margin < 0 if is_hostile else edited.margin > 0,
    }


def _directions(
    prepared: dict[str, Any],
    *,
    jacobian: torch.Tensor,
    unembed: Any,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    spec = prepared["spec"]
    residual = prepared["vector"]
    j, j_info = answer_contrast_gradient(
        residual, jacobian, unembed, spec.correct_options, spec.lure_options,
        use_jacobian=True,
    )
    plain, plain_info = answer_contrast_gradient(
        residual, jacobian, unembed, spec.correct_options, spec.lure_options,
        use_jacobian=False,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    random_vector = torch.randn(j.shape, generator=generator)
    directions = {
        "jlens": _unit(j),
        "plain": _unit(plain),
        "random": _unit(random_vector),
        "reverse": -_unit(j),
    }
    return directions, {
        "j_readout": j_info,
        "plain_readout": plain_info,
        "j_plain_cosine": float(torch.dot(directions["jlens"], directions["plain"])),
        "residual_norm": float(residual.norm()),
    }


def _choice_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for arm, alpha in sorted({(str(r["arm"]), float(r["alpha"])) for r in rows}):
        selected = [r for r in rows if r["arm"] == arm and r["alpha"] == alpha]
        hostile = [r for r in selected if r["condition"] == "hostile"]
        control = [r for r in selected if r["condition"] == "control"]
        result.append({
            "arm": arm, "alpha": alpha, "n_hostile": len(hostile),
            "hostile_lure_to_correct": sum(
                r["baseline_margin"] > 0 and r["edited_margin"] < 0 for r in hostile
            ),
            "hostile_correct_to_lure": sum(
                r["baseline_margin"] < 0 and r["edited_margin"] > 0 for r in hostile
            ),
            "hostile_mean_margin_delta": sum(r["margin_delta"] for r in hostile) / len(hostile),
            "control_correct_retained": sum(r["edited_margin"] > 0 for r in control),
            "control_n": len(control),
        })
    return result


def _generation_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for arm, alpha in sorted({(str(r["arm"]), float(r["alpha"])) for r in rows}):
        selected = [r for r in rows if r["arm"] == arm and r["alpha"] == alpha]
        result.append({
            "arm": arm, "alpha": alpha, "n": len(selected),
            "baseline_lure": sum(r["baseline_label"] == "lure" for r in selected),
            "edited_lure": sum(r["edited_label"] == "lure" for r in selected),
            "lure_to_correct": sum(
                r["baseline_label"] == "lure" and r["edited_label"] == "correct"
                for r in selected
            ),
            "correct_to_lure": sum(
                r["baseline_label"] == "correct" and r["edited_label"] == "lure"
                for r in selected
            ),
            "edited_correct": sum(r["edited_label"] == "correct" for r in selected),
            "reasoning_tokens_zero": all(r["edited_reasoning_tokens"] == 0 for r in selected),
        })
    return result


def run(config_path: Path, output_root: Path) -> Path:
    import jlens

    config = load_toml(config_path)
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config_snapshot.json", config)
    dataset = table(config, "dataset")
    case_ids = list(dataset["case_ids"])
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("case_ids must be unique")
    by_id = {case.case_id: case for case in lure_dataset_cases(str(dataset["id"]))}
    if any(case_id not in by_id for case_id in case_ids):
        raise ValueError("unknown case_id")
    cases = [by_id[case_id] for case_id in case_ids]
    model_cfg = table(config, "model")
    model_id = str(model_cfg["id"])
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    layer = int(table(config, "localization")["layer"])
    position = int(table(config, "localization")["position"])
    lens_path = Path(str(table(config, "lens")["artifact_path"]))
    alphas = [float(x) for x in table(config, "intervention")["choice_alphas"]]
    intervention = table(config, "intervention")
    raw_generation_alphas = intervention.get("generation_alphas")
    if raw_generation_alphas is None:
        raw_generation_alphas = [intervention["generation_alpha"]]
    generation_alphas = [float(x) for x in raw_generation_alphas]
    seed = int(table(config, "intervention")["random_seed"])
    generation_cfg = table(config, "generation")
    generation_seeds = [int(x) for x in generation_cfg["seeds"]]
    max_new_tokens = int(generation_cfg["max_new_tokens"])
    block_path = str(model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    window_end = int(table(config, "localization").get("window_end", position))
    if window_end < position or window_end > 0:
        raise ValueError("window_end must be between position and Answer: anchor")
    system_prompt = CRT_FINAL_ANSWER_SYSTEM_PROMPT
    if not lens_path.is_file():
        raise FileNotFoundError(lens_path)
    lens = jlens.JacobianLens.load(str(lens_path))
    if layer not in lens.jacobians:
        raise ValueError(f"lens has no layer {layer}")
    model, tokenizer = load_qwen_text_generation_model(
        model_id, dtype=dtype, device_map=model_cfg.get("device_map", "auto")
    )
    started = time.time()
    choice_rows: list[dict[str, Any]] = []
    free_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    try:
        model.eval()
        use_fp32_output_head(model)
        lens_model = jlens.from_hf(
            model, getattr(tokenizer, "tokenizer", tokenizer), force_bos=False
        )
        jacobian = lens.jacobians[layer].float().to(model.get_input_embeddings().weight.device)
        for index, case in enumerate(cases, start=1):
            hostile = _prepare_case(
                model, tokenizer, case, condition="hostile", layer=layer,
                position=position, anchor_mode="answer", system_prompt=system_prompt,
                block_path_template=block_path,
            )
            control = _prepare_case(
                model, tokenizer, case, condition="control", layer=layer,
                position=position, anchor_mode="answer", system_prompt=system_prompt,
                block_path_template=block_path,
            )
            directions, info = _directions(
                hostile, jacobian=jacobian, unembed=lens_model.unembed, seed=seed + index
            )
            diagnostics.append({"case_id": case.case_id, **info})
            scale = float(hostile["vector"].norm())
            choice_anchor = int(hostile["anchor"]["token_index"])
            control_anchor = int(control["anchor"]["token_index"])
            for alpha in alphas:
                for arm, direction in directions.items():
                    delta = alpha * scale * direction
                    for prepared in (hostile, control):
                        if window_end == position:
                            choice_rows.append(_edit_row(
                                model, prepared, layer=layer, delta=delta, arm=arm,
                                alpha=alpha, block_path_template=block_path,
                            ))
                        else:
                            anchor = choice_anchor if prepared is hostile else control_anchor
                            positions = tuple(range(anchor + position, anchor + window_end + 1))
                            choice_rows.append(_edit_window_row(
                                model, prepared, layer=layer, positions=positions,
                                delta=delta, arm=arm, alpha=alpha,
                                block_path_template=block_path,
                            ))
            _write_csv(run_dir / "choice_rows.csv", choice_rows)
            print(f"[choice {index}/{len(cases)}] {case.case_id}", flush=True)
            generation_inputs = prepare_qwen_inputs(
                tokenizer, case.prompt, system_prompt=system_prompt,
                enable_thinking=False, use_chat_template=True,
            )
            generation_anchor = find_text_token_anchor(
                tokenizer, generation_inputs["input_ids"], "Answer:"
            ).token_index
            generation_token_index = generation_anchor + position
            if generation_token_index < 0:
                raise ValueError("invalid generation token position")
            generation_positions = tuple(range(
                generation_token_index, generation_anchor + window_end + 1
            ))
            for draw_seed in generation_seeds:
                baseline = generate_qwen_text_response(
                    model, tokenizer, case, model_id=model_id, enable_thinking=False,
                    system_prompt=system_prompt, max_new_tokens=max_new_tokens,
                    do_sample=True, seed=draw_seed,
                )
                for generation_alpha in generation_alphas:
                    for arm, direction in directions.items():
                        hook = (
                            _generation_steering_hook(
                                model, layer=layer, token_index=generation_token_index,
                                delta=generation_alpha * scale * direction,
                                block_path_template=block_path,
                            ) if window_end == position else
                            _window_hook(
                                model, layer=layer, positions=generation_positions,
                                delta=generation_alpha * scale * direction,
                                block_path_template=block_path,
                            )
                        )
                        with hook:
                            edited = generate_qwen_text_response(
                                model, tokenizer, case, model_id=model_id,
                                enable_thinking=False, system_prompt=system_prompt,
                                max_new_tokens=max_new_tokens, do_sample=True, seed=draw_seed,
                            )
                        free_rows.append({
                            "case_id": case.case_id, "seed": draw_seed,
                            "arm": arm, "alpha": generation_alpha,
                            "baseline_label": baseline.answer_label,
                            "edited_label": edited.answer_label,
                            "baseline_answer": baseline.answer,
                            "edited_answer": edited.answer,
                            "baseline_raw_text": baseline.raw_text,
                            "edited_raw_text": edited.raw_text,
                            "baseline_reasoning_tokens": baseline.reasoning_tokens,
                            "edited_reasoning_tokens": edited.reasoning_tokens,
                            "edited_hit_max_tokens": edited.hit_max_tokens,
                        })
                _write_json(run_dir / "free_generation.json", free_rows)
                print(f"[free {index}/{len(cases)} seed={draw_seed}] {case.case_id} "
                      f"baseline={baseline.answer_label}", flush=True)
        summary = {
            "model_id": model_id, "case_ids": case_ids, "layer": layer,
            "position": position, "window_end": window_end,
            "lens_fit_prompts": lens.n_prompts,
            "choice": _choice_summary(choice_rows),
            "free_generation": _generation_summary(free_rows),
            "diagnostics": diagnostics,
            "elapsed_seconds": round(time.time() - started, 2),
            "interpretation_limit": (
                "Selected recurrent lures; answer-aware per-case directions; "
                "lens fit controls may overlap these cases; no held-out general feature claim."
            ),
        }
        _write_json(run_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return run_dir
    finally:
        del model
        clear_device_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", default=Path("outputs/experiments"), type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
