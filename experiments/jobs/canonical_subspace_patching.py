"""Explore whether a low-rank paired subspace causally controls canonical traps."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from collections import defaultdict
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
    logits_with_layer_patch,
)
from mindscopex_analysis.causal_subspace import (  # noqa: E402
    family_balanced_basis,
    project_onto_basis,
)
from mindscopex_analysis.choice_scoring import (  # noqa: E402
    constrained_choice_from_logits,
    prepare_constrained_choice_inputs,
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


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row)) if rows else []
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


def _paired_cases(cases: list[Any]) -> list[tuple[Any, Any]]:
    grouped: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for case in cases:
        grouped[case.family][case.condition].append(case)
    pairs: list[tuple[Any, Any]] = []
    for family in sorted(grouped):
        originals = grouped[family].get("original", [])
        backgrounded = grouped[family].get("backgrounded", [])
        if not originals or not backgrounded:
            continue
        if len(originals) != 1:
            raise ValueError(f"family {family!r} needs exactly one original")
        for trap in backgrounded:
            pairs.append((originals[0], trap))
    if not pairs:
        raise ValueError("dataset has no original/backgrounded pairs")
    return pairs


def _prepare(
    model: Any,
    tokenizer: Any,
    case: Any,
    *,
    layers: tuple[int, ...],
    system_prompt: str,
    block_path_template: str,
) -> dict[str, Any]:
    device = model.get_input_embeddings().weight.device
    inputs, spec, input_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )
    token_index = int(inputs["input_ids"].shape[-1]) - 1
    logits, vectors = capture_layer_vectors(
        model,
        inputs,
        layers,
        token_index=token_index,
        block_path_template=block_path_template,
    )
    score = constrained_choice_from_logits(
        case.case_id, spec, logits, input_tokens=input_tokens
    )
    return {
        "case": case,
        "inputs": inputs,
        "spec": spec,
        "input_tokens": input_tokens,
        "token_index": token_index,
        "vectors": vectors,
        "baseline": score,
    }


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["layer"]), int(row["rank"]))].append(row)
    output: list[dict[str, Any]] = []
    for (layer, rank), group in sorted(grouped.items()):
        output.append(
            {
                "layer": layer,
                "rank": rank,
                "n_pairs": len(group),
                "n_families": len({str(row["family"]) for row in group}),
                "mean_rescue_delta": sum(float(row["rescue_delta"]) for row in group)
                / len(group),
                "mean_harm_delta": sum(float(row["harm_delta"]) for row in group)
                / len(group),
                "rescue_flips": sum(bool(row["rescue_flip"]) for row in group),
                "harm_flips": sum(bool(row["harm_flip"]) for row in group),
                "bidirectional_flips": sum(
                    bool(row["rescue_flip"] and row["harm_flip"]) for row in group
                ),
                "mean_reconstruction_fraction": sum(
                    float(row["reconstruction_fraction"]) for row in group
                )
                / len(group),
                "mean_train_top1_fraction": sum(
                    float(row["train_top1_explained_fraction"]) for row in group
                )
                / len(group),
                "mean_train_rank_fraction": sum(
                    float(row["train_rank_explained_fraction"]) for row in group
                )
                / len(group),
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
    pairs = _paired_cases(lure_dataset_cases(str(dataset_cfg["id"])))
    subspace_cfg = table(config, "subspace")
    layers = _ints(subspace_cfg["layers"], field="[subspace].layers")
    ranks = _ints(subspace_cfg["ranks"], field="[subspace].ranks")
    selection_cfg = table(config, "selection")
    trap_minimum = float(selection_cfg.get("trap_minimum", 0.5))
    clean_maximum = float(selection_cfg.get("clean_maximum", -0.5))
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
        "job": "canonical_subspace_patching",
        "started_at": _timestamp(),
        "model_id": model_id,
        "dataset": dataset_cfg["id"],
        "layers": list(layers),
        "ranks": list(ranks),
        "selection": {"trap_minimum": trap_minimum, "clean_maximum": clean_maximum},
        "protocol": "leave_one_family_out_pca_of_original_to_backgrounded_differences",
        "python": sys.version,
        "platform": platform.platform(),
    }
    _write_json(run_dir / "manifest.json", manifest)

    started = time.time()
    model, tokenizer = load_qwen_text_generation_model(
        model_id, device_map=device_map, dtype=dtype
    )
    prepared: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    try:
        model.eval()
        head_status = use_fp32_output_head(model)
        unique_cases = {case.case_id: case for pair in pairs for case in pair}
        for index, case in enumerate(unique_cases.values(), start=1):
            prepared[case.case_id] = _prepare(
                model,
                tokenizer,
                case,
                layers=layers,
                system_prompt=system_prompt,
                block_path_template=block_path_template,
            )
            print(f"[capture {index}/{len(unique_cases)}] {case.case_id}", flush=True)

        valid: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for original_case, trap_case in pairs:
            original = prepared[original_case.case_id]
            trap = prepared[trap_case.case_id]
            if (
                original["baseline"].margin <= clean_maximum
                and trap["baseline"].margin >= trap_minimum
            ):
                valid.append((original, trap))
        valid_families = {original["case"].family for original, _ in valid}
        if len(valid_families) <= max(ranks):
            raise ValueError(
                f"need more than rank={max(ranks)} valid families; got {len(valid_families)}"
            )

        for pair_index, (original, trap) in enumerate(valid, start=1):
            heldout_family = str(original["case"].family)
            training = [
                pair for pair in valid if str(pair[0]["case"].family) != heldout_family
            ]
            for layer in layers:
                train_differences = [
                    train_trap["vectors"][layer] - train_original["vectors"][layer]
                    for train_original, train_trap in training
                ]
                train_families = [
                    str(train_original["case"].family)
                    for train_original, _ in training
                ]
                heldout_difference = trap["vectors"][layer] - original["vectors"][layer]
                denominator = float(heldout_difference.square().sum().item())
                for rank in ranks:
                    basis, diagnostics = family_balanced_basis(
                        train_differences, train_families, rank=rank
                    )
                    component = project_onto_basis(heldout_difference, basis)
                    reconstruction = float(component.square().sum().item() / denominator)
                    rescue_logits = logits_with_layer_patch(
                        model,
                        trap["inputs"],
                        layer=layer,
                        token_index=trap["token_index"],
                        replacement=trap["vectors"][layer] - component,
                        block_path_template=block_path_template,
                    )
                    harm_logits = logits_with_layer_patch(
                        model,
                        original["inputs"],
                        layer=layer,
                        token_index=original["token_index"],
                        replacement=original["vectors"][layer] + component,
                        block_path_template=block_path_template,
                    )
                    rescue = constrained_choice_from_logits(
                        trap["case"].case_id,
                        trap["spec"],
                        rescue_logits,
                        input_tokens=trap["input_tokens"],
                    )
                    harm = constrained_choice_from_logits(
                        original["case"].case_id,
                        original["spec"],
                        harm_logits,
                        input_tokens=original["input_tokens"],
                    )
                    rows.append(
                        {
                            "family": heldout_family,
                            "original_case_id": original["case"].case_id,
                            "trap_case_id": trap["case"].case_id,
                            "layer": layer,
                            "rank": rank,
                            "n_train_families": diagnostics["n_families"],
                            "original_margin": original["baseline"].margin,
                            "trap_margin": trap["baseline"].margin,
                            "rescue_margin": rescue.margin,
                            "harm_margin": harm.margin,
                            "rescue_delta": rescue.margin - trap["baseline"].margin,
                            "harm_delta": harm.margin - original["baseline"].margin,
                            "rescue_flip": rescue.margin < 0,
                            "harm_flip": harm.margin > 0,
                            "reconstruction_fraction": reconstruction,
                            "train_top1_explained_fraction": diagnostics[
                                "top1_explained_fraction"
                            ],
                            "train_rank_explained_fraction": diagnostics[
                                "rank_explained_fraction"
                            ],
                        }
                    )
            print(
                f"[subspace {pair_index}/{len(valid)}] {trap['case'].case_id}",
                flush=True,
            )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    site_summary = _summarize(rows)
    best = max(
        site_summary,
        key=lambda item: (
            item["rescue_flips"],
            item["bidirectional_flips"],
            -item["mean_rescue_delta"],
        ),
    )
    summary = {
        "model_id": model_id,
        "n_source_pairs": len(pairs),
        "n_behavior_valid_pairs": len(
            {(row["original_case_id"], row["trap_case_id"]) for row in rows}
        ),
        "n_behavior_valid_families": len({str(row["family"]) for row in rows}),
        "best_site": best,
        "sites": site_summary,
        "interpretation": (
            "Exploratory only: a causal multi-dimensional subspace should rescue held-out "
            "backgrounded traps and harm matched originals, with higher ranks improving "
            "over rank 1."
        ),
    }
    _write_csv(run_dir / "subspace_rows.csv", rows)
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
