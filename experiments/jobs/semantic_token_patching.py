"""Patch matched semantic-token states instead of the final answer position.

The experiment swaps clean/trap activations at the same lexical anchors (for
example ``died`` and ``morning``), then measures the protocol-aligned
lure-minus-correct choice margin.  Whole-block residuals are swept broadly;
attention and MLP outputs can be tested at a smaller preregistered layer set.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from experiments.jobs.choice_layer_patching import _load_pair, _model_id  # noqa: E402
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activation_patching import (  # noqa: E402
    TokenAnchor,
    capture_layer_vectors,
    find_text_token_anchor,
    logits_with_layer_patch,
)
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

PATCH_COLUMNS = [
    "component",
    "layer",
    "target",
    "target_role",
    "target_text",
    "trap_token_index",
    "clean_token_index",
    "trap_token_id",
    "clean_token_id",
    "trap_token_text",
    "clean_token_text",
    "trap_baseline_margin",
    "clean_baseline_margin",
    "clean_to_trap_margin",
    "trap_to_clean_margin",
    "clean_to_trap_delta",
    "trap_to_clean_delta",
    "expected_bidirectional_strength",
    "clean_to_trap_preferred",
    "trap_to_clean_preferred",
    "clean_to_trap_flip",
    "trap_to_clean_flip",
    "activation_cosine",
    "activation_l2_distance",
]


@dataclass(frozen=True)
class TargetSpec:
    name: str
    text: str
    occurrence: int
    special: str
    role: str
    components: tuple[str, ...]


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    layers: tuple[int, ...]
    path_template: str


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


def _input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, TypeError):
        return next(model.parameters()).device


def _layer_list(raw: Any, *, field: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"[patch].{field} must be a non-empty list")
    if not all(isinstance(layer, int) and not isinstance(layer, bool) for layer in raw):
        raise TypeError(f"[patch].{field} must contain only integers")
    layers = tuple(int(layer) for layer in raw)
    if any(layer < 0 for layer in layers):
        raise ValueError(f"[patch].{field} must contain only non-negative indices")
    if len(layers) != len(set(layers)):
        raise ValueError(f"[patch].{field} must not contain duplicates")
    return layers


def _components(config: dict[str, Any]) -> dict[str, ComponentSpec]:
    patch_cfg = table(config, "patch")
    model_cfg = table(config, "model")
    block_layers = _layer_list(patch_cfg.get("block_layers"), field="block_layers")
    component_layers = _layer_list(
        patch_cfg.get("component_layers"), field="component_layers"
    )
    paths = {
        "block": str(
            model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE)
        ).strip(),
        "attention": str(
            patch_cfg.get(
                "attention_path_template",
                "model.language_model.layers.{layer}.self_attn",
            )
        ).strip(),
        "mlp": str(
            patch_cfg.get("mlp_path_template", "model.language_model.layers.{layer}.mlp")
        ).strip(),
    }
    if any(not path for path in paths.values()):
        raise ValueError("patch module path templates must be non-empty")
    return {
        "block": ComponentSpec("block", block_layers, paths["block"]),
        "attention": ComponentSpec("attention", component_layers, paths["attention"]),
        "mlp": ComponentSpec("mlp", component_layers, paths["mlp"]),
    }


def _targets(config: dict[str, Any]) -> tuple[TargetSpec, ...]:
    raw = config.get("targets")
    if not isinstance(raw, list) or not raw:
        raise ValueError("[[targets]] must define at least one token target")
    targets: list[TargetSpec] = []
    seen: set[str] = set()
    valid_components = {"block", "attention", "mlp"}
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise TypeError(f"target #{index} must be a table")
        name = str(item.get("name") or "").strip()
        text = str(item.get("text") or "").strip()
        special = str(item.get("special") or "").strip()
        role = str(item.get("role") or "semantic").strip()
        occurrence = item.get("occurrence", 0)
        components = item.get("components", ["block"])
        if not name or name in seen:
            raise ValueError(f"target #{index} needs a unique non-empty name")
        if bool(text) == bool(special):
            raise ValueError(f"target {name!r} must define exactly one of text or special")
        if special and special != "last_prompt":
            raise ValueError(f"target {name!r} has unsupported special={special!r}")
        if not isinstance(occurrence, int) or isinstance(occurrence, bool) or occurrence < 0:
            raise ValueError(f"target {name!r} occurrence must be a non-negative integer")
        if not isinstance(components, list) or not components:
            raise ValueError(f"target {name!r} components must be a non-empty list")
        normalized_components = tuple(str(value).strip() for value in components)
        invalid = sorted(set(normalized_components) - valid_components)
        if invalid:
            raise ValueError(f"target {name!r} has unknown components: {', '.join(invalid)}")
        if len(normalized_components) != len(set(normalized_components)):
            raise ValueError(f"target {name!r} components must not contain duplicates")
        seen.add(name)
        targets.append(
            TargetSpec(
                name=name,
                text=text,
                occurrence=occurrence,
                special=special,
                role=role,
                components=normalized_components,
            )
        )
    return tuple(targets)


def _decode_token(tokenizer: Any, token_id: int) -> str:
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    try:
        return str(
            backend.decode(
                [int(token_id)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        return str(backend.decode([int(token_id)], skip_special_tokens=False))


def _anchor(
    tokenizer: Any,
    input_ids: torch.Tensor,
    prompt_tokens: int,
    target: TargetSpec,
) -> TokenAnchor:
    if not target.special:
        return find_text_token_anchor(
            tokenizer,
            input_ids,
            target.text,
            occurrence=target.occurrence,
        )
    index = prompt_tokens - 1
    token_id = int(input_ids[0, index].detach().cpu().item())
    return TokenAnchor(
        target_text="",
        occurrence=0,
        matched_text="<last_prompt_token>",
        span_start=index,
        span_end=index + 1,
        token_index=index,
        token_id=token_id,
        token_text=_decode_token(tokenizer, token_id),
    )


def _score(
    case: Any,
    choice_spec: Any,
    logits: torch.Tensor,
    prompt_tokens: int,
) -> ConstrainedChoiceMargin:
    return constrained_choice_from_logits(
        case.case_id,
        choice_spec,
        logits,
        input_tokens=prompt_tokens,
    )


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    denominator = float(first.norm().item() * second.norm().item())
    if denominator == 0.0:
        return 0.0
    return float(torch.dot(first, second).item() / denominator)


def semantic_token_patch_sweep(
    model: Any,
    tokenizer: Any,
    trap_case: Any,
    clean_case: Any,
    targets: tuple[TargetSpec, ...],
    components: dict[str, ComponentSpec],
    *,
    system_prompt: str,
) -> dict[str, Any]:
    """Run bidirectional token-position swaps for every configured site."""

    if trap_case.correct_answer.strip() != clean_case.correct_answer.strip():
        raise ValueError("trap and clean correct answers must match")
    if trap_case.lure_answer.strip() != clean_case.lure_answer.strip():
        raise ValueError("trap and clean lure answers must match")

    device = _input_device(model)
    trap_inputs, trap_choice, trap_prompt_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        trap_case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )
    clean_inputs, clean_choice, clean_prompt_tokens = prepare_constrained_choice_inputs(
        tokenizer,
        clean_case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=True,
    )

    anchors: dict[str, dict[str, TokenAnchor]] = {}
    for target in targets:
        anchors[target.name] = {
            "trap": _anchor(
                tokenizer,
                trap_inputs["input_ids"],
                trap_prompt_tokens,
                target,
            ),
            "clean": _anchor(
                tokenizer,
                clean_inputs["input_ids"],
                clean_prompt_tokens,
                target,
            ),
        }

    trap_baseline: ConstrainedChoiceMargin | None = None
    clean_baseline: ConstrainedChoiceMargin | None = None
    rows: list[dict[str, Any]] = []
    for component_name, component in components.items():
        for target in (item for item in targets if component_name in item.components):
            trap_anchor = anchors[target.name]["trap"]
            clean_anchor = anchors[target.name]["clean"]
            trap_logits, trap_vectors = capture_layer_vectors(
                model,
                trap_inputs,
                component.layers,
                token_index=trap_anchor.token_index,
                block_path_template=component.path_template,
            )
            clean_logits, clean_vectors = capture_layer_vectors(
                model,
                clean_inputs,
                component.layers,
                token_index=clean_anchor.token_index,
                block_path_template=component.path_template,
            )
            observed_trap = _score(
                trap_case, trap_choice, trap_logits, trap_prompt_tokens
            )
            observed_clean = _score(
                clean_case, clean_choice, clean_logits, clean_prompt_tokens
            )
            if trap_baseline is None:
                trap_baseline = observed_trap
                clean_baseline = observed_clean
            elif (
                abs(observed_trap.margin - trap_baseline.margin) > 1e-4
                or clean_baseline is None
                or abs(observed_clean.margin - clean_baseline.margin) > 1e-4
            ):
                raise RuntimeError("unpatched baseline changed between capture passes")

            for layer in component.layers:
                clean_to_trap_logits = logits_with_layer_patch(
                    model,
                    trap_inputs,
                    layer=layer,
                    token_index=trap_anchor.token_index,
                    replacement=clean_vectors[layer],
                    block_path_template=component.path_template,
                )
                trap_to_clean_logits = logits_with_layer_patch(
                    model,
                    clean_inputs,
                    layer=layer,
                    token_index=clean_anchor.token_index,
                    replacement=trap_vectors[layer],
                    block_path_template=component.path_template,
                )
                clean_to_trap = _score(
                    trap_case,
                    trap_choice,
                    clean_to_trap_logits,
                    trap_prompt_tokens,
                )
                trap_to_clean = _score(
                    clean_case,
                    clean_choice,
                    trap_to_clean_logits,
                    clean_prompt_tokens,
                )
                clean_delta = clean_to_trap.margin - trap_baseline.margin
                trap_delta = trap_to_clean.margin - clean_baseline.margin
                trap_vector = trap_vectors[layer]
                clean_vector = clean_vectors[layer]
                rows.append(
                    {
                        "component": component_name,
                        "layer": layer,
                        "target": target.name,
                        "target_role": target.role,
                        "target_text": target.text or target.special,
                        "trap_token_index": trap_anchor.token_index,
                        "clean_token_index": clean_anchor.token_index,
                        "trap_token_id": trap_anchor.token_id,
                        "clean_token_id": clean_anchor.token_id,
                        "trap_token_text": trap_anchor.token_text,
                        "clean_token_text": clean_anchor.token_text,
                        "trap_baseline_margin": trap_baseline.margin,
                        "clean_baseline_margin": clean_baseline.margin,
                        "clean_to_trap_margin": clean_to_trap.margin,
                        "trap_to_clean_margin": trap_to_clean.margin,
                        "clean_to_trap_delta": clean_delta,
                        "trap_to_clean_delta": trap_delta,
                        "expected_bidirectional_strength": min(-clean_delta, trap_delta),
                        "clean_to_trap_preferred": clean_to_trap.preferred_answer,
                        "trap_to_clean_preferred": trap_to_clean.preferred_answer,
                        "clean_to_trap_flip": (
                            trap_baseline.preferred_answer == "lure"
                            and clean_to_trap.preferred_answer == "correct"
                        ),
                        "trap_to_clean_flip": (
                            clean_baseline.preferred_answer == "correct"
                            and trap_to_clean.preferred_answer == "lure"
                        ),
                        "activation_cosine": _cosine(trap_vector, clean_vector),
                        "activation_l2_distance": float(
                            (trap_vector - clean_vector).norm().item()
                        ),
                    }
                )

    if trap_baseline is None or clean_baseline is None:
        raise RuntimeError("no patch rows were produced")
    return {
        "trap_case_id": trap_case.case_id,
        "clean_case_id": clean_case.case_id,
        "trap_input_tokens": trap_prompt_tokens,
        "clean_input_tokens": clean_prompt_tokens,
        "trap_baseline": trap_baseline.as_row(),
        "clean_baseline": clean_baseline.as_row(),
        "targets": {
            name: {condition: anchor.as_row() for condition, anchor in pair.items()}
            for name, pair in anchors.items()
        },
        "components": {
            name: {
                "layers": list(spec.layers),
                "path_template": spec.path_template,
            }
            for name, spec in components.items()
        },
        "rows": rows,
    }


def _summary(result: dict[str, Any], *, dataset_id: str, model_id: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in result["rows"]:
        grouped.setdefault(f"{row['component']}:{row['target']}", []).append(row)
    site_summaries: dict[str, Any] = {}
    for key, rows in grouped.items():
        best = max(rows, key=lambda row: row["expected_bidirectional_strength"])
        site_summaries[key] = {
            "best_layer": best["layer"],
            "best_bidirectional_strength": best["expected_bidirectional_strength"],
            "best_clean_to_trap_delta": best["clean_to_trap_delta"],
            "best_trap_to_clean_delta": best["trap_to_clean_delta"],
            "bidirectional_flip_layers": [
                row["layer"]
                for row in rows
                if row["clean_to_trap_flip"] and row["trap_to_clean_flip"]
            ],
        }
    trap_baseline = result["trap_baseline"]
    clean_baseline = result["clean_baseline"]
    return {
        "dataset": dataset_id,
        "model_id": model_id,
        "trap_case_id": result["trap_case_id"],
        "clean_case_id": result["clean_case_id"],
        "trap_baseline_margin": trap_baseline["choice_margin"],
        "clean_baseline_margin": clean_baseline["choice_margin"],
        "behavior_pair_valid": (
            trap_baseline["preferred_answer"] == "lure"
            and clean_baseline["preferred_answer"] == "correct"
        ),
        "n_patch_rows": len(result["rows"]),
        "site_summaries": site_summaries,
    }


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_id, trap_case, clean_case = _load_pair(config)
    targets = _targets(config)
    components = _components(config)
    model_cfg = table(config, "model")
    prompt_cfg = table(config, "prompt")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))
    if bool(prompt_cfg.get("enable_thinking", False)):
        raise ValueError("semantic token patching is defined only for thinking OFF")

    manifest = {
        "run_name": name,
        "job": "semantic_token_patching",
        "started_at": _timestamp(),
        "dataset": dataset_id,
        "pair_id": trap_case.pair_id,
        "trap_case_id": trap_case.case_id,
        "clean_case_id": clean_case.case_id,
        "targets": [target.__dict__ for target in targets],
        "components": {name: spec.__dict__ for name, spec in components.items()},
        "model_id": model_id,
        "dtype": dtype,
        "device_map": device_map,
        "prompt_protocol": "qwen_chat_template_thinking_off",
        "patch_protocol": "matched_token_post_module_activation_bidirectional",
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
        print(f"[semantic-token-patch] fp32 output head: {head_status}", flush=True)
        result = semantic_token_patch_sweep(
            model,
            tokenizer,
            trap_case,
            clean_case,
            targets,
            components,
            system_prompt=system_prompt,
        )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    summary = _summary(result, dataset_id=dataset_id, model_id=model_id)
    _write_csv(run_dir / "semantic_token_patches.csv", result["rows"])
    _write_json(run_dir / "semantic_token_patches.json", result)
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

    for key, item in summary["site_summaries"].items():
        print(
            f"[{key}] best L{item['best_layer']} bilateral="
            f"{item['best_bidirectional_strength']:+.4f} "
            f"(clean->trap {item['best_clean_to_trap_delta']:+.4f}, "
            f"trap->clean {item['best_trap_to_clean_delta']:+.4f})",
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
