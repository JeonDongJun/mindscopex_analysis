"""Fit a held-out Jacobian lens and read out Hagendorff CRT answer states.

This is deliberately a two-split pilot.  The lens is fitted without labels on
matched-control questions from some Hagendorff items, then evaluated on
disjoint hostile/control pairs.  It also records a plain logit-lens baseline so
we do not attribute ordinary residual alignment to the Jacobian transport.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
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
from mindscopex_analysis.choice_scoring import (  # noqa: E402
    prepare_constrained_choice_inputs,
)
from mindscopex_analysis.j_lens_analysis import (  # noqa: E402
    branch_margin,
    compare_j_lens_to_logit_lens,
    stratified_j_lens_split,
    summarize_j_lens_rows,
    token_rank,
)
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402

JLENS_UPSTREAM_COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if columns:
            writer.writeheader()
            writer.writerows(rows)
    return path


def _model_id(config: dict[str, Any]) -> str:
    raw = table(config, "model").get("ids")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        return raw[0]
    raise ValueError("[model].ids must name exactly one model")


def _int_list(raw: Any, *, field: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"[lens].{field} must be a non-empty integer list")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in raw):
        raise TypeError(f"[lens].{field} must contain only integers")
    values = tuple(int(value) for value in raw)
    if len(values) != len(set(values)):
        raise ValueError(f"[lens].{field} must not contain duplicates")
    return values


def _chat_text(tokenizer: Any, prompt: str, *, system_prompt: str) -> str:
    """Render exactly the thinking-OFF chat prefix used by behavioral scoring."""

    multimodal = hasattr(tokenizer, "image_processor")

    def content(text: str) -> str | list[dict[str, str]]:
        return [{"type": "text", "text": text}] if multimodal else text

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": content(system_prompt)})
    messages.append({"role": "user", "content": content(prompt)})
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        messages[-1] = {"role": "user", "content": content(prompt + " /no_think")}
        kwargs.pop("enable_thinking")
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str):
        raise TypeError("chat template did not return text with tokenize=False")
    return rendered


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


def _top_tokens(tokenizer: Any, logits: torch.Tensor, top_k: int) -> str:
    ids = logits.topk(min(top_k, logits.numel())).indices.tolist()
    return json.dumps([_decode_token(tokenizer, token_id) for token_id in ids], ensure_ascii=False)


def _readout_condition(
    lens: Any,
    lens_model: Any,
    tokenizer: Any,
    case: Any,
    *,
    condition: str,
    source_layers: tuple[int, ...],
    positions: tuple[int, ...],
    system_prompt: str,
    top_k: int,
    hostile_choice_margin: float | None = None,
    use_chat_template: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    if condition == "hostile":
        condition_case = case
    elif condition == "control":
        if not case.control_prompt:
            raise ValueError(f"case {case.case_id!r} has no matched control")
        condition_case = replace(case, prompt=case.control_prompt)
    else:
        raise ValueError(f"unknown condition {condition!r}")

    device = lens_model.input_device
    # Qwen3.5's AutoProcessor may interpret a bare string as an image path.
    # For plain-text diagnostics use its text tokenizer, as in J-Lens fitting.
    input_tokenizer = tokenizer if use_chat_template else getattr(tokenizer, "tokenizer", tokenizer)
    model_inputs, spec, input_tokens = prepare_constrained_choice_inputs(
        input_tokenizer,
        condition_case,
        device=device,
        system_prompt=system_prompt,
        enable_thinking=False,
        use_chat_template=use_chat_template,
    )
    input_ids = model_inputs["input_ids"]
    seq_len = int(input_ids.shape[-1])
    # Anchor readouts to the explicit Answer: marker in the user message.  The
    # Qwen no-thinking template appends empty <think></think> control tokens;
    # indexing backward from the full sequence would mostly inspect those.
    answer_anchor = find_text_token_anchor(tokenizer, input_ids, "Answer:")
    resolved_positions = tuple(
        answer_anchor.token_index + position for position in positions
    )
    if any(position < 0 or position >= seq_len for position in resolved_positions):
        raise ValueError(f"positions {positions} exceed sequence length {seq_len}")

    final_layer = lens_model.n_layers - 1
    record_at = sorted({*source_layers, final_layer})
    import jlens

    with torch.no_grad(), jlens.ActivationRecorder(lens_model.layers, at=record_at) as recorder:
        lens_model.forward(input_ids)
        activations = {layer: recorder.activations[layer].detach() for layer in record_at}

    final_logits = lens_model.unembed(activations[final_layer][0, -1].float()).float().cpu()
    final_score = branch_margin(final_logits, spec)
    final_margin = float(final_score["margin"])
    hostile_margin = final_margin if hostile_choice_margin is None else hostile_choice_margin
    rows: list[dict[str, Any]] = []
    for layer in source_layers:
        jacobian = lens.jacobians[layer].to(
            device=activations[layer].device,
            dtype=torch.float32,
        )
        for relative_position, absolute_position in zip(positions, resolved_positions, strict=True):
            residual = activations[layer][0, absolute_position].float()
            transported = residual @ jacobian.T
            j_logits = lens_model.unembed(transported).float().cpu()
            raw_logits = lens_model.unembed(residual).float().cpu()
            j_score = branch_margin(j_logits, spec)
            raw_score = branch_margin(raw_logits, spec)
            correct_id = int(j_score["correct_token_id"])
            lure_id = int(j_score["lure_token_id"])
            rows.append(
                {
                    "case_id": case.case_id,
                    "family": case.family,
                    "condition": condition,
                    "layer": layer,
                    "position": relative_position,
                    "absolute_position": absolute_position,
                    "source_token_id": int(input_ids[0, absolute_position].item()),
                    "source_token": _decode_token(
                        tokenizer, int(input_ids[0, absolute_position].item())
                    ),
                    "sequence_tokens": seq_len,
                    "input_tokens_before_answer_prefix": input_tokens,
                    "correct_answer": spec.correct_answer,
                    "lure_answer": spec.lure_answer,
                    "correct_token_id": correct_id,
                    "correct_token": _decode_token(tokenizer, correct_id),
                    "lure_token_id": lure_id,
                    "lure_token": _decode_token(tokenizer, lure_id),
                    "j_margin": float(j_score["margin"]),
                    "logit_lens_margin": float(raw_score["margin"]),
                    "final_choice_margin": final_margin,
                    "hostile_choice_margin": hostile_margin,
                    "j_correct_rank": token_rank(j_logits, correct_id),
                    "j_lure_rank": token_rank(j_logits, lure_id),
                    "j_top_tokens": _top_tokens(tokenizer, j_logits, top_k),
                    "logit_top_tokens": _top_tokens(tokenizer, raw_logits, top_k),
                }
            )
        del jacobian
    return rows, final_margin


def run(config_path: Path, output_root: Path) -> Path:
    try:
        import jlens
    except ImportError as exc:
        raise ImportError(
            "jacobian_lens_crt requires Anthropic's jlens package at commit "
            f"{JLENS_UPSTREAM_COMMIT}; use the Colab launcher or install it manually"
        ) from exc

    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_cfg = table(config, "dataset")
    dataset_id = str(dataset_cfg.get("id", "hagendorff_crt"))
    if dataset_id != "hagendorff_crt":
        raise ValueError("the first J-lens protocol is frozen to dataset.id='hagendorff_crt'")
    families_raw = dataset_cfg.get("families")
    families = tuple(str(value) for value in families_raw) if families_raw else None
    cases = lure_dataset_cases(dataset_id, families=families)
    fit_per_family = int(dataset_cfg.get("fit_per_family", 1))
    eval_per_family = int(dataset_cfg.get("eval_per_family", 1))
    split_seed = int(dataset_cfg.get("split_seed", 42))
    split = stratified_j_lens_split(
        cases,
        fit_per_family=fit_per_family,
        eval_per_family=eval_per_family,
        seed=split_seed,
    )

    model_cfg = table(config, "model")
    lens_cfg = table(config, "lens")
    prompt_cfg = table(config, "prompt")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    source_layers = _int_list(lens_cfg.get("source_layers"), field="source_layers")
    positions = _int_list(lens_cfg.get("positions", [-1]), field="positions")
    target_layer = int(lens_cfg.get("target_layer", -2))
    dim_batch = int(lens_cfg.get("dim_batch", 4))
    fit_max_seq_len = int(lens_cfg.get("fit_max_seq_len", 128))
    skip_first = int(lens_cfg.get("skip_first", 16))
    checkpoint_every = int(lens_cfg.get("checkpoint_every", 1))
    top_k = int(lens_cfg.get("top_k", 8))
    fit_prompt_format = str(lens_cfg.get("fit_prompt_format", "plain_control"))
    if fit_prompt_format not in {"plain_control", "chat_control"}:
        raise ValueError("[lens].fit_prompt_format must be plain_control or chat_control")
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))
    if bool(prompt_cfg.get("enable_thinking", False)):
        raise ValueError("the first J-lens CRT protocol is frozen to thinking OFF")

    manifest = {
        "run_name": name,
        "job": "jacobian_lens_crt",
        "started_at": _timestamp(),
        "dataset": dataset_id,
        "dataset_source": "Hagendorff et al. 2023 / OSF w5vhp",
        "split_protocol": "stratified_disjoint_matched_controls_fit_hostile_control_eval",
        "split_seed": split_seed,
        "fit_case_ids": [case.case_id for case in split.fit],
        "eval_case_ids": [case.case_id for case in split.evaluate],
        "model_id": model_id,
        "dtype": dtype,
        "device_map": device_map,
        "source_layers": list(source_layers),
        "target_layer": target_layer,
        "positions": list(positions),
        "fit_max_seq_len": fit_max_seq_len,
        "fit_prompt_format": fit_prompt_format,
        "position_reference": "offset_from_last_token_of_user_Answer_marker",
        "dim_batch": dim_batch,
        "skip_first": skip_first,
        "jlens_upstream_commit": JLENS_UPSTREAM_COMMIT,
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
    lens_path = run_dir / "jacobian_lens.pt"
    keep_lens_artifact = bool(lens_cfg.get("keep_lens_artifact", False))
    checkpoint_path = run_dir / "fit_checkpoint.pt"
    rows: list[dict[str, Any]] = []
    head_status: dict[str, Any] = {}
    try:
        # Qwen3.5's AutoProcessor treats its first positional argument as an
        # image.  jlens.encode expects an ordinary text tokenizer, while the
        # CRT chat/scoring path still needs the outer processor.
        lens_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        lens_model = jlens.from_hf(model, lens_tokenizer, force_bos=False)
        resolved_target = target_layer if target_layer >= 0 else lens_model.n_layers + target_layer
        if any(layer < 0 or layer >= resolved_target for layer in source_layers):
            raise ValueError(
                f"source_layers must be within [0, target_layer={resolved_target}); "
                f"got {source_layers}"
            )
        if fit_prompt_format == "plain_control":
            fit_prompts = [case.control_prompt for case in split.fit]
        else:
            fit_prompts = [
                _chat_text(tokenizer, case.control_prompt, system_prompt=system_prompt)
                for case in split.fit
            ]
        print(
            f"[j-lens] fitting {len(source_layers)} layers on {len(fit_prompts)} "
            "held-out matched-control prompts",
            flush=True,
        )
        lens = jlens.fit(
            lens_model,
            fit_prompts,
            source_layers=source_layers,
            target_layer=target_layer,
            dim_batch=dim_batch,
            max_seq_len=fit_max_seq_len,
            skip_first=skip_first,
            checkpoint_path=str(checkpoint_path),
            checkpoint_every=checkpoint_every,
            resume=True,
        )
        if keep_lens_artifact:
            lens.save(str(lens_path))
        head_status = use_fp32_output_head(model)
        print(f"[j-lens] fp32 output head for readout: {head_status}", flush=True)

        for index, case in enumerate(split.evaluate, start=1):
            hostile_rows, hostile_margin = _readout_condition(
                lens,
                lens_model,
                tokenizer,
                case,
                condition="hostile",
                source_layers=source_layers,
                positions=positions,
                system_prompt=system_prompt,
                top_k=top_k,
            )
            control_rows, control_margin = _readout_condition(
                lens,
                lens_model,
                tokenizer,
                case,
                condition="control",
                source_layers=source_layers,
                positions=positions,
                system_prompt=system_prompt,
                top_k=top_k,
                hostile_choice_margin=hostile_margin,
            )
            rows.extend(hostile_rows)
            rows.extend(control_rows)
            print(
                f"[{index}/{len(split.evaluate)}] {case.case_id} "
                f"hostile={hostile_margin:+.3f} control={control_margin:+.3f}",
                flush=True,
            )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    grouped = summarize_j_lens_rows(rows)
    hostile_margins = {
        row["case_id"]: float(row["hostile_choice_margin"])
        for row in rows
        if row["condition"] == "hostile"
    }
    valid_pairs = {
        row["case_id"]
        for row in rows
        if row["condition"] == "control"
        and float(row["final_choice_margin"]) > 0
        and hostile_margins[row["case_id"]] > 0
    }
    summary = {
        "dataset": dataset_id,
        "model_id": model_id,
        "n_fit_cases": len(split.fit),
        "n_eval_cases": len(split.evaluate),
        "n_hostile_lure_preferred": sum(value > 0 for value in hostile_margins.values()),
        "n_behavior_valid_pairs": len(valid_pairs),
        "behavior_valid_case_ids": sorted(valid_pairs),
        "grouped_readouts": grouped,
        "lens_comparison": compare_j_lens_to_logit_lens(rows),
        "interpretation": (
            "Positive margins mean the original intuitive/lure answer token is favored. "
            "J-lens claims require separation beyond the plain logit-lens control and "
            "replication on behavior-valid held-out pairs."
        ),
    }
    _write_csv(run_dir / "j_lens_readouts.csv", rows)
    _write_json(run_dir / "j_lens_readouts.json", rows)
    _write_json(run_dir / "summary.json", summary)
    manifest.update(
        {
            "finished_at": _timestamp(),
            "elapsed_seconds": round(time.time() - started, 3),
            "fp32_output_head": head_status,
            "kept_lens_artifact": keep_lens_artifact,
            "summary": summary,
        }
    )
    _write_json(run_dir / "manifest.json", manifest)
    if checkpoint_path.exists() and not bool(lens_cfg.get("keep_fit_checkpoint", False)):
        checkpoint_path.unlink()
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
