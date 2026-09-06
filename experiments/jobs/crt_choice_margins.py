"""Measure Qwen's protocol-aligned constrained correct-vs-lure choice margin."""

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
from mindscopex_analysis.choice_scoring import constrained_choice_margin  # noqa: E402
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "case_id",
        "pair_id",
        "family",
        "condition",
        "correct_answer",
        "lure_answer",
        "input_tokens",
        "common_prefix_tokens",
        "correct_branch_token_id",
        "lure_branch_token_id",
        "correct_branch_logit",
        "lure_branch_logit",
        "choice_margin",
        "preferred_answer",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)
    return path


def _load_cases(config: dict[str, Any]) -> tuple[str, list[Any]]:
    dataset_cfg = table(config, "dataset")
    dataset_id = str(dataset_cfg.get("id") or dataset_cfg.get("preset") or "").strip()
    if not dataset_id:
        raise ValueError("[dataset].id or [dataset].preset is required")
    families = dataset_cfg.get("families") or None
    limit = dataset_cfg.get("limit_per_family")
    cases = lure_dataset_cases(
        dataset_id,
        families=tuple(str(family) for family in families) if families else None,
        limit_per_family=None if limit in (None, 0) else int(limit),
    )
    case_ids = dataset_cfg.get("case_ids")
    if case_ids is not None:
        if not isinstance(case_ids, list) or not all(isinstance(item, str) for item in case_ids):
            raise TypeError("[dataset].case_ids must be a list of strings")
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("[dataset].case_ids must not contain duplicates")
        by_id = {case.case_id: case for case in cases}
        unknown = [case_id for case_id in case_ids if case_id not in by_id]
        if unknown:
            raise ValueError(f"unknown [dataset].case_ids: {unknown}")
        cases = [by_id[case_id] for case_id in case_ids]
    return dataset_id, cases


def _model_id(config: dict[str, Any]) -> str:
    raw = table(config, "model").get("ids")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        return raw[0]
    raise ValueError("[model].ids must name exactly one model")


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_id, cases = _load_cases(config)
    model_cfg = table(config, "model")
    prompt_cfg = table(config, "prompt")
    model_id = _model_id(config)
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    device_map = model_cfg.get("device_map", "auto")
    system_prompt = str(prompt_cfg.get("system_prompt", CRT_FINAL_ANSWER_SYSTEM_PROMPT))
    enable_thinking = bool(prompt_cfg.get("enable_thinking", False))
    if enable_thinking:
        raise ValueError("choice-margin screening is defined only for thinking OFF")

    manifest = {
        "run_name": name,
        "job": "crt_choice_margins",
        "started_at": _timestamp(),
        "dataset": dataset_id,
        "n_cases": len(cases),
        "model_id": model_id,
        "dtype": dtype,
        "device_map": device_map,
        "prompt_protocol": "qwen_chat_template_thinking_off",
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
    rows: list[dict[str, Any]] = []
    try:
        head_status = use_fp32_output_head(model)
        print(f"[choice-margin] fp32 output head: {head_status}", flush=True)
        for index, case in enumerate(cases, start=1):
            score = constrained_choice_margin(
                model,
                tokenizer,
                case,
                system_prompt=system_prompt,
                enable_thinking=False,
                use_chat_template=True,
            )
            row = {
                **score.as_row(),
                "pair_id": case.pair_id,
                "family": case.family,
                "condition": case.condition,
            }
            rows.append(row)
            print(
                f"[{index}/{len(cases)}] {case.case_id} "
                f"margin={score.margin:+.4f} -> {score.preferred_answer}",
                flush=True,
            )
    finally:
        del model
        del tokenizer
        clear_device_cache()

    _write_csv(run_dir / "choice_margins.csv", rows)
    _write_json(run_dir / "choice_margins.json", rows)
    summary = {
        "dataset": dataset_id,
        "model_id": model_id,
        "n_cases": len(rows),
        "lure_preferred": sum(row["preferred_answer"] == "lure" for row in rows),
        "correct_preferred": sum(row["preferred_answer"] == "correct" for row in rows),
        "ties": sum(row["preferred_answer"] == "tie" for row in rows),
    }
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
