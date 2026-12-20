"""Measure Qwen model load, warm inference, and reasoning-length scaling on Colab."""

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
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402

from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.generation import generate_qwen_text_response  # noqa: E402
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary(
    rows: list[dict[str, Any]], *, load_seconds: float, wall_seconds: float
) -> dict[str, Any]:
    warm = [row for row in rows if row["phase"] == "non_thinking"]
    return {
        "model_load_seconds": round(load_seconds, 3),
        "job_wall_seconds": round(wall_seconds, 3),
        "warmup_seconds": round(rows[0]["call_wall_seconds"], 3),
        "non_thinking_cases": len(warm),
        "non_thinking_median_generation_seconds": round(
            median(row["generation_seconds"] for row in warm), 3
        ),
        "non_thinking_median_call_seconds": round(
            median(row["call_wall_seconds"] for row in warm), 3
        ),
        "non_thinking_total_call_seconds": round(
            sum(row["call_wall_seconds"] for row in warm), 3
        ),
        "reasoning_cap_rows": [
            {key: row[key] for key in (
                "max_new_tokens", "output_tokens", "generation_seconds",
                "call_wall_seconds", "hit_max_tokens", "evaluation_label",
            )}
            for row in rows if row["phase"] == "thinking_cap"
        ],
    }


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    dataset_cfg = table(config, "dataset")
    dataset_id = str(dataset_cfg["id"])
    cases = lure_dataset_cases(dataset_id)
    raw_ids = dataset_cfg.get("case_ids")
    if raw_ids is not None:
        if not isinstance(raw_ids, list) or not all(isinstance(item, str) for item in raw_ids):
            raise TypeError("[dataset].case_ids must be a list of strings")
        by_id = {case.case_id: case for case in cases}
        if len(raw_ids) != len(set(raw_ids)) or any(item not in by_id for item in raw_ids):
            raise ValueError("[dataset].case_ids must be unique known case IDs")
        cases = [by_id[item] for item in raw_ids]
    if not cases:
        raise ValueError("benchmark dataset is empty")

    model_cfg = table(config, "model")
    model_ids = model_cfg.get("ids")
    if not isinstance(model_ids, list) or len(model_ids) != 1:
        raise ValueError("[model].ids must contain exactly one model")
    model_id = str(model_ids[0])
    dtype = str(model_cfg.get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    benchmark_cfg = table(config, "benchmark")
    caps = benchmark_cfg.get("reasoning_caps", [16, 128, 512, 2048])
    if not isinstance(caps, list) or not caps or any(
        isinstance(cap, bool) or not isinstance(cap, int) or cap < 1 for cap in caps
    ):
        raise ValueError("[benchmark].reasoning_caps must be positive integers")
    if len(caps) != len(set(caps)):
        raise ValueError("[benchmark].reasoning_caps must be unique")
    seed = int(benchmark_cfg.get("seed", 42))
    reasoning_case_id = str(benchmark_cfg.get("reasoning_case_id", cases[0].case_id))
    matches = [case for case in cases if case.case_id == reasoning_case_id]
    if len(matches) != 1:
        raise ValueError("reasoning_case_id must be one of the selected dataset cases")
    reasoning_case = matches[0]

    manifest = {
        "run_name": run_name(config),
        "job": "inference_runtime_benchmark",
        "started_at": _timestamp(),
        "dataset": dataset_id,
        "n_cases": len(cases),
        "model_id": model_id,
        "dtype": dtype,
        "reasoning_case_id": reasoning_case_id,
        "reasoning_caps": caps,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "platform": platform.platform(),
        "python": sys.version,
        "timing_note": "generation_seconds excludes tokenization; call_wall_seconds includes it. "
        "Model download/loading and warmup are recorded separately.",
    }
    _write_json(run_dir / "manifest.json", manifest)

    started = time.perf_counter()
    load_started = time.perf_counter()
    model, tokenizer = load_qwen_text_generation_model(
        model_id, device_map=model_cfg.get("device_map", "auto"), dtype=dtype
    )
    load_seconds = time.perf_counter() - load_started
    rows: list[dict[str, Any]] = []

    def measure(case: Any, *, phase: str, enable_thinking: bool, cap: int) -> None:
        call_started = time.perf_counter()
        response = generate_qwen_text_response(
            model,
            tokenizer,
            case,
            model_id=model_id,
            enable_thinking=enable_thinking,
            use_chat_template=True,
            system_prompt=CRT_FINAL_ANSWER_SYSTEM_PROMPT,
            max_new_tokens=cap,
            do_sample=True,
            seed=seed,
        )
        call_seconds = time.perf_counter() - call_started
        row = {
            "phase": phase,
            "case_id": case.case_id,
            "family": case.family,
            "input_tokens": response.input_tokens,
            "max_new_tokens": cap,
            "output_tokens": response.output_tokens,
            "generation_seconds": round(response.elapsed_seconds, 6),
            "call_wall_seconds": round(call_seconds, 6),
            "tokens_per_generation_second": (
                round(response.output_tokens / response.elapsed_seconds, 3)
                if response.elapsed_seconds else 0
            ),
            "hit_max_tokens": response.hit_max_tokens,
            "evaluation_label": response.evaluation_label,
            "reasoning_tokens": response.reasoning_tokens,
        }
        rows.append(row)
        _write_csv(run_dir / "timings.csv", rows)
        _write_json(run_dir / "timings.json", rows)
        print(
            f"[{phase}] {case.case_id} cap={cap} out={response.output_tokens} "
            f"generate={response.elapsed_seconds:.3f}s call={call_seconds:.3f}s",
            flush=True,
        )

    try:
        model.eval()
        measure(cases[0], phase="warmup", enable_thinking=False, cap=16)
        for case in cases:
            measure(case, phase="non_thinking", enable_thinking=False, cap=32)
        for cap in caps:
            measure(reasoning_case, phase="thinking_cap", enable_thinking=True, cap=cap)
    finally:
        model = None
        tokenizer = None
        clear_device_cache()

    summary = _summary(
        rows, load_seconds=load_seconds, wall_seconds=time.perf_counter() - started
    )
    _write_json(run_dir / "summary.json", summary)
    manifest.update({"finished_at": _timestamp(), "summary": summary})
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
