"""Supplemental hosted Qwen3.5 behavior screen for models too large for Colab G4.

The OpenRouter request is deliberately recorded as a separate protocol from the
local Qwen chat-template runs. Four requests are repeats, not guaranteed seeds.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from openrouter_common import (  # noqa: E402
    extract_content,
    http_json,
    load_dotenv,
    read_json,
    utc_now,
    write_json,
)

from mindscopex_analysis import CRT_FINAL_ANSWER_SYSTEM_PROMPT, load_lure_dataset  # noqa: E402
from mindscopex_analysis.generation import classify_lure_answer  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = ("qwen/qwen3.5-122b-a10b", "qwen/qwen3.5-397b-a17b")
DATASET_ID = "trap_clean_structural_expansion_dev_v2"
OUTPUT = ROOT / "results" / "trap_clean_structural_v2_qwen_hosted_20261004.json"


def _request(api_key: str, model: str, case: Any, repeat: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": CRT_FINAL_ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": case.prompt},
        ],
        "reasoning": {"enabled": False, "exclude": False},
        "provider": {"require_parameters": True},
        "temperature": 0.7,
        "top_p": 0.8,
        "max_completion_tokens": 64,
    }
    started = time.perf_counter()
    last_error = ""
    for attempt in range(3):
        try:
            result = http_json(
                API_URL,
                method="POST",
                headers={"Authorization": f"Bearer {api_key}"},
                payload=payload,
                timeout=180,
            )
            if result.get("error"):
                raise ValueError(str(result["error"]))
            message = result["choices"][0]["message"]
            answer = extract_content(message)
            reasoning = str(message.get("reasoning") or "")
            usage = result.get("usage") or {}
            label = classify_lure_answer(answer, case)
            return {
                "model_id": model,
                "case_id": case.case_id,
                "family": case.family,
                "repeat": repeat,
                "prompt": case.prompt,
                "correct_answer": case.correct_answer.strip(),
                "lure_answer": case.lure_answer.strip(),
                "answer": answer,
                "answer_label": label,
                "evaluation_label": label,
                "final_answer_format_ok": bool(re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", answer)),
                "reasoning_detected": bool(reasoning.strip() or "<think>" in answer),
                "reasoning_chars": len(reasoning),
                "usage": usage,
                "provider": result.get("provider"),
                "response_model": result.get("model"),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "attempts": attempt + 1,
            }
        except (OSError, KeyError, IndexError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    return {
        "model_id": model,
        "case_id": case.case_id,
        "family": case.family,
        "repeat": repeat,
        "error": last_error,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def run(*, repeats: int, workers: int, output: Path, limit: int | None = None) -> None:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    cases = load_lure_dataset(DATASET_ID)
    if limit is not None:
        cases = cases[:limit]
    existing = read_json(output) if output.is_file() else {"rows": []}
    rows = list(existing["rows"])
    done = {(r["model_id"], r["case_id"], r["repeat"]) for r in rows if "error" not in r}
    tasks = [
        (model, case, repeat)
        for model in MODELS
        for repeat in range(repeats)
        for case in cases
        if (model, case.case_id, repeat) not in done
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_request, api_key, *task): task for task in tasks}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            result = {
                "dataset_id": DATASET_ID,
                "protocol": (
                    "OpenRouter API, reasoning.enabled=false, 64 max completion tokens, "
                    "temperature=0.7; not identical to local Qwen chat-template inference"
                ),
                "generated_at": utc_now(),
                "repeats": repeats,
                "models": list(MODELS),
                "rows": rows,
            }
            write_json(output, result)
            counts = Counter(r.get("answer_label", "error") for r in rows)
            print(
                f"[{len(rows)}/{len(tasks) + len(done)}] {row['model_id']} "
                f"{row['case_id']} {row.get('answer_label', 'ERROR')} counts={dict(counts)}",
                flush=True,
            )
    print(f"output={output} completed={len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(repeats=args.repeats, workers=args.workers, output=args.output, limit=args.limit)
