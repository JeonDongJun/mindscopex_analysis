"""Separate reasoning/final budgets with explicit, auditable </think> insertion.

This is a NEW generation policy. The frozen 20261102 native-termination worker
and its results are never modified. No model download or torch import on import.
The policy core accepts a generator callback so boundary behavior is testable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

POLICY_ID = "native_thinking_budget_close_then_separate_final_v1"
PARENT_SHA256 = "7bba9dc3fc5686fdfb693b411908213b859679e576a46a78cdee8e8708a5188e"
MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
INSERT_TEXT = "\n</think>\n\n"


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def positive(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def occurrences(ids: list[int], needle: list[int]) -> list[int]:
    return [i for i in range(len(ids) - len(needle) + 1) if ids[i : i + len(needle)] == needle]


def budget_close_generate(
    prompt_ids: list[int],
    *,
    reasoning_budget: int,
    final_budget: int,
    close_ids: list[int],
    insertion_ids: list[int],
    eos_ids: list[int],
    generate: Callable[[list[int], int, list[int] | None], list[int]],
) -> dict:
    """Callback returns ONLY new IDs; phase 1 stops after close_ids or EOS.

    Prefixes are passed as IDs without decode/re-encode. Phase 2 deliberately
    re-prefills the complete prefix rather than trying to transplant KV states.
    Manually inserted tokens are never counted as model-generated tokens.
    """
    positive(reasoning_budget, "reasoning_budget")
    positive(final_budget, "final_budget")
    if not prompt_ids or not close_ids or not eos_ids:
        raise ValueError("Nonempty prompt, close marker and EOS IDs are required")
    if set(close_ids) & set(eos_ids):
        raise ValueError("Thinking close marker cannot also be an EOS")
    if len(occurrences(insertion_ids, close_ids)) != 1 or set(insertion_ids) & set(eos_ids):
        raise ValueError("Insertion must contain exactly one close marker and no EOS")

    def checked(prefix: list[int], budget: int, stop: list[int] | None) -> list[int]:
        result = generate(list(prefix), budget, stop)
        if not result or len(result) > budget or any(type(t) is not int for t in result):
            raise ValueError("Generator must return 1..budget new integer token IDs")
        if any(token in eos_ids for token in result[:-1]):
            raise ValueError("Generator continued after native EOS")
        return result

    reasoning = checked(prompt_ids, reasoning_budget, close_ids)
    closes = occurrences(reasoning, close_ids)
    if closes and (len(closes) != 1 or closes[0] + len(close_ids) != len(reasoning)):
        raise ValueError("Reasoning phase must stop immediately after its first close marker")
    natural_eos = reasoning[-1] in eos_ids
    hit_cap = len(reasoning) == reasoning_budget
    injected: list[int] = []
    final: list[int] = []
    if closes:
        origin = "natural"
    elif natural_eos:
        origin = "missing_close_at_eos"
    elif hit_cap:
        origin = "budget_forced"
        injected = list(insertion_ids)
    else:
        raise ValueError("Reasoning stopped before its budget without close marker or EOS")
    if origin in {"natural", "budget_forced"}:
        final = checked(prompt_ids + reasoning + injected, final_budget, None)
    ended = (final or reasoning)[-1] in eos_ids
    final_truncated = bool(final and len(final) == final_budget and not ended)
    continuation = reasoning + injected + final
    segments = []
    cursor = len(prompt_ids)
    for phase, source, tokens in (
        ("reasoning", "model", reasoning),
        ("forced_close", "injected", injected),
        ("final", "model", final),
    ):
        if tokens:
            segments.append({"phase": phase, "source": source, "start": cursor,
                             "end_exclusive": cursor + len(tokens), "ids": tokens})
            cursor += len(tokens)
    return {
        "close_origin": origin,
        "forced_close": origin == "budget_forced",
        "reasoning_budget_hit": hit_cap,
        "reasoning_budget_exhausted_without_close": origin == "budget_forced",
        "reasoning_generated_ids": reasoning,
        "injected_ids": injected,
        "final_generated_ids": final,
        "model_generated_ids": reasoning + final,
        "continuation_ids": continuation,
        "continuation_ids_sha256": ids_hash(continuation),
        "continuation_segments": segments,
        "reasoning_generated_tokens": len(reasoning),
        "final_generated_tokens": len(final),
        "model_generated_tokens": len(reasoning) + len(final),
        "injected_tokens": len(injected),
        "final_budget_exhausted": final_truncated,
        "eos_terminated": ended,
        "finish_reason": "final_length" if final_truncated else "eos" if ended else "other",
        "phase2_prompt_ids_sha256": ids_hash(prompt_ids + reasoning + injected) if final else None,
        "phase2_prefill": "full_original_token_ids_no_retokenization" if final else None,
    }


def load_parent() -> Any:
    path = Path(__file__).with_name("cognitive_traps_sae_pilot_20261102.py")
    if sha_file(path) != PARENT_SHA256:
        raise ValueError("Frozen parent worker hash changed")
    spec = importlib.util.spec_from_file_location("cognitive_traps_frozen_20261102", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_generator(model: Any, tokenizer: Any, eos_ids: list[int]):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class AfterClose(StoppingCriteria):
        def __init__(self, close: list[int], prompt_length: int):
            self.close, self.prompt_length = close, prompt_length

        def __call__(self, input_ids, scores, **kwargs):
            generated_length = input_ids.shape[-1] - self.prompt_length
            stopped = (
                generated_length >= len(self.close)
                and input_ids[0, -len(self.close) :].tolist() == self.close
            )
            return torch.tensor([stopped], device=input_ids.device, dtype=torch.bool)

    def generate(prefix: list[int], budget: int, close: list[int] | None) -> list[int]:
        tensor = torch.tensor([prefix], device=next(model.parameters()).device)
        extra = {"stopping_criteria": StoppingCriteriaList([AfterClose(close, len(prefix))])}
        if close is None:
            extra = {}
        with torch.inference_mode():
            generated = model.generate(
                input_ids=tensor, attention_mask=torch.ones_like(tensor), do_sample=False,
                max_new_tokens=budget, use_cache=True,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id, eos_token_id=eos_ids, **extra,
            )
        result = generated[0].tolist()
        if result[:len(prefix)] != prefix:
            raise ValueError("Model changed the original prefix IDs")
        return result[len(prefix):]

    return generate


def validate_config(config: dict) -> None:
    if config.get("generation_policy") != POLICY_ID:
        raise ValueError("An explicit new generation_policy is required")
    if config.get("model_id") != MODEL_ID or config.get("model_revision") != MODEL_REVISION:
        raise ValueError("This validated adapter is pinned to the original 2B model")
    for key in ("reasoning_budget", "final_budget"):
        positive(config.get(key), key)
    if config.get("insertion_text", INSERT_TEXT) != INSERT_TEXT:
        raise ValueError("Use the reviewed newline + </think> + two-newline insertion")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate_config(config)
    parent = load_parent()
    import torch

    torch.manual_seed(config.get("seed", 42))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    cases = parent.load_cases(Path(config["dataset_path"]))
    receipt = {
        "schema_version": 1, "generation_policy": POLICY_ID,
        "source_sha256": sha_file(Path(__file__)), "parent_source_sha256": PARENT_SHA256,
        "config_sha256": sha_file(args.config),
        "dataset_sha256": sha_file(Path(config["dataset_path"])),
        "selected_cases_sha256": parent.digest(cases), "n_cases": len(cases),
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "reasoning_budget": config["reasoning_budget"], "final_budget": config["final_budget"],
        "insertion_text": INSERT_TEXT, "mode": "on", "seed": config.get("seed", 42),
        "scoring_protocol": parent.SCORING_PROTOCOL,
        "continuation_schema": "model and manually injected IDs have separate provenance",
        "comparison_limit": "Two-phase full prefill; not the old native termination policy",
    }
    receipt_path = output / "policy_receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise ValueError("Frozen policy/data/config changed: use a new output directory")
    parent.atomic_json(receipt_path, receipt)
    model, tokenizer, _ = parent.load_model(config, output)
    eos_ids = parent.generation_stop_ids(model, tokenizer)
    close_ids = parent.as_ids(tokenizer("</think>", add_special_tokens=False))
    insertion_ids = parent.as_ids(tokenizer(INSERT_TEXT, add_special_tokens=False))
    if tokenizer.decode(close_ids, skip_special_tokens=False) != "</think>":
        raise ValueError("Tokenizer close marker round-trip failed")
    generate = model_generator(model, tokenizer, eos_ids)
    path = output / "behavior.jsonl"
    previous = parent.read_jsonl(path)
    done = {row["case_id"] for row in previous}
    if len(done) != len(previous) or not done <= {c["case_id"] for c in cases}:
        raise ValueError("Duplicate or out-of-dataset saved rows")
    if any(row.get("generation_policy") != POLICY_ID for row in previous):
        raise ValueError("Saved rows use a different policy")
    for case in cases:
        if case["case_id"] in done:
            continue
        prompt = parent.make_prompt(tokenizer, case, True)
        if not prompt["initial_thinking"]:
            raise ValueError("Native ON prompt must open a thinking span")
        row = {
            "case_id": case["case_id"], "scenario_id": case.get("scenario_id"),
            "family": case["family"], "condition": case["condition"],
            "correct_answer": case["correct_answer"], "lure_answer": case["lure_answer"],
            "generation_policy": POLICY_ID, "enable_thinking": True, "mode": "on",
            "prompt": prompt, "generation_stop_ids": eos_ids,
            "reasoning_budget": config["reasoning_budget"], "final_budget": config["final_budget"],
            "close_marker_ids": close_ids, "insertion_text": INSERT_TEXT,
            "scoring_protocol": parent.SCORING_PROTOCOL,
        }
        started = time.monotonic()
        try:
            result = budget_close_generate(
                prompt["input_ids"], reasoning_budget=config["reasoning_budget"],
                final_budget=config["final_budget"], close_ids=close_ids,
                insertion_ids=insertion_ids, eos_ids=eos_ids, generate=generate,
            )
            text, removed, preserved = parent.score_text_from_ids(
                tokenizer, result["continuation_ids"], eos_ids
            )
            outcome, answer = parent.score_completion(
                case, text, initial_thinking=True, truncated=result["final_budget_exhausted"]
            )
            row.update(result)
            row.update(
                raw_continuation=tokenizer.decode(result["continuation_ids"],
                    skip_special_tokens=False, clean_up_tokenization_spaces=False),
                score_text=text, removed_special_token_ids=removed,
                preserved_think_token_ids=preserved, outcome=outcome, answer=answer, status="ok",
            )
        except Exception as exc:
            row.update(status="error", outcome="error", error_type=type(exc).__name__,
                       error_message=str(exc)[:500])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        row["elapsed_seconds"] = time.monotonic() - started
        parent.append_jsonl(path, row)
        print(json.dumps({"case_id": case["case_id"], "outcome": row["outcome"],
                          "close_origin": row.get("close_origin")}), flush=True)
    parent.atomic_json(output / "completion.json", {
        "status": "completed", "generation_policy": POLICY_ID,
        "n_rows": len(parent.read_jsonl(path)), "behavior_sha256": sha_file(path),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
