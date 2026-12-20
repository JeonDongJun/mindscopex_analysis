"""Read native OFF decision logits from saved prompts; never generate an answer.

This is a separate descriptive diagnostic. It preserves all original behavioral
outcomes and does not manufacture decision positions for unfinished ON answers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import re
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WORKER_SHA256 = "7bba9dc3fc5686fdfb693b411908213b859679e576a46a78cdee8e8708a5188e"
DATASET_SHA256 = "90a2b125f6ad353748917693a9a316cd75e1c95aaa9f2866c76dc0844f7a9cbc"
REFERENCE_MODEL_SHA256 = "ffd02a43ab970885667152033d669dfc455153cf6bb4ef0658129cf8f7cb08bd"
SCORING_PROTOCOL = "strict_visible_final_non_think_special_ids_removed_v2"
LABELS = ("A", "B", "C", "D")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def choice_metrics(logits: torch.Tensor, token_ids: list[int], gold: str, lure: str) -> dict:
    """Keep full-vocabulary mass, all four alternatives and the gold/lure margin."""
    if logits.ndim != 1 or len(token_ids) != 4 or len(set(token_ids)) != 4:
        raise ValueError("One vocabulary vector and four unique label tokens are required")
    if gold not in LABELS or lure not in LABELS or gold == lure:
        raise ValueError("Gold and lure must be different A-D labels")
    if any(type(t) is not int or t < 0 or t >= logits.numel() for t in token_ids):
        raise ValueError("Label token ID outside vocabulary")
    values = logits.float()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Non-finite vocabulary logits")
    selected = values[token_ids]
    log_z = torch.logsumexp(values, dim=0)
    log_probs = selected - log_z
    conditional = torch.softmax(selected, dim=0)
    rank = sorted(range(4), key=lambda i: (-float(selected[i]), i))
    return {
        "label_token_ids": dict(zip(LABELS, token_ids)),
        "label_logits": dict(zip(LABELS, selected.tolist())),
        "label_log_probs_full_vocabulary": dict(zip(LABELS, log_probs.tolist())),
        "label_probs_full_vocabulary": dict(zip(LABELS, log_probs.exp().tolist())),
        "label_probs_conditional_on_ABCD": dict(zip(LABELS, conditional.tolist())),
        "ABCD_probability_mass": float(log_probs.exp().sum()),
        "label_rank": [LABELS[i] for i in rank],
        "top_label": LABELS[rank[0]],
        "raw_vocabulary_argmax_token_id": int(values.argmax()),
        "gold_minus_lure_margin": float(
            selected[LABELS.index(gold)] - selected[LABELS.index(lure)]
        ),
        "third_or_fourth_option_top": LABELS[rank[0]] not in {gold, lure},
    }


def validate_inputs(cases: list[dict], rows: list[dict]) -> dict[str, dict]:
    by_id = {case["case_id"]: case for case in cases}
    if len(by_id) != len(cases):
        raise ValueError("Duplicate authored case")
    observed = {}
    for row in rows:
        key = row["case_id"]
        if key in observed or key not in by_id:
            raise ValueError("Duplicate or unexpected OFF response")
        case = by_id[key]
        for field in ("family", "condition", "scenario_id", "correct_answer", "lure_answer"):
            if row.get(field) != case.get(field):
                raise ValueError(f"Authored metadata mismatch: {key} {field}")
        if row.get("mode") != "off" or row.get("enable_thinking") is not False:
            raise ValueError("Only native OFF responses are supported")
        if row.get("status") != "ok" or row.get("max_new_tokens") != 64:
            raise ValueError("Completed original OFF responses under the frozen budget required")
        if row.get("prompt", {}).get("initial_thinking") is not False:
            raise ValueError("Original native OFF prompt required")
        if row.get("scoring_protocol") != SCORING_PROTOCOL:
            raise ValueError("Original scoring protocol required")
        if row.get("run_key") != hashlib.sha256(key.encode()).hexdigest()[:20] + "_off":
            raise ValueError("Original run key mismatch")
        ids = row.get("generated_ids")
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(token) is not int or token < 0 for token in ids)
            or digest(ids) != row.get("generated_ids_sha256")
            or len(ids) != row.get("generated_tokens")
        ):
            raise ValueError("Original generated token IDs or hash mismatch")
        score = row.get("score_text")
        match = re.fullmatch(r"\s*([A-D])\s*", score) if isinstance(score, str) else None
        if not match:
            raise ValueError("Original OFF must have one visible final A-D label")
        answer = match[1]
        expected = (
            "correct"
            if answer == case["correct_answer"]
            else "lure"
            if answer == case["lure_answer"]
            else "other"
        )
        if (row.get("answer"), row.get("outcome")) != (answer, expected):
            raise ValueError("Original OFF independent grading mismatch")
        if row.get("eos_terminated") is not True or row.get("finish_reason") != "eos":
            raise ValueError("Original OFF must be EOS-completed, not censored")
        observed[key] = row
    if observed.keys() != by_id.keys():
        raise ValueError("Exactly one OFF response for every authored case is required")
    return observed


def label_token_ids(tokenizer) -> list[int]:
    result = []
    for label in LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if (
            len(ids) != 1
            or type(ids[0]) is not int
            or ids[0] < 0
            or tokenizer.decode(ids, skip_special_tokens=False) != label
        ):
            raise ValueError("Single-token A-D labels are required; no automatic fallback")
        result.append(ids[0])
    if len(set(result)) != 4:
        raise ValueError("A-D labels must have different token IDs")
    return result


def validate_native_prefix(tokenizer, prompt: dict, token_ids: list[int]) -> None:
    """Appending any candidate must preserve every saved native prompt token."""
    if len(token_ids) != 4 or len(set(token_ids)) != 4:
        raise ValueError("Four distinct label token IDs are required")
    for label, label_id in zip(LABELS, token_ids, strict=True):
        ids = tokenizer.encode(prompt["text"] + label, add_special_tokens=False)
        if ids != prompt["input_ids"] + [label_id]:
            raise ValueError("Candidate tokenization changes the saved prefix")


def validate_saved_choice(row: dict, token_ids: list[int], stop_ids: list[int]) -> str:
    """Tie the saved answer to its immediate first token and pinned EOS IDs."""
    ids = row["generated_ids"]
    if (
        len(token_ids) != 4
        or len(set(token_ids)) != 4
        or len(ids) != 2
        or ids[0] not in token_ids
        or row.get("generation_stop_ids") != stop_ids
        or ids[-1] not in stop_ids
    ):
        raise ValueError("Original OFF did not choose one label immediately then pinned EOS")
    label = LABELS[token_ids.index(ids[0])]
    if row["answer"] != label or row["score_text"].strip() != label:
        raise ValueError("Original first generated token differs from the saved visible label")
    return label


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--behavior", type=Path, required=True)
    parser.add_argument("--reference-model-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-snapshot-path", type=Path)
    args = parser.parse_args(argv)
    if sha(args.worker) != WORKER_SHA256:
        raise ValueError("Frozen behavior worker SHA does not match")
    if sha(args.dataset) != DATASET_SHA256:
        raise ValueError("Registered full 192-case dataset SHA does not match")
    if sha(args.reference_model_receipt) != REFERENCE_MODEL_SHA256:
        raise ValueError("Registered original model receipt SHA does not match")
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
    rows = [
        json.loads(line)
        for line in args.behavior.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    original = validate_inputs(cases, rows)
    if len(cases) != 192:
        raise ValueError("This diagnostic is registered for the existing full 192-case set")
    source = importlib.util.spec_from_file_location("frozen_behavior_worker", args.worker)
    worker = importlib.util.module_from_spec(source)
    source.loader.exec_module(worker)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    config = {
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "model_dtype": "float16",
        "device": "cuda:0",
        "attn_implementation": "sdpa",
    }
    if args.model_snapshot_path:
        config["model_snapshot_path"] = str(args.model_snapshot_path)
    receipt = {
        "diagnostic": "native_OFF_prompt_last_position_raw_model_choice_logits_v1",
        "source_sha256": sha(Path(__file__)),
        "worker_sha256": sha(args.worker),
        "dataset_sha256": sha(args.dataset),
        "behavior_sha256": sha(args.behavior),
        "reference_model_receipt_sha256": sha(args.reference_model_receipt),
        "model_config": config,
        "python": platform.python_version(),
        "expected_cases": len(cases),
        "new_generations": 0,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "huggingface_hub", "tokenizers")
        },
        "policy": (
            "Exact saved native OFF prompt; full model forward including final norm and LM head; "
            "no logit processors or forced closes; primary outcomes unchanged"
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output / "diagnostic_receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise ValueError("Diagnostic inputs or source changed; use another output directory")
    worker.atomic_json(receipt_path, receipt)
    model, tokenizer, model_receipt = worker.load_model(config, args.output)
    if model_receipt != json.loads(args.reference_model_receipt.read_text()) or sha(
        args.output / "model_receipt.json"
    ) != sha(args.reference_model_receipt):
        raise ValueError("Diagnostic model is not identical to the original model receipt")
    token_ids = label_token_ids(tokenizer)
    destination = args.output / "choice_logits.jsonl"
    done_rows = worker.read_jsonl(destination)
    done = {row["case_id"] for row in done_rows}
    if len(done) != len(done_rows) or not done <= original.keys():
        raise ValueError("Invalid diagnostic resume keys")
    for case in cases:
        key = case["case_id"]
        row = original[key]
        prompt = worker.make_prompt(tokenizer, case, False)
        if worker.digest(prompt) != worker.digest(row["prompt"]):
            raise ValueError(f"Native prompt or tokenizer alignment changed: {key}")
        ids = row["generated_ids"]
        validate_saved_choice(row, token_ids, model_receipt["generation_stop_ids"])
        validate_native_prefix(tokenizer, prompt, token_ids)
        if key in done:
            continue
        inputs = torch.tensor([prompt["input_ids"]], device=next(model.parameters()).device)
        with torch.inference_mode():
            output = model(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
            metrics = choice_metrics(
                output.logits[0, -1], token_ids, case["correct_answer"], case["lure_answer"]
            )
        result = {
            "case_id": key,
            "family": case["family"],
            "condition": case["condition"],
            "scenario_id": case["scenario_id"],
            "mode": "off",
            "original_outcome": row["outcome"],
            "original_answer": row["answer"],
            "correct_answer": case["correct_answer"],
            "lure_answer": case["lure_answer"],
            "original_first_generated_token_id": ids[0],
            "prompt_ids_sha256": prompt["ids_sha256"],
            "prompt_tokens": len(prompt["input_ids"]),
            "decision_position": len(prompt["input_ids"]) - 1,
            **metrics,
        }
        result["raw_argmax_matches_original_first_token"] = (
            metrics["raw_vocabulary_argmax_token_id"] == ids[0]
        )
        worker.append_jsonl(destination, result)
        print(json.dumps({"stage": "choice_margin", "case_id": key}), flush=True)
        del output, inputs
    saved = worker.read_jsonl(destination)
    if len(saved) != 192 or {r["case_id"] for r in saved} != original.keys():
        raise ValueError("Incomplete diagnostic coverage")
    worker.atomic_json(
        args.output / "completion_receipt.json",
        {
            "status": "complete",
            "cases": len(saved),
            "choice_logits_sha256": sha(destination),
            "raw_argmax_matches_original": sum(
                r["raw_argmax_matches_original_first_token"] for r in saved
            ),
            "new_generations": 0,
            "diagnostic_receipt_sha256": sha(receipt_path),
        },
    )
    print(json.dumps({"status": "complete", "cases": len(saved)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
