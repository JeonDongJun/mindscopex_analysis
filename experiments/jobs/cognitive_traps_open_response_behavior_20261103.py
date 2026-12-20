"""Independent English CT-OR native-OFF behavior for pinned 2B and 9B models.

This policy uses the dataset's public messages unchanged, no choices, BF16 and
greedy batch-one generation. Raw prompts/IDs, responses and conservative source
grades are retained; uncertain free text remains manual_review.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

POLICY = "ct_or_native_off_greedy_short_response_v1"
MODELS = {
    "2b": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", 24, 2048),
    "9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 32, 4096),
}
SYSTEM = (
    "Answer the question. Give only your final answer as a short phrase or number, "
    "with the appropriate unit when applicable. Do not include an explanation."
)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_row(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_config(config):
    key = config.get("model_key")
    if key not in MODELS or config.get("generation_policy") != POLICY:
        raise ValueError("Pinned model and explicit native-OFF policy required")
    if (config.get("model_id"), config.get("model_revision")) != MODELS[key][:2]:
        raise ValueError("Model revision differs from frozen comparison")
    required = {
        "enable_thinking": False,
        "do_sample": False,
        "batch_size": 1,
        "max_new_tokens": 64,
        "model_dtype": "bfloat16",
        "seed": 42,
        "attn_implementation": "sdpa",
        "language": "en",
        "expected_cases": 1440,
    }
    for field, expected in required.items():
        if type(config.get(field)) is not type(expected) or config[field] != expected:
            raise ValueError(f"Changed comparison setting: {field}")


def load_inputs(config):
    path, public_path = Path(config["dataset_path"]), Path(config["public_inputs_path"])
    if (
        file_sha(path) != config["dataset_sha256"]
        or file_sha(public_path) != config["public_inputs_sha256"]
    ):
        raise ValueError("Frozen data changed")
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    public = [json.loads(line) for line in public_path.read_text(encoding="utf-8").splitlines()]
    by_id = {case["case_id"]: case for case in cases}
    prompts = {item["case_id"]: item["messages"] for item in public}
    if (
        len(cases) != 1440
        or len(by_id) != 1440
        or len(public) != 1440
        or set(prompts) != set(by_id)
    ):
        raise ValueError("All 1440 unique English inputs required")
    for case_id, case in by_id.items():
        if prompts[case_id] != [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": case["question"]},
        ]:
            raise ValueError("Exactly one public question per fresh chat required")
        if case["language"] != "en" or "options" in case:
            raise ValueError("Only English open response supported")
    # Deterministic round-robin by situation number and family, quartet adjacent.
    families = list(dict.fromkeys(case["family"] for case in cases))
    worlds = {
        family: list(
            dict.fromkeys(case["scenario_id"] for case in cases if case["family"] == family)
        )
        for family in families
    }
    lookup = {(c["scenario_id"], c["condition"]): c for c in cases}
    conditions = ("trap", "clean", "counterfactual", "counterfactual_clean")
    schedule = [
        lookup[worlds[family][index], condition]
        for index in range(30)
        for family in families
        for condition in conditions
    ]
    return schedule, prompts


def make_prompt(tokenizer, messages):
    arguments = {"add_generation_prompt": True, "enable_thinking": False}
    text = tokenizer.apply_chat_template(messages, tokenize=False, **arguments)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = as_ids(encoded)
    native = as_ids(tokenizer.apply_chat_template(messages, tokenize=True, **arguments))
    if ids != native or text.rfind("<think>") > text.rfind("</think>"):
        raise ValueError("Native OFF rendering/tokenization disagrees")
    return {
        "messages": messages,
        "text": text,
        "input_ids": ids,
        "offsets": encoded["offset_mapping"],
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ids_sha256": value_sha(ids),
        "enable_thinking": False,
        "initial_thinking": False,
    }


def as_ids(value):
    """HF native chat may return a mapping or a batch-one tensor/list."""
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Only a single independent prompt is supported")
        value = value[0]
    if any(type(item) is not int for item in value):
        raise ValueError("Native token IDs must be integers")
    return list(value)


def grade_generation(case, text, ids, stop_ids, scorer, max_tokens=64):
    ended = bool(ids and ids[-1] in stop_ids)
    truncated = len(ids) >= max_tokens and not ended
    raw_grade = scorer.grade_response(case, text)
    if truncated:
        outcome, reason = "truncated", "native_off_output_budget_exhausted"
    elif "<think>" in text or "</think>" in text:
        outcome, reason = "manual_review", "unexpected_think_marker_in_native_off_output"
    else:
        outcome, reason = raw_grade["outcome"], raw_grade["reason"]
    return {
        "source_grade": raw_grade,
        "outcome": outcome,
        "grade_reason": reason,
        "eos_terminated": ended,
        "truncated": truncated,
        "finish_reason": "eos" if ended else "length" if truncated else "other",
    }


def load_scorer(path, expected):
    if file_sha(path) != expected:
        raise ValueError("Frozen conservative scorer changed")
    spec = importlib.util.spec_from_file_location("ct_or_frozen_scorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(config, output):
    import torch
    import transformers
    from transformers import AutoTokenizer

    proof = json.loads(Path(config["snapshot_receipt_path"]).read_text())
    if (proof["model_id"], proof["revision"]) != (config["model_id"], config["model_revision"]):
        raise ValueError("Snapshot identity differs")
    snapshot = Path(proof["snapshot_path"])
    if snapshot.name != config["model_revision"]:
        raise ValueError("Exact model commit snapshot required")
    for relative, expected in proof["files_sha256"].items():
        if file_sha(snapshot / relative) != expected:
            raise ValueError("Loaded snapshot file changed")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 comparison requires supporting CUDA device")
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    ).eval()
    text_config = model.config.text_config
    if (text_config.num_hidden_layers, text_config.hidden_size) != MODELS[config["model_key"]][2:]:
        raise ValueError("Pinned architecture differs")
    if set(str(p.dtype) for p in model.parameters()) != {"torch.bfloat16"}:
        raise ValueError("Both models must use full BF16 parameters")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("CPU offloading is outside this comparison")
    stop_ids = set()
    for item in (tokenizer.eos_token_id, model.generation_config.eos_token_id):
        stop_ids.update(item if isinstance(item, (list, tuple)) else [item])
    stop_ids = sorted(x for x in stop_ids if type(x) is int)
    if not stop_ids:
        raise ValueError("Native EOS IDs required")
    receipt = {
        "model_id": config["model_id"],
        "revision": config["model_revision"],
        "model_class": type(model).__name__,
        "model_dtype": "torch.bfloat16",
        "parameter_devices": sorted(set(str(p.device) for p in model.parameters())),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "decoder_blocks": text_config.num_hidden_layers,
        "hidden_size": text_config.hidden_size,
        "snapshot_files_sha256": proof["files_sha256"],
        "generation_stop_ids": stop_ids,
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "generation_config": model.generation_config.to_dict(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "accelerate", "huggingface-hub", "safetensors")
        },
        "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
        "attn_implementation": "sdpa",
        "quantized": False,
    }
    target = output / "model_receipt.json"
    if target.exists() and json.loads(target.read_text()) != receipt:
        raise ValueError("A resumed run must preserve the model/software receipt")
    atomic_json(target, receipt)
    return model, tokenizer, stop_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    cases, prompts = load_inputs(config)
    scorer = load_scorer(Path(config["scorer_path"]), config["scorer_sha256"])
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "generation_policy": POLICY,
        "worker_sha256": file_sha(__file__),
        "scorer_sha256": config["scorer_sha256"],
        "config_sha256": file_sha(args.config),
        "dataset_sha256": config["dataset_sha256"],
        "public_inputs_sha256": config["public_inputs_sha256"],
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "n_cases": 1440,
        "n_situations": 360,
        "schedule_case_ids_sha256": value_sha([x["case_id"] for x in cases]),
        "question_independence": "One unchanged public system+user chat per generate; no history",
        "enable_thinking": False,
        "max_new_tokens": 64,
        "batch_size": 1,
        "model_dtype": "bfloat16",
        "seed": 42,
        "do_sample": False,
    }
    if (output / "run_receipt.json").exists() and json.loads(
        (output / "run_receipt.json").read_text()
    ) != receipt:
        raise ValueError("Changed source/data/config requires a new run directory")
    atomic_json(output / "run_receipt.json", receipt)
    atomic_json(output / "config_snapshot.json", config)
    import torch

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model, tokenizer, stop_ids = load_model(config, output)
    behavior = output / "behavior.jsonl"
    previous = (
        [json.loads(line) for line in behavior.read_text().splitlines()]
        if behavior.exists()
        else []
    )
    done = {row["case_id"] for row in previous}
    if (
        len(done) != len(previous)
        or not done <= set(prompts)
        or any(r["status"] != "ok" for r in previous)
    ):
        raise ValueError("Invalid or failed saved rows; no silent retry")
    counts = Counter(row["outcome"] for row in previous)
    for index, case in enumerate(cases):
        if case["case_id"] in done:
            continue
        prompt = make_prompt(tokenizer, prompts[case["case_id"]])
        row = {
            "case_id": case["case_id"],
            "scenario_id": case["scenario_id"],
            "family": case["family"],
            "condition": case["condition"],
            "analysis_split": case["analysis_design"]["analysis_split"],
            "model_key": config["model_key"],
            "generation_policy": POLICY,
            "schedule_index": index,
            "mode": "off",
            "prompt": prompt,
            "max_new_tokens": 64,
            "generation_stop_ids": stop_ids,
        }
        start = time.monotonic()
        try:
            tensor = torch.tensor([prompt["input_ids"]], device="cuda:0")
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=tensor,
                    attention_mask=torch.ones_like(tensor),
                    do_sample=False,
                    max_new_tokens=64,
                    num_beams=1,
                    use_cache=True,
                    past_key_values=None,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id,
                )
            sequence = generated[0].tolist()
            if sequence[: len(prompt["input_ids"])] != prompt["input_ids"]:
                raise ValueError("Generation changed its independent prefix")
            ids = sequence[len(prompt["input_ids"]) :]
            raw = tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            preserved = {tokenizer.convert_tokens_to_ids(x) for x in ("<think>", "</think>")}
            removable = (set(tokenizer.all_special_ids) | set(stop_ids)) - preserved
            visible = [t for t in ids if t not in removable]
            text = tokenizer.decode(
                visible, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            row.update(
                status="ok",
                generated_ids=ids,
                generated_ids_sha256=value_sha(ids),
                generated_tokens=len(ids),
                raw_completion=raw,
                score_text=text,
                removed_special_ids=[t for t in ids if t in removable],
                **grade_generation(case, text, ids, stop_ids, scorer),
            )
            del generated, tensor
        except Exception as exc:
            row.update(
                status="error",
                outcome="error",
                error_type=type(exc).__name__,
                error_message=str(exc)[:500],
            )
        row["elapsed_seconds"] = time.monotonic() - start
        append_row(behavior, row)
        counts[row["outcome"]] += 1
        atomic_json(
            output / "progress.json",
            {
                "status": "running" if row["status"] == "ok" else "failed",
                "model_key": config["model_key"],
                "n_rows": sum(counts.values()),
                "expected_rows": 1440,
                "outcomes": dict(counts),
                "last_case_id": row["case_id"],
                "last_elapsed_seconds": row["elapsed_seconds"],
                "updated_unix": time.time(),
            },
        )
        print(
            json.dumps(
                {
                    "model": config["model_key"],
                    "n": sum(counts.values()),
                    "case_id": case["case_id"],
                    "outcome": row["outcome"],
                }
            ),
            flush=True,
        )
        if row["status"] != "ok":
            raise RuntimeError("Inference error retained; aborting without automatic resubmission")
    atomic_json(
        output / "completion.json",
        {
            "status": "complete",
            "n_rows": 1440,
            "behavior_sha256": file_sha(behavior),
            "outcomes": dict(counts),
            "generation_policy": POLICY,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
