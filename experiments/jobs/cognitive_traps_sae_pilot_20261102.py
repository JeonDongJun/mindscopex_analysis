"""Resumable, batch-one native Qwen3.5-2B behavior and all-token SAE pilot.

Stages: behavior -> collect -> sae -> analyze. No inference/download happens on
import. Collection teacher-forces the exact saved token IDs so the final generated
token is represented, rather than being lost to the one-token decode lag. SAE
checkpoints are streamed one at a time in FP32; IDs have checkpoint-local meaning.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import gzip
import hashlib
import importlib.metadata
import inspect
import json
import platform
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

MODEL_ID = "Qwen/Qwen3.5-2B"
ENCODING_ID = "uncentered_relu_value_topk_fp32_stable_feature_id_v1"
OFFICIAL_APP_REVISION = "8f9f60b7eb3e19207bfd640214c9ae68320e6453"
LABELS = ("A", "B", "C", "D")
SYSTEM = (
    "Read the question and choose the best option. "
    "Output exactly one uppercase letter A, B, C, or D as your final answer. "
    "Do not include any explanation in the final answer."
)
REPLY_INSTRUCTION = "Reply with exactly one letter: A, B, C, or D."
SCORING_PROTOCOL = "strict_visible_final_non_think_special_ids_removed_v2"
HASH_RE = re.compile(r"[0-9a-f]{40}")


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def latest_sae_rows(path: Path) -> list[dict]:
    latest = {}
    for row in read_jsonl(path):
        latest[(row["variant"], row["layer"])] = row
    return list(latest.values())


def run_key(case_id: str, thinking: bool) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:20] + ("_on" if thinking else "_off")


def validate_config(config: dict) -> None:
    if config.get("model_id", MODEL_ID) != MODEL_ID:
        raise ValueError("This worker is frozen to the exact Qwen/Qwen3.5-2B model")
    if not HASH_RE.fullmatch(config.get("model_revision", "")):
        raise ValueError("model_revision must be a pinned 40-character commit")
    modes = config.get("modes", [False, True])
    if not modes or any(type(mode) is not bool for mode in modes) or len(set(modes)) != len(modes):
        raise ValueError("modes must be distinct booleans")
    for key in ("max_new_tokens_off", "max_new_tokens_on", "token_stride", "sae_token_chunk"):
        value = config.get(
            key,
            {
                "max_new_tokens_off": 64,
                "max_new_tokens_on": 1024,
                "token_stride": 1,
                "sae_token_chunk": 32,
            }[key],
        )
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    seen = set()
    for entry in config.get("sae_entries", []):
        if not HASH_RE.fullmatch(entry.get("revision", "")):
            raise ValueError("Every SAE revision must be pinned")
        if type(entry.get("layer")) is not int or entry["layer"] not in range(24):
            raise ValueError("SAE layer must be zero-based, 0 through 23")
        if entry.get("top_k") not in (50, 100):
            raise ValueError("Official 2B variants are K50 or K100")
        key = (entry["variant"], entry["layer"])
        if key in seen:
            raise ValueError("Duplicate variant/layer checkpoint")
        seen.add(key)
    if config.get("sae_entries"):
        by_variant = defaultdict(set)
        for entry in config["sae_entries"]:
            by_variant[entry["variant"]].add(entry["layer"])
        if any(layers != set(range(24)) for layers in by_variant.values()):
            raise ValueError("Each configured SAE variant must cover ALL 24 layers")


def load_cases(path: Path, limit: int | None = None) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    cases = payload if isinstance(payload, list) else payload["cases"]
    seen = set()
    for case in cases:
        if case["case_id"] in seen:
            raise ValueError("Duplicate case_id")
        seen.add(case["case_id"])
        if set(case["options"]) != set(LABELS):
            raise ValueError("Exactly four A-D options are required")
        if case["correct_answer"] not in LABELS or case["lure_answer"] not in LABELS:
            raise ValueError("Gold and lure must be A-D labels")
        if case["correct_answer"] == case["lure_answer"]:
            raise ValueError("Gold and lure cannot coincide")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive")
    return cases if limit is None else cases[:limit]


def freeze_run(config: dict, config_path: Path, cases: list[dict]) -> dict:
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    receipt = {
        "config_sha256": file_hash(config_path),
        "source_sha256": file_hash(Path(__file__)),
        "dataset_sha256": file_hash(Path(config["dataset_path"])),
        "selected_cases_sha256": digest(cases),
        "model_id": MODEL_ID,
        "model_revision": config["model_revision"],
        "seed": config.get("seed", 42),
        "generation_policy": "greedy; tokenizer enable_thinking boolean; no forced close",
        "state_policy": "post-decoder-block; state after reading token, predicts next position",
        "sae_transfer_scope": "Base-trained SAE applied to post-trained Qwen3.5-2B",
        "normalization": "identity: raw residual, no centering or per-token normalization",
        "encoding_id": ENCODING_ID,
        "official_app_revision": OFFICIAL_APP_REVISION,
        "card_difference": "model-card example omits ReLU; this worker follows pinned app",
        "python": platform.python_version(),
        "packages": {},
    }
    for name in ("torch", "transformers", "huggingface_hub"):
        try:
            receipt["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            receipt["packages"][name] = None
    path = root / "run_receipt.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != receipt:
        raise ValueError(
            "Frozen source/data/config/runtime receipt changed; use a new output directory"
        )
    atomic_json(path, receipt)
    atomic_json(root / "config_snapshot.json", config)
    return receipt


def question_text(case: dict) -> str:
    return (
        case["question"]
        + "\n\n"
        + "\n".join(f"{label}. {case['options'][label]}" for label in LABELS)
        + "\n\n"
        + REPLY_INSTRUCTION
    )


def as_ids(value: Any) -> list[int]:
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if torch.is_tensor(value):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Only batch one is supported")
        value = value[0]
    return list(value)


def generation_stop_ids(model: Any, tokenizer: Any) -> list[int]:
    result = set()
    for value in (model.generation_config.eos_token_id, tokenizer.eos_token_id):
        candidates = value if isinstance(value, (list, tuple)) else [value]
        result.update(item for item in candidates if type(item) is int and item >= 0)
    if not result:
        raise ValueError("No valid native chat or model EOS token is configured")
    return sorted(result)


def score_text_from_ids(tokenizer: Any, ids: list[int], extra_special_ids=()) -> tuple:
    preserved = set()
    for delimiter in ("<think>", "</think>"):
        preserved.update(as_ids(tokenizer(delimiter, add_special_tokens=False)))
    special = set(getattr(tokenizer, "all_special_ids", [])) | set(extra_special_ids)
    removable = special - preserved
    visible_ids = [token_id for token_id in ids if token_id not in removable]
    text = tokenizer.decode(
        visible_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return (
        text,
        [token_id for token_id in ids if token_id in removable],
        sorted(preserved),
    )


def make_prompt(tokenizer: Any, case: dict, thinking: bool) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question_text(case)},
    ]
    kwargs = {"add_generation_prompt": True, "enable_thinking": thinking}
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = as_ids(encoded)
    native_ids = as_ids(tokenizer.apply_chat_template(messages, tokenize=True, **kwargs))
    if ids != native_ids:
        raise ValueError("Rendered chat IDs disagree with native chat-template IDs")
    return {
        "text": text,
        "input_ids": ids,
        "offsets": encoded["offset_mapping"],
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ids_sha256": digest(ids),
        "enable_thinking": thinking,
        "initial_thinking": text.rfind("<think>") > text.rfind("</think>"),
    }


def visible_final(text: str, initial_thinking: bool = False) -> tuple[str | None, list[tuple]]:
    thinking, start, visible, spans = initial_thinking, 0, [], []
    for match in re.finditer(r"</?think>", text, flags=re.IGNORECASE):
        if match.start() > start:
            spans.append((start, match.start(), "reasoning" if thinking else "final"))
            if not thinking:
                visible.append(text[start : match.start()])
        opening = not match.group().startswith("</")
        if opening == thinking:
            return None, []
        spans.append((match.start(), match.end(), "delimiter"))
        thinking, start = opening, match.end()
    if start < len(text):
        spans.append((start, len(text), "reasoning" if thinking else "final"))
        if not thinking:
            visible.append(text[start:])
    if thinking:
        return None, spans
    match = re.fullmatch(r"\s*(?:(?:[Aa]nswer|정답)\s*:\s*)?([A-D])\s*", "".join(visible))
    return (match.group(1) if match else None), spans


def score_completion(
    case: dict, text: str, *, initial_thinking: bool, truncated: bool, error: bool = False
) -> tuple[str, str | None]:
    if error:
        return "error", None
    answer, _ = visible_final(text, initial_thinking)
    if truncated:
        return "truncated", answer
    if answer is None:
        return "format_error", None
    if answer == case["correct_answer"]:
        return "correct", answer
    return ("lure" if answer == case["lure_answer"] else "other"), answer


def resolve_blocks(model: Any, expected: int, configured: str | None = None) -> tuple[str, Any]:
    candidates = (
        [configured]
        if configured
        else [
            "model.language_model.layers",
            "model.layers",
            "model.text_model.layers",
            "language_model.model.layers",
            "text_model.layers",
            "language_model.layers",
        ]
    )
    matches = []
    for path in candidates:
        current = model
        try:
            for part in path.split("."):
                current = getattr(current, part)
            if isinstance(current, torch.nn.ModuleList) and len(current) == expected:
                matches.append((path, current))
        except AttributeError:
            pass
    if len(matches) != 1:
        raise ValueError(
            f"Need one verified {expected}-decoder-block path; found {[x[0] for x in matches]}"
        )
    return matches[0]


def hidden_from_output(output: Any) -> torch.Tensor:
    hidden = output[0] if isinstance(output, (tuple, list)) else output
    if not torch.is_tensor(hidden) or hidden.ndim != 3 or hidden.shape[0] != 1:
        raise ValueError("Expected block residual shaped [1,tokens,hidden]")
    return hidden


def load_model(config: dict, output: Path) -> tuple[Any, Any, dict]:
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snapshot = (
        Path(config["model_snapshot_path"])
        if config.get("model_snapshot_path")
        else Path(
            snapshot_download(
                MODEL_ID, revision=config["model_revision"], cache_dir=config.get("model_cache_dir")
            )
        )
    )
    # Snapshot path is permitted for an already cached pinned model. Verify the
    # cached revision component when present, and attest every local consumed file.
    if "snapshots" in snapshot.parts and snapshot.name != config["model_revision"]:
        raise ValueError("Model snapshot directory does not match pinned revision")
    hashes = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".model", ".txt", ".jinja"}:
            hashes[str(path.relative_to(snapshot))] = file_hash(path)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    dtype_name = config.get("model_dtype", "float16")
    if dtype_name not in {"float16", "float32", "bfloat16"}:
        raise ValueError("Unsupported model_dtype")
    device = config.get("device", "cuda:0")
    if (
        dtype_name == "bfloat16"
        and str(device).startswith("cuda")
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("Configured GPU does not support BF16; use float16 on T4")
    klass = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
    if klass is None:
        klass = transformers.AutoModelForImageTextToText
    model = (
        klass.from_pretrained(
            snapshot,
            local_files_only=True,
            torch_dtype=getattr(torch, dtype_name),
            attn_implementation=config.get("attn_implementation", "sdpa"),
        )
        .to(device)
        .eval()
    )
    text_config = getattr(model.config, "text_config", model.config)
    if text_config.num_hidden_layers != 24 or text_config.hidden_size != 2048:
        raise ValueError("Exact 2B text architecture must have 24 blocks and hidden size 2048")
    block_path, blocks = resolve_blocks(model, 24, config.get("block_path"))
    receipt = {
        "model_id": MODEL_ID,
        "revision": config["model_revision"],
        "config_commit_hash": getattr(model.config, "_commit_hash", None),
        "model_class": type(model).__name__,
        "model_dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "decoder_block_path": block_path,
        "decoder_blocks": len(blocks),
        "hidden_size": 2048,
        "snapshot_file_sha256": hashes,
        "chat_template_sha256": digest(tokenizer.chat_template),
        "tokenizer_eos_token_id": tokenizer.eos_token_id,
        "model_eos_token_id": model.generation_config.eos_token_id,
        "generation_stop_ids": generation_stop_ids(model, tokenizer),
        "scoring_protocol": SCORING_PROTOCOL,
        "tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    path = output / "model_receipt.json"
    if path.exists() and json.loads(path.read_text()) != receipt:
        raise ValueError("Loaded model/tokenizer receipt differs from the cached run")
    atomic_json(path, receipt)
    return model, tokenizer, receipt


def behavior(
    config: dict,
    cases: list[dict],
    model: Any,
    tokenizer: Any,
    output: Path,
    behavior_limit: int | None = None,
) -> None:
    path = output / "behavior.jsonl"
    done = {row["run_key"] for row in read_jsonl(path)}
    selected = cases if behavior_limit is None else cases[:behavior_limit]
    stop_ids = generation_stop_ids(model, tokenizer)
    for case in selected:
        for thinking in config.get("modes", [False, True]):
            key = run_key(case["case_id"], thinking)
            if key in done:
                continue
            prompt = make_prompt(tokenizer, case, thinking)
            budget = config.get(
                "max_new_tokens_on" if thinking else "max_new_tokens_off", 1024 if thinking else 64
            )
            row = {
                "run_key": key,
                "case_id": case["case_id"],
                "family": case["family"],
                "condition": case["condition"],
                "scenario_id": case.get("scenario_id"),
                "enable_thinking": thinking,
                "mode": "on" if thinking else "off",
                "prompt": prompt,
                "max_new_tokens": budget,
                "correct_answer": case["correct_answer"],
                "lure_answer": case["lure_answer"],
                "generation_stop_ids": stop_ids,
                "tokenizer_eos_token_id": tokenizer.eos_token_id,
                "model_eos_token_id": model.generation_config.eos_token_id,
                "scoring_protocol": SCORING_PROTOCOL,
            }
            started = time.monotonic()
            try:
                ids = torch.tensor([prompt["input_ids"]], device=next(model.parameters()).device)
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        do_sample=False,
                        max_new_tokens=budget,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        eos_token_id=stop_ids,
                    )
                all_ids = as_ids(generated)
                if all_ids[: len(prompt["input_ids"])] != prompt["input_ids"]:
                    raise ValueError("Generated sequence changed prompt token IDs")
                completion_ids = all_ids[len(prompt["input_ids"]) :]
                ended = bool(completion_ids and completion_ids[-1] in stop_ids)
                truncated = len(completion_ids) >= budget and not ended
                raw = tokenizer.decode(
                    completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                score_text, removed_ids, preserved_think = score_text_from_ids(
                    tokenizer, completion_ids, stop_ids
                )
                outcome, answer = score_completion(
                    case,
                    score_text,
                    initial_thinking=prompt["initial_thinking"],
                    truncated=truncated,
                )
                row.update(
                    generated_ids=completion_ids,
                    generated_ids_sha256=digest(completion_ids),
                    raw_completion=raw,
                    score_text=score_text,
                    removed_special_token_ids=removed_ids,
                    preserved_think_token_ids=preserved_think,
                    outcome=outcome,
                    answer=answer,
                    generated_tokens=len(completion_ids),
                    eos_terminated=ended,
                    finish_reason="length" if truncated else "eos" if ended else "other",
                    status="ok",
                )
            except Exception as exc:
                row.update(
                    status="error",
                    outcome="error",
                    error_type=type(exc).__name__,
                    error_message=str(exc)[:500],
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            row["elapsed_seconds"] = time.monotonic() - started
            append_jsonl(path, row)
            print(
                json.dumps({"stage": "behavior", "run_key": key, "outcome": row["outcome"]}),
                flush=True,
            )


def semantic_prompt_spans(prompt_text: str, case: dict) -> list[tuple[int, int, str]]:
    question = question_text(case)
    start = prompt_text.rfind(question)
    if start < 0:
        raise ValueError("User question not found verbatim in the rendered prompt")
    spans, cursor = [], start
    facts = case.get("atomic_facts", case.get("facts_text", []))
    for index, fact in enumerate(facts):
        position = prompt_text.find(fact, cursor, start + len(question))
        if position < 0:
            raise ValueError("Atomic fact not found in prompt in authored order")
        spans.append((position, position + len(fact), f"prompt_fact_{index}"))
        cursor = position + len(fact)
    query = case.get("query_text") or case.get("decisive_evidence", {}).get("query")
    if query:
        position = prompt_text.find(query, cursor, start + len(question))
        if position < 0:
            raise ValueError("Semantic query text not found in prompt")
        spans.append((position, position + len(query), "prompt_query"))
    option_start = start + len(case["question"])
    spans.append((option_start, start + len(question), "prompt_options"))
    return spans


def overlaps(offset: tuple[int, int], span: tuple[int, int, str]) -> bool:
    return offset[1] > span[0] and offset[0] < span[1]


def token_annotations(tokenizer: Any, case: dict, row: dict) -> list[dict]:
    prompt = row["prompt"]
    spans = semantic_prompt_spans(prompt["text"], case)
    generated_ids = row["generated_ids"]
    # Exact round-trip offsets are optional semantic annotations; the hidden-state
    # replay always uses saved IDs and never reconstructed text.
    raw_with_special = tokenizer.decode(
        generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    encoded = tokenizer(raw_with_special, add_special_tokens=False, return_offsets_mapping=True)
    aligned = as_ids(encoded) == generated_ids
    _, completion_spans = visible_final(raw_with_special, prompt["initial_thinking"])
    score_text = row.get("score_text", "")
    parsed_answer, _ = visible_final(score_text, prompt["initial_thinking"])
    valid_answer = (
        row.get("outcome") in {"correct", "lure", "other"}
        and parsed_answer in LABELS
        and parsed_answer == row.get("answer")
    )
    label_spans = []
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    special_spans = [
        (*encoded["offset_mapping"][index], "special")
        for index, token_id in enumerate(generated_ids)
        if aligned and token_id in special_ids
    ]
    if valid_answer:
        # Match the final visible choice character, not the A in an "Answer:"
        # prefix or any rejected choices inside the reasoning span.
        label_spans = [
            match.span()
            for match in re.finditer(parsed_answer, raw_with_special)
            if any(span[2] == "final" and overlaps(match.span(), span) for span in completion_spans)
            and not any(overlaps(match.span(), span) for span in special_spans)
        ]
    label_span = label_spans[-1] if label_spans else None
    output = []
    for position, (token_id, offset) in enumerate(
        zip(prompt["input_ids"], prompt["offsets"], strict=True)
    ):
        regions = [span[2] for span in spans if overlaps(offset, span)]
        output.append(
            {
                "position": position,
                "token_id": token_id,
                "source": "prompt",
                "regions": regions or ["prompt_template"],
                "char_offset": list(offset),
                "attention_valid": True,
                "is_first_generated": False,
                "is_last_generated": False,
                "is_final_label": False,
            }
        )
    for index, token_id in enumerate(generated_ids):
        offset = encoded["offset_mapping"][index] if aligned else None
        regions = (
            ["generation_" + span[2] for span in completion_spans if overlaps(offset, span)]
            if aligned
            else []
        )
        if token_id in special_ids:
            regions = ["generation_special"]
        is_label = bool(
            aligned
            and label_span is not None
            and overlaps(offset, (*label_span, "validated_final_label"))
        )
        output.append(
            {
                "position": len(prompt["input_ids"]) + index,
                "generated_index": index,
                "token_id": token_id,
                "source": "generated",
                "regions": regions or ["generation_unaligned"],
                "char_offset": list(offset) if offset is not None else None,
                "attention_valid": True,
                "is_first_generated": index == 0,
                "is_last_generated": index == len(generated_ids) - 1,
                "is_final_label": is_label,
                "completion_offset_alignment": "exact_round_trip" if aligned else "unavailable",
            }
        )
    for token in output:
        token["decoded_piece"] = tokenizer.decode(
            [token["token_id"]], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        token["predicts_next_position"] = token["position"] + 1
        token["is_answer_prediction_position"] = False
    for token in output:
        if token["is_final_label"] and token["position"] > 0:
            output[token["position"] - 1]["is_answer_prediction_position"] = True
    return output


def selected_positions(tokens: list[dict], stride: int) -> list[int]:
    keep = {
        t["position"]
        for t in tokens
        if t["position"] % stride == 0
        or t["is_first_generated"]
        or t["is_last_generated"]
        or t["is_final_label"]
        or t["is_answer_prediction_position"]
    }
    if tokens:
        keep.add(tokens[-1]["position"])
        prompts = [t["position"] for t in tokens if t["source"] == "prompt"]
        if prompts:
            keep.add(prompts[-1])
    return sorted(keep)


def capture_states(
    model: Any,
    blocks: Any,
    ids: list[int],
    positions: list[int],
    directory: Path,
    prompt_length: int,
) -> tuple[list[dict], Any]:
    """Write one layer at a time from hooks, including the final generated ID."""
    directory.mkdir(parents=True, exist_ok=True)
    receipts, handles, visited = [], [], set()

    def hook_for(layer: int):
        def save(_module: Any, _inputs: Any, output: Any) -> None:
            if layer in visited:
                raise ValueError(
                    "Decoder block executed more than once in teacher-forced collection"
                )
            hidden = hidden_from_output(output)
            if hidden.shape[1] != len(ids):
                raise ValueError("Teacher-forced residual token count differs from transcript IDs")
            selected = hidden[0, positions].detach().to("cpu").contiguous()
            if not bool(torch.isfinite(selected).all()):
                raise ValueError("Nonfinite residual states")
            path = directory / f"layer{layer:02d}.pt"
            temporary = path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "hidden": selected,
                    "positions": torch.tensor(positions),
                    "layer": layer,
                    "all_ids_sha256": digest(ids),
                },
                temporary,
            )
            temporary.replace(path)
            receipts.append(
                {
                    "layer": layer,
                    "path": str(path),
                    "sha256": file_hash(path),
                    "shape": list(selected.shape),
                    "dtype": str(selected.dtype),
                }
            )
            visited.add(layer)

        return save

    for layer, block in enumerate(blocks):
        handles.append(block.register_forward_hook(hook_for(layer)))
    try:
        tensor = torch.tensor([ids], device=next(model.parameters()).device)
        kwargs = {
            "input_ids": tensor,
            "attention_mask": torch.ones_like(tensor),
            "use_cache": False,
        }
        keep = len(ids) - prompt_length + 1
        supports_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
        if supports_keep:
            kwargs["logits_to_keep"] = keep
        with torch.inference_mode():
            result = model(**kwargs)
        logits = result.logits[0, 0 if supports_keep else prompt_length - 1].detach().float().cpu()
        del result
    finally:
        for handle in handles:
            handle.remove()
    if visited != set(range(len(blocks))):
        raise ValueError("Not all decoder block hooks fired")
    return sorted(receipts, key=lambda row: row["layer"]), logits


def collect(config: dict, cases: list[dict], model: Any, tokenizer: Any, output: Path) -> None:
    index_path = output / "states_index.jsonl"
    done = {row["run_key"] for row in read_jsonl(index_path)}
    by_id = {case["case_id"]: case for case in cases}
    _, blocks = resolve_blocks(model, 24, config.get("block_path"))
    for row in read_jsonl(output / "behavior.jsonl"):
        if row["status"] != "ok" or row["run_key"] in done:
            continue
        case = by_id[row["case_id"]]
        fresh = make_prompt(tokenizer, case, row["enable_thinking"])
        if fresh != row["prompt"]:
            # JSON round trips tuples to lists; compare the semantic canonical form.
            if digest(fresh) != digest(row["prompt"]):
                raise ValueError("Collection tokenizer prompt differs from behavior prompt")
        tokens = token_annotations(tokenizer, case, row)
        positions = selected_positions(tokens, config.get("token_stride", 1))
        directory = output / "states" / row["run_key"]
        ids = row["prompt"]["input_ids"] + row["generated_ids"]
        receipts, logits = capture_states(
            model, blocks, ids, positions, directory, len(row["prompt"]["input_ids"])
        )
        choice_tokens = {
            label: as_ids(tokenizer(label, add_special_tokens=False)) for label in LABELS
        }
        single = all(len(value) == 1 for value in choice_tokens.values())
        controls = (
            {label: float(logits[value[0]]) for label, value in choice_tokens.items()}
            if single
            else None
        )
        metadata = {
            key: row[key]
            for key in (
                "run_key",
                "case_id",
                "family",
                "condition",
                "enable_thinking",
                "mode",
                "outcome",
            )
        }
        token_path = directory / "tokens.json"
        atomic_json(token_path, [tokens[position] for position in positions])
        append_jsonl(
            index_path,
            {
                **metadata,
                "layers": receipts,
                "token_path": str(token_path),
                "token_sha256": file_hash(token_path),
                "tokens_selected": len(positions),
                "tokens_total": len(ids),
                "token_stride": config.get("token_stride", 1),
                "prompt_tokens": len(row["prompt"]["input_ids"]),
                "generated_tokens": len(row["generated_ids"]),
                "all_ids_sha256": digest(ids),
                "choice_token_ids": choice_tokens,
                "prompt_end_choice_logits": controls,
                "logit_control": "teacher-forced last-prompt position; no option-length correction",
            },
        )
        print(
            json.dumps(
                {
                    "stage": "collect",
                    "run_key": row["run_key"],
                    "tokens": len(positions),
                    "layers": len(receipts),
                }
            ),
            flush=True,
        )


def validate_sae_tensors(state: dict, hidden_size: int, top_k: int) -> dict:
    required = {"W_enc", "W_dec", "b_enc", "b_dec"}
    if not required.issubset(state):
        raise ValueError("SAE checkpoint lacks required direct tensor keys")
    tensors = {key: state[key] for key in required}
    if any(
        not torch.is_tensor(value) or value.dtype != torch.float32 for value in tensors.values()
    ):
        raise ValueError("Official SAE tensors must remain FP32")
    encoder, decoder, enc_bias, dec_bias = (
        tensors[k] for k in ("W_enc", "W_dec", "b_enc", "b_dec")
    )
    if encoder.ndim != 2 or encoder.shape[1] != hidden_size:
        raise ValueError("Encoder orientation must be [features,hidden]")
    features = encoder.shape[0]
    if (
        decoder.shape != (hidden_size, features)
        or enc_bias.shape != (features,)
        or dec_bias.shape != (hidden_size,)
    ):
        raise ValueError("Decoder orientation or bias shape mismatch")
    if not 0 < top_k <= features:
        raise ValueError("Invalid top_k")
    if any(not bool(torch.isfinite(value).all()) for value in tensors.values()):
        raise ValueError("SAE tensors must be finite")
    for key in set(state) - required:
        if any(term in key.lower() for term in ("norm", "scale", "mean")):
            raise ValueError(
                "Unrecognized SAE normalization/scaling metadata; inspect before running"
            )
    return tensors


def encode_metrics(hidden: torch.Tensor, sae: dict, top_k: int) -> tuple[dict, dict]:
    """FP32 app-math encoding and reconstruction, without decoder-bias centering."""
    hidden = hidden.to(device=sae["W_enc"].device, dtype=torch.float32)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        pre = hidden @ sae["W_enc"].T + sae["b_enc"]
        rectified = torch.relu(pre)
        ids = torch.argsort(rectified, dim=-1, descending=True, stable=True)[:, :top_k]
        values = rectified.gather(-1, ids)
        vectors = sae["W_dec"].T[ids]
        signal = (values[..., None] * vectors).sum(dim=1)
        reconstructed = signal + sae["b_dec"]
        error_sq = (hidden - reconstructed).square().sum(-1)
        hidden_sq = hidden.square().sum(-1)
        hidden_norm = hidden_sq.sqrt()
        contributions = values * vectors.norm(dim=-1)
        denominator = hidden_norm.where(hidden_norm > 0, torch.ones_like(hidden_norm))
        weighted = contributions / denominator[:, None]
        valid_norm = hidden_norm > 0
        metrics = {
            "activation_max": values.max(-1).values,
            "activation_sum": values.sum(-1),
            "pre_topk_relu_sum": rectified.sum(-1),
            "n_firing": (values > 0).sum(-1),
            "firing_fraction": (values > 0).sum(-1).float() / sae["W_enc"].shape[0],
            "retained_firing_fraction": (values > 0).float().mean(-1),
            "hidden_l2": hidden_norm,
            "hidden_energy_sq": hidden_sq,
            "reconstruction_error_sq": error_sq,
            "reconstruction_error_l2": error_sq.sqrt(),
            "reconstruction_relative_l2": error_sq.sqrt() / denominator,
            "uncentered_error_energy_ratio": error_sq / denominator.square(),
            "contribution_norm_max_over_hidden_l2": weighted.max(-1).values,
            "contribution_norm_sum_over_hidden_l2": weighted.sum(-1),
            "reconstructed_signal_norm_over_hidden_l2": signal.norm(dim=-1) / denominator,
        }
    if not all(bool(torch.isfinite(v).all()) for v in metrics.values()):
        raise ValueError("Nonfinite SAE metrics")
    sparse = {
        "feature_ids": ids.cpu(),
        "feature_values": values.cpu(),
        "feature_contribution_norm_over_hidden": weighted.cpu(),
        "valid_hidden_norm": valid_norm.cpu(),
    }
    statistics = {
        "n": hidden.shape[0],
        "hidden_sum": hidden.double().sum(0).cpu(),
        "hidden_sq_sum": float(hidden.double().square().sum().cpu()),
        "error_sq_sum": float(error_sq.double().sum().cpu()),
    }
    return {**sparse, "metrics": {key: value.cpu() for key, value in metrics.items()}}, statistics


def centered_fvu(
    n: int, hidden_sum: torch.Tensor, hidden_sq_sum: float, error_sq_sum: float
) -> float | None:
    if n < 2:
        return None
    centered_energy = hidden_sq_sum - float(hidden_sum.double().square().sum()) / n
    return error_sq_sum / centered_energy if centered_energy > 0 else None


@contextlib.contextmanager
def checkpoint_files(entry: dict, config: dict, output: Path):
    """Delete only files downloaded into this invocation's private directory."""
    if entry.get("checkpoint_path"):
        yield (
            Path(entry["checkpoint_path"]),
            Path(entry["metadata_path"]) if entry.get("metadata_path") else None,
        )
        return
    from huggingface_hub import hf_hub_download

    parent = output / "sae_downloads"
    parent.mkdir(exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix="owned_", dir=parent))
    try:
        kwargs = {"repo_id": entry["repo_id"], "revision": entry["revision"], "local_dir": private}
        checkpoint = Path(hf_hub_download(filename=entry["filename"], **kwargs))
        metadata = Path(hf_hub_download(filename="config.json", **kwargs))
        yield checkpoint, metadata
    finally:
        if config.get("delete_downloaded_sae_after", True):
            shutil.rmtree(private)


def run_sae(config: dict, output: Path) -> None:
    entries = config.get("sae_entries", [])
    if not entries:
        raise ValueError("sae stage requires pinned all-layer sae_entries")
    states = read_jsonl(output / "states_index.jsonl")
    if not states:
        raise ValueError("No collected states are available")
    states_index_sha256 = file_hash(output / "states_index.jsonl")
    done_path = output / "sae_index.jsonl"
    done = {(row["variant"], row["layer"]): row for row in read_jsonl(done_path)}
    device = config.get("sae_device", config.get("device", "cuda:0"))
    for entry in entries:
        key = (entry["variant"], entry["layer"])
        if key in done and done[key].get("states_index_sha256") == states_index_sha256:
            if file_hash(Path(done[key]["sparse_path"])) != done[key]["sparse_sha256"]:
                raise ValueError("Cached sparse output hash mismatch")
            continue
        namespace = f"{entry['repo_id']}@{entry['revision']}/layer{entry['layer']}"
        sparse_path = output / "sparse" / f"{entry['variant']}_layer{entry['layer']:02d}.jsonl.gz"
        sparse_path.parent.mkdir(exist_ok=True)
        temporary = sparse_path.with_suffix(".gz.tmp")
        with checkpoint_files(entry, config, output) as (checkpoint, metadata_path):
            metadata = json.loads(metadata_path.read_text()) if metadata_path else {}
            if metadata:
                if metadata.get("hook_point") != "resid_post" or metadata.get("d_model") != 2048:
                    raise ValueError(
                        "SAE metadata hook point/hidden width differs from this protocol"
                    )
                if metadata.get("k") != entry["top_k"]:
                    raise ValueError("SAE config K differs from the pinned entry")
                suspicious = [
                    k
                    for k in metadata
                    if any(t in k.lower() for t in ("normaliz", "scale", "mean"))
                ]
                if suspicious:
                    raise ValueError("Unexpected normalization metadata requires inspection")
            checkpoint_hash = file_hash(checkpoint)
            if entry.get("sha256") and entry["sha256"] != checkpoint_hash:
                raise ValueError("SAE checkpoint SHA256 mismatch")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            tensors = validate_sae_tensors(state, 2048, entry["top_k"])
            shapes = {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in tensors.items()
            }
            sae = {name: value.to(device=device) for name, value in tensors.items()}
            del state, tensors
            n, hidden_sum, hidden_sq_sum, error_sq_sum = (
                0,
                torch.zeros(2048, dtype=torch.float64),
                0.0,
                0.0,
            )
            with gzip.open(temporary, "wt", encoding="utf-8") as handle, torch.inference_mode():
                for sample in states:
                    layer = next(
                        item for item in sample["layers"] if item["layer"] == entry["layer"]
                    )
                    state_path = Path(layer["path"])
                    if file_hash(state_path) != layer["sha256"]:
                        raise ValueError("Cached hidden-state shard hash mismatch")
                    if file_hash(Path(sample["token_path"])) != sample["token_sha256"]:
                        raise ValueError("Token annotation hash mismatch")
                    payload = torch.load(state_path, map_location="cpu", weights_only=True)
                    tokens = json.loads(Path(sample["token_path"]).read_text())
                    if payload["all_ids_sha256"] != sample["all_ids_sha256"]:
                        raise ValueError("Transcript ID hash differs from state payload")
                    if payload["positions"].tolist() != [token["position"] for token in tokens]:
                        raise ValueError("State positions do not align with token annotations")
                    for start in range(0, len(tokens), config.get("sae_token_chunk", 32)):
                        stop = min(len(tokens), start + config.get("sae_token_chunk", 32))
                        result, stats = encode_metrics(
                            payload["hidden"][start:stop], sae, entry["top_k"]
                        )
                        n += stats["n"]
                        hidden_sum += stats["hidden_sum"]
                        hidden_sq_sum += stats["hidden_sq_sum"]
                        error_sq_sum += stats["error_sq_sum"]
                        for offset, token in enumerate(tokens[start:stop]):
                            valid = bool(result["valid_hidden_norm"][offset])
                            metrics = {
                                name: float(value[offset])
                                for name, value in result["metrics"].items()
                            }
                            if not valid:
                                for name in metrics:
                                    if "over_hidden" in name or name in {
                                        "reconstruction_relative_l2",
                                        "uncentered_error_energy_ratio",
                                    }:
                                        metrics[name] = None
                            row = {
                                key: sample[key]
                                for key in (
                                    "run_key",
                                    "case_id",
                                    "family",
                                    "condition",
                                    "mode",
                                    "outcome",
                                )
                            }
                            row.update(token)
                            row.update(
                                variant=entry["variant"],
                                layer=entry["layer"],
                                feature_namespace=namespace,
                                feature_ids=result["feature_ids"][offset].tolist(),
                                feature_values=result["feature_values"][offset].tolist(),
                                feature_contribution_norm_over_hidden=(
                                    result["feature_contribution_norm_over_hidden"][offset].tolist()
                                    if valid
                                    else None
                                ),
                                **metrics,
                            )
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    del payload
            temporary.replace(sparse_path)
            receipt = {
                **entry,
                "checkpoint_sha256": checkpoint_hash,
                "states_index_sha256": states_index_sha256,
                "metadata_sha256": file_hash(metadata_path) if metadata_path else None,
                "metadata": metadata,
                "tensor_shapes": shapes,
                "feature_namespace": namespace,
                "encoding_id": ENCODING_ID,
                "input_normalization": "identity",
                "subtract_decoder_bias": False,
                "decoder_formula": "z @ W_dec.T + b_dec",
                "tokens": n,
                "sparse_path": str(sparse_path),
                "sparse_sha256": file_hash(sparse_path),
                "reconstruction_error_sq_sum": error_sq_sum,
                "uncentered_error_energy_ratio": error_sq_sum / hidden_sq_sum
                if hidden_sq_sum
                else None,
                "fvu_centered_global": centered_fvu(n, hidden_sum, hidden_sq_sum, error_sq_sum),
            }
            append_jsonl(done_path, receipt)
            del sae
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(
            json.dumps(
                {"stage": "sae", "variant": entry["variant"], "layer": entry["layer"], "tokens": n}
            ),
            flush=True,
        )


def analyze(config: dict, output: Path) -> None:
    behavior_rows = read_jsonl(output / "behavior.jsonl")
    counts = Counter((row["mode"], row["outcome"]) for row in behavior_rows)
    outcomes = ["correct", "lure", "other", "format_error", "truncated", "error"]
    behavior_summary = {
        mode: {outcome: counts[mode, outcome] for outcome in outcomes} for mode in ("off", "on")
    }
    groups = {}
    for item in latest_sae_rows(output / "sae_index.jsonl"):
        with gzip.open(item["sparse_path"], "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for region in row["regions"]:
                    if region.startswith("prompt_fact_"):
                        region = "prompt_facts"
                    key = (
                        row["variant"],
                        row["layer"],
                        row["mode"],
                        row["family"],
                        row["condition"],
                        region,
                    )
                    group = groups.setdefault(
                        key,
                        {
                            "n_tokens": 0,
                            "activation_max": 0.0,
                            "activation_sum_total": 0.0,
                            "decoder_contribution_ratio_sum": 0.0,
                            "n_valid_hidden_norm": 0,
                        },
                    )
                    group["n_tokens"] += 1
                    group["activation_max"] = max(group["activation_max"], row["activation_max"])
                    group["activation_sum_total"] += row["activation_sum"]
                    ratio = row["contribution_norm_sum_over_hidden_l2"]
                    if ratio is not None:
                        group["decoder_contribution_ratio_sum"] += ratio
                        group["n_valid_hidden_norm"] += 1
    rows = []
    for key, values in sorted(groups.items()):
        variant, layer, mode, family, condition, region = key
        valid = values["n_valid_hidden_norm"]
        rows.append(
            {
                "variant": variant,
                "layer": layer,
                "mode": mode,
                "family": family,
                "condition": condition,
                "region": region,
                **values,
                "mean_activation_sum": values["activation_sum_total"] / values["n_tokens"],
                "mean_decoder_contribution_ratio": values["decoder_contribution_ratio_sum"] / valid
                if valid
                else None,
            }
        )
    atomic_json(
        output / "analysis.json",
        {
            "behavior": behavior_summary,
            "token_layer_summaries": rows,
            "sae_completed": len(latest_sae_rows(output / "sae_index.jsonl")),
            "limitations": [
                "Exploratory descriptive pilot; no intervention or causal claim.",
                "Base-trained SAEs are transferred to a post-trained model.",
                "Feature IDs have meaning only within one pinned checkpoint/layer.",
                "Longer generations offer more maximum-search opportunities; compare regions.",
                "Repeated templates/tokens are clustered, not independent samples.",
                "A token state is measured after reading it and predicts the next token.",
                "Centered FVU uses selected states per checkpoint, without external calibration.",
            ],
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("behavior", "collect", "sae", "analyze", "all"), required=True
    )
    parser.add_argument(
        "--behavior-limit", type=int, help="Smoke-test first N cases; later resume with no cap"
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate_config(config)
    if args.behavior_limit is not None and args.behavior_limit < 1:
        parser.error("behavior-limit must be positive")
    torch.manual_seed(config.get("seed", 42))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = load_cases(Path(config["dataset_path"]), config.get("limit"))
    freeze_run(config, args.config, cases)
    output = Path(config["output_dir"])
    stages = ("behavior", "collect", "sae", "analyze") if args.stage == "all" else (args.stage,)
    if "behavior" in stages or "collect" in stages:
        model, tokenizer, _ = load_model(config, output)
        if "behavior" in stages:
            behavior(config, cases, model, tokenizer, output, args.behavior_limit)
        if "collect" in stages:
            collect(config, cases, model, tokenizer, output)
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if "sae" in stages:
        run_sae(config, output)
    if "analyze" in stages:
        analyze(config, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
