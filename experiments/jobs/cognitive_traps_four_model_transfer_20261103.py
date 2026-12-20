"""Fixed CT-OR rewrite transfer, independent native-OFF BF16 generations."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

POLICY = "ct_or_fixed_four_model_transfer_off_v1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(plan, data_path, public_path):
    if sha(data_path) != plan["dataset_sha256"] or sha(public_path) != plan["inputs_sha256"]:
        raise ValueError("Frozen transfer inputs changed")
    cases = json.loads(data_path.read_text())["cases"]
    public = {
        r["case_id"]: r["messages"] for r in map(json.loads, public_path.read_text().splitlines())
    }
    if len(cases) != plan["n_cases_per_model"] or len(public) != len(cases):
        raise ValueError("Fixed complete input coverage required")
    for case in cases:
        if case["language"] != "en" or "options" in case:
            raise ValueError("Only fixed English open response is allowed")
        if case["analysis_design"]["analysis_split"] != "feature_discovery":
            raise ValueError("Held-out data is not authorized in this transfer study")
        if public[case["case_id"]] != [
            {"role": "system", "content": plan["system"]},
            {"role": "user", "content": case["question"]},
        ]:
            raise ValueError("One unchanged independent public question required")
    return cases, public


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("2b", "9b", "27b", "35ba3b"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    root = source.parent
    sys.path.insert(0, str(source))
    import torch
    import transformers

    from scripts import cognitive_traps_9b_rewrite_score_20261103 as grader

    plan = json.loads((source / "plan.json").read_text())
    if sha(__file__) != plan["worker_sha256"]:
        raise ValueError("Frozen worker changed")
    for name, expected in plan["source_sha256"].items():
        if sha(source / name) != expected:
            raise ValueError("Frozen prompt/scoring source changed")
    spec = importlib.util.spec_from_file_location("ct_or_native", source / "native_parent.py")
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    cases, public = validate_inputs(plan, root / "data/all.json", root / "data/inputs.jsonl")
    output = root / "runs" / args.model
    output.mkdir(parents=True)
    config = plan["models"][args.model]
    proof = json.loads((root / ("snapshot_" + args.model + ".json")).read_text())
    if (proof["model_id"], proof["revision"]) != (config["id"], config["revision"]):
        raise ValueError("Pinned snapshot identity differs")
    snapshot = Path(proof["snapshot_path"])
    if snapshot.name != config["revision"]:
        raise ValueError("Pinned snapshot path differs")
    for name, expected in proof["files_sha256"].items():
        if sha(snapshot / name) != expected:
            raise ValueError("Consumed snapshot bytes differ")
    if sha(snapshot / "config.json") != config["config_sha256"]:
        raise ValueError("Official frozen architecture configuration differs")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, use_fast=True
    )
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    ).eval()
    if {str(p.dtype) for p in model.parameters()} != {"torch.bfloat16"}:
        raise ValueError("Unquantized full BF16 parameters required")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("CPU offload is outside this comparison")
    text_config = model.config.text_config
    if (text_config.num_hidden_layers, text_config.hidden_size) != (
        config["num_hidden_layers"],
        config["hidden_size"],
    ):
        raise ValueError("Model dimensions differ")
    stop_ids = set()
    for item in (tokenizer.eos_token_id, model.generation_config.eos_token_id):
        stop_ids.update(item if isinstance(item, (list, tuple)) else [item])
    stop_ids = sorted(x for x in stop_ids if type(x) is int)
    if not stop_ids:
        raise ValueError("Native EOS required")
    receipt = {
        "model_id": config["id"],
        "revision": config["revision"],
        "model_class": type(model).__name__,
        "model_dtype": "torch.bfloat16",
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "parameter_devices": sorted({str(p.device) for p in model.parameters()}),
        "decoder_blocks": text_config.num_hidden_layers,
        "hidden_size": text_config.hidden_size,
        "is_moe": args.model == "35ba3b",
        "quantized": False,
        "cpu_offload": False,
        "snapshot_files_sha256": proof["files_sha256"],
        "generation_stop_ids": stop_ids,
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "generation_config": model.generation_config.to_dict(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "accelerate", "huggingface-hub", "safetensors")
        },
        "attn_implementation": "sdpa",
        "tf32_allowed": False,
    }
    parent.atomic_json(output / "model_receipt.json", receipt)
    parent.atomic_json(
        output / "run_receipt.json",
        {
            "model_key": args.model,
            "policy": POLICY,
            "worker_sha256": sha(__file__),
            "dataset_sha256": sha(root / "data/all.json"),
            "public_inputs_sha256": sha(root / "data/inputs.jsonl"),
            "model_receipt_sha256": sha(output / "model_receipt.json"),
            "expected_rows": len(cases),
            "enable_thinking": False,
            "max_new_tokens": 64,
            "batch_size": 1,
            "scoring_protocol": grader.PROTOCOL,
            "no_prior_history": True,
        },
    )
    counts = Counter()
    for case in cases:
        prompt = parent.make_prompt(tokenizer, public[case["case_id"]])
        row = {
            "case_id": case["case_id"],
            "scenario_id": case["source_scenario_id"],
            "model_key": args.model,
            "family": case["family"],
            "rewrite_role": case["rewrite_role"],
            "prompt": prompt,
            "mode": "off",
            "max_new_tokens": 64,
            "policy": POLICY,
            "generation_stop_ids": stop_ids,
        }
        started = time.monotonic()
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
                    pad_token_id=tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            sequence = generated.sequences[0].tolist()
            if sequence[: len(prompt["input_ids"])] != prompt["input_ids"]:
                raise ValueError("Generation changed the prompt prefix")
            ids = sequence[len(prompt["input_ids"]) :]
            if len(generated.scores) != len(ids):
                raise ValueError("Score/token coverage differs")
            logprobs = []
            for token, score in zip(ids, generated.scores, strict=True):
                logits = score[0].float()
                if int(logits.argmax()) != token:
                    raise ValueError("Greedy score/token mismatch")
                if token not in stop_ids:
                    logprobs.append(float(logits[token] - torch.logsumexp(logits, 0)))
            preserve = {tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>")}
            removable = (set(tokenizer.all_special_ids) | set(stop_ids)) - preserve
            visible = [t for t in ids if t not in removable]
            text = tokenizer.decode(
                visible, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            row.update(
                status="ok",
                generated_ids=ids,
                generated_ids_sha256=parent.value_sha(ids),
                generated_tokens=len(ids),
                raw_completion=tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
                score_text=text,
                mean_generated_logprob=sum(logprobs) / len(logprobs) if logprobs else None,
                **grader.grade(case, text, ids, stop_ids),
            )
            del generated, tensor
        except Exception as exc:
            row.update(
                status="error",
                outcome="error",
                error_type=type(exc).__name__,
                error_message=str(exc)[:400],
            )
        row["elapsed_seconds"] = time.monotonic() - started
        parent.append_row(output / "behavior.jsonl", row)
        counts[row["outcome"]] += 1
        parent.atomic_json(
            root / "driver_status.json",
            {
                "status": "running",
                "model_key": args.model,
                "n_rows": sum(counts.values()),
                "expected_rows": len(cases),
                "outcomes": dict(counts),
                "updated_unix": time.time(),
            },
        )
        if row["status"] != "ok":
            raise RuntimeError("Failure preserved; no automatic generation retry")
    parent.atomic_json(
        output / "completion.json",
        {
            "status": "complete",
            "model_key": args.model,
            "n_rows": len(cases),
            "behavior_sha256": sha(output / "behavior.jsonl"),
            "outcomes": dict(counts),
        },
    )


if __name__ == "__main__":
    main()
