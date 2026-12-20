"""One loaded pinned9B, independent OFF generations for frozen adaptive stages."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

PARENT_SHA = "21a1f6d17b95440e5f868e7d828f08a2de021c9c44ab272d3ad9e2d98604121c"
POLICY = "ct_or_reference_guided_9b_off_scorelog_v1"
STAGES = ("round0", "round1", "round2", "round3", "verification")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_parent():
    path = Path(__file__).with_name("native_parent.py")
    if sha(path) != PARENT_SHA:
        raise ValueError("Frozen prior native worker changed")
    spec = importlib.util.spec_from_file_location("ct_or_native_parent", path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    return parent


def main():
    source = Path(__file__).resolve().parent
    sys.path.insert(0, str(source))
    import torch

    from scripts import cognitive_traps_9b_rewrite_score_20261103 as grader

    parent = load_parent()
    root = source.parent
    plan = json.loads((source / "plan.json").read_text())
    if plan["worker_sha256"] != sha(__file__) or plan["parent_sha256"] != PARENT_SHA:
        raise ValueError("Frozen rewrite sources differ")
    for name, expected in plan["scoring_sources_sha256"].items():
        if sha(source / name) != expected:
            raise ValueError("Frozen grading source changed")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    config = json.loads((source / "model_config.json").read_text())
    model, tokenizer, stop_ids = parent.load_model(config, root)
    if sha(root / "model_receipt.json") != plan["prior_model_receipt_sha256"]:
        raise ValueError("Loaded9B differs from prior clean-correct experiment receipt")
    parent.atomic_json(
        root / "server_status.json",
        {
            "status": "ready",
            "policy": POLICY,
            "model_receipt_sha256": sha(root / "model_receipt.json"),
        },
    )
    total = 0
    last_heartbeat = 0
    for stage in STAGES:
        directory = root / "stages" / stage
        while not (directory / "ready.json").exists():
            if time.monotonic() - last_heartbeat > 10:
                parent.atomic_json(
                    root / "server_status.json",
                    {
                        "status": "waiting",
                        "next_stage": stage,
                        "total_responses": total,
                        "updated_unix": time.time(),
                    },
                )
                last_heartbeat = time.monotonic()
            time.sleep(2)
        ready = json.loads((directory / "ready.json").read_text())
        data = directory / "all.json"
        public_path = directory / "inputs.jsonl"
        if (
            sha(data) != ready["dataset_sha256"]
            or sha(public_path) != ready["public_inputs_sha256"]
        ):
            raise ValueError("Stage payload hash differs")
        cases = json.loads(data.read_text())["cases"]
        public = {
            r["case_id"]: r["messages"]
            for r in map(json.loads, public_path.read_text().splitlines())
        }
        if len(cases) != len(public) or set(public) != {c["case_id"] for c in cases}:
            raise ValueError("Stage input coverage differs")
        for c in cases:
            if c["analysis_design"]["analysis_split"] != "feature_discovery" or "options" in c:
                raise ValueError("Only discovery open response is allowed")
            if public[c["case_id"]] != [
                {"role": "system", "content": parent.SYSTEM},
                {"role": "user", "content": c["question"]},
            ]:
                raise ValueError("Changed public independent messages")
        if total + len(cases) > plan["max_total_responses"]:
            raise ValueError("Registered budget exceeded")
        receipt = {
            "stage": stage,
            "worker_sha256": sha(__file__),
            "parent_sha256": PARENT_SHA,
            "policy": POLICY,
            "dataset_sha256": sha(data),
            "public_inputs_sha256": sha(public_path),
            "model_receipt_sha256": sha(root / "model_receipt.json"),
            "expected_rows": len(cases),
            "enable_thinking": False,
            "max_new_tokens": 64,
            "batch_size": 1,
            "model_dtype": "bfloat16",
            "scoring_protocol": grader.PROTOCOL,
            "no_prior_history": True,
        }
        parent.atomic_json(directory / "run_receipt.json", receipt)
        behavior = directory / "behavior.jsonl"
        if behavior.exists():
            raise ValueError("No implicit stage retry or response replacement")
        counts = Counter()
        for case in cases:
            prompt = parent.make_prompt(tokenizer, public[case["case_id"]])
            row = {
                "case_id": case["case_id"],
                "scenario_id": case["source_scenario_id"],
                "family": case["family"],
                "stage": stage,
                "rewrite_role": case["rewrite_role"],
                "rewrite_node_id": case["rewrite_node_id"],
                "prompt": prompt,
                "policy": POLICY,
                "generation_stop_ids": stop_ids,
                "max_new_tokens": 64,
                "mode": "off",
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
                    raise ValueError("Prefix changed")
                ids = sequence[len(prompt["input_ids"]) :]
                if len(generated.scores) != len(ids):
                    raise ValueError("Generated score coverage differs")
                token_logprobs = []
                for token, score in zip(ids, generated.scores, strict=True):
                    logits = score[0].float()
                    if int(logits.argmax()) != token:
                        raise ValueError("Greedy score/id connection differs")
                    if token not in stop_ids:
                        token_logprobs.append(float(logits[token] - torch.logsumexp(logits, 0)))
                raw = tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                preserve = {tokenizer.convert_tokens_to_ids(x) for x in ("<think>", "</think>")}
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
                    raw_completion=raw,
                    score_text=text,
                    mean_generated_logprob=sum(token_logprobs) / len(token_logprobs)
                    if token_logprobs
                    else None,
                    confidence_note=(
                        "Mean log probability of generated non-EOS surface tokens, "
                        "not semantic probability."
                    ),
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
            parent.append_row(behavior, row)
            counts[row["outcome"]] += 1
            total += 1
            parent.atomic_json(
                root / "server_status.json",
                {
                    "status": "running",
                    "stage": stage,
                    "stage_rows": sum(counts.values()),
                    "expected_rows": len(cases),
                    "outcomes": dict(counts),
                    "total_responses": total,
                    "updated_unix": time.time(),
                },
            )
            if row["status"] != "ok":
                raise RuntimeError("Failed response preserved; no automatic retry")
        parent.atomic_json(
            directory / "completion.json",
            {
                "status": "complete",
                "stage": stage,
                "n_rows": len(cases),
                "behavior_sha256": sha(behavior),
                "outcomes": dict(counts),
            },
        )
    parent.atomic_json(
        root / "server_status.json",
        {"status": "complete", "total_responses": total, "updated_unix": time.time()},
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        root = Path(__file__).resolve().parent.parent
        path = root / "server_failure.json"
        path.write_text(json.dumps({"type": type(exc).__name__, "message": str(exc)[:400]}) + "\n")
        raise
