"""Independent native-OFF questions with auditable first-step choice scores.

The new score logging does not feed a prior answer, a control answer, or another
question to the model. Each generate call receives exactly one fresh native chat.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

POLICY_ID = "native_off_greedy_with_first_step_choice_scores_v1"
PARENT_SHA256 = "7bba9dc3fc5686fdfb693b411908213b859679e576a46a78cdee8e8708a5188e"
MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
LABEL_IDS = {"A": 32, "B": 33, "C": 34, "D": 35}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_parent():
    path = Path(__file__).with_name("cognitive_traps_sae_pilot_20261102.py")
    if sha(path) != PARENT_SHA256:
        raise ValueError("Frozen native worker changed")
    spec = importlib.util.spec_from_file_location("ct_iter_parent", path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    return parent


def validate_config(config: dict) -> None:
    if config.get("generation_policy") != POLICY_ID:
        raise ValueError("Explicit new score-logging policy required")
    if config.get("model_id") != MODEL_ID or config.get("model_revision") != MODEL_REVISION:
        raise ValueError("Exact pinned2B required")
    modes = config.get("modes")
    if (not isinstance(modes, list) or len(modes) != 1 or modes[0] is not False
            or type(config.get("max_new_tokens_off")) is not int
            or config["max_new_tokens_off"] != 64):
        raise ValueError("Only independent native OFF64 is supported")
    if config.get("seed", 42) != 42 or config.get("model_dtype") != "float16":
        raise ValueError("Preserve the original greedy FP16 seed42 policy")
    if config.get("attn_implementation") != "sdpa":
        raise ValueError("Preserve SDPA")


def first_step_scores(scores, generated_ids: list[int], label_ids: dict) -> dict:
    import torch

    if not generated_ids or not scores or scores[0].ndim != 2 or scores[0].shape[0] != 1:
        raise ValueError("Batch-one first generation scores required")
    first = scores[0][0].detach().float()
    if not torch.isfinite(first[list(label_ids.values())]).all():
        raise ValueError("Non-finite A-D score")
    argmax_id = int(first.argmax())
    if argmax_id != generated_ids[0]:
        raise ValueError("Greedy generated first token disagrees with recorded scores")
    normalizer = float(torch.logsumexp(first, dim=0))
    if not torch.isfinite(torch.tensor(normalizer)):
        raise ValueError("Non-finite full-vocabulary score normalizer")
    return {
        "source": "HF generate.scores[0], after native generation logits processors",
        "label_token_ids": label_ids,
        "choice_scores": {label: float(first[token]) for label, token in label_ids.items()},
        "choice_logprobs": {label: float(first[token]) - normalizer
                            for label, token in label_ids.items()},
        "full_vocab_logsumexp": normalizer,
        "full_vocab_argmax_id": argmax_id,
        "first_generated_token_id": generated_ids[0],
        "full_vocabulary_vector_saved": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate_config(config)
    parent = load_parent()
    import torch

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    cases = parent.load_cases(Path(config["dataset_path"]))
    receipt = {
        "generation_policy": POLICY_ID, "source_sha256": sha(Path(__file__)),
        "parent_source_sha256": PARENT_SHA256, "config_sha256": sha(args.config),
        "dataset_sha256": sha(Path(config["dataset_path"])),
        "selected_cases_sha256": parent.digest(cases), "n_cases": len(cases),
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "question_independence": "One system message + one item per generate; no prior history",
        "mode": "off", "max_new_tokens": 64, "seed": 42,
        "scoring_protocol": parent.SCORING_PROTOCOL,
        "score_logging": "return_dict_in_generate=True, output_scores=True; native greedy",
    }
    path = output / "search_run_receipt.json"
    if path.exists() and json.loads(path.read_bytes()) != receipt:
        raise ValueError("Changed source/config/data requires a new output directory")
    parent.atomic_json(path, receipt)
    parent.atomic_json(output / "config_snapshot.json", config)
    model, tokenizer, _ = parent.load_model(config, output)
    stop_ids = parent.generation_stop_ids(model, tokenizer)
    label_ids = {label: parent.as_ids(tokenizer(label, add_special_tokens=False))
                 for label in "ABCD"}
    if label_ids != {label: [token] for label, token in LABEL_IDS.items()}:
        raise ValueError("A-D must each be the original single native token")
    behavior_path = output / "behavior.jsonl"
    previous = parent.read_jsonl(behavior_path)
    done = {row["case_id"] for row in previous}
    if (len(done) != len(previous) or not done <= {c["case_id"] for c in cases}
            or any(r.get("generation_policy") != POLICY_ID for r in previous)):
        raise ValueError("Duplicate, foreign or different-policy saved rows")
    for case in cases:
        if case["case_id"] in done:
            continue
        prompt = parent.make_prompt(tokenizer, case, False)
        if prompt["initial_thinking"]:
            raise ValueError("Native OFF prompt unexpectedly opens thinking")
        for label, token in LABEL_IDS.items():
            appended = parent.as_ids(tokenizer(prompt["text"] + label, add_special_tokens=False))
            if appended != prompt["input_ids"] + [token]:
                raise ValueError("A-D appended tokenization does not preserve prompt boundary")
        row = {
            "run_key": parent.run_key(case["case_id"], False), "case_id": case["case_id"],
            "family": case["family"], "condition": case["condition"],
            "scenario_id": case.get("scenario_id"), "mode": "off", "enable_thinking": False,
            "generation_policy": POLICY_ID, "prompt": prompt, "max_new_tokens": 64,
            "correct_answer": case["correct_answer"], "lure_answer": case["lure_answer"],
            "generation_stop_ids": stop_ids, "scoring_protocol": parent.SCORING_PROTOCOL,
            "metadata": {key: case[key] for key in (
                "search_world_id", "iteration", "parent_case_id", "applied_operators",
                "variant_name", "screen_rotation", "mutation_state", "edit_name",
            ) if key in case},
        }
        start = time.monotonic()
        try:
            tensor = torch.tensor([prompt["input_ids"]], device=next(model.parameters()).device)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=tensor, attention_mask=torch.ones_like(tensor), do_sample=False,
                    max_new_tokens=64, use_cache=True, eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    return_dict_in_generate=True, output_scores=True,
                )
            ids = parent.as_ids(generated.sequences)
            if ids[:len(prompt["input_ids"])] != prompt["input_ids"]:
                raise ValueError("Generated sequence changed the prompt IDs")
            completion = ids[len(prompt["input_ids"]):]
            ended = bool(completion and completion[-1] in stop_ids)
            truncated = len(completion) >= 64 and not ended
            scores = first_step_scores(generated.scores, completion, LABEL_IDS)
            raw = tokenizer.decode(completion, skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
            text, removed, preserved = parent.score_text_from_ids(tokenizer, completion, stop_ids)
            outcome, answer = parent.score_completion(
                case, text, initial_thinking=False, truncated=truncated
            )
            row.update(
                status="ok", generated_ids=completion,
                generated_ids_sha256=parent.digest(completion),
                generated_tokens=len(completion), raw_completion=raw, score_text=text,
                removed_special_token_ids=removed, preserved_think_token_ids=preserved,
                outcome=outcome, answer=answer, eos_terminated=ended,
                finish_reason="length" if truncated else "eos" if ended else "other",
                first_step=scores,
                lure_minus_gold=scores["choice_scores"][case["lure_answer"]]
                    - scores["choice_scores"][case["correct_answer"]],
            )
            del generated
        except Exception as exc:
            row.update(status="error", outcome="error", error_type=type(exc).__name__,
                       error_message=str(exc)[:500])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        row["elapsed_seconds"] = time.monotonic() - start
        parent.append_jsonl(behavior_path, row)
        print(json.dumps({"case_id": case["case_id"], "outcome": row["outcome"],
                          "lure_minus_gold": row.get("lure_minus_gold")}), flush=True)
    final_rows = parent.read_jsonl(behavior_path)
    parent.atomic_json(output / "completion.json", {
        "status": "completed", "n_rows": len(final_rows), "expected_rows": len(cases),
        "behavior_sha256": sha(behavior_path), "generation_policy": POLICY_ID,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
