"""One-resident-model, fixed-physical-edit output-head precision DEV diagnostic.

No SAE is loaded or fitted. The same archived BF16 recipient and replacement
are used in three head-only phases. This is not J-Lens or a universal feature test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import torch  # noqa: E402

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_response_row,
    strict_numeric_output,
)
from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    runtime_backend,
    safe_failure_details,
    safe_source_traceback,
)
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.activation_patching import _hidden_from_output  # noqa: E402
from mindscopex_analysis.activations import get_module  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    find_output_head,
    load_qwen_text_generation_model,
)

NAME = "research_20261006_greedy_l55_precision_bridge"
ROLE = "development_output_head_precision_bridge"
MODEL = "Qwen/Qwen3.5-27B"
SYSTEM = ("Give the final answer as exactly one number. Do not include units, words, "
          "labels, or explanation in the final answer.")
TRAP_ID = "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1__trap"
CASE_IDS = (TRAP_ID, TRAP_ID.removesuffix("__trap") + "__clean",
            "probe_cat_alive", "numeric_control_add_fifty")
CONDITIONS = ("trap", "clean", "changed_premise", "numeric_control")
PHASES = ("bf16_initial", "fp32_head", "bf16_restored")
ARMS = ("baseline", "identity", "fixed_alpha1")
POLICY = {"mode": "greedy", "do_sample": False, "num_beams": 1,
          "seed": 42, "enable_thinking": False, "max_new_tokens": 64,
          "sampling_parameters_applied": False}
LIMIT = (
    "Four fixed known development cases of one cat family plus a numeric control. "
    "One resident model, head precision only; no SAE re-encoding, refitting, reranking, "
    "donor state, extrapolation, finite-difference attribution or universal feature claim. "
    "The restored BF16 phase is a restoration check, not an independent repeated sample. "
    "Failed source identity, first-BF16 replication, restoration, output validity or "
    "technical completion cannot establish a precision-caused correction. First-token "
    "head logits are not full-answer-string probabilities or processed generation logits."
)


def tensor_digest(value, *, canonical_dtype=None, chunk_elements=1_048_576):
    """Hash bounded host chunks, including shape/dtype, never copy a whole head to RAM."""
    if not isinstance(value, torch.Tensor) or not value.is_contiguous():
        raise ValueError("Precision audit requires a contiguous dense tensor")
    dtype = value.dtype if canonical_dtype is None else canonical_dtype
    digest = hashlib.sha256(json.dumps(
        {"shape": list(value.shape), "dtype": str(dtype)}, sort_keys=True,
        separators=(",", ":"),
    ).encode())
    flat = value.detach().view(-1)
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start:start + chunk_elements].to(device="cpu", dtype=dtype).contiguous()
        digest.update(chunk.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def weight_snapshot(model, head):
    ignored = {id(parameter) for parameter in head.parameters()}
    digest, count = hashlib.sha256(), 0
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if id(parameter) in ignored:
            continue
        digest.update(name.encode() + b"\0" + tensor_digest(parameter).encode())
        count += parameter.numel()
    return {"non_head_weights_sha256": digest.hexdigest(), "non_head_parameter_elements": count,
            "head_weight_sha256": tensor_digest(head.weight),
            "head_bias_sha256": tensor_digest(head.bias) if head.bias is not None else None,
            "head_weight_as_bf16_sha256": tensor_digest(
                head.weight, canonical_dtype=torch.bfloat16),
            "head_bias_as_bf16_sha256": tensor_digest(
                head.bias, canonical_dtype=torch.bfloat16) if head.bias is not None else None,
            "head_dtype": str(head.weight.dtype), "head_shape": list(head.weight.shape)}


class PrecisionController:
    """Refuse tied/modified heads; restore cast-only original values exactly."""

    def __init__(self, model):
        self.model = model
        self.path, self.head = find_output_head(model)
        head = self.head
        embedding = model.get_input_embeddings()
        if (not isinstance(head, torch.nn.Linear) or head.weight.dtype != torch.bfloat16
                or head.bias is not None and head.bias.dtype != torch.bfloat16
                or getattr(head, "_mindscopex_fp32_input_hook", None) is not None
                or embedding.weight.data_ptr() == head.weight.data_ptr()):
            raise ValueError("Unsupported, previously converted or tied output head")
        self.handle = None
        self.original = weight_snapshot(model, head)
        self.restoration = {"attempted": False, "passed": False}

    def snapshot(self):
        current = weight_snapshot(self.model, self.head)
        if (current["non_head_weights_sha256"] != self.original["non_head_weights_sha256"]
                or current["head_weight_as_bf16_sha256"] != self.original["head_weight_sha256"]
                or current["head_bias_as_bf16_sha256"] != self.original["head_bias_sha256"]):
            raise ValueError("A model weight changed beyond the declared head-only cast")
        return current

    def fp32(self):
        if self.handle is not None or self.head.weight.dtype != torch.bfloat16:
            raise ValueError("FP32 transition must start from the original BF16 head")
        self.head.to(dtype=torch.float32)

        def cast_inputs(_module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                raise ValueError("Output head requires one leading hidden-state tensor")
            return (args[0].to(torch.float32), *args[1:])

        self.handle = self.head.register_forward_pre_hook(cast_inputs)
        return self.snapshot()

    def restore(self):
        self.restoration = {"attempted": True, "passed": False}
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.head.to(dtype=torch.bfloat16)
        current = self.snapshot()
        if current != self.original:
            raise ValueError("BF16 head/whole-weight restoration was not bit exact")
        self.restoration = {"attempted": True, "passed": True, "snapshot": current}
        return current


@contextmanager
def first_head_logits(head, correct_first, lure_first):
    """Capture the actual generation head's first last-position logits; no new forward."""
    result = {}

    def hook(_module, _inputs, output):
        if result:
            return
        if (not isinstance(output, torch.Tensor) or output.ndim != 3 or output.shape[0] != 1
                or not 0 <= correct_first < output.shape[-1]
                or not 0 <= lure_first < output.shape[-1]):
            raise ValueError("Unsupported actual first generation head output")
        logits = output[0, -1].detach()
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("Nonfinite first-token head logits")
        maximum = logits.max()
        a, b = float(logits[correct_first]), float(logits[lure_first])
        result.update(correct_first_token_id=correct_first, lure_first_token_id=lure_first,
                      correct_first_logit=a, lure_first_logit=b,
                      lure_minus_correct_first_logit=b - a,
                      global_max_logit=float(maximum),
                      global_argmax_token_id=int(logits.argmax()),
                      global_argmax_tie_count=int((logits == maximum).sum()),
                      target_first_tokens_tied=a == b,
                      correct_first_is_global_max=bool(logits[correct_first] == maximum),
                      lure_first_is_global_max=bool(logits[lure_first] == maximum),
                      head_logits_dtype=str(logits.dtype), capture_count=1)

    handle = head.register_forward_hook(hook)
    try:
        yield result
        if not result:
            raise ValueError("The actual generation did not call the output head")
    finally:
        handle.remove()


@contextmanager
def observe_applied_prefill(model, *, prompt_length):
    """Register after the edit hook, observing its actual returned tensor unchanged."""
    result = {"calls": 0}
    block = get_module(model, DEFAULT_BLOCK_PATH_TEMPLATE.format(layer=55, i=55))

    def hook(_module, _inputs, output):
        if result["calls"]:
            return
        hidden = _hidden_from_output(output)
        if hidden.ndim != 3 or hidden.shape[:2] != (1, prompt_length):
            raise ValueError("Applied observer requires one full-prompt prefill")
        result["state"] = hidden[0, -1].detach().cpu().clone()
        result["calls"] = 1

    handle = block.register_forward_hook(hook)
    try:
        yield result
        if result["calls"] != 1:
            raise ValueError("Actual post-edit prefill observation did not fire")
    finally:
        handle.remove()


def validate_inputs(config, asset, anchors):
    gen, model = config["generation"], config["model"]
    if (config["run"]["name"] != NAME or config["run"]["job"] != "sae_precision_bridge"
            or model.get("id") != MODEL or type(model.get("layer")) is not int
            or model.get("layer") != 55 or gen.get("system_prompt") != SYSTEM
            or model.get("dtype") != "bfloat16" or gen.get("do_sample") is not False
            or type(gen.get("num_beams")) is not int or gen["num_beams"] != 1
            or gen.get("seeds") != [42] or any(type(seed) is not int for seed in gen["seeds"])
            or type(gen.get("max_new_tokens")) is not int or gen["max_new_tokens"] != 64
            or asset.get("source_system_prompt") != SYSTEM
            or asset.get("evaluation_role") != ROLE or asset.get("feature_selection_allowed")
            is not False or tuple(case["case_id"] for case in asset["cases"]) != CASE_IDS
            or set(anchors) != {"states", "deltas"}
            or set(anchors["states"]) != set(CASE_IDS)
            or set(anchors["deltas"]) != set(CASE_IDS)):
        raise ValueError("Only the fixed four-case greedy MAIN precision bridge is supported")
    replacements = {}
    for case, condition in zip(asset["cases"], CONDITIONS, strict=True):
        cid = case["case_id"]
        state, delta = anchors["states"][cid], anchors["deltas"][cid]
        if (case["condition"] != condition or not isinstance(state, torch.Tensor)
                or state.dtype != torch.bfloat16 or state.shape != (5120,)
                or not isinstance(delta, torch.Tensor) or delta.dtype != torch.float32
                or delta.shape != (5120,) or not bool(torch.isfinite(state).all())
                or not bool(torch.isfinite(delta).all())
                or not strict_numeric_output(case["correct_answer"])
                or not strict_numeric_output(case["lure_answer"])):
            raise ValueError("Frozen source coordinates or numeric labels are malformed")
        replacement = (state.float() + delta).to(torch.bfloat16)
        if (not torch.equal(replacement.float() - state.float(), delta)
                or tensor_digest(state) != case["h0_sha256"]
                or tensor_digest(delta) != case["actual_delta_sha256"]
                or tensor_digest(replacement) != case["replacement_sha256"]):
            raise ValueError("Frozen actual physical delta/replacement identity changed")
        replacements[cid] = replacement
    return replacements


def planned_attempts():
    return [{"phase": phase, "case_id": cid, "arm": arm, "status": "not_run"}
            for phase in PHASES for cid in CASE_IDS for arm in ARMS]


def summarize_bridge(rows, asset, *, technical_completed, source_identity, restoration):
    lookup = {(r["phase"], r["case_id"], r["arm"]): r for r in rows}
    all_complete = len(lookup) == len(rows) == 36
    valid = all(r["valid_complete_answer"] for r in rows) and all_complete
    applied_exact = all(r["applied_state_bit_exact"] for r in rows) and all_complete
    first_complete = all((PHASES[0], cid, arm) in lookup for cid in CASE_IDS for arm in ARMS)
    original_replication = first_complete and all(
        lookup[("bf16_initial", c["case_id"], arm)]["raw_text"]
        == c["source_raw_text" if arm != "fixed_alpha1" else "source_fixed_raw_text"]
        for c in asset["cases"] for arm in ARMS)
    restore_outputs = all_complete and all(
        lookup[("bf16_initial", cid, arm)]["raw_text"]
        == lookup[("bf16_restored", cid, arm)]["raw_text"]
        and lookup[("bf16_initial", cid, arm)]["first_token_logits"]
        == lookup[("bf16_restored", cid, arm)]["first_token_logits"]
        for cid in CASE_IDS for arm in ARMS)
    gate = bool(technical_completed and source_identity and restoration.get("passed")
                and all_complete and applied_exact and valid and original_replication
                and restore_outputs)
    changes = []
    for cid in CASE_IDS:
        before, after = lookup.get((PHASES[0], cid, "fixed_alpha1")), lookup.get(
            (PHASES[1], cid, "fixed_alpha1"))
        if before and after:
            changes.append({"case_id": cid, "bf16_raw": before["raw_text"],
                            "fp32_raw": after["raw_text"],
                            "changed": before["raw_text"] != after["raw_text"],
                            "interpretable_head_precision_comparison": gate})
    return {"evaluation_role": ROLE, "expected_free_generation_attempts": 36,
            "completed_free_generation_attempts": len(rows), "n_cases": 4,
            "n_baselines": sum(r["arm"] == "baseline" for r in rows),
            "n_interventions": sum(r["arm"] != "baseline" for r in rows),
            "technical_completed": bool(technical_completed),
            "source_identity_passed": bool(source_identity and all_complete),
            "applied_state_identity_passed": bool(applied_exact),
            "first_bf16_source_replication_passed": bool(original_replication),
            "restored_weight_identity_passed": bool(restoration.get("passed")),
            "restored_raw_and_first_logits_passed": bool(restore_outputs),
            "complete_valid_output_gate": bool(valid), "precision_causal_gate": gate,
            "status": "completed_protocol_matched_precision_diagnostic" if gate else
            "completed_unvalidated_precision_diagnostic" if technical_completed else
            "technical_failure_precision_diagnostic", "precision_changes": changes,
            "truncated": sum(r["hit_max_tokens"] for r in rows),
            "invalid_complete_output": sum(not r["valid_complete_answer"] for r in rows),
            "feature_selection_allowed": False, "official_trained_jlens": False,
            "interpretation_limit": LIMIT}


def run(config_path, output_root):
    config = load_toml(config_path)
    receipt = validate_provenance_assets(config, ROOT)
    asset = json.loads((ROOT / config["probe"]["cohort_path"]).read_bytes())
    anchor_path = ROOT / config["precision_bridge"]["anchor_path"]
    if hashlib.sha256(anchor_path.read_bytes()).hexdigest() != config["precision_bridge"][
            "anchor_sha256"]:
        raise ValueError("Frozen anchor archive checksum changed before model loading")
    anchors = torch.load(anchor_path, weights_only=True, map_location="cpu")
    replacements = validate_inputs(config, asset, anchors)
    destination = Path(output_root) / NAME
    destination.mkdir(parents=True, exist_ok=True)
    rows, attempts, snapshots, captured, applied, tokens = [], planned_attempts(), [], {}, {}, {}
    runtime = {"status": "not_loaded", "evaluation_role": ROLE,
               "effective_generation_policy": POLICY, "restoration": {"passed": False}}
    started, controller, model, stage = time.perf_counter(), None, None, "model_load"
    technical_completed, source_identity, failure = False, True, None

    def save():
        atomic_json(destination / "response_ledger.json", rows)
        atomic_json(destination / "baselines.json", [r for r in rows if r["arm"] == "baseline"])
        atomic_json(destination / "responses.json", [r for r in rows if r["arm"] != "baseline"])
        atomic_json(destination / "attempt_ledger.json", attempts)
        atomic_json(destination / "phase_weight_snapshots.json", snapshots)
        atomic_json(destination / "prompt_token_ids.json", tokens)
        atomic_json(destination / "runtime.json", runtime)
        for name, values in (("captured_states.pt", captured), ("applied_states.pt", applied)):
            temporary = destination / (name + ".tmp")
            torch.save(values, temporary)
            temporary.replace(destination / name)
        atomic_json(destination / "progress.json", {"stage": stage, "completed": len(rows),
                    "total": 36, "elapsed_seconds": time.perf_counter() - started})

    atomic_json(destination / "config_snapshot.json", config)
    atomic_json(destination / "original_cohort.json", asset)
    atomic_json(destination / "provenance_validation.json", receipt)
    atomic_json(destination / "frozen_anchor_receipt.json", {
        "path": config["precision_bridge"]["anchor_path"],
        "sha256": config["precision_bridge"]["anchor_sha256"], "no_SAE_encoding": True})
    save()
    try:
        model, tokenizer = load_qwen_text_generation_model(
            MODEL, device_map=config["model"].get("device_map", "auto"), dtype="bfloat16")
        model.eval()
        model.requires_grad_(False)
        controller = PrecisionController(model)
        backend = getattr(tokenizer, "tokenizer", tokenizer)
        answer_first_ids = {}
        for original in asset["cases"]:
            encoded = [backend.encode(original[field], add_special_tokens=False)
                       for field in ("correct_answer", "lure_answer")]
            if any(not value or type(value[0]) is not int or value[0] < 0 for value in encoded):
                raise ValueError("Actual tokenizer requires valid answer first-token IDs")
            answer_first_ids[original["case_id"]] = {
                "correct_first_token_id": encoded[0][0], "lure_first_token_id": encoded[1][0]}
        runtime.update(status="loaded", model_id=MODEL, layer_zero_based=55,
                       model_training=model.training, backend=runtime_backend(model),
                       source_output_head_weight_hash_recorded=False,
                       head_path=controller.path, frozen_anchor_sha256=config[
                           "precision_bridge"]["anchor_sha256"],
                       answer_first_token_ids=answer_first_ids)
        for phase in PHASES:
            stage = phase + "_weight_identity"
            snapshot = (controller.fp32() if phase == "fp32_head" else
                        controller.restore() if phase == "bf16_restored" else
                        controller.snapshot())
            snapshots.append({"phase": phase, **snapshot})
            for original in asset["cases"]:
                cid = original["case_id"]
                case = LureCase(case_id=cid, family=original["condition"],
                                prompt=original["prompt"],
                                correct_answer=original["correct_answer"],
                                lure_answer=original["lure_answer"])
                prepared = prepare_qwen_inputs(tokenizer, case.prompt,
                            system_prompt=config["generation"]["system_prompt"],
                            enable_thinking=False, use_chat_template=True)
                actual_tokens = prepared["input_ids"][0].tolist()
                tokens[f"{phase}:{cid}"] = actual_tokens
                if actual_tokens != original["source_prompt_token_ids"]:
                    source_identity = False
                    raise ValueError("Exact frozen source prompt-token identity failed")
                first = [answer_first_ids[cid][field] for field in (
                    "correct_first_token_id", "lure_first_token_id")]
                for arm in ARMS:
                    stage = phase + "_" + arm
                    replacement = ({55: anchors["states"][cid]} if arm == "identity" else
                                   {55: replacements[cid]} if arm == "fixed_alpha1" else None)
                    with torch.inference_mode(), prefill_state_hook(
                        model, [55], prompt_length=len(actual_tokens), replacements=replacement,
                    ) as trace, observe_applied_prefill(
                        model, prompt_length=len(actual_tokens),
                    ) as observed, first_head_logits(controller.head, *first) as logits:
                        row = numeric_response_row(generate_qwen_text_response(
                            model, tokenizer, case, model_id=MODEL, enable_thinking=False,
                            system_prompt=config["generation"]["system_prompt"],
                            max_new_tokens=64, do_sample=False, seed=42,
                            generation_kwargs={"num_beams": 1}))
                    state = trace.vectors[55]
                    captured[f"{phase}:{cid}:{arm}"] = state
                    post = observed["state"]
                    applied[f"{phase}:{cid}:{arm}"] = post
                    expected_post = replacements[cid] if arm == "fixed_alpha1" else anchors[
                        "states"][cid]
                    applied_exact = (post.dtype == torch.bfloat16 and post.shape == (5120,)
                                     and bool(torch.isfinite(post).all())
                                     and torch.equal(post, expected_post))
                    actual_delta = post.float() - state.float()
                    exact = (state.dtype == torch.bfloat16 and state.shape == (5120,)
                             and bool(torch.isfinite(state).all())
                             and torch.equal(state, anchors["states"][cid]))
                    source_identity = source_identity and exact and applied_exact
                    valid = bool(strict_numeric_output(row["raw_text"]) and not row[
                        "hit_max_tokens"] and row["thinking_protocol_ok"]
                        and row["reasoning_tokens"] == 0)
                    row.update(phase=phase, arm=arm, condition=original["condition"],
                               evaluation_role=ROLE, known_development=True,
                               effective_generation_policy=POLICY, valid_complete_answer=valid,
                               evaluation_label=row["answer_label"] if valid else
                               "truncated" if row["hit_max_tokens"] else "invalid",
                               source_h0_bit_exact=exact, h0_sha256=tensor_digest(state),
                               source_h0_max_abs_difference=float((
                                   state.float() - anchors["states"][cid].float()).abs().max()),
                               first_token_logits=dict(logits), head_dtype=snapshot["head_dtype"],
                               fraction=1.0 if arm == "fixed_alpha1" else 0.0,
                               actual_delta_sha256=original["actual_delta_sha256"]
                               if arm == "fixed_alpha1" else None,
                               replacement_sha256=original["replacement_sha256"]
                               if arm == "fixed_alpha1" else original["h0_sha256"]
                               if arm == "identity" else None,
                               edit_l2=float(anchors["deltas"][cid].norm())
                               if arm == "fixed_alpha1" else 0.0,
                               prefill_capture_count=trace.calls[55],
                               applied_prefill_capture_count=observed["calls"],
                               applied_state_bit_exact=applied_exact,
                               observed_post_sha256=tensor_digest(post),
                               observed_actual_delta_sha256=tensor_digest(actual_delta),
                               observed_edit_l2=float(actual_delta.norm()))
                    rows.append(row)
                    next(item for item in attempts if item["phase"] == phase
                         and item["case_id"] == cid and item["arm"] == arm)["status"] = "completed"
                    save()
                    if not exact:
                        raise ValueError("Actual captured prefill h0 is not the exact source state")
                    if not applied_exact:
                        raise ValueError("Observed actual post-hook replacement is not bit exact")
        technical_completed = True
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, LookupError) as error:
        failure = {"stage": stage, "exception_type": type(error).__name__,
                   "safe_exception": safe_failure_details(error),
                   "source_traceback": safe_source_traceback(error),
                   "exception_message_sha256": hashlib.sha256(str(error).encode()).hexdigest()}
    finally:
        if controller is not None:
            try:
                controller.restore()
            except (RuntimeError, ValueError, TypeError) as error:
                technical_completed = False
                failure = {"stage": "final_restoration", "exception_type": type(error).__name__,
                           "safe_exception": safe_failure_details(error),
                           "source_traceback": safe_source_traceback(error),
                           "exception_message_sha256": hashlib.sha256(
                               str(error).encode()).hexdigest()}
            runtime["restoration"] = controller.restoration
        runtime["failure"] = failure
        summary = summarize_bridge(rows, asset, technical_completed=technical_completed,
                                   source_identity=source_identity,
                                   restoration=runtime["restoration"])
        summary["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(destination / "summary.json", summary)
        stage = "complete" if technical_completed else "technical_failure"
        save()
        if model is not None:
            del model
        clear_device_cache()
    print(f"DONE precision bridge: {summary['status']}; {len(rows)}/36 attempts", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
