"""Posthoc DEV transfer of ONE archived physical residual direction; no SAE fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import torch  # noqa: E402

from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.greedy_counterfactual_behavior import (  # noqa: E402
    ASSET_SHA,
    inventory,
    strict_chat_inputs,
)
from experiments.jobs.greedy_prompt_budget_cross import normalized_eos  # noqa: E402
from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    safe_failure_details,
    safe_source_traceback,
)
from experiments.jobs.sae_strength_precision_curve import (  # noqa: E402
    CASE_IDS,
    MODEL,
    PHASES,
    POLICY,
    SYSTEM,
    PrecisionController,
    first_head_logits,
    observe_applied_prefill,
    tensor_digest,
    typed_equal,
)
from experiments.jobs.sae_strength_precision_curve import (  # noqa: E402
    SOURCE_ARMS as SOURCE_ARMS,
)
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    _input_device,
    _reasoning_token_count,
    classify_lure_answer,
    split_qwen_thinking,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
)
from scripts.build_greedy_type_screen_20261006 import RUNTIME_SUFFIX  # noqa: E402

JOB = "fixed_direction_type_transfer"
PREFIX = "research_20261006_greedy_l55_fixed_direction_transfer_"
ROLE = "posthoc_development_fixed_physical_direction_type_transfer"
TYPES = ("relation", "role", "premise", "familiar")
AMPLITUDES = (1.0, 1.1, 1.25, 1.5)
RD_SEEDS = (101, 202, 303)
NORM_RTOL = 0.01
SEARCH = {
    "initial_scale": True,
    "grid_points": 128,
    "bisection_steps": 32,
    "norm_relative_tolerance": NORM_RTOL,
    "outcome_access": False,
    "direction_redraws": 0,
}
LIMIT = (
    "Posthoc DEVELOPMENT diagnostic: a single archived SAE24-derived physical residual "
    "delta from one dead-cat input is copied to every recipient, without recipient SAE "
    "encoding, feature fitting, reranking or feature-semantic interpretation. Four "
    "amplitudes were fixed after observing the source DEV strength curve; all are "
    "reported and none is selected as optimal. 68 inputs/34 pairs across four type "
    "labels and seven conservative semantic lineages are not independent final "
    "generalization. Designated numeric foils are not necessarily observed lures. "
    "Random directions have fixed seeds; only outcome-free scalar norm matching is "
    "allowed. Unavailable comparisons, wrong, OTHER, invalid and truncated outputs "
    "remain in the planned denominator. Maximum 2784 generations across four jobs "
    "assumes every random condition is available. Twelve source restoration checks "
    "per job use each source case's own archived delta, not the transfer delta. "
    "Head precision is a technical diagnostic, not reasoning, gradients, J-Lens or "
    "a circuit proof. Named-parameter SHA does not attest every dynamic buffer. "
    "Tokenizer bytes are not independently attested; exact source prompt tokens, "
    "physical states, source raw answers and first logits are checked."
)


def recipient_cases(raw_cohort, asset, kind):
    selected = [c for c in inventory(raw_cohort) if c["primary_type"] == kind]
    numeric = dict(next(c for c in asset["source_cases"] if c["case_id"] == CASE_IDS[3]))
    numeric.update(
        primary_type="shared_numeric_control",
        split="safety_only",
        pair_id=None,
        template_id="arithmetic_add_fifty",
        semantic_group="arithmetic_add_fifty",
    )
    selected.extend(
        (
            numeric,
            {
                "case_id": "fixed_direction_shared_add_five",
                "prompt": "What is 2 plus 3?" + RUNTIME_SUFFIX,
                "question": "What is 2 plus 3?",
                "correct_answer": "5",
                "lure_answer": "0",
                "condition": "numeric_control",
                "primary_type": "shared_numeric_control",
                "split": "safety_only",
                "pair_id": None,
                "template_id": "arithmetic_add_five",
                "semantic_group": "arithmetic_add_five",
                "known_development": True,
                "designated_foil_is_behaviorally_validated_lure": False,
            },
        )
    )
    return selected


def condition_key(item):
    return f"{item['phase']}:{item['case_id']}:{item['arm']}"


def main_arm(alpha):
    if type(alpha) is not float or alpha not in AMPLITUDES:
        raise ValueError("Undeclared transfer amplitude")
    return f"fixed_alpha_{alpha:g}"


def random_arm(alpha, seed):
    if type(seed) is not int or seed not in RD_SEEDS:
        raise ValueError("Undeclared random direction")
    return f"random_{seed}_alpha_{alpha:g}"


def planned_attempts(cases):
    result = []
    for phase in PHASES[:2]:
        for case in cases:
            for arm, alpha, seed in (
                ("baseline", 0.0, None),
                ("identity", 0.0, None),
                *((main_arm(a), a, None) for a in AMPLITUDES),
                *((random_arm(a, s), a, s) for a in AMPLITUDES for s in RD_SEEDS),
            ):
                result.append(
                    {
                        "phase": phase,
                        "case_id": case["case_id"],
                        "arm": arm,
                        "fraction": alpha,
                        "random_seed": seed,
                        "scope": "recipient",
                        "status": "not_run",
                    }
                )
    for cid in CASE_IDS:
        for arm, alpha in (("baseline", 0.0), ("identity", 0.0), ("fixed_alpha1", 1.0)):
            result.append(
                {
                    "phase": PHASES[2],
                    "case_id": cid,
                    "arm": arm,
                    "fraction": alpha,
                    "random_seed": None,
                    "scope": "source_restoration",
                    "status": "not_run",
                }
            )
    return result


def checked_vector(value, dtype):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != dtype
        or value.shape != (5120,)
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError("Finite declared-dtype 5120-vector required")
    return value


def fixed_replacement(h0, delta, alpha):
    checked_vector(h0, torch.bfloat16)
    checked_vector(delta, torch.float32)
    if type(alpha) is not float or alpha not in AMPLITUDES:
        raise ValueError("Undeclared physical edit amplitude")
    return (h0.float() + alpha * delta).to(torch.bfloat16).contiguous()


def random_direction(seed):
    if type(seed) is not int or seed not in RD_SEEDS:
        raise ValueError("Undeclared random seed")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(5120, generator=generator, dtype=torch.float32)
    return direction / direction.norm()


def match_random_norm(h0, target_norm, seed):
    """Fixed direction; bounded deterministic scalar search; never reads answers."""
    checked_vector(h0, torch.bfloat16)
    if type(target_norm) is not float or not math.isfinite(target_norm) or target_norm < 0:
        raise ValueError("Finite nonnegative physical target norm required")
    direction = random_direction(seed)

    def evaluate(scale):
        replacement = (h0.float() + scale * direction).to(torch.bfloat16).contiguous()
        actual = float((replacement.float() - h0.float()).norm())
        gap = abs(actual - target_norm) / target_norm if target_norm else abs(actual)
        return replacement, actual, gap

    best_scale = target_norm
    best, actual, gap = evaluate(best_scale)
    count = 1
    if gap > NORM_RTOL:
        upper = max(2.0 * target_norm, 2.0 * float(h0.float().abs().max()) / 128.0, 1e-8)
        scales = torch.linspace(0.0, upper, SEARCH["grid_points"], dtype=torch.float64)
        proposals = (h0.float()[None, :] + scales.float()[:, None] * direction).to(torch.bfloat16)
        norms = (proposals.float() - h0.float()[None, :]).norm(dim=1)
        count += len(scales)
        index = int((norms - target_norm).abs().argmin())
        candidate_scale = float(scales[index])
        candidate, candidate_norm, candidate_gap = evaluate(candidate_scale)
        count += 1
        if candidate_gap < gap:
            best_scale, best, actual, gap = (
                candidate_scale,
                candidate,
                candidate_norm,
                candidate_gap,
            )
        lower_indices = torch.nonzero(norms <= target_norm).flatten()
        upper_indices = torch.nonzero(norms >= target_norm).flatten()
        if len(lower_indices) and len(upper_indices):
            lo, hi = float(scales[int(lower_indices[-1])]), float(scales[int(upper_indices[0])])
            for _ in range(SEARCH["bisection_steps"]):
                midpoint = (lo + hi) / 2.0
                candidate, candidate_norm, candidate_gap = evaluate(midpoint)
                count += 1
                if candidate_gap < gap:
                    best_scale, best, actual, gap = (
                        midpoint,
                        candidate,
                        candidate_norm,
                        candidate_gap,
                    )
                if candidate_norm < target_norm:
                    lo = midpoint
                else:
                    hi = midpoint
    receipt = {
        "seed": seed,
        "direction_sha256": tensor_digest(direction),
        "scale": best_scale,
        "target_norm": target_norm,
        "actual_norm": actual,
        "relative_gap": gap,
        "available": bool(gap <= NORM_RTOL),
        "evaluations": count,
        "search_policy": SEARCH,
    }
    return best, receipt


def validate_inputs(config, asset, anchors, raw_cohort):
    kind = config.get("transfer", {}).get("primary_type")
    cases = inventory(raw_cohort)
    selected = recipient_cases(raw_cohort, asset, kind)
    if (
        kind not in TYPES
        or config.get("run") != {"name": PREFIX + kind, "job": JOB}
        or not typed_equal(
            config.get("model"),
            {"id": MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        )
        or not typed_equal(
            config.get("generation"),
            {
                "system_prompt": SYSTEM,
                "seeds": [42],
                "do_sample": False,
                "num_beams": 1,
                "max_new_tokens": 64,
                "use_cache": True,
            },
        )
        or not typed_equal(config["transfer"].get("amplitudes"), list(AMPLITUDES))
        or not typed_equal(config["transfer"].get("random_seeds"), list(RD_SEEDS))
        or not typed_equal(config.get("transfer_norm_search"), SEARCH)
        or config["transfer"].get("SAE_reencoding") is not False
        or config["transfer"].get("automatic_amplitude_selection") is not False
        or asset.get("evaluation_role") != ROLE
        or asset.get("source_system_prompt") != SYSTEM
        or asset.get("raw_cohort_sha256") != ASSET_SHA
        or asset.get("source_transfer_case_id") != CASE_IDS[0]
        or not typed_equal(asset.get("recipient_cases"), cases)
        or len(asset.get("source_cases", [])) != 4
        or tuple(c["case_id"] for c in asset["source_cases"]) != CASE_IDS
        or not typed_equal(asset.get("amplitudes"), list(AMPLITUDES))
        or asset.get("recipient_SAE_encoding") is not False
        or asset.get("independent_generalization") is not False
        or set(anchors) != {"states", "deltas"}
        or set(anchors["states"]) != set(CASE_IDS)
        or set(anchors["deltas"]) != set(CASE_IDS)
        or not selected
    ):
        raise ValueError("Frozen source-only four-type transfer protocol changed")
    for case in asset["source_cases"]:
        cid = case["case_id"]
        state, delta = anchors["states"][cid], anchors["deltas"][cid]
        replacement = fixed_replacement(state, delta, 1.0)
        if (
            tensor_digest(state) != case["h0_sha256"]
            or tensor_digest(delta) != case["actual_delta_sha256"]
            or tensor_digest(replacement) != case["replacement_sha256"]
            or not torch.equal(replacement.float() - state.float(), delta)
        ):
            raise ValueError("Archived source physical direction or anchor changed")
    if asset.get("transfer_delta_sha256") != tensor_digest(anchors["deltas"][CASE_IDS[0]]):
        raise ValueError("Transfer must use the one original dead-cat physical delta")
    return selected


def generate_condition(model, processor, source, replacement, head, first_ids):
    inputs, _messages, _multimodal = strict_chat_inputs(processor, source["prompt"], False)
    ids = inputs["input_ids"][0].tolist()
    inputs = {k: v.to(_input_device(model)) for k, v in inputs.items()}
    backend = getattr(processor, "tokenizer", processor)
    eos = normalized_eos(getattr(model.generation_config, "eos_token_id", None))
    kwargs = {"max_new_tokens": 64, "do_sample": False, "num_beams": 1, "use_cache": True}
    if backend.pad_token_id is not None:
        kwargs["pad_token_id"] = backend.pad_token_id
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
    started = time.perf_counter()
    with (
        torch.inference_mode(),
        prefill_state_hook(
            model,
            [55],
            prompt_length=len(ids),
            replacements=None if replacement is None else {55: replacement},
        ) as trace,
        observe_applied_prefill(model, prompt_length=len(ids)) as observed,
        first_head_logits(head, *first_ids) as logits,
    ):
        output = model.generate(**inputs, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if (
        not isinstance(output, torch.Tensor)
        or output.ndim != 2
        or output.shape[0] != 1
        or output.shape[1] <= len(ids)
        or output[0, : len(ids)].tolist() != ids
    ):
        raise ValueError("Actual native generation prefix/sequence identity failed")
    generated = output[0, len(ids) :].tolist()
    raw = processor.decode(generated, skip_special_tokens=False)
    reason, answer = split_qwen_thinking(raw)
    case = LureCase(
        case_id=source["case_id"],
        family=source.get("primary_type", "source"),
        prompt=source["prompt"],
        correct_answer=source["correct_answer"],
        lure_answer=source["lure_answer"],
    )
    row = numeric_behavior_row(
        QwenTextResponse(
            model_id=MODEL,
            case_id=case.case_id,
            family=case.family,
            enable_thinking=False,
            prompt=case.prompt,
            correct_answer=case.correct_answer,
            lure_answer=case.lure_answer,
            raw_text=raw,
            thinking=reason,
            answer=answer,
            answer_label=classify_lure_answer(answer, case),
            input_tokens=len(ids),
            output_tokens=len(generated),
            elapsed_seconds=time.perf_counter() - started,
            seed=42,
            hit_max_tokens=len(generated) >= 64 and generated[-1] not in eos,
            reasoning_tokens=_reasoning_token_count(
                generated, backend, enable_thinking=False, eos_ids=eos
            ),
        )
    )
    return (
        row,
        trace.vectors[55],
        observed["state"],
        ids,
        generated,
        eos,
        dict(logits),
        (trace.calls[55], observed["calls"]),
    )


def score_label(row, case):
    valid = bool(
        strict_numeric_output(row["raw_text"])
        and row["hit_max_tokens"] is False
        and row["thinking_protocol_ok"] is True
        and row["reasoning_tokens"] == 0
    )
    label = strict_numeric_label(row["raw_text"], case["correct_answer"], case["lure_answer"])
    return valid, label if valid else "truncated" if row["hit_max_tokens"] else "invalid"


def summarize(
    rows,
    attempts,
    asset,
    cases,
    *,
    technical_completed,
    physical_identity,
    source_weights,
    snapshots,
    restoration,
):
    expected = len(planned_attempts(cases))
    completed = sum(a["status"] == "completed" for a in attempts)
    unavailable = sum(a["status"] == "unavailable" for a in attempts)
    keys = [condition_key(r) for r in rows]
    matrix_complete = (
        len(set(keys)) == len(rows) == completed and completed + unavailable == expected
    )
    source = {(r["case_id"], r["arm"]): r for r in asset["source_bf16_replication"]}
    lookup = {(r["phase"], r["case_id"], r["arm"]): r for r in rows}
    identity = all(
        (phase, c["case_id"], "baseline") in lookup
        and (phase, c["case_id"], "identity") in lookup
        and all(
            typed_equal(
                lookup[(phase, c["case_id"], "baseline")][f],
                lookup[(phase, c["case_id"], "identity")][f],
            )
            for f in ("raw_text", "first_token_logits", "prompt_token_ids", "generated_token_ids")
        )
        for phase in PHASES[:2]
        for c in cases
    )
    restored_rows = [r for r in rows if r["scope"] == "source_restoration"]
    restored = len(restored_rows) == 12 and all(
        all(
            typed_equal(r.get(f), source[(r["case_id"], r["arm"])][f])
            for f in ("raw_text", "first_token_logits")
        )
        for r in restored_rows
    )
    weights = bool(
        source_weights
        and len(snapshots) == 3
        and typed_equal(snapshots, asset["source_weight_snapshots"])
    )
    protocol = bool(
        technical_completed
        and matrix_complete
        and physical_identity
        and weights
        and identity
        and restoration.get("passed") is True
        and restored
    )
    return {
        "evaluation_role": ROLE,
        "n_cases": len(cases),
        "n_unique_pairs": len({c["pair_id"] for c in cases if c.get("pair_id") is not None}),
        "shared_numeric_controls": 2,
        "expected_free_generation_attempts": expected,
        "completed_free_generation_attempts": completed,
        "unavailable_random_conditions": unavailable,
        "not_run_conditions": expected - completed - unavailable,
        "n_baselines": sum(r["arm"] == "baseline" for r in rows),
        "n_interventions": sum(r["arm"] != "baseline" for r in rows),
        "technical_completed": bool(technical_completed),
        "matrix_complete": bool(matrix_complete),
        "physical_state_identity_passed": bool(physical_identity),
        "zero_edit_raw_and_first_logits_identity_passed": bool(identity),
        "source_weight_identity_passed": weights,
        "restored_weight_identity_passed": restoration.get("passed") is True,
        "restored_source_raw_and_first_logits_passed": bool(restored),
        "scientific_protocol_gate": protocol,
        "complete_valid_output_gate": matrix_complete
        and all(r["valid_complete_answer"] for r in rows),
        "status": "completed_validated_physical_direction_transfer"
        if protocol
        else "completed_unvalidated_physical_direction_transfer"
        if technical_completed
        else "technical_failure_physical_direction_transfer",
        "correct": sum(r["evaluation_label"] == "correct" for r in rows),
        "designated_foil": sum(r["evaluation_label"] == "lure" for r in rows),
        "other": sum(r["evaluation_label"] == "other" for r in rows),
        "truncated": sum(r["hit_max_tokens"] for r in rows),
        "invalid_numeric": sum(not r["valid_complete_answer"] for r in rows),
        "amplitudes": list(AMPLITUDES),
        "automatic_amplitude_selection": False,
        "recipient_SAE_encoding": False,
        "independent_generalization": False,
        "interpretation_limit": LIMIT,
    }


def run(config_path, output_root):
    config = load_toml(config_path)
    receipt = validate_provenance_assets(config, ROOT)
    if (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        != config["transfer"]["job_source_sha256"]
    ):
        raise ValueError("Configured actual transfer job SHA changed before model loading")
    raw_path = ROOT / config["transfer"]["raw_cohort_path"]
    if hashlib.sha256(raw_path.read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("Raw68 frozen corpus changed")
    raw_cohort = json.loads(raw_path.read_bytes())
    asset = json.loads((ROOT / config["probe"]["cohort_path"]).read_bytes())
    anchor_path = ROOT / config["transfer"]["anchor_path"]
    if hashlib.sha256(anchor_path.read_bytes()).hexdigest() != config["transfer"]["anchor_sha256"]:
        raise ValueError("Source physical anchor SHA changed")
    anchors = torch.load(anchor_path, weights_only=True, map_location="cpu")
    cases = validate_inputs(config, asset, anchors, raw_cohort)
    all_cases = {c["case_id"]: c for c in asset["source_cases"] + cases}
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    rows, attempts, snapshots, captured, applied = [], planned_attempts(cases), [], {}, {}
    recipient_states, frozen_posts, matches, prompt_tokens, first_ids = {}, {}, {}, {}, {}
    runtime = {
        "evaluation_role": ROLE,
        "status": "not_loaded",
        "restoration": {"passed": False},
        "source_weight_identity_passed": False,
        "effective_generation_policy": POLICY,
    }
    started, stage, controller, model = time.perf_counter(), "model_load", None, None
    technical, physical, weights, failure = False, True, False, None

    def save():
        for name, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("phase_weight_snapshots.json", snapshots),
            ("runtime.json", runtime),
            ("norm_matches.json", matches),
            ("prompt_token_ids.json", prompt_tokens),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
        ):
            atomic_json(destination / name, value)
        for name, value in (
            ("captured_states.pt", captured),
            ("applied_states.pt", applied),
            ("recipient_states.pt", recipient_states),
            ("frozen_posts.pt", frozen_posts),
        ):
            temporary = destination / (name + ".tmp")
            torch.save(value, temporary)
            temporary.replace(destination / name)
        atomic_json(
            destination / "progress.json",
            {
                "stage": stage,
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "total": len(attempts),
                "actual_generated": len(rows),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    atomic_json(destination / "config_snapshot.json", config)
    atomic_json(destination / "original_cohort.json", asset)
    atomic_json(destination / "raw_cohort.json", raw_cohort)
    atomic_json(destination / "provenance_validation.json", receipt)
    atomic_json(
        destination / "frozen_anchor_receipt.json",
        {
            "path": config["transfer"]["anchor_path"],
            "sha256": config["transfer"]["anchor_sha256"],
            "no_SAE_encoding": True,
            "transfer_case_id": CASE_IDS[0],
            "transfer_delta_sha256": asset["transfer_delta_sha256"],
        },
    )
    save()
    try:
        model, processor = load_qwen_text_generation_model(
            MODEL, device_map="auto", dtype="bfloat16"
        )
        model.eval()
        model.requires_grad_(False)
        controller = PrecisionController(model)
        original = {k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"}
        weights = typed_equal(controller.original, original)
        runtime.update(
            source_weight_identity_passed=weights,
            loaded_initial_weight_snapshot=controller.original,
        )
        if not weights:
            raise ValueError("Loaded original head/trunk SHA differs before any generation")
        backend = getattr(processor, "tokenizer", processor)
        for cid, case in all_cases.items():
            encoded = [
                backend.encode(case[f], add_special_tokens=False)
                for f in ("correct_answer", "lure_answer")
            ]
            if any(not v or type(v[0]) is not int or v[0] < 0 for v in encoded):
                raise ValueError("Valid numeric answer first-token IDs required")
            first_ids[cid] = [v[0] for v in encoded]
        runtime.update(
            status="loaded",
            model_id=MODEL,
            layer_zero_based=55,
            model_training=False,
            head_path=controller.path,
            answer_first_token_ids=first_ids,
            no_SAE_loaded=True,
        )
        delta = anchors["deltas"][CASE_IDS[0]]
        for phase in PHASES:
            stage = phase + "_weights"
            snapshot = (
                controller.fp32()
                if phase == PHASES[1]
                else (controller.restore() if phase == PHASES[2] else controller.snapshot())
            )
            snapshots.append({"phase": phase, **snapshot})
            if not typed_equal(snapshots[-1], asset["source_weight_snapshots"][len(snapshots) - 1]):
                weights = False
                raise ValueError("Head-only phase parameter hashes differ from source")
            for attempt in (a for a in attempts if a["phase"] == phase):
                cid, arm, alpha, seed = (
                    attempt[k] for k in ("case_id", "arm", "fraction", "random_seed")
                )
                restoration = attempt["scope"] == "source_restoration"
                source = (
                    next(c for c in asset["source_cases"] if c["case_id"] == cid)
                    if restoration
                    else all_cases[cid]
                )
                expected_state = (
                    anchors["states"][cid] if restoration else recipient_states.get(cid)
                )
                match_key = f"{cid}:{arm}"
                if restoration:
                    expected_post = (
                        fixed_replacement(expected_state, anchors["deltas"][cid], 1.0)
                        if alpha
                        else expected_state
                    )
                elif arm == "baseline":
                    expected_post = None
                elif arm == "identity":
                    expected_post = expected_state
                elif seed is None:
                    if phase == PHASES[0]:
                        frozen_posts[match_key] = fixed_replacement(expected_state, delta, alpha)
                    expected_post = frozen_posts[match_key]
                else:
                    if phase == PHASES[0]:
                        target = fixed_replacement(expected_state, delta, alpha)
                        random_post, match = match_random_norm(
                            expected_state,
                            float((target.float() - expected_state.float()).norm()),
                            seed,
                        )
                        matches[match_key] = match
                        frozen_posts[match_key] = random_post
                    if not matches[match_key]["available"]:
                        attempt["status"] = "unavailable"
                        save()
                        continue
                    expected_post = frozen_posts[match_key]
                stage = phase + "_" + arm
                row, pre, post, ids, generated, eos, logits, calls = generate_condition(
                    model,
                    processor,
                    source,
                    None if arm == "baseline" else expected_post,
                    controller.head,
                    first_ids[cid],
                )
                checked_vector(pre, torch.bfloat16)
                checked_vector(post, torch.bfloat16)
                if not restoration and phase == PHASES[0] and arm == "baseline":
                    recipient_states[cid] = pre.clone()
                    expected_state, expected_post = pre, pre
                if expected_post is None:
                    expected_post = expected_state
                exact = torch.equal(pre, expected_state) and torch.equal(post, expected_post)
                if calls != (1, 1):
                    exact = False
                if restoration and ids != source["source_prompt_token_ids"]:
                    exact = False
                if (
                    not restoration
                    and cid == CASE_IDS[3]
                    and (
                        ids != source["source_prompt_token_ids"]
                        or not torch.equal(pre, anchors["states"][cid])
                    )
                ):
                    exact = False
                token_key = f"{phase}:{cid}"
                if token_key in prompt_tokens and prompt_tokens[token_key] != ids:
                    exact = False
                if (
                    not restoration
                    and f"{PHASES[0]}:{cid}" in prompt_tokens
                    and (prompt_tokens[f"{PHASES[0]}:{cid}"] != ids)
                ):
                    exact = False
                prompt_tokens[token_key] = ids
                physical = physical and exact
                actual = post.float() - pre.float()
                valid, label = score_label(row, source)
                row.update({**attempt, "status": "completed"})
                row.update(
                    evaluation_role=ROLE,
                    primary_type=source.get("primary_type", "source_restoration"),
                    condition=source["condition"],
                    split=source.get("split", "source_development"),
                    pair_id=source.get("pair_id"),
                    template_id=source.get("template_id"),
                    semantic_group=source.get("semantic_group"),
                    known_development=True,
                    valid_complete_answer=valid,
                    evaluation_label=label,
                    designated_foil_is_behaviorally_validated_lure=False,
                    source_transfer_delta_sha256=asset["transfer_delta_sha256"],
                    h0_sha256=tensor_digest(pre),
                    observed_post_sha256=tensor_digest(post),
                    observed_actual_delta_sha256=tensor_digest(actual),
                    observed_edit_l2=float(actual.norm()),
                    requested_delta_l2=float(
                        (alpha * (anchors["deltas"][cid] if restoration else delta)).norm()
                    )
                    if seed is None
                    else float(matches[match_key]["scale"]),
                    physical_state_bit_exact=exact,
                    prefill_capture_count=calls[0],
                    applied_prefill_capture_count=calls[1],
                    first_token_logits=logits,
                    generated_token_ids=generated,
                    eos_token_ids=eos,
                    prompt_token_ids=ids,
                    effective_generation_policy=POLICY,
                    head_dtype=snapshot["head_dtype"],
                )
                key = condition_key(attempt)
                captured[key], applied[key] = pre, post
                rows.append(row)
                attempt["status"] = "completed"
                save()
                if len(rows) % 10 == 0:
                    print(f"TRANSFER {len(rows)}/{len(attempts)} {phase} {arm}", flush=True)
                if not exact:
                    raise ValueError("Actual pre/post-hook h0/replacement/token identity failed")
        technical = True
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, LookupError) as error:
        failure = {
            "stage": stage,
            "exception_type": type(error).__name__,
            "safe_exception": safe_failure_details(error),
            "source_traceback": safe_source_traceback(error),
            "exception_message_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
        }
    finally:
        if controller is not None:
            try:
                controller.restore()
            except (RuntimeError, ValueError, TypeError) as error:
                technical = False
                failure = {
                    "stage": "final_restoration",
                    "exception_type": type(error).__name__,
                    "safe_exception": safe_failure_details(error),
                }
            runtime["restoration"] = controller.restoration
        runtime.update(failure=failure, source_weight_identity_passed=weights)
        summary = summarize(
            rows,
            attempts,
            asset,
            cases,
            technical_completed=technical,
            physical_identity=physical,
            source_weights=weights,
            snapshots=snapshots,
            restoration=runtime["restoration"],
        )
        summary["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(destination / "summary.json", summary)
        stage = "complete" if technical else "technical_failure"
        save()
        if model is not None:
            del model
        clear_device_cache()
    print(
        f"DONE fixed direction transfer: {summary['status']}; {len(rows)}/{len(attempts)} "
        "generated/planned conditions",
        flush=True,
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
