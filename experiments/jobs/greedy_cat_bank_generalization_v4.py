"""Frozen L55 cat bank, recipient-own SAE encoding, new-context DEV validation.

All feature IDs and alpha are fixed before new-context outcomes. Native BF16 and
FP32-head conditions share the same physically frozen recipient-specific edits.
This is NOT transfer of the original cat delta, SAE discovery, or a blind final
benchmark. The original family is tested separately from two new premise families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_response_row,
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.greedy_cat_component_precision import (  # noqa: E402
    FEATURES,
    checked_vector,
    match_norm,
    physical_norm,
    scaled_post,
)
from experiments.jobs.greedy_structural_numeric_screen_27b import observe_generate  # noqa: E402
from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    runtime_backend,
    safe_failure_details,
    safe_source_traceback,
)
from experiments.jobs.sae_precision_bridge import (  # noqa: E402
    CASE_IDS,
    MODEL,
    PHASES,
    POLICY,
    SYSTEM,
    PrecisionController,
    observe_applied_prefill,
    tensor_digest,
)
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import (  # noqa: E402
    adaptive_feature_edit,
    save_tensor,
)
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
)
from mindscopex_analysis.qwen_scope import QwenScopeSAE  # noqa: E402

JOB = "greedy_cat_bank_generalization_v4"
PREFIX = "research_20261007_greedy_cat_bank_generalization_v4_"
ROLE = "prespecified_FP64_canonical_own_encoding_cat_bank_development_validation"
ALPHA = 1.25
SEEDS = (19101, 19102, 19103)
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
SAE_REVISION = "13d4221569f7ca5d3c1e605e3e3dc95117e4807c"
SAE_FILE_SHA = "4ae6b9621e8cb28b3a4f3c0f7849c40d936026f083604370fc7de1d22565c427"
ARMS = (
    "baseline",
    "identity",
    "full24",
    "without35159",
    "same_norm_full24",
    "RD_19101",
    "RD_19102",
    "RD_19103",
)
LIMIT = (
    "Prespecified DEVELOPMENT: four new trap/clean pairs from three semantic families, "
    "including two probability variants of the previously observed cat family; two new "
    "irreversible-state families are separate. Hypothesized wrong answers are not behaviorally "
    "validated lures. Current input's positive TopK50 SAE coefficients, fixed24 IDs and alpha1.25. "
    "Alpha scales each bank's REALIZED BF16 alpha1 delta, not raw alpha*a*d and not a donor delta. "
    "Same-norm full does not match active count. RD3 seeds are controls, not independent cases. "
    "Unavailable and no-op conditions retained. Native and FP32 head results reported separately. "
    "No minimum bank, synergy, universal intuition feature or final heldout claim. Old SAE encoder "
    "bytes were not attested: pinned new checkpoint, original source baseline/state and decoder "
    "column identities are gates, not a retrospective encoder SHA proof. "
    " SAE encoding uses the original fourteen-row geometry with only the recipient "
    "row replaced: rows are independently encoded, not donor activation mixing. New inputs always "
    "use row0, original bridges retain their original row solely for numeric protocol continuity."
    " NEW numerical algorithm: FP64 encoder accumulation, FP32 preactivation then TopK50; "
    "decoder contributions are summed in fixed ascending-feature order in FP64 before BF16 "
    "unit rounding. This is NOT exact reproduction of the earlier FP32 encoding experiment. "
    " v4 explicitly passes use_cache=True to native generation; the failed v3 archive "
    "is retained as a pre-generation protocol failure, not a scientific negative result. "
    "Old source coefficients/deltas are old-proof controls only; ALL new MAIN edits, including "
    "source bridge inputs, use the current input's own canonical encoding. No tolerance is relaxed."
)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pinned_sae():
    path = hf_hub_download(repo_id=SAE_REPO, filename="layer55.sae.pt", revision=SAE_REVISION)
    if file_sha(path) != SAE_FILE_SHA:
        raise ValueError("Pinned_SAE_file_SHA_changed")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not {"W_enc", "W_dec", "b_enc", "b_dec"}.issubset(data):
        raise ValueError("Pinned_SAE_required_tensors_missing")
    sae = QwenScopeSAE(
        SAE_REPO, 55, *(data[k].float() for k in ("W_enc", "W_dec", "b_enc", "b_dec")), 50
    )
    if (sae.d_sae, sae.d_model) != (81920, 5120) or sae.W_dec.shape != (5120, 81920):
        raise ValueError("Pinned_SAE_coordinates_changed")
    receipt = {
        "repo_id": SAE_REPO,
        "revision": SAE_REVISION,
        "file_sha256": SAE_FILE_SHA,
        "tensor_sha256": {
            k: tensor_digest(getattr(sae, k).contiguous())
            for k in ("W_enc", "W_dec", "b_enc", "b_dec")
        },
    }
    return sae, receipt


def canonical_unit(h0, sparse, directions, ids):
    """Fixed-order FP64 decoder accumulation, preserving original SAE error."""
    delta = torch.zeros_like(h0, dtype=torch.float64, device="cpu")
    active = []
    for fid in sorted(set(ids)):
        coefficient = max(0.0, float(sparse.get(fid, 0.0)))
        if not math.isfinite(coefficient):
            raise ValueError("Nonfinite_SAE_coefficient")
        if coefficient:
            delta = delta - coefficient * directions[fid].double().cpu()
            active.append({"feature_id": fid, "activation": coefficient, "removed": coefficient})
    return (h0.double().cpu() + delta).bfloat16().contiguous(), active


def frozen_random_directions():
    """Producer-only fixed seeds before any outcomes; later consumed as frozen bytes."""
    result = {}
    for seed in SEEDS:
        generator = random.Random(seed)
        vector = torch.tensor([generator.gauss(0.0, 1.0) for _ in range(5120)], dtype=torch.float32)
        result[seed] = (vector / physical_norm(vector)).contiguous()
    return result


def make_posts(h0, sparse, directions, random_directions=None):
    """Freeze outcome-free own encoding physical edits, with bounded norm controls."""
    checked_vector(h0, torch.bfloat16)
    posts, receipts = {"identity": h0.clone()}, {}
    for arm, ids in (("full24", FEATURES), ("without35159", [f for f in FEATURES if f != 35159])):
        unit, active = canonical_unit(h0, sparse, directions, ids)
        delta = (unit.float() - h0.float()).contiguous()
        posts[arm] = scaled_post(h0, delta, ALPHA)
        receipts[arm] = {
            "available": True,
            "active_features": active,
            "nominal_feature_ids": list(ids),
            "alpha": ALPHA,
            "alpha1_actual_delta_sha256": tensor_digest(delta),
            "alpha1_actual_l2": physical_norm(delta),
            "actual_l2": physical_norm(posts[arm].float() - h0.float()),
        }
    full_delta = (
        canonical_unit(h0, sparse, directions, FEATURES)[0].float() - h0.float()
    ).contiguous()
    loo_norm = receipts["without35159"]["actual_l2"]
    posts["same_norm_full24"], receipts["same_norm_full24"] = match_norm(
        h0, full_delta, loo_norm, max_scale=ALPHA
    )
    receipts["same_norm_full24"].update(target_arm="without35159", active_count_matched=False)
    target = receipts["full24"]["actual_l2"]
    random_directions = (
        frozen_random_directions() if random_directions is None else random_directions
    )
    for seed in SEEDS:
        direction = checked_vector(random_directions[seed], torch.float32)
        arm = f"RD_{seed}"
        posts[arm], receipts[arm] = match_norm(
            h0, direction, target, max_scale=float(max(1.0, 2.0 * target))
        )
        receipts[arm].update(
            target_arm="full24",
            random_seed=seed,
            direction_sha256=tensor_digest(direction),
            outcomes_read=False,
            frozen_direction_bytes=True,
        )
    receipts["identity"] = {"available": True, "actual_l2": 0.0}
    return posts, receipts


def encode_own(h0, case_id, sae, anchors):
    """FP64 accumulation, FP32 preactivation then row-independent TopK50."""
    ids = anchors["encoding_reference_case_ids"]
    index = ids.index(case_id) if case_id in CASE_IDS else 0
    batch = torch.stack(
        [
            h0.double() if i == index else anchors["encoding_reference_states"][cid].double()
            for i, cid in enumerate(ids)
        ]
    )
    preactivation = (batch @ sae.W_enc.double().T + sae.b_enc.double()).float()
    values, indices = preactivation.topk(sae.top_k, dim=-1)
    selected = {
        int(f): float(a)
        for f, a in zip(indices[index].tolist(), values[index].tolist(), strict=True)
        if a > 0
    }
    if any(not math.isfinite(a) for a in selected.values()):
        raise ValueError("Nonfinite_own_SAE_coefficients")
    return selected


def row_key(phase, cid, arm):
    return f"{phase}:{cid}:{arm}"


def planned_attempts(cases):
    rows = [
        {"phase": phase, "case_id": c["case_id"], "arm": arm, "status": "not_run"}
        for phase in PHASES[:2]
        for c in cases
        for arm in ARMS
    ]
    rows += [
        {"phase": PHASES[2], "case_id": c["case_id"], "arm": arm, "status": "not_run"}
        for c in cases
        for arm in ("baseline", "identity")
    ]
    return rows


def evaluate_summary(
    rows, attempts, asset, *, completed, identity, source_bridge, source_weights, restoration
):
    lookup = {(r["phase"], r["case_id"], r["arm"]): r for r in rows}
    strata = []
    for phase in PHASES[:2]:
        for scope in sorted({c["report_scope"] for c in asset["cases"]}):
            for condition in sorted(
                {c["condition"] for c in asset["cases"] if c["report_scope"] == scope}
            ):
                cases = [
                    c
                    for c in asset["cases"]
                    if c["report_scope"] == scope and c["condition"] == condition
                ]
                for arm in ARMS[2:]:
                    paired = [
                        (
                            lookup.get((phase, c["case_id"], "baseline")),
                            lookup.get((phase, c["case_id"], arm)),
                        )
                        for c in cases
                    ]
                    available = [(b, r) for b, r in paired if b is not None and r is not None]
                    strata.append(
                        {
                            "phase": phase,
                            "report_scope": scope,
                            "condition": condition,
                            "arm": arm,
                            "planned_cases": len(cases),
                            "available_cases": len(available),
                            "baseline_correct": sum(
                                b["evaluation_label"] == "correct" for b, _ in available
                            ),
                            "intervention_correct": sum(
                                r["evaluation_label"] == "correct" for _, r in available
                            ),
                            "foil_to_correct": sum(
                                b["evaluation_label"] == "lure"
                                and r["evaluation_label"] == "correct"
                                for b, r in available
                            ),
                            "OTHER_to_correct": sum(
                                b["evaluation_label"] == "other"
                                and r["evaluation_label"] == "correct"
                                for b, r in available
                            ),
                            "correct_to_noncorrect": sum(
                                b["evaluation_label"] == "correct"
                                and r["evaluation_label"] != "correct"
                                for b, r in available
                            ),
                        }
                    )
    technical = bool(
        completed
        and all(a["status"] in {"completed", "noop_reused", "unavailable"} for a in attempts)
    )
    gate = bool(technical and identity and source_bridge and source_weights and restoration)
    return {
        "evaluation_role": ROLE,
        "technical_completed": technical,
        "new_context_gate": gate,
        "identity_passed": identity,
        "source_bridge_passed": source_bridge,
        "source_weight_identity_passed": source_weights,
        "restoration_passed": restoration,
        "n_unique_inputs": len(asset["cases"]),
        "n_new_context_cases": sum(
            c["report_scope"] not in {"source_bridge", "arithmetic"} for c in asset["cases"]
        ),
        "n_planned_conditions": len(attempts),
        "n_generated_conditions": sum(a["status"] == "completed" for a in attempts),
        "n_reused_conditions": sum(a["status"] == "noop_reused" for a in attempts),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "strata": strata,
        "interpretation_limit": LIMIT,
    }


def native_generation_kwargs():
    """Explicit policy handed to the real generate call, not only a ledger label."""
    return {"num_beams": 1, "use_cache": True}


def run(config_path, output_root):
    from scripts import prepare_cat_bank_generalization_v4_20261007 as builder

    config = load_toml(config_path)
    validated = validate_provenance_assets(config, ROOT)
    asset = json.loads((ROOT / builder.ASSET_PATH).read_bytes())
    anchors = torch.load(ROOT / builder.ANCHOR_PATH, map_location="cpu", weights_only=True)
    builder.validate_inputs(config, asset, anchors, root=ROOT)
    cases = builder.cases_for_part(asset, config["generalization"]["part"])
    asset = {**asset, "cases": cases, "part": config["generalization"]["part"]}
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_generalization_checkpoint_overwrite_forbidden")
    attempts, rows, captured, applied, states, posts, receipts, sparse, token_ids = (
        planned_attempts(cases),
        [],
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    snapshots, runtime = (
        [],
        {
            "evaluation_role": ROLE,
            "effective_generation_policy": POLICY,
            "source_weight_identity_passed": False,
            "restoration": {"passed": False},
        },
    )
    started, model, controller, completed, identity, bridge, weights, failure = (
        time.perf_counter(),
        None,
        None,
        False,
        True,
        True,
        False,
        None,
    )
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("provenance_validation.json", validated),
    ):
        atomic_json(destination / name, value)
    save_tensor(anchors, destination / "source_anchors.pt")

    def checkpoint(stage):
        for name, value in (
            ("response_ledger.json", rows),
            ("attempt_ledger.json", attempts),
            ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
            ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
            ("runtime.json", runtime),
            ("phase_weight_snapshots.json", snapshots),
            ("prompt_token_ids.json", token_ids),
            ("sparse_activations.json", sparse),
            ("control_receipts.json", receipts),
        ):
            atomic_json(destination / name, value)
        save_tensor(captured, destination / "captured_states.pt")
        save_tensor(applied, destination / "applied_states.pt")
        save_tensor(states, destination / "states.pt")
        save_tensor(posts, destination / "frozen_posts.pt")
        atomic_json(
            destination / "progress.json",
            {
                "stage": stage,
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "total": len(attempts),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    def generate(case, phase, arm, post=None):
        nonlocal identity, bridge
        cid = case["case_id"]
        item = LureCase(
            cid, case["condition"], case["prompt"], case["correct_answer"], case["lure_answer"]
        )
        prepared = prepare_qwen_inputs(
            tokenizer,
            item.prompt,
            system_prompt=SYSTEM,
            enable_thinking=False,
            use_chat_template=True,
        )
        ids = prepared["input_ids"][0].tolist()
        with (
            torch.inference_mode(),
            prefill_state_hook(
                model,
                [55],
                prompt_length=len(ids),
                replacements=None if post is None else {55: post},
            ) as trace,
            observe_applied_prefill(model, prompt_length=len(ids)) as observed,
            observe_generate(model, ids, False) as generated,
        ):
            row = numeric_response_row(
                generate_qwen_text_response(
                    model,
                    tokenizer,
                    item,
                    model_id=MODEL,
                    enable_thinking=False,
                    system_prompt=SYSTEM,
                    max_new_tokens=64,
                    do_sample=False,
                    seed=42,
                    generation_kwargs=native_generation_kwargs(),
                )
            )
        pre, after = (
            checked_vector(trace.vectors[55], torch.bfloat16),
            checked_vector(observed["state"], torch.bfloat16),
        )
        k = row_key(phase, cid, arm)
        token_ids[k] = ids
        expected = pre if post is None else post
        exact = torch.equal(after, expected) and (
            cid not in states or torch.equal(pre, states[cid])
        )
        identity = identity and exact
        valid = bool(
            strict_numeric_output(row["raw_text"])
            and not row["hit_max_tokens"]
            and row["thinking_protocol_ok"]
            and row["reasoning_tokens"] == 0
        )
        row.update(
            phase=phase,
            arm=arm,
            condition_key=k,
            report_scope=case["report_scope"],
            semantic_group=case["semantic_group"],
            pair_id=case.get("pair_id"),
            effective_generation_policy=POLICY,
            evaluation_role=ROLE,
            valid_complete_answer=valid,
            evaluation_label=strict_numeric_label(
                row["raw_text"], item.correct_answer, item.lure_answer
            )
            if valid
            else "truncated"
            if row["hit_max_tokens"]
            else "invalid",
            actual_edit_l2=physical_norm(after.float() - pre.float()),
            h0_sha256=tensor_digest(pre),
            observed_post_sha256=tensor_digest(after),
            actual_delta_sha256=tensor_digest(after.float() - pre.float()),
            source_h0_bit_exact=exact,
            prefill_capture_count=trace.calls[55],
            generated_token_ids=generated["generated_token_ids"],
            applied_prefill_capture_count=observed["calls"],
            generation_reused_noop=False,
            actual_capture_calls_this_condition=1,
            reused_from_condition_key=None,
        )
        captured[k], applied[k] = pre, after
        if case["report_scope"] == "source_bridge":
            if ids != case["source_prompt_token_ids"] or not torch.equal(
                pre, anchors["states"][cid]
            ):
                bridge = False
                raise ValueError("Original_source_bridge_tokens_or_h0_changed")
            if (
                phase == PHASES[0]
                and arm == "baseline"
                and row["raw_text"] != case["source_raw_text"]
            ):
                bridge = False
                raise ValueError("Original_source_bridge_baseline_output_changed")
        if not exact:
            raise ValueError("Actual_recipient_or_applied_state_changed")
        return row, pre

    try:
        model, tokenizer = load_qwen_text_generation_model(
            MODEL, dtype="bfloat16", device_map="auto"
        )
        model.eval()
        model.requires_grad_(False)
        controller = PrecisionController(model)
        weights = typed_equal(controller.original, asset["source_weight_snapshot"])
        if not weights:
            raise ValueError("Original_named_head_and_trunk_SHA_changed")
        runtime.update(
            model_id=MODEL,
            model_revision=getattr(model.config, "_commit_hash", None),
            layer_zero_based=55,
            head_path=controller.path,
            backend=runtime_backend(model),
            model_training=model.training,
            source_weight_identity_passed=True,
            SAE_encoding_protocol={
                "device": "cpu",
                "accumulation_dtype": "torch.float64",
                "coefficient_dtype": "torch.float32",
                "batch_rows": 14,
                "new_case_row": 0,
                "bridge_row": "original_reference_index",
                "TF32_applicable": False,
            },
            current_CUDA_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            current_float32_matmul_precision=torch.get_float32_matmul_precision(),
        )
        sae, sae_receipt = load_pinned_sae()
        atomic_json(destination / "sae_checkpoint_receipt.json", sae_receipt)
        sae.W_enc = sae.W_enc.double()
        sae.b_enc = sae.b_enc.double()
        directions = {f: sae.W_dec[:, f].float().contiguous().clone() for f in FEATURES}
        if any(not torch.equal(directions[f], anchors["directions"][f]) for f in FEATURES):
            bridge = False
            raise ValueError("Pinned_SAE_decoder_columns_differ_from_source")
        save_tensor(directions, destination / "decoder_directions.pt")
        snapshots.append({"phase": PHASES[0], **controller.snapshot()})
        old_new_delta_comparison = {}
        # Source bridges precede new inputs. Padding remains independent by row;
        # accumulation precision is explicitly changed from the old experiment.
        for case in cases:
            cid = case["case_id"]
            row, h0 = generate(case, PHASES[0], "baseline")
            rows.append(row)
            next(
                a
                for a in attempts
                if a["phase"] == PHASES[0] and a["case_id"] == cid and a["arm"] == "baseline"
            )["status"] = "completed"
            states[cid] = h0
            with torch.inference_mode():
                coefficients = encode_own(h0, cid, sae, anchors)
            sparse[cid] = coefficients
            if case["report_scope"] == "source_bridge":
                old_unit, _ = adaptive_feature_edit(
                    h0, anchors["archived_coefficients"][cid], directions, FEATURES, 1.0
                )
                if not torch.equal(old_unit.float() - h0.float(), anchors["unit_deltas"][cid]):
                    bridge = False
                    raise ValueError("Archived_source_coefficient_decoder_physical_proof_changed")
                new_unit, _ = canonical_unit(h0, coefficients, directions, FEATURES)
                new_delta, old_delta = new_unit.float() - h0.float(), anchors["unit_deltas"][cid]
                old_new_delta_comparison[cid] = {
                    "physical_delta_bit_exact": torch.equal(old_delta, new_delta),
                    "different_coordinates": int((old_delta != new_delta).sum()),
                    "difference_l2": physical_norm(new_delta - old_delta),
                    "old_l2": physical_norm(old_delta),
                    "new_l2": physical_norm(new_delta),
                    "is_algorithm_continuity_not_replication_gate": True,
                }
                atomic_json(destination / "old_new_delta_comparison.json", old_new_delta_comparison)
            posts[cid], receipts[cid] = make_posts(
                h0, coefficients, directions, anchors["RD_directions"]
            )
            checkpoint("baseline_encode")
        del sae
        clear_device_cache()
        lookup = {(r["phase"], r["case_id"], r["arm"]): r for r in rows}
        for phase in PHASES:
            if phase == PHASES[1]:
                snapshots.append({"phase": phase, **controller.fp32()})
            elif phase == PHASES[2]:
                snapshots.append({"phase": phase, **controller.restore()})
            cache = {}
            for attempt in [
                a for a in attempts if a["phase"] == phase and a["status"] == "not_run"
            ]:
                cid, arm = attempt["case_id"], attempt["arm"]
                case = next(c for c in cases if c["case_id"] == cid)
                if arm == "baseline":
                    row, _ = generate(case, phase, arm)
                else:
                    post, receipt = posts[cid][arm], receipts[cid][arm]
                    attempt["control_geometry"] = receipt
                    if not receipt["available"]:
                        attempt["status"] = "unavailable"
                        checkpoint(phase)
                        continue
                    cache_key = (cid, tensor_digest(post))
                    # Identity is always a physical generation, never a shortcut.
                    reused = cache.get(cache_key) if arm not in {"identity", "full24"} else None
                    if reused is not None:
                        row = {
                            **reused,
                            "arm": arm,
                            "condition_key": row_key(phase, cid, arm),
                            "generation_reused_noop": True,
                            "actual_capture_calls_this_condition": 0,
                            "reused_from_condition_key": reused["condition_key"],
                        }
                        captured[row["condition_key"]] = captured[reused["condition_key"]]
                        applied[row["condition_key"]] = applied[reused["condition_key"]]
                    else:
                        row, _ = generate(case, phase, arm, post)
                        cache.setdefault(cache_key, row)
                    row["control_geometry"] = receipt
                if arm == "identity":
                    baseline = lookup[(phase, cid, "baseline")]
                    if any(
                        not typed_equal(row[f], baseline[f])
                        for f in (
                            "raw_text",
                            "generated_token_ids",
                            "h0_sha256",
                            "observed_post_sha256",
                        )
                    ):
                        identity = False
                        raise ValueError("Physical_identity_raw_tokens_or_state_changed")
                if (
                    cid == CASE_IDS[0]
                    and arm == "full24"
                    and phase in PHASES[:2]
                    and row["evaluation_label"] != "correct"
                ):
                    bridge = False
                    raise ValueError("Canonical_known_cat_MAIN_smoke_did_not_correct_answer")
                if phase == PHASES[2]:
                    initial = lookup[(PHASES[0], cid, arm)]
                    if any(
                        not typed_equal(row[f], initial[f])
                        for f in (
                            "raw_text",
                            "generated_token_ids",
                            "h0_sha256",
                            "observed_post_sha256",
                        )
                    ):
                        identity = False
                        raise ValueError("Restored_BF16_condition_output_changed")
                rows.append(row)
                lookup[(phase, cid, arm)] = row
                attempt["status"] = "noop_reused" if row["generation_reused_noop"] else "completed"
                checkpoint(phase)
        completed = True
    except BaseException as error:
        failure = {
            "details": safe_failure_details(error),
            "source_traceback": safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime["restoration"] = controller.restoration
        runtime.update(elapsed_seconds=time.perf_counter() - started, failure=failure)
        checkpoint("complete" if completed else "failed")
        atomic_json(
            destination / "summary.json",
            evaluate_summary(
                rows,
                attempts,
                asset,
                completed=completed,
                identity=identity,
                source_bridge=bridge,
                source_weights=weights,
                restoration=runtime["restoration"]["passed"],
            ),
        )
        if model is not None:
            del model
        clear_device_cache()
    print(f"DONE {config['run']['name']}: {len(rows)} conditions", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()

