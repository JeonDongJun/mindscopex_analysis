"""Prepare a bounded MAIN full24-vs-LOO physical-edit-size DEV diagnostic.

Preparation is read-only unless --apply is explicit. The same fixed48 inputs
are retained. Three fractions reduce full24 to the archived original-cat LOO
norms, not to the LOO norms of all other inputs. No numerical job is modified.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs.sae_type_intervention import (  # noqa: E402
    adaptive_feature_edit,
    additional_case_inputs,
)
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_cat_composition_20261006 as composition  # noqa: E402
from scripts import append_greedy_cat_question_cross_20261006 as cross  # noqa: E402
from scripts import append_greedy_hagendorff_transfer_20261006 as source  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    TOLERANCE,
    json_bytes,
    save_fixed,
    sha256,
    verified_payloads,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    append_only,
    remote_config,
    render_toml,
)
from scripts.append_greedy_width_transfer_20261006 import validate_matrix  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

NAME = "research_20261006_greedy_cat_main_norm_reduction"
ROLE = "posthoc_development_MAIN_norm_reduction"
FULL_ID = cross.PREFIX + "_suppress"
LOO_ID = composition.NAME
EXCLUDED_IDS = (80014, 22431, 35159)
BANK_PATH = "experiments/assets/greedy_20261006_cat_main_norm_bank.json"
AUDIT_PATH = "experiments/assets/greedy_20261006_cat_main_norm_source_audit.json"
CONFIG_PATH = "experiments/configs/" + NAME + ".toml"
LIMITATION = (
    "Posthoc DEVELOPMENT physical-edit-size diagnostic of one known original cat family. "
    "Full24 is reduced, not LOO23 increased: bounded current-recipient-positive suppression "
    "only. Each fraction is the exact archived MAIN original-cat LOO norm divided by the "
    "archived MAIN full24 norm, with no rounded ratios, reranking or target-outcome tuning. "
    "Norm matching applies ONLY to the original trap source-bridge case; other47 fixed inputs "
    "are scaled safety/conditional controls, not norm-matched LOO comparisons. All48 inputs, "
    "no-ops, output failures and missing matched-active controls remain reported. Full24 and "
    "LOO23 still differ in count, direction and feature distribution. A matched-size response "
    "difference cannot establish individually sufficient/global necessary features or a "
    "minimum causal set, independence, universal trap features or generalization. The three "
    "fractions are correlated arms, not three independent questions. Existing1% main norm "
    "gate and3% random-control gate are unchanged, and exact actual norm gaps are reported."
)
BASELINE_FIELDS = (
    "model_id", "seed", "enable_thinking", "prompt", "correct_answer", "lure_answer",
    "raw_text", "answer_label", "input_tokens", "output_tokens", "hit_max_tokens",
    "valid_complete_answer", "thinking_protocol_ok", "reasoning_tokens",
)


def completed_run(root, plan, state, identifier):
    entry = next((item for item in plan["jobs"] if item["id"] == identifier), None)
    prior = state.get("jobs", {}).get(identifier, {})
    if entry is None or prior.get("status") != "succeeded":
        raise ValueError("Every prespecified MAIN prerequisite must already have succeeded")
    if prior.get("fingerprint") != fingerprint(entry) or prior.get("config") != entry["config"]:
        raise ValueError("Completed MAIN source definition changed")
    run = source.run_directory(root, prior.get("run_dir"))
    raw = (run / "config.toml").read_bytes()
    if raw != (root / entry["config"]).read_bytes():
        raise ValueError("Archived MAIN source config differs from immutable submitted bytes")
    return run, raw, prior


def tensor_payloads(run, names):
    """Exact full-ZIP tensor bytes first; only trusted CPU weights-only loading."""
    output, hashes = {}, {}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        for name in names:
            raw = (run / "artifacts" / name).read_bytes()
            if archive.namelist().count(name) != 1 or archive.read(name) != raw:
                raise ValueError("Frozen tensor differs from its verified full artifact archive")
            hashes[name] = sha256(raw)
            output[name] = torch.load(run / "artifacts" / name,
                                      map_location="cpu", weights_only=True)
    return output, hashes


def baseline_identity(rows):
    return {row["case_id"]: {field: row[field] for field in BASELINE_FIELDS} for row in rows}


def physical_delta(own, sparse, directions, members, fraction):
    coefficients = {int(fid): value for fid, value in sparse.items()}
    replacement, active = adaptive_feature_edit(own, coefficients, directions, members, fraction)
    return replacement.float() - own.float(), active


def physical_row(values, tensors, case_id, bank_name, members, fraction):
    matches = [row for row in values["responses.json"] if row["case_id"] == case_id
               and row["source_type"] == bank_name and row["arm"] == "suppress"
               and row["fraction"] == fraction]
    if len(matches) != 1:
        raise ValueError("Expected one unique complete MAIN physical-edit source arm")
    row = matches[0]
    own = tensors["states.pt"][case_id]
    delta, active = physical_delta(own, values["sparse_activations.json"][case_id],
                                   tensors["decoder_directions.pt"], members, fraction)
    saved = tensors["edit_deltas.pt"].get(f"{bank_name}:{case_id}:{fraction}")
    if (not isinstance(saved, torch.Tensor) or not torch.equal(saved.float(), delta)
            or not math.isclose(float(delta.norm()), row["edit_l2"], rel_tol=1e-6, abs_tol=1e-6)
            or row["active_features"] != active or row["active_feature_count"] != len(active)):
        raise ValueError("Recorded MAIN norm/members differ from actual own-recipient BF16 edit")
    return row, delta


def verified_sources(root, plan, state):
    """Both full receipts and all same48 coordinates, never a best-run search."""
    root = Path(root).resolve()
    full_run, full_raw, full_state = completed_run(root, plan, state, FULL_ID)
    loo_run, loo_raw, loo_state = completed_run(root, plan, state, LOO_ID)
    # These auditors replay their exact original recipes and every required arm.
    cross.audit_run(full_run, root=root, plan=plan, state=state)
    loo_proof = composition.audit_run(loo_run, root=root, plan=plan, state=state)
    if loo_proof["matched_full24_parent"]["status"] != "matched":
        raise ValueError("MAIN LOO source must match the verified MAIN full24 parent")
    selection, bridge, anchor_proof = cross.source55_data(root, plan, state)
    anchor_run, _, _ = completed_run(root, plan, state, source.SOURCE55)
    members = [row["feature_id"] for row in selection["members"]]
    cat_id = next(row["case_id"] for row in bridge if row["condition"] == "trap")
    full, full_hashes, full_receipt = verified_payloads(full_run, cross.REQUIRED)
    loo, loo_hashes, loo_receipt = verified_payloads(loo_run, cross.REQUIRED)
    full_tensors, full_tensor_hashes = tensor_payloads(
        full_run, ("states.pt", "decoder_directions.pt", "edit_deltas.pt"))
    loo_tensors, loo_tensor_hashes = tensor_payloads(
        loo_run, ("states.pt", "decoder_directions.pt", "edit_deltas.pt"))
    anchor_tensors, anchor_tensor_hashes = tensor_payloads(
        anchor_run, ("decoder_directions.pt",))
    expected_ids = {row["case_id"] for row in full["original_cohort.json"]["cases"]}
    if (len(expected_ids) != 48 or cat_id not in expected_ids
            or full["original_cohort.json"] != loo["original_cohort.json"]
            or baseline_identity(full["baselines.json"]) != baseline_identity(loo["baselines.json"])
            or full["prompt_token_ids.json"] != loo["prompt_token_ids.json"]
            or full["sparse_activations.json"] != loo["sparse_activations.json"]
            or full["selected_features.json"]["cat24"]["members"] != selection["members"]
            or set(full_tensors["states.pt"]) != expected_ids
            or set(loo_tensors["states.pt"]) != expected_ids):
        raise ValueError("Both MAIN sources must retain same48 inputs, own coefficients and bank")
    for cid in expected_ids:
        own, other = full_tensors["states.pt"][cid], loo_tensors["states.pt"][cid]
        if (not isinstance(own, torch.Tensor) or own.dtype != torch.bfloat16
                or own.shape != (5120,) or not torch.isfinite(own).all()
                or not isinstance(other, torch.Tensor) or other.dtype != torch.bfloat16
                or other.shape != (5120,) or not torch.isfinite(other).all()
                or not torch.equal(own, other)):
            raise ValueError("MAIN full24/LOO original recipient coordinates differ")
    for fid in members:
        vector = full_tensors["decoder_directions.pt"].get(fid)
        if (not isinstance(vector, torch.Tensor) or vector.shape != (5120,)
                or not torch.isfinite(vector).all()
                or not torch.equal(vector, loo_tensors["decoder_directions.pt"].get(fid))
                or not torch.equal(vector, anchor_tensors["decoder_directions.pt"].get(fid))):
            raise ValueError("Original MAIN anchor/full24/LOO SAE decoder coordinates differ")
    full_row, _ = physical_row(full, full_tensors, cat_id, "cat24", members, 1.0)
    if (full_row["answer_label"] != "correct" or not full_row["valid_complete_answer"]
            or not full_row["thinking_protocol_ok"] or full_row["reasoning_tokens"] != 0
            or not 0 < full_row["active_feature_count"] <= 24 or full_row["edit_l2"] <= 0):
        raise ValueError("Frozen MAIN full24 cat arm lacks complete own-active correction evidence")
    references = []
    for fid in EXCLUDED_IDS:
        bank_name = f"cat24__leave_out_{fid}"
        subset = [member for member in members if member != fid]
        if [row["feature_id"] for row in loo["selected_features.json"][bank_name]["members"]] != (
                subset):
            raise ValueError("MAIN LOO bank must remain exact original24 minus one frozen ID")
        row, _ = physical_row(loo, loo_tensors, cat_id, bank_name, subset, 1.0)
        if (row["answer_label"] != "lure" or not row["valid_complete_answer"]
                or not row["thinking_protocol_ok"] or row["reasoning_tokens"] != 0
                or row["active_feature_count"] != full_row["active_feature_count"] - 1
                or row["edit_l2"] <= 0):
            raise ValueError("Frozen MAIN LOO reference lacks complete own-active lure evidence")
        fraction = row["edit_l2"] / full_row["edit_l2"]
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("Bounded MAIN norm diagnostic can only reduce full24 suppression")
        predicted, _ = physical_delta(full_tensors["states.pt"][cat_id],
                                       full["sparse_activations.json"][cat_id],
                                       full_tensors["decoder_directions.pt"], members, fraction)
        predicted_norm = float(predicted.norm())
        references.append({"excluded_feature_id": fid, "reference_source_type": bank_name,
                           "fraction": fraction, "reference_fraction": 1.0,
                           "reference_edit_l2": row["edit_l2"],
                           "source_full24_edit_l2": full_row["edit_l2"],
                           "reference_bank_feature_count": 23, "target_bank_feature_count": 24,
                           "reference_active_count": row["active_feature_count"],
                           "target_active_count": full_row["active_feature_count"],
                           "reference_raw_text": row["raw_text"],
                           "reference_archive_sha256": loo_receipt["archive_sha256"],
                           "cpu_predicted_actual_edit_l2": predicted_norm,
                           "cpu_predicted_relative_norm_gap": abs(
                               predicted_norm - row["edit_l2"]) / row["edit_l2"]})
    if len({item["fraction"] for item in references}) != 3:
        raise ValueError("Frozen three LOO references unexpectedly share a dose; do not duplicate")
    proofs = []
    for identifier, run, raw, prior, receipt, hashes, tensor_hashes in (
        (FULL_ID, full_run, full_raw, full_state, full_receipt, full_hashes, full_tensor_hashes),
        (LOO_ID, loo_run, loo_raw, loo_state, loo_receipt, loo_hashes, loo_tensor_hashes),
    ):
        proofs.append({"source_job_id": identifier, "source_job_fingerprint": prior["fingerprint"],
                       "source_run_directory": run.relative_to(root).as_posix(),
                       "source_config_sha256": sha256(raw),
                       "source_archive_sha256": receipt["archive_sha256"],
                       "source_submitted_archive_sha256": sha256((run / "source.zip").read_bytes()),
                       "source_collection_receipt_sha256": sha256(
                           (run / "collection_receipt.json").read_bytes()),
                       "source_file_sha256": {**hashes, **tensor_hashes}})
    audit = {"evaluation_role": ROLE, "sources": proofs, "anchor_source": anchor_proof,
             "anchor_decoder_file_sha256": anchor_tensor_hashes["decoder_directions.pt"],
             "case_id": cat_id, "references": references, "same48_baseline_tokens": True,
             "same48_recipient_states_and_coefficients": True, "same_original_decoder": True,
             "state_dtype": "torch.bfloat16", "post_edit_relative_norm_tolerance": TOLERANCE,
             "norm_matched_individual_cases": 1, "scaled_safety_cases": 47,
             "feature_selection_allowed": False, "feature_reranking_allowed": False,
             "target_outcome_tuning_allowed": False, "posthoc_development": True,
             "minimal_causal_set_claim": False, "global_necessity_claim": False,
             "independent_generalization": False, "interpretation_limit": LIMITATION}
    return {"selection": selection, "audit": audit, "full_values": full,
            "full_tensors": full_tensors, "asset_bytes": (root / cross.ASSET_PATH).read_bytes()}


def build_inputs(root, plan, state):
    """Pure new bank/audit/config proposal; no existing asset, outcome or queue writes."""
    root = Path(root).resolve()
    inputs = verified_sources(root, plan, state)
    audit = inputs["audit"]
    bank = {"schema_version": 1, "model_id": source.MODEL, "layer": 55,
            "sae_repo_id": source.SAE_REPO, "evaluation_role": ROLE,
            "selections": {"cat24": copy.deepcopy(inputs["selection"])},
            "source_provenance": audit, "feature_selection_allowed": False,
            "feature_reranking_allowed": False, "independent_generalization": False}
    files = {BANK_PATH: json_bytes(bank), AUDIT_PATH: json_bytes(audit)}
    references = audit["references"]
    provenance = {"cohort_path": cross.ASSET_PATH,
                  "cohort_sha256": sha256(inputs["asset_bytes"]),
                  "additional_cases_path": cross.ASSET_PATH,
                  "additional_cases_sha256": sha256(inputs["asset_bytes"]),
                  "feature_bank_path": BANK_PATH, "feature_bank_sha256": sha256(files[BANK_PATH]),
                  "source_audit_path": AUDIT_PATH, "source_audit_sha256": sha256(files[AUDIT_PATH]),
                  "evaluation_role": ROLE, "feature_selection_allowed": False,
                  "feature_reranking_allowed": False, "posthoc_development": True,
                  "source_target_system_prompt_identical": True,
                  "outcome_based_dose_tuning_allowed": False,
                  "independent_generalization": False, "minimal_causal_set_claim": False}
    config = {
        "run": {"name": NAME, "job": "sae_type_intervention"},
        "model": {"id": source.MODEL, "layer": 55, "dtype": "auto", "device_map": "auto"},
        "sae": {"repo_id": source.SAE_REPO, "operation": "suppress", "feature_bank_path": BANK_PATH,
                "fractions": [item["fraction"] for item in references],
                "random_seeds": list(cross.RANDOM_SEEDS), "random_match_attempts": 64},
        "generation": {"system_prompt": SYSTEM, "seeds": [SEED], "do_sample": False,
                       "num_beams": 1, "max_new_tokens": 64},
        "probe": {"cohort_path": cross.ASSET_PATH, "additional_cases_path": cross.ASSET_PATH,
                  "include_numeric_controls": False, "include_transfer_probes": False,
                  "evaluate_discovery": False, "discovery_requires_behavior": False,
                  "token_site": "last", "evaluation_role": ROLE,
                  "feature_selection_allowed": False},
        "norm_diagnostic": {"case_id": audit["case_id"],
                            "reference_excluded_feature_ids": list(EXCLUDED_IDS),
                            "reference_edit_l2": [r["reference_edit_l2"] for r in references],
                            "fractions": [r["fraction"] for r in references],
                            "relative_norm_tolerance": TOLERANCE,
                            "norm_matching_case_count": 1, "scaled_safety_case_count": 47,
                            "fraction_ratios_rounded": False, "LOO_norm_restoration": False,
                            "count_matched_to_LOO": False},
        "provenance": provenance, **remote_config(),
    }
    files[CONFIG_PATH] = render_toml(config).encode("utf-8")
    entry = job(NAME, CONFIG_PATH, LIMITATION, timeout=3600,
                dependencies=[source.SOURCE55, FULL_ID, LOO_ID])
    entry.update(evaluation_role=ROLE, expected_total_cases=48, expected_main_case_arms=144,
                 expected_factorial_cases=36, expected_source_bridge_cases=2,
                 expected_arithmetic_cases=10, norm_matched_individual_cases=1,
                 scaled_safety_cases=47, feature_selection_allowed=False,
                 independent_generalization=False,
                 analysis=[{"argv": ["{python}", "scripts/append_greedy_cat_main_norm_20261006.py",
                                     "--analyze-run", "{run_dir}"], "timeout_seconds": 180}])
    return files, [entry]


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Audit must target one existing repository research run")
    plan = plan if plan is not None else json.loads((root / source.QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / source.STATE_PATH).read_bytes())
    files, jobs = build_inputs(root, plan, state)
    raw_config = (run / "config.toml").read_bytes()
    if raw_config != files[CONFIG_PATH]:
        raise ValueError("Submitted norm diagnostic differs from exact source-only recipe")
    config = tomllib.loads(raw_config.decode("utf-8"))
    validate_provenance_assets(config, root)
    for relative in (BANK_PATH, AUDIT_PATH):
        if (root / relative).read_bytes() != files[relative]:
            raise ValueError("Frozen norm bank/audit changed after source-only freeze")
    values, _, receipt = verified_payloads(run, cross.REQUIRED)
    progress = values["progress.json"]
    if (values["summary.json"].get("evaluation_role") != ROLE
            or type(progress.get("completed")) is not int
            or type(progress.get("total")) is not int
            or progress["completed"] != 144 or progress["total"] != 144):
        raise ValueError("Norm diagnostic role/progress must cover exactly144 MAIN case arms")
    with zipfile.ZipFile(run / "source.zip") as archive:
        uploaded = {**files, cross.ASSET_PATH: (root / cross.ASSET_PATH).read_bytes()}
        for relative, raw in uploaded.items():
            if archive.namelist().count(relative) != 1 or archive.read(relative) != raw:
                raise ValueError("Uploaded norm diagnostic input/config bytes changed")
    asset = json.loads((root / cross.ASSET_PATH).read_bytes())
    if (values["original_cohort.json"] != asset
            or values["cohort.json"] != {**copy.deepcopy(asset), "evaluation_role": ROLE}):
        raise ValueError("Norm diagnostic must retain exactly same48 frozen source questions")
    bank = json.loads(files[BANK_PATH])
    listed, tags = additional_case_inputs(asset, existing_ids={})
    values["_receipt"] = receipt
    proof = validate_matrix(values, config, bank,
                            cases={case.case_id: case for case in listed}, metadata=tags)
    if proof["cases"] != 48 or proof["main_case_arms"] != 144:
        raise ValueError("Norm diagnostic does not cover full48 x3 fractions")
    inputs = verified_sources(root, plan, state)
    original = inputs["full_values"]
    if (baseline_identity(values["baselines.json"]) != baseline_identity(original["baselines.json"])
            or values["prompt_token_ids.json"] != original["prompt_token_ids.json"]
            or values["sparse_activations.json"] != original["sparse_activations.json"]):
        raise ValueError("Actual MAIN baseline/prompt/token/own-coefficient identity changed")
    tensors, _ = tensor_payloads(run, ("states.pt", "decoder_directions.pt", "edit_deltas.pt"))
    for cid in tags:
        actual_state = tensors["states.pt"].get(cid)
        if (not isinstance(actual_state, torch.Tensor) or actual_state.dtype != torch.bfloat16
                or actual_state.shape != (5120,) or not torch.isfinite(actual_state).all()
                or not torch.equal(actual_state, inputs["full_tensors"]["states.pt"][cid])):
            raise ValueError("Actual norm diagnostic recipient state differs from MAIN source")
    members = [r["feature_id"] for r in inputs["selection"]["members"]]
    for fid in members:
        if not torch.equal(tensors["decoder_directions.pt"].get(fid),
                           inputs["full_tensors"]["decoder_directions.pt"][fid]):
            raise ValueError("Actual norm diagnostic decoder changed from frozen original bank")
    norms = []
    cat_id = inputs["audit"]["case_id"]
    for reference in inputs["audit"]["references"]:
        fraction = reference["fraction"]
        for cid in tags:
            row, _ = physical_row(values, tensors, cid, "cat24", members, fraction)
            if (row.get("known_development") is not True
                    or type(row.get("reasoning_tokens")) is not int or row["reasoning_tokens"] < 0
                    or type(row.get("thinking_protocol_ok")) is not bool):
                raise ValueError("Norm diagnostic must retain explicit DEV/protocol metadata")
            if cid != cat_id:
                continue
            target, actual = reference["reference_edit_l2"], row["edit_l2"]
            gap = abs(actual - target) / target
            norm_ok = (gap <= TOLERANCE
                       and row["active_feature_count"] == reference["target_active_count"])
            completion_ok = (row["valid_complete_answer"] and not row["hit_max_tokens"]
                             and row["thinking_protocol_ok"] and row["reasoning_tokens"] == 0)
            norms.append({**reference, "case_id": cid, "actual_edit_l2": actual,
                          "actual_relative_norm_gap": gap, "relative_norm_tolerance": TOLERANCE,
                          "norm_gate_passed": norm_ok, "completion_gate_passed": completion_ok,
                          "effect_interpretation_allowed": norm_ok and completion_ok,
                          "target_raw_text": row["raw_text"], "target_label": row["answer_label"],
                          "count_matched_to_reference": False})
    return {"status": "passed", "evaluation_role": ROLE, **proof,
            "norm_comparisons": norms, "all_main_norm_gates_passed": all(
                row["norm_gate_passed"] for row in norms),
            "norm_matched_individual_cases": 1, "scaled_safety_cases": 47,
            "factorial_conditions": 36, "source_bridge_controls": 2, "arithmetic_controls": 10,
            "cat_semantic_families": 1, "minimal_causal_set_claim": False,
            "global_necessity_claim": False, "independent_generalization": False,
            "interpretation_limit": LIMITATION}


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    from scripts import analyze_overnight_run as analyzer

    values, _, _ = verified_payloads(Path(run_dir), cross.REQUIRED)
    result = analyzer.analyze(run_dir)
    result["MAIN_norm_reduction_audit"] = proof
    matrix = cross.question_cross_matrix(
        values["original_cohort.json"], values["baselines.json"],
        values["responses.json"], values["random_active_audit.json"])
    by_fraction = {row["fraction"]: row for row in proof["norm_comparisons"]}
    for row in matrix:
        reference = by_fraction.get(row["fraction"])
        row["norm_matching_scope"] = (
            "original_cat_only" if row["case_id"] == reference["case_id"]
            else "scaled_safety_not_LOO_norm_matched"
        ) if reference else "identity"
        if reference:
            row["reference_excluded_feature_id"] = reference["excluded_feature_id"]
    result["MAIN_norm_reduction_matrix"] = matrix
    edited = [row for row in matrix if row["arm"] == "suppress"
              and row["baseline_valid_complete"] and row["after_valid_complete"]]
    result["MAIN_norm_generic_designated_foil_rescue_signal"] = result["signals"].get(
        "development_lure_rescue_case_arms", 0)
    original_cat_rescues = [
        row for row in edited if row["report_scope"] == "source_bridge2"
        and row["norm_matching_scope"] == "original_cat_only"
        and row["baseline_label"] == "lure" and row["after_label"] == "correct"
    ]
    result["MAIN_norm_unqualified_original_cat_lure_rescue_case_arms"] = len(original_cat_rescues)
    validated_rescues = sum(
        by_fraction[row["fraction"]]["effect_interpretation_allowed"]
        for row in original_cat_rescues
    )
    result["signals"]["norm_valid_original_cat_lure_rescue_case_arms"] = validated_rescues
    result["signals"]["development_lure_rescue_case_arms"] = validated_rescues
    result["MAIN_norm_signal_interpretation"] = (
        "Raw responses/groups and all denominators are retained. Original-cat influence signals "
        "require the matching fraction's1% physical-norm gate and complete valid protocol; "
        "unqualified generic and original-cat counts are preserved separately, "
        "not validated claims."
    )
    result["signals"]["MAIN_norm_all_three_physical_gates_passed"] = int(
        proof["all_main_norm_gates_passed"])
    result["MAIN_norm_reduction_design"] = {
        "evaluation_role": ROLE, "norm_matched_individual_cases": 1, "scaled_safety_cases": 47,
        "main_case_arms": 144, "norm_comparisons": proof["norm_comparisons"],
        "independent_generalization": False, "interpretation_limit": LIMITATION}
    analyzer.atomic_json(Path(run_dir) / "analysis.json", result)
    return {"run": NAME, "audit": proof, "matrix_rows": len(matrix), "signals": result["signals"]}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / source.STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if plan.get("deadline") != state.get("deadline"):
        raise ValueError("Queue/source state deadline changed")
    files, additions = build_inputs(root, plan, state)
    proposed = append_only(plan, additions)
    if apply:
        for relative, raw in files.items():
            save_fixed(root / relative, raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during frozen source-only preparation")
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        atomic_json(queue_path, proposed)
    return {"applied": apply, "new_jobs": additions, "proposed_files": len(files),
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(proposed["jobs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / source.QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / source.STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    auditing = parser.add_mutually_exclusive_group()
    auditing.add_argument("--audit-run", type=Path)
    auditing.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analysis cannot append the queue")
    result = (audit_run(args.audit_run) if args.audit_run else
              analyze_run(args.analyze_run) if args.analyze_run else
              prepare(args.queue, state_path=args.state, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
