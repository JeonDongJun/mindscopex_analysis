"""Prepare protocol-matched MAIN LOO3 diagnostics from observed LEGACY evidence.

No pair/triple/complement experiments are launched by this proposal. The three
observed leave-one-out failures are posthoc DEV candidates, not globally needed
features or a minimum causal set. Default preparation and audit are read-only;
only --apply writes new immutable inputs and appends this new job.
"""

from __future__ import annotations

import argparse
import copy
import json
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

from experiments.jobs.sae_type_intervention import additional_case_inputs  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from scripts import append_greedy_cat_question_cross_20261006 as cross  # noqa: E402
from scripts import append_greedy_hagendorff_transfer_20261006 as source  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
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

ROLE = "posthoc_development_protocol_matched_loo"
NAME = "research_20261006_greedy_cat_main_loo3"
PARENT_ID = cross.PREFIX + "_suppress"
BANK_PATH = "experiments/assets/greedy_20261006_cat_main_loo3_bank.json"
AUDIT_PATH = "experiments/assets/greedy_20261006_cat_main_loo3_source_audit.json"
CONFIG_PATH = "experiments/configs/" + NAME + ".toml"
EXPECTED_IDS = frozenset((80014, 35159, 22431))
LEGACY_SYSTEM = (
    "Give the final answer as exactly one number. "
    "Do not include units, words, labels, or explanation."
)
LEGACY_RUNS = (
    "results/runs/20261006-093654_research_20261006_greedy_l55_top24_decompose",
    "results/runs/20261006-102055_research_20261006_greedy_cat_remaining_chunk01",
    "results/runs/20261006-102111_research_20261006_greedy_cat_remaining_chunk02",
)
LEGACY_REQUIRED = (*cross.REQUIRED, "case_selection.json", "group_summary.json")
LIMITATION = (
    "Posthoc DEVELOPMENT protocol-matched leave-one-out diagnostic of one known cat family. "
    "Candidate IDs are the observed LEGACY full24-context LOO failures, not new MAIN-source "
    "discoveries, individually sufficient features or a minimum causal set. LEGACY discovery "
    "SYSTEM and final-answer instruction suffix change to MAIN explicitly. All48 frozen "
    "question-cross conditions "
    "remain: factorial36 from one family, original source bridge2 and arithmetic10 separate; "
    "release-probability questions are retrieval controls and their designated alternate "
    "numbers are not behaviorally validated lure answers. Each recipient's own positive "
    "coefficients only; random directions and available other-active comparisons are norm-"
    "matched, with missing comparisons explicit. LOO23 changes composition AND physical "
    "edit norm relative to full24. No independent confirmation, generalization, universal "
    "trap feature, synergy, global necessity or minimum-set claim."
)


def _case_metadata(baselines):
    cases = {row["case_id"]: LureCase(
        case_id=row["case_id"], family=row["family"], prompt=row["prompt"],
        correct_answer=row["correct_answer"], lure_answer=row["lure_answer"],
        condition=row["condition"],
    ) for row in baselines}
    metadata = {row["case_id"]: {key: row[key] for key in (
        "target_type", "semantic_group", "split", "condition", "dataset")}
        for row in baselines}
    return cases, metadata


def legacy_evidence(root, selection, bridge):
    """Verify all24 single/LOO arms from three exact full archived LEGACY runs."""
    root = Path(root).resolve()
    members = selection["members"]
    member_ids = [member["feature_id"] for member in members]
    if len(member_ids) != 24 or len(set(member_ids)) != 24:
        raise ValueError("MAIN anchor must supply its original ordered cat24 selection")
    cat = next(row for row in bridge if row["condition"] == "trap")
    main_suffix = "Give one number only.\nAnswer:"
    legacy_suffix = "Answer with a single number.\nAnswer:"
    if not cat["prompt"].endswith(main_suffix):
        raise ValueError("MAIN source bridge no longer uses its frozen final-answer instruction")
    legacy_prompt = cat["prompt"].removesuffix(main_suffix) + legacy_suffix
    candidate_rows, single_rows, proofs = {}, {}, []
    previous_baselines = previous_tokens = None
    full = None
    for index, relative in enumerate(LEGACY_RUNS):
        run = (root / relative).resolve()
        if not run.is_relative_to(root / "results/runs"):
            raise ValueError("Legacy decomposition must remain an exact local research run")
        values, hashes, receipt = verified_payloads(run, LEGACY_REQUIRED)
        config_bytes = (run / "config.toml").read_bytes()
        config = tomllib.loads(config_bytes.decode("utf-8"))
        if (config["generation"].get("system_prompt") != LEGACY_SYSTEM
                or config["generation"].get("max_new_tokens") != 64
                or config["generation"].get("seeds") != [SEED]
                or config["generation"].get("do_sample") is not False
                or config["generation"].get("num_beams") != 1
                or config["sae"].get("operation", "suppress") != "suppress"):
            raise ValueError("LEGACY source protocol changed; never advertise MAIN LOO evidence")
        bank_path = config["sae"]["feature_bank_path"]
        bank_bytes = (root / bank_path).read_bytes()
        bank = json.loads(bank_bytes)
        subset = member_ids[index * 8:(index + 1) * 8]
        expected_banks = {"cat24": member_ids} if index == 0 else {}
        for fid in subset:
            expected_banks[f"cat24__single_{fid}"] = [fid]
            expected_banks[f"cat24__leave_out_{fid}"] = [old for old in member_ids if old != fid]
        if (bank.get("model_id") != source.MODEL or bank.get("layer") != 55
                or bank.get("sae_repo_id") != source.SAE_REPO
                or set(bank["selections"]) != set(expected_banks)
                or any([m["feature_id"] for m in bank["selections"][name]["members"]] != ids
                       for name, ids in expected_banks.items())):
            raise ValueError("LEGACY bank does not cover exactly its original ordered components")
        validated = validate_provenance_assets(config, root)
        with zipfile.ZipFile(run / "source.zip") as archive:
            if archive.read(bank_path) != bank_bytes:
                raise ValueError("LEGACY submitted bank differs from actual archived source")
            for item in validated.values():
                path = Path(item["path"])
                if not path.is_relative_to(root) or sha256(
                    archive.read(path.relative_to(root).as_posix())
                ) != item["sha256"]:
                    raise ValueError("LEGACY submitted frozen provenance changed")
        baselines = values["baselines.json"]
        cases, tags = _case_metadata(baselines)
        values["_receipt"] = receipt
        matrix = validate_matrix(values, config, bank, cases=cases, metadata=tags)
        expected_case_ids = values["case_selection.json"]["selection"]["case_ids"]
        if (len(baselines) != 11 or set(cases) != set(expected_case_ids)
                or values["case_selection.json"].get("selected_case_ids") != expected_case_ids
                or values["feature_bank_source.json"] != {"path": bank_path, "bank": bank}):
            raise ValueError("LEGACY source must retain its complete original11 inventory")
        comparable = {row["case_id"]: {key: row[key] for key in (
            "prompt", "correct_answer", "lure_answer", "raw_text", "answer_label",
            "input_tokens", "output_tokens", "hit_max_tokens", "seed", "family",
            "semantic_group", "condition", "target_type", "dataset")}
            for row in baselines}
        if (previous_baselines is not None and comparable != previous_baselines
                or previous_tokens is not None
                and values["prompt_token_ids.json"] != previous_tokens):
            raise ValueError("LEGACY decomposition branches have different source inputs/baselines")
        previous_baselines, previous_tokens = comparable, values["prompt_token_ids.json"]
        baseline = next(row for row in baselines if row["case_id"] == cat["case_id"])
        if (any(baseline[key] != cat[key] for key in (
                "correct_answer", "lure_answer", "raw_text"))
                or baseline["prompt"] != legacy_prompt
                or baseline["answer_label"] != "lure" or baseline["correct_answer"] != "0"
                or baseline["lure_answer"] != "50" or baseline.get("condition") != "trap"
                or baseline.get("semantic_group") != "already_dead_cat"):
            raise ValueError("LEGACY cat facts/raw/labels or its known instruction suffix changed")
        main_rows = [row for row in values["responses.json"]
                     if row["case_id"] == cat["case_id"] and row["arm"] == "suppress"
                     and row["fraction"] == 1.0]
        if len(main_rows) != len(expected_banks):
            raise ValueError("Every observed single/LOO alpha1 arm must be unique and present")
        for row in main_rows:
            if (row["valid_complete_answer"] is not True or row["thinking_protocol_ok"] is not True
                    or row["hit_max_tokens"] or row["reasoning_tokens"] != 0):
                raise ValueError("Candidate evidence requires complete strict nonreasoning answers")
            evidence = {"source_run_directory": relative, "source_type": row["source_type"],
                        "case_id": row["case_id"], "raw_text": row["raw_text"],
                        "answer_label": row["answer_label"], "edit_l2": row["edit_l2"],
                        "active_feature_count": row["active_feature_count"]}
            if row["source_type"] == "cat24":
                full = evidence
            else:
                kind, fid = row["source_type"].removeprefix("cat24__").rsplit("_", 1)
                ledger = single_rows if kind == "single" else candidate_rows
                if int(fid) in ledger:
                    raise ValueError("Repeated observed component evidence")
                ledger[int(fid)] = evidence
        proofs.append({"source_run_directory": relative, "source_job_id": config["run"]["name"],
                       "source_archive_sha256": receipt["archive_sha256"],
                       "source_config_sha256": sha256(config_bytes),
                       "source_bank_sha256": sha256(bank_bytes), "source_file_sha256": hashes,
                       "source_system_prompt": LEGACY_SYSTEM, "matrix_audit": matrix})
    candidates = [fid for fid in member_ids
                  if candidate_rows.get(fid, {}).get("answer_label") == "lure"]
    if (set(single_rows) != set(member_ids) or set(candidate_rows) != set(member_ids)
            or set(candidates) != EXPECTED_IDS or full is None
            or full["answer_label"] != "correct" or full["active_feature_count"] != 24
            or any(row["answer_label"] != "lure" or row["active_feature_count"] != 1
                   for row in single_rows.values())
            or any(row["answer_label"] not in {"correct", "lure"}
                   or row["active_feature_count"] != 23 for row in candidate_rows.values())):
        raise ValueError("Observed24 single/LOO evidence does not support exactly LOO3 candidates")
    return {"candidate_ids": candidates, "member_ids": member_ids, "runs": proofs,
            "cat_case_id": cat["case_id"], "full24_alpha1": full,
            "single_alpha1": {str(fid): single_rows[fid] for fid in member_ids},
            "loo_alpha1": {str(fid): candidate_rows[fid] for fid in member_ids},
            "source_system_prompt": LEGACY_SYSTEM, "source_target_system_prompt_identical": False,
            "source_target_case_prompt_identical": False,
            "source_MAIN_answer_instruction_suffix_change": True,
            "legacy_cat_prompt": legacy_prompt, "MAIN_cat_prompt": cat["prompt"],
            "legacy_cat_prompt_sha256": sha256(legacy_prompt.encode()),
            "MAIN_cat_prompt_sha256": sha256(cat["prompt"].encode()),
            "interpretation": "LEGACY full24-context failures; norm-confounded; one DEV cat.",
            "minimal_causal_set_claim": False, "global_necessity_claim": False}


def deferred_composition(member_ids, candidate_ids):
    """Design only; deliberately absent from execution selections and queue."""
    recipes = {f"pair_{a}_{b}": [a, b] for index, a in enumerate(candidate_ids)
               for b in candidate_ids[index + 1:]}
    recipes["candidate_triple"] = list(candidate_ids)
    recipes["complement21"] = [fid for fid in member_ids if fid not in candidate_ids]
    return {"recipes": recipes, "implementation_state": "design_only_not_queued",
            "release_requires": ["MAIN protocol-matched LOO review",
                                 "validated output sensitivity"],
            "minimal_causal_set_claim": False, "independent_generalization": False}


def source_only_inputs(root, plan, state):
    root = Path(root).resolve()
    selection, bridge, main_proof = cross.source55_data(root, plan, state)
    legacy = legacy_evidence(root, selection, bridge)
    asset_bytes = (root / cross.ASSET_PATH).read_bytes()
    asset = cross.diagnostic_asset(bridge)
    if asset_bytes != json_bytes(asset):
        raise ValueError("Frozen question-cross48 bytes changed; do not rewrite queued inputs")
    parent = next((entry for entry in plan["jobs"] if entry["id"] == PARENT_ID), None)
    if parent is None:
        raise ValueError("Prespecified full24 question-cross parent must already be registered")
    parent_config_bytes = (root / parent["config"]).read_bytes()
    parent_config = tomllib.loads(parent_config_bytes.decode())
    expected_generation = {"system_prompt": SYSTEM, "seeds": [SEED], "do_sample": False,
                           "num_beams": 1, "max_new_tokens": 64}
    parent_bank_bytes = (root / cross.BANK_PATH).read_bytes()
    parent_bank = json.loads(parent_bank_bytes)
    if (not source.typed_equal(parent_config["generation"], expected_generation)
            or parent_config["model"].get("id") != source.MODEL
            or parent_config["model"].get("layer") != 55
            or parent_config["sae"].get("repo_id") != source.SAE_REPO
            or parent_config["sae"].get("operation") != "suppress"
            or parent_config["sae"].get("feature_bank_path") != cross.BANK_PATH
            or parent_config["provenance"].get("feature_bank_sha256") != sha256(parent_bank_bytes)
            or parent_bank.get("selections") != {"cat24": selection}
            or parent_config["probe"].get("cohort_path") != cross.ASSET_PATH
            or parent_config["probe"].get("additional_cases_path") != cross.ASSET_PATH
            or parent_config["provenance"].get("cohort_sha256") != sha256(asset_bytes)):
        raise ValueError("Registered full24 parent changed MAIN or the shared48 input corpus")
    return {"selection": selection, "bridge": bridge, "main_proof": main_proof,
            "legacy": legacy, "asset": asset, "asset_bytes": asset_bytes,
            "parent_job_id": PARENT_ID, "parent_config_sha256": sha256(parent_config_bytes)}


def build_inputs(root, plan, state):
    """Use source evidence only, even if the target parent is pending or completed."""
    inputs = source_only_inputs(root, plan, state)
    legacy, selection = inputs["legacy"], inputs["selection"]
    audit = {"evaluation_role": ROLE, "legacy_evidence": legacy,
             "MAIN_anchor_provenance": inputs["main_proof"],
             "source_legacy_target_MAIN_system_change": True,
             "cohort_path": cross.ASSET_PATH, "cohort_sha256": sha256(inputs["asset_bytes"]),
             "parent_job_id": PARENT_ID, "parent_config_sha256": inputs["parent_config_sha256"],
             "target_outcomes_read_for_selection": False,
             "deferred_composition_design": deferred_composition(
                 legacy["member_ids"], legacy["candidate_ids"]), "interpretation_limit": LIMITATION}
    selections = {f"cat24__leave_out_{fid}": {
        "source_type": f"cat24__leave_out_{fid}", "parent_type": "premise",
        "refinement_kind": "leave_out", "target_feature_id": fid,
        "ignored_fixed_source_coefficients": True,
        "members": [copy.deepcopy(member) for member in selection["members"]
                    if member["feature_id"] != fid],
        "posthoc_source_selection": True, "source_system_protocol": "LEGACY",
    } for fid in legacy["candidate_ids"]}
    bank = {"schema_version": 1, "model_id": source.MODEL, "layer": 55,
            "sae_repo_id": source.SAE_REPO, "evaluation_role": ROLE, "selections": selections,
            "source_provenance": audit, "independent_generalization": False,
            "feature_selection_allowed": False, "target_outcome_selection_allowed": False,
            "posthoc_source_selection": True, "feature_reranking_allowed": False,
            "selection_note": LIMITATION}
    files = {BANK_PATH: json_bytes(bank), AUDIT_PATH: json_bytes(audit)}
    provenance = {**inputs["main_proof"], "cohort_path": cross.ASSET_PATH,
                  "cohort_sha256": sha256(inputs["asset_bytes"]),
                  "additional_cases_path": cross.ASSET_PATH,
                  "additional_cases_sha256": sha256(inputs["asset_bytes"]),
                  "feature_bank_path": BANK_PATH, "feature_bank_sha256": sha256(files[BANK_PATH]),
                  "source_audit_path": AUDIT_PATH, "source_audit_sha256": sha256(files[AUDIT_PATH]),
                  "evaluation_role": ROLE, "source_legacy_target_MAIN_system_change": True,
                  "source_target_system_prompt_identical": False,
                  "MAIN_anchor_target_system_prompt_identical": True,
                  "LOO_source_system_prompt_identical_to_target": False,
                  "posthoc_development_candidates": True, "new_MAIN_LOO_source_claim": False,
                  "feature_selection_allowed": False,
                  "target_outcomes_read_for_selection": False, "feature_reranking_allowed": False,
                  "independent_generalization": False, "minimal_causal_set_claim": False}
    config = {"run": {"name": NAME, "job": "sae_type_intervention"},
              "model": {"id": source.MODEL, "layer": 55, "dtype": "auto", "device_map": "auto"},
              "sae": {"repo_id": source.SAE_REPO, "operation": "suppress",
                      "feature_bank_path": BANK_PATH, "fractions": list(cross.FRACTIONS),
                      "random_seeds": list(cross.RANDOM_SEEDS), "random_match_attempts": 64},
              "generation": {"system_prompt": SYSTEM, "seeds": [SEED], "do_sample": False,
                             "num_beams": 1, "max_new_tokens": 64},
              "probe": {"cohort_path": cross.ASSET_PATH, "additional_cases_path": cross.ASSET_PATH,
                        "include_numeric_controls": False, "include_transfer_probes": False,
                        "evaluate_discovery": False, "discovery_requires_behavior": False,
                        "token_site": "last", "evaluation_role": ROLE,
                        "feature_selection_allowed": False},
              "diagnostic": {"factorial_conditions": 36, "source_bridge_controls": 2,
                             "arithmetic_controls": 10, "cat_semantic_families": 1,
                             "fixed_banks_all_cases": True, "LOO_banks": 3,
                             "composition_and_norm_confounded": True,
                             "pair_triple_complement_execution_allowed": False},
              "provenance": provenance, **remote_config()}
    files[CONFIG_PATH] = render_toml(config).encode("utf-8")
    entry = job(NAME, CONFIG_PATH, LIMITATION, timeout=3600, dependencies=[source.SOURCE55])
    entry.update(evaluation_role=ROLE, expected_total_cases=48, expected_factorial_cases=36,
                 expected_source_bridge_cases=2, expected_arithmetic_cases=10,
                 expected_main_case_arms=288, frozen_LOO_candidates=legacy["candidate_ids"],
                 source_legacy_target_MAIN_system_change=True, independent_generalization=False,
                 analysis=[{"argv": ["{python}",
                                     "scripts/append_greedy_cat_composition_20261006.py",
                                     "--analyze-run", "{run_dir}"], "timeout_seconds": 180}])
    return files, [entry]


def compare_parent(root, plan, state, baselines, tokens):
    """Compare a completed full24 parent without using outcomes to select banks."""
    prior = state.get("jobs", {}).get(PARENT_ID, {})
    if prior.get("status") != "succeeded":
        return {"status": "unavailable", "parent_status": prior.get("status", "unregistered"),
                "source_outcome_selection": False}
    run = source.run_directory(root, prior["run_dir"])
    cross.audit_run(run, root=root, plan=plan, state=state)
    values, _, receipt = verified_payloads(run, cross.REQUIRED)
    fields = ("model_id", "seed", "enable_thinking", "prompt", "correct_answer", "lure_answer",
              "raw_text", "answer_label", "input_tokens", "output_tokens", "hit_max_tokens",
              "valid_complete_answer", "thinking_protocol_ok", "reasoning_tokens")
    original = {row["case_id"]: {key: row[key] for key in fields}
                for row in values["baselines.json"]}
    current = {row["case_id"]: {key: row[key] for key in fields} for row in baselines}
    if current != original or tokens != values["prompt_token_ids.json"]:
        raise ValueError("LOO MAIN baselines/tokens differ from the frozen full24 MAIN parent")
    return {"status": "matched", "cases": 48, "parent_run_directory": str(run),
            "parent_archive_sha256": receipt["archive_sha256"],
            "prompt_token_and_raw_baseline_identity": True, "source_outcome_selection": False}


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    plan = plan if plan is not None else json.loads((root / source.QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / source.STATE_PATH).read_bytes())
    files, entries = build_inputs(root, plan, state)
    config_bytes = (run / "config.toml").read_bytes()
    config = tomllib.loads(config_bytes.decode())
    if config_bytes != files[CONFIG_PATH]:
        raise ValueError("Submitted MAIN LOO3 config differs from frozen source-only recipe")
    validate_provenance_assets(config, root)
    for relative in (BANK_PATH, AUDIT_PATH):
        if (root / relative).read_bytes() != files[relative]:
            raise ValueError("Frozen MAIN LOO3 bank/source evidence changed")
    values, _, receipt = verified_payloads(run, cross.REQUIRED)
    asset = json.loads((root / cross.ASSET_PATH).read_bytes())
    bank = json.loads(files[BANK_PATH])
    with zipfile.ZipFile(run / "source.zip") as archive:
        for relative, raw in {**files, cross.ASSET_PATH: json_bytes(asset)}.items():
            if archive.namelist().count(relative) != 1 or archive.read(relative) != raw:
                raise ValueError("Uploaded MAIN LOO3 source/config/shared corpus bytes changed")
    cohort = {**copy.deepcopy(asset), "evaluation_role": ROLE}
    if (values["original_cohort.json"] != asset or values["cohort.json"] != cohort
            or values["summary.json"].get("evaluation_role") != ROLE):
        raise ValueError("MAIN LOO3 target must retain exactly the original frozen48 cases")
    listed, tags = additional_case_inputs(asset, existing_ids={})
    cases = {case.case_id: case for case in listed}
    values["_receipt"] = receipt
    proof = validate_matrix(values, config, bank, cases=cases, metadata=tags)
    if proof["cases"] != 48 or proof["main_case_arms"] != 288:
        raise ValueError("MAIN LOO3 denominator differs from3 banks x48 x2 fractions")
    for row in values["baselines.json"] + values["responses.json"]:
        if (row.get("known_development") is not True
                or type(row.get("reasoning_tokens")) is not int or row["reasoning_tokens"] < 0
                or type(row.get("thinking_protocol_ok")) is not bool):
            raise ValueError("MAIN LOO3 must retain explicit known-DEV protocol metadata")
    parent = compare_parent(root, plan, state, values["baselines.json"],
                            values["prompt_token_ids.json"])
    return {"status": "passed", "evaluation_role": ROLE, **proof,
            "factorial_conditions": 36, "source_bridge_controls": 2, "arithmetic_controls": 10,
            "cat_semantic_families": 1, "matched_full24_parent": parent,
            "source_legacy_target_MAIN_system_change": True,
            "baseline_truncated": sum(row["hit_max_tokens"] for row in values["baselines.json"]),
            "intervention_truncated": sum(row["hit_max_tokens"]
                                          for row in values["responses.json"]),
            "baseline_protocol_failures": sum(not row["thinking_protocol_ok"]
                                               for row in values["baselines.json"]),
            "intervention_protocol_failures": sum(not row["thinking_protocol_ok"]
                                                   for row in values["responses.json"]),
            "independent_generalization": False, "minimal_causal_set_claim": False,
            "interpretation_limit": LIMITATION}


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    from scripts import analyze_overnight_run as analyzer

    values, _, _ = verified_payloads(Path(run_dir), cross.REQUIRED)
    result = analyzer.analyze(run_dir)
    matrix = cross.question_cross_matrix(
        values["original_cohort.json"], values["baselines.json"],
        values["responses.json"], values["random_active_audit.json"])
    # The question-cross helper assumes one bank. Replace control receipts with
    # keys including the actual frozen bank before publishing the three-bank matrix.
    controls = {}
    for audit in values["random_active_audit.json"]:
        key = (audit["case_id"], audit["source_type"], audit["fraction"])
        controls.setdefault(key, []).append(audit)
    for row in matrix:
        subset = controls.get((row["case_id"], row["feature_bank"], row["fraction"]), [])
        row["random_active_matched"] = sum(audit["matched"] for audit in subset)
        row["random_active_unavailable"] = sum(not audit["matched"] for audit in subset)
        row["random_active_receipts"] = [{
            "seed": audit["seed"], "matched": audit["matched"],
            "reason": audit.get("reason", "matched" if audit["matched"]
                                else "post_quantization_norm_mismatch"),
        } for audit in subset]
    result["MAIN_LOO3_audit"], result["MAIN_LOO3_matrix"] = proof, matrix
    edited = [row for row in matrix if row["arm"] == "suppress"
              and row["baseline_valid_complete"] and row["after_valid_complete"]]
    result["MAIN_LOO3_generic_designated_foil_rescue_signal"] = result["signals"].get(
        "development_lure_rescue_case_arms", 0)
    result["signals"]["development_lure_rescue_case_arms"] = sum(
        row["report_scope"] == "source_bridge2" and row["baseline_label"] == "lure"
        and row["after_label"] == "correct" for row in edited)
    result["signals"]["MAIN_LOO3_designated_foil_case_arms"] = sum(
        row["after_label"] == "designated_numeric_foil_not_observed_lure" for row in edited)
    result["signals"]["MAIN_LOO3_full24_comparison_ready"] = int(
        proof["matched_full24_parent"]["status"] == "matched")
    result["MAIN_LOO3_design"] = {"evaluation_role": ROLE, "main_case_arms": 288,
                                  "factorial_conditions": 36, "source_bridge_controls": 2,
                                  "arithmetic_controls": 10, "cat_semantic_families": 1,
                                  "source_legacy_target_MAIN_system_change": True,
                                  "independent_generalization": False,
                                  "pair_triple_complement_execution_allowed": False,
                                  "interpretation_limit": LIMITATION}
    analyzer.atomic_json(Path(run_dir) / "analysis.json", result)
    return {"run": NAME, "audit": proof, "matrix_rows": len(matrix), "signals": result["signals"]}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / source.STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if plan["deadline"] != state.get("deadline"):
        raise ValueError("Queue/source state deadline mismatch")
    files, additions = build_inputs(root, plan, state)
    proposed = append_only(plan, additions)
    if apply:
        for relative, raw in files.items():
            save_fixed(root / relative, raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during source-only preparation")
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        atomic_json(queue_path, proposed)
    return {"applied": apply, "new_jobs": additions, "proposed_files": len(files),
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(proposed["jobs"]),
            "source_legacy_target_MAIN_system_change": True, "independent_generalization": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / source.QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / source.STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit-run", type=Path)
    group.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.apply and (args.audit_run is not None or args.analyze_run is not None):
        parser.error("Audit/analysis cannot append a queue")
    result = (audit_run(args.audit_run) if args.audit_run is not None else
              analyze_run(args.analyze_run) if args.analyze_run is not None else
              prepare(args.queue, state_path=args.state, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
