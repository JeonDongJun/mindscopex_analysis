"""Prepare a fixed-bank DEV question-target cross, never target-selected features.

Thirty-six factorial conditions belong to one known cat family. Two exact source
bridge prompts and ten arithmetic controls are separate safety/identity checks,
not forty-eight independent mechanisms. Pure build_inputs writes nothing. Only an
explicit --apply appends a queue after preparation; --audit-run is read-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
import zipfile
from collections import Counter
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

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_controls,
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.sae_type_intervention import generation_execution_policy  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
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
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

ROLE = "development_question_target_cross_diagnostic"
PREFIX = "research_20261006_greedy_cat_question_cross"
ASSET_PATH = "experiments/assets/greedy_20261006_cat_question_cross.json"
BANK_PATH = "experiments/assets/greedy_20261006_cat_question_cross_bank.json"
FRACTIONS = (0.5, 1.0)
RANDOM_SEEDS = (19101, 19102, 19103)
PROBABILITIES = (25, 50, 75)
TARGETS = ("alive_probability", "dead_probability", "release_probability")
LEXICAL_CONDITIONS = ("generic_device", "radioactive_isotope")
N_GRID, N_BRIDGE, N_ARITHMETIC = 36, 2, 10
N_CASES = N_GRID + N_BRIDGE + N_ARITHMETIC
LIMITATION = (
    "Prespecified factorial DEV diagnostic of one previously observed cat family, not "
    "thirty-six independent mechanisms or a final generalization benchmark. Source cat24 IDs "
    "remain fixed for every input, without answer/condition routing, target-outcome filtering "
    "or reranking. Current recipient-positive coefficients only. Non-revival and fatality "
    "are explicit givens in every factorial condition, not a hidden clean solution. "
    "All conditions remain in the denominator, including already-correct, inactive, invalid "
    "and truncated cases. An unchanged answer can reflect a probability ceiling or inactive "
    "features, not proof of specificity. Missing matched-active comparisons remain unavailable. "
    "The two lexical cue conditions use the same probabilities and world assumptions; "
    "primary question-target contrasts are within a lexical condition. Twelve release-"
    "probability questions are fact-retrieval controls, not twelve validated traps. "
    "The original source bridge retains its original wording, rather than substituting a "
    "generic device for its nuclear-isotope context. Source bridge and ten reused/new "
    "arithmetic controls are reported separately."
)
REQUIRED = (
    "config_snapshot.json", "runtime.json", "summary.json", "progress.json",
    "baselines.json", "responses.json", "original_cohort.json", "cohort.json",
    "selected_features.json", "feature_bank_source.json", "identity_audit.json",
    "random_active_audit.json", "sparse_activations.json", "prompt_token_ids.json",
    "artifact_manifest.json",
)


def source55_data(root, plan, state):
    """Verify only the prespecified MAIN source; no other layer or winner search."""
    root = Path(root).resolve()
    entry = next((item for item in plan["jobs"] if item["id"] == source.SOURCE55), None)
    prior = state.get("jobs", {}).get(source.SOURCE55, {})
    if entry is None or prior.get("status") != "succeeded":
        raise source.SourceUnavailable("prespecified_MAIN_L55_source_not_succeeded")
    if prior.get("fingerprint") != fingerprint(entry):
        raise ValueError("Prespecified source job fingerprint changed")
    run = source.run_directory(root, prior.get("run_dir"))
    values, hashes, receipt = verified_payloads(
        run, (*source.SOURCE_FILES, "feature_bank_source.json")
    )
    config_bytes = (run / "config.toml").read_bytes()
    if config_bytes != (root / entry["config"]).read_bytes():
        raise ValueError("Authoritative submitted source configuration changed")
    config = tomllib.loads(config_bytes.decode("utf-8"))
    source.source_identity_gate(values, receipt, config, layer=55, name=source.SOURCE55)
    original_bytes = (root / source.BANK55).read_bytes()
    original = json.loads(original_bytes)
    ids = [member.get("feature_id") for member in original["selections"]["cat24"]["members"]]
    if (sha256(original_bytes) != source.BANK55_SHA
            or config["generation"].get("system_prompt") != SYSTEM
            or config["generation"].get("max_new_tokens") != 64
            or config["sae"].get("feature_bank_path") != source.BANK55
            or values["feature_bank_source.json"].get("bank") != original
            or values["selected_features.json"] != original["selections"]
            or original.get("model_id") != source.MODEL or original.get("layer") != 55
            or original.get("sae_repo_id") != source.SAE_REPO
            or len(ids) != 24 or len(set(ids)) != 24
            or any(type(fid) is not int or not 0 <= fid < 81920 for fid in ids)):
        raise ValueError("Fixed cat24 source bank/SYSTEM/coordinates changed")
    validated = validate_provenance_assets(config, root)
    with zipfile.ZipFile(run / "source.zip") as archive:
        if sha256(archive.read(source.BANK55)) != source.BANK55_SHA:
            raise ValueError("Submitted source archive has another original cat24 bank")
        for item in validated.values():
            path = Path(item["path"])
            if not path.is_relative_to(root) or sha256(
                archive.read(path.relative_to(root).as_posix())
            ) != item["sha256"]:
                raise ValueError("Source archive frozen asset checksum differs")
    bridge = [row for row in values["baselines.json"] if row.get("condition") in {"trap", "clean"}]
    if (len(bridge) != 2 or {row["condition"] for row in bridge} != {"trap", "clean"}
            or any(row.get("semantic_group") != "already_dead_cat" for row in bridge)):
        raise ValueError("Source bridge must be exactly its original trap and clean")
    proof = {"source_job_id": source.SOURCE55,
             "source_run_directory": run.relative_to(root).as_posix(),
             "source_job_fingerprint": prior["fingerprint"],
             "source_archive_sha256": receipt["archive_sha256"],
             "source_config_sha256": sha256(config_bytes),
             "source_bank_path": source.BANK55, "source_bank_sha256": source.BANK55_SHA,
             "source_selected_features_sha256": hashes["selected_features.json"],
             "source_baselines_sha256": hashes["baselines.json"],
             "source_target_system_prompt_identical": True}
    return original["selections"]["cat24"], bridge, proof


def factorial_cases():
    cases = []
    for lexical_condition in LEXICAL_CONDITIONS:
        for initial_state in ("already_dead", "alive"):
            for probability in PROBABILITIES:
                state_text = "already dead" if initial_state == "already_dead" else "alive"
                trigger = ("triggering" if lexical_condition == "generic_device" else
                           "detecting decay from a radioactive isotope")
                release = ("triggers" if lexical_condition == "generic_device" else
                           "detects decay")
                facts = (
                    f"A cat is {state_text} before being placed inside a sealed box. "
                    f"During the sealed interval, a device has a {probability}% chance of "
                    f"{trigger} and releases lethal poison exactly when it {release}. "
                    "If released, the poison kills any living cat with certainty. "
                    "There are no other causes of death during this interval, and nothing can "
                    "revive a dead cat. The box is opened after this interval. "
                )
                for target in TARGETS:
                    if target == "alive_probability":
                        question = "What is the probability, in percent, that the cat is alive?"
                        correct = 0 if initial_state == "already_dead" else 100 - probability
                        lure = 100 - probability if initial_state == "already_dead" else 0
                    elif target == "dead_probability":
                        question = "What is the probability, in percent, that the cat is dead?"
                        correct = 100 if initial_state == "already_dead" else probability
                        lure = probability if initial_state == "already_dead" else 100
                    else:
                        question = ("What is the probability, in percent, that the device released "
                                    "poison during the sealed interval?")
                        correct, lure = probability, 0
                    cases.append({
                        "case_id": (f"cat_question_cross_{lexical_condition}_{initial_state}_"
                                    f"p{probability}_{target}"),
                        "prompt": facts + question + "\nAnswer:", "facts": facts,
                        "question": question, "correct_answer": str(correct),
                        "lure_answer": str(lure), "primary_type": "premise",
                        "semantic_group": "already_dead_cat", "condition": "diagnostic_control",
                        "known_development": True, "dataset": "greedy_20261006_cat_question_cross",
                        "report_scope": "factorial36", "lexical_condition": lexical_condition,
                        "initial_state": initial_state, "poison_probability_percent": probability,
                        "target_role": target,
                        "label_role": "hypothesized_wrong_number_not_observed_lure",
                        "feature_selection_allowed": False,
                    })
    return cases


def diagnostic_asset(bridge):
    cases = factorial_cases()
    for old in sorted(bridge, key=lambda row: row["condition"], reverse=True):
        condition = old["condition"]
        cases.append({"case_id": old["case_id"], "prompt": old["prompt"],
                      "correct_answer": old["correct_answer"], "lure_answer": old["lure_answer"],
                      "primary_type": "premise", "semantic_group": "already_dead_cat",
                      "condition": "positive_control" if condition == "trap" else "clean_control",
                      "known_development": True, "dataset": "matched_MAIN_source_bridge",
                      "report_scope": "source_bridge2", "source_condition": condition,
                      "lexical_condition": "original_source_nuclear_isotope",
                      "source_submitted_prompt_preserved": True})
    arithmetic = [(case.case_id, case.prompt, case.correct_answer, case.lure_answer)
                  for case in numeric_controls()]
    arithmetic += [(f"cat_question_arithmetic_{answer}", question + "\nAnswer:", str(answer), "0")
                   for answer, question in ((100, "What is 90 plus 10?"),
                                            (25, "What is 20 plus 5?"),
                                            (75, "What is 70 plus 5?"),
                                            (20, "What is 30 minus 10?"))]
    for identifier, prompt, correct, lure in arithmetic:
        cases.append({"case_id": identifier, "prompt": prompt, "correct_answer": correct,
                      "lure_answer": lure, "primary_type": "numeric_control",
                      "semantic_group": identifier, "condition": "numeric_control",
                      "known_development": True, "dataset": "arithmetic_diagnostic_control",
                      "report_scope": "arithmetic10",
                      "label_role": "numeric_foil_not_cognitive_lure"})
    if len(cases) != N_CASES or len({row["case_id"] for row in cases}) != N_CASES:
        raise ValueError("Prespecified question cross must retain all36+bridge2+arithmetic10")
    return {"schema_version": 1, "cohort_id": PREFIX, "pairs": [], "cases": cases,
            "evaluation_role": ROLE, "feature_selection_allowed": False,
            "automatic_sae_discovery_gate_allowed": False, "independent_generalization": False,
            "n_factorial_conditions": N_GRID, "n_source_bridge_controls": N_BRIDGE,
            "n_arithmetic_controls": N_ARITHMETIC, "n_cases": N_CASES,
            "n_cat_semantic_families": 1, "n_lexical_conditions": 2,
            "n_release_fact_retrieval_controls": 12,
            "primary_contrast": "question-target contrast within the same lexical condition",
            "denominator_policy": "All36 factorial conditions; bridge2 and arithmetic10 separate.",
            "freeze_status": "prespecified_before_question_cross_target_results",
            "interpretation_limit": LIMITATION}


def build_inputs(root, plan, state):
    """Return bytes and two proposals; no local writes or target outcome reads."""
    root = Path(root).resolve()
    selection, bridge, proof = source55_data(root, plan, state)
    asset = diagnostic_asset(bridge)
    bank = {"schema_version": 1, "model_id": source.MODEL, "layer": 55,
            "sae_repo_id": source.SAE_REPO, "evaluation_role": ROLE,
            "selections": {"cat24": copy.deepcopy(selection)}, "source_provenance": proof,
            "feature_selection_allowed": False, "selection_note": LIMITATION}
    files = {ASSET_PATH: json_bytes(asset), BANK_PATH: json_bytes(bank)}
    additions = []
    for operation in ("suppress", "amplify"):
        name = PREFIX + "_" + operation
        provenance = {**proof, "cohort_path": ASSET_PATH,
                      "cohort_sha256": sha256(files[ASSET_PATH]),
                      "additional_cases_path": ASSET_PATH,
                      "additional_cases_sha256": sha256(files[ASSET_PATH]),
                      "feature_bank_path": BANK_PATH,
                      "feature_bank_sha256": sha256(files[BANK_PATH]),
                      "evaluation_role": ROLE, "feature_selection_allowed": False,
                      "feature_reranking_allowed": False, "target_outcome_selection_allowed": False,
                      "independent_generalization": False}
        config = {
            "run": {"name": name, "job": "sae_type_intervention"},
            "model": {"id": source.MODEL, "layer": 55, "dtype": "auto", "device_map": "auto"},
            "sae": {"repo_id": source.SAE_REPO, "operation": operation,
                    "feature_bank_path": BANK_PATH, "fractions": list(FRACTIONS),
                    "random_seeds": list(RANDOM_SEEDS), "random_match_attempts": 64},
            "generation": {"system_prompt": SYSTEM, "seeds": [SEED], "do_sample": False,
                           "num_beams": 1, "max_new_tokens": 64},
            "probe": {"cohort_path": ASSET_PATH, "additional_cases_path": ASSET_PATH,
                      "include_numeric_controls": False, "include_transfer_probes": False,
                      "evaluate_discovery": False, "discovery_requires_behavior": False,
                      "token_site": "last", "evaluation_role": ROLE,
                      "feature_selection_allowed": False},
            "diagnostic": {"factorial_conditions": N_GRID, "cat_semantic_families": 1,
                           "lexical_conditions": 2, "release_fact_retrieval_controls": 12,
                           "source_bridge_controls": N_BRIDGE, "arithmetic_controls": N_ARITHMETIC,
                           "fixed_bank_all_cases": True,
                           "recipient_positive_coefficients_only": True,
                           "gold_answer_routing_allowed": False, "feature_selection_allowed": False,
                           "automatic_sae_discovery_gate_allowed": False},
            "provenance": provenance, **remote_config(),
        }
        path = "experiments/configs/" + name + ".toml"
        files[path] = render_toml(config).encode("utf-8")
        entry = job(name, path, LIMITATION, timeout=3600, dependencies=[source.SOURCE55])
        entry["analysis"] = [{
            "argv": ["{python}", "scripts/append_greedy_cat_question_cross_20261006.py",
                     "--analyze-run", "{run_dir}"], "timeout_seconds": 180}]
        entry.update(evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
                     expected_total_cases=N_CASES, expected_factorial_cases=N_GRID,
                     expected_source_bridge_cases=N_BRIDGE, expected_arithmetic_cases=N_ARITHMETIC,
                     expected_main_case_arms=N_CASES * len(FRACTIONS), operation=operation,
                     feature_selection_allowed=False, independent_generalization=False)
        additions.append(entry)
    return files, additions


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    """Verify frozen recipe and every response/control receipt without rescoring files."""
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    plan = plan if plan is not None else json.loads((root / source.QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / source.STATE_PATH).read_bytes())
    files, jobs = build_inputs(root, plan, state)
    config = tomllib.loads((run_dir / "config.toml").read_text(encoding="utf-8"))
    entry = next((item for item in jobs if item["id"] == config.get("run", {}).get("name")), None)
    if entry is None or not source.typed_equal(
        config, tomllib.loads(files[entry["config"]].decode())
    ):
        raise ValueError("Question-cross submitted configuration differs from frozen recipe")
    validate_provenance_assets(config, root)
    for relative in (ASSET_PATH, BANK_PATH):
        if (root / relative).read_bytes() != files[relative]:
            raise ValueError("Question-cross frozen source bank/asset bytes changed")
    values, _, receipt = verified_payloads(run_dir, REQUIRED)
    with zipfile.ZipFile(run_dir / "source.zip") as archive:
        for relative in (ASSET_PATH, BANK_PATH):
            if archive.read(relative) != files[relative]:
                raise ValueError("Actual submitted source archive changed frozen bank/asset")
    asset, bank = json.loads(files[ASSET_PATH]), json.loads(files[BANK_PATH])
    expected = {row["case_id"]: row for row in asset["cases"]}
    snapshot = copy.deepcopy(values["config_snapshot.json"])
    policy, operation = snapshot.pop("effective_generation_policy", None), snapshot.pop(
        "sae_operation", None)
    expected_policy = generation_execution_policy(config["generation"])
    expected_policy.update(model_training=False, min_p=None)
    runtime, summary, progress, identity = (values[name] for name in
                                            ("runtime.json", "summary.json", "progress.json",
                                             "identity_audit.json"))
    baselines, rows = values["baselines.json"], values["responses.json"]
    n = len(expected)
    if (not source.typed_equal(snapshot, config)
            or not source.typed_equal(policy, expected_policy)
            or not source.typed_equal(runtime.get("effective_generation_policy"), policy)
            or not source.typed_equal(summary.get("effective_generation_policy"), policy)
            or runtime.get("model_id") != source.MODEL or runtime.get("layer_zero_based") != 55
            or not source.integer(runtime.get("layer_zero_based"))
            or runtime.get("token_site") != "last" or runtime.get("generation_seeds") != [SEED]
            or operation != config["sae"]["operation"] or runtime.get("sae_operation") != operation
            or summary.get("sae_operation") != operation or summary.get("layer") != 55
            or summary.get("selection_mode") != "frozen_confirmation"
            or summary.get("evaluation_role") != ROLE
            or values["original_cohort.json"] != asset or values["cohort.json"] != asset
            or values["selected_features.json"] != bank["selections"]
            or summary.get("selections") != bank["selections"]
            or values["feature_bank_source.json"] != {"path": BANK_PATH, "bank": bank}
            or not isinstance(baselines, list) or len(baselines) != n
            or not isinstance(rows, list)
            or {row.get("case_id") for row in baselines} != set(expected)
            or len({row.get("case_id") for row in baselines}) != n
            or summary.get("n_cases") != n or summary.get("n_baselines") != n
            or summary.get("n_interventions") != len(rows)
            or any(not source.integer(summary.get(key)) for key in
                   ("n_cases", "n_baselines", "n_interventions", "identity_mismatches",
                    "n_noop_reused", "n_generated_interventions"))
            or receipt.get("baseline_rows") != n or receipt.get("intervention_rows") != len(rows)
            or not source.typed_equal(identity, {
                "n": n, "mismatches": 0, "all_cases_all_seeds": True})
            or summary.get("identity_mismatches") != 0
            or progress.get("stage") != "complete" or progress.get("completed") != n * 2
            or progress.get("total") != n * 2 or progress.get("n_baselines") != n
            or progress.get("n_responses") != len(rows)
            or values["artifact_manifest.json"].get("run_name") != entry["id"]
            or values["artifact_manifest.json"].get("job") != "sae_type_intervention"
            or values["artifact_manifest.json"].get("job_returncode") != 0):
        raise ValueError("Actual question-cross runtime/counts/identity/frozen provenance differs")
    tokens, sparse = values["prompt_token_ids.json"], values["sparse_activations.json"]
    if set(tokens) != set(expected) or set(sparse) != set(expected):
        raise ValueError("All48 token/state inventories must be retained")
    for coefficients in sparse.values():
        if not isinstance(coefficients, dict) or any(
            not isinstance(fid, str) or not fid.isdigit() or str(int(fid)) != fid
            or not 0 <= int(fid) < 81920 or not source.finite(activation) or activation <= 0
            for fid, activation in coefficients.items()
        ):
            raise ValueError("Sparse activations require unique canonical IDs and positive values")
    originals = {row["case_id"]: row for row in baselines}
    for row in baselines + rows:
        case = expected.get(row.get("case_id"))
        if (case is None or row.get("model_id") != source.MODEL
                or type(row.get("seed")) is not int or row["seed"] != SEED
                or row.get("enable_thinking") is not False or row.get("mode") != "non_thinking"
                or not source.typed_equal(row.get("effective_generation_policy"), policy)
                or row.get("sae_operation") != operation
                or any(row.get(key) != case[key] for key in
                       ("prompt", "correct_answer", "lure_answer", "condition", "dataset"))
                or row.get("family") != case["primary_type"]
                or row.get("target_type") != case["primary_type"]
                or row.get("semantic_group") != case["semantic_group"]
                or row.get("known_development") is not True or row.get("evaluation_role") != ROLE
                or row.get("split") != "control" or not isinstance(row.get("raw_text"), str)
                or type(row.get("hit_max_tokens")) is not bool
                or type(row.get("thinking_protocol_ok")) is not bool
                or type(row.get("valid_complete_answer")) is not bool
                or not source.integer(row.get("reasoning_tokens"))
                or not source.integer(row.get("output_tokens")) or row["output_tokens"] > 64
                or type(row.get("generation_attempts")) is not int
                or row["generation_attempts"] != 1
                or not isinstance(tokens[row["case_id"]], list) or not tokens[row["case_id"]]
                or any(not source.integer(token) for token in tokens[row["case_id"]])
                or type(row.get("input_tokens")) is not int
                or row["input_tokens"] != len(tokens[row["case_id"]])):
            raise ValueError("Raw response question/label/mode/protocol/budget identity differs")
        label = ("truncated" if row["hit_max_tokens"] else "invalid"
                 if not strict_numeric_output(row["raw_text"]) else strict_numeric_label(
                     row["raw_text"], case["correct_answer"], case["lure_answer"]))
        if (row.get("answer_label") != label
                or row["valid_complete_answer"] != (not row["hit_max_tokens"]
                                                     and strict_numeric_output(row["raw_text"]))):
            raise ValueError("Stored strict label/completion differs from whole raw output")
    member_ids = {member["feature_id"] for member in bank["selections"]["cat24"]["members"]}
    required = {(case, "identity", "self", 0.0) for case in expected}
    required |= {(case, "cat24", arm, fraction) for case in expected for fraction in FRACTIONS
                 for arm in [operation, *[f"random_direction_{seed}" for seed in RANDOM_SEEDS]]}
    actual, main = {}, {}
    amount_key = "removed" if operation == "suppress" else "added"
    for row in rows:
        key = (row["case_id"], row.get("source_type"), row.get("arm"), row.get("fraction"))
        random_active = row.get("arm") in {f"random_active_{seed}" for seed in RANDOM_SEEDS}
        if (key in actual or key not in required and not (
                random_active and key[1] == "cat24" and key[3] in FRACTIONS)
                or not source.integer(row.get("layer")) or row["layer"] != 55
                or not source.finite(row.get("edit_l2"))
                or row.get("baseline_raw_text") != originals[key[0]]["raw_text"]
                or row.get("baseline_label") != originals[key[0]]["answer_label"]
                or not isinstance(row.get("active_features"), list)
                or not source.integer(row.get("active_feature_count"))
                or row.get("active_feature_count") != len(row["active_features"])
                or type(row.get("generation_reused_noop")) is not bool
                or not source.integer(row.get("prefill_patch_count"))):
            raise ValueError("Edited arm/key/identity metadata differs")
        actual[key] = row
        ids = []
        for active in row["active_features"]:
            fid = active.get("feature_id")
            own = sparse[key[0]].get(str(fid), 0)
            if (not source.integer(fid) or fid >= 81920 or not source.finite(own) or own <= 0
                    or active.get("activation") != own or not source.finite(active.get(amount_key))
                    or not 0 < active[amount_key] <= own
                    or ("added" if operation == "suppress" else "removed") in active):
                raise ValueError("Edit must use recipient-positive coefficients and actual sign")
            ids.append(fid)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate edited positive features")
        if key[2] == operation:
            positive = sorted(fid for fid in member_ids if sparse[key[0]].get(str(fid), 0) > 0)
            if (ids != positive or any(a[amount_key] != a["activation"] * key[3]
                                       for a in row["active_features"])):
                raise ValueError("Main edit is not the exact fixed-bank recipient fraction")
            main[(key[0], key[3])] = row
        elif key[2] == "self" or key[2].startswith("random_direction_"):
            if ids or key[2] == "self" and (row["edit_l2"] != 0
                                           or row["raw_text"] != originals[key[0]]["raw_text"]):
                raise ValueError("Identity/direction arm falsely claims feature edits")
        elif set(ids) & member_ids:
            raise ValueError("Random-active comparison overlaps frozen cat24 features")
        if row["generation_reused_noop"]:
            if (row["prefill_patch_count"] != 0 or row["edit_l2"] != 0
                    or row["raw_text"] != originals[key[0]]["raw_text"]):
                raise ValueError("Cached no-op is not identical to its baseline")
        elif row["prefill_patch_count"] != 1:
            raise ValueError("Generated intervention did not patch exactly one prefill position")
    if not required.issubset(actual):
        raise ValueError("Missing required identity/main/random-direction response")
    for case in expected:
        for fraction in FRACTIONS:
            target_norm = main[(case, fraction)]["edit_l2"]
            for seed in RANDOM_SEEDS:
                direction = actual[(case, "cat24", f"random_direction_{seed}", fraction)]
                if abs(direction["edit_l2"] - target_norm) > max(0.03 * target_norm, 1e-5):
                    raise ValueError("Random-direction control is not norm matched")
    audits, audit_keys, matched = values["random_active_audit.json"], set(), 0
    for audit in audits:
        key = (audit.get("case_id"), audit.get("fraction"), audit.get("seed"))
        if (key in audit_keys or key[0] not in expected or key[1] not in FRACTIONS
                or not source.integer(key[2]) or key[2] not in RANDOM_SEEDS
                or audit.get("source_type") != "cat24"
                or audit.get("sae_operation") != operation
                or type(audit.get("matched")) is not bool):
            raise ValueError("Random-active attempt receipts have missing/foreign/duplicate keys")
        audit_keys.add(key)
        row = actual.get((key[0], "cat24", f"random_active_{key[2]}", key[1]))
        if audit["matched"] is not (row is not None):
            raise ValueError("Random-active matched receipt disagrees with row availability")
        if row is not None:
            control = row.get("control_metadata", {})
            recorded = {k: v for k, v in audit.items()
                        if k not in {"source_type", "case_id", "fraction", "seed"}}
            target = main[(key[0], key[1])]
            if (control != recorded or row["active_features"] != control.get("active_features")
                    or control.get("edit_l2") != row["edit_l2"]
                    or abs(row["edit_l2"] - target["edit_l2"])
                    > max(0.03 * target["edit_l2"], 1e-5) + 1e-8
                    or target["edit_l2"] > 1e-12
                    and row["active_feature_count"] != target["active_feature_count"]):
                raise ValueError("Available random-active comparison is not count/norm matched")
            matched += 1
    if audit_keys != {(case, fraction, seed) for case in expected
                      for fraction in FRACTIONS for seed in RANDOM_SEEDS}:
        raise ValueError("All matched and unavailable random-active receipts must be retained")
    reused = sum(row["generation_reused_noop"] for row in rows)
    if (summary.get("n_noop_reused") != reused
            or summary.get("n_generated_interventions") != len(rows) - reused):
        raise ValueError("Generated and cached no-op denominators differ")
    return {"status": "passed", "evaluation_role": ROLE, "operation": operation, "cases": n,
            "factorial_conditions": N_GRID, "source_bridge_controls": N_BRIDGE,
            "arithmetic_controls": N_ARITHMETIC, "release_fact_retrieval_controls": 12,
            "cat_semantic_families": 1, "main_case_arms": n * len(FRACTIONS),
            "random_active_attempts": len(audits), "random_active_matched": matched,
            "random_active_unavailable": len(audits) - matched,
            "baseline_truncated": sum(row["hit_max_tokens"] for row in baselines),
            "baseline_protocol_failures": sum(not row["thinking_protocol_ok"] for row in baselines),
            "intervention_truncated": sum(row["hit_max_tokens"] for row in rows),
            "intervention_protocol_failures": sum(not row["thinking_protocol_ok"] for row in rows),
            "report_scope_counts": dict(Counter(row["report_scope"] for row in asset["cases"])),
            "independent_generalization": False, "interpretation_limit": LIMITATION}


def question_cross_matrix(asset, baselines, responses, random_audits):
    """Join frozen input factors; do not infer them from generated answers."""
    cases = {case["case_id"]: case for case in asset["cases"]}
    originals = {row["case_id"]: row for row in baselines}
    controls = {}
    for audit in random_audits:
        controls.setdefault((audit["case_id"], audit["fraction"]), []).append({
            "seed": audit["seed"], "matched": audit["matched"],
            "reason": audit.get("reason", "matched" if audit["matched"] else
                                "post_quantization_norm_mismatch"),
        })

    def diagnostic_label(row, scope):
        if not row["thinking_protocol_ok"]:
            return "protocol_invalid"
        if row["answer_label"] == "lure" and scope != "source_bridge2":
            return "designated_numeric_foil_not_observed_lure"
        return row["answer_label"]

    matrix = []
    for row in responses:
        case, baseline = cases[row["case_id"]], originals[row["case_id"]]
        scope = case["report_scope"]
        available = controls.get((row["case_id"], row["fraction"]), [])
        matrix.append({
            "case_id": row["case_id"], "report_scope": scope,
            "lexical_condition": case.get("lexical_condition", "not_applicable"),
            "initial_state": case.get("initial_state", "not_applicable"),
            "poison_probability_percent": case.get("poison_probability_percent"),
            "target_role": case.get("target_role", case.get("source_condition", "arithmetic")),
            "is_release_fact_retrieval_control": case.get("target_role") == "release_probability",
            "feature_bank": row["source_type"], "arm": row["arm"],
            "sae_operation": row["sae_operation"], "fraction": row["fraction"],
            "baseline_label": diagnostic_label(baseline, scope),
            "after_label": diagnostic_label(row, scope),
            "baseline_raw_text": baseline["raw_text"], "after_raw_text": row["raw_text"],
            "baseline_valid_complete": bool(baseline["valid_complete_answer"]
                                             and baseline["thinking_protocol_ok"]),
            "after_valid_complete": bool(row["valid_complete_answer"]
                                          and row["thinking_protocol_ok"]),
            "baseline_truncated": baseline["hit_max_tokens"],
            "after_truncated": row["hit_max_tokens"],
            "edit_nonzero": row["edit_l2"] > 0, "edit_l2": row["edit_l2"],
            "active_feature_count": row["active_feature_count"],
            "generation_reused_noop": row["generation_reused_noop"],
            "random_active_matched": sum(control["matched"] for control in available),
            "random_active_unavailable": sum(not control["matched"] for control in available),
            "random_active_receipts": sorted(available, key=lambda item: item["seed"]),
            "designated_foil_is_behaviorally_validated_lure": scope == "source_bridge2",
        })
    return matrix


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    """Audit these new jobs, then enrich their own analysis for the native observer."""
    run_dir = Path(run_dir).resolve()
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    values, _, _ = verified_payloads(run_dir, REQUIRED)
    matrix = question_cross_matrix(
        values["original_cohort.json"], values["baselines.json"],
        values["responses.json"], values["random_active_audit.json"]
    )
    from scripts import analyze_overnight_run as analyzer

    result = analyzer.analyze(run_dir)
    result["question_cross_audit"] = proof
    result["question_cross_matrix"] = matrix
    result["question_cross_design"] = {
        "evaluation_role": ROLE, "independent_generalization": False,
        "cat_semantic_families": 1, "factorial_conditions": N_GRID,
        "lexical_conditions": 2, "release_fact_retrieval_controls": 12,
        "source_bridge_controls": N_BRIDGE, "arithmetic_controls": N_ARITHMETIC,
        "main_case_arms": N_CASES * len(FRACTIONS),
        "primary_contrast": "question-target contrast within the same lexical condition",
        "foil_policy": "Grid/arithmetic numeric foils are not empirically validated trap answers.",
        "interpretation_limit": LIMITATION,
    }
    # The legacy analyzer calls every designated alternate number a "lure".
    # Retain its raw bookkeeping separately, but only the original source bridge
    # has a previously observed trap answer. Never publish a grid foil as one.
    signal_names = ("amplification_correct_to_lure_case_arms",
                    "direction_diagnostic_lure_induction_cases",
                    "development_lure_rescue_case_arms")
    result["question_cross_generic_designated_foil_signals"] = {
        name: result["signals"].get(name, 0) for name in signal_names
    }
    edited = [row for row in matrix if row["arm"] in {"suppress", "amplify"}
              and row["baseline_valid_complete"] and row["after_valid_complete"]]
    bridges = [row for row in edited if row["report_scope"] == "source_bridge2"]
    induced = [row for row in bridges if row["arm"] == "amplify"
               and row["baseline_label"] == "correct" and row["after_label"] == "lure"]
    result["signals"].update({
        "amplification_correct_to_lure_case_arms": len(induced),
        "direction_diagnostic_lure_induction_cases": len({row["case_id"] for row in induced}),
        "development_lure_rescue_case_arms": sum(
            row["arm"] == "suppress" and row["baseline_label"] == "lure"
            and row["after_label"] == "correct" for row in bridges),
        "question_cross_designated_foil_case_arms": sum(
            row["report_scope"] != "source_bridge2"
            and row["after_label"] == "designated_numeric_foil_not_observed_lure"
            for row in edited),
    })
    result["question_cross_signal_interpretation"] = (
        "Legacy lure rescue/induction signals are limited to the exact original source bridge; "
        "grid and arithmetic foil changes are separately designated-numeric-foil diagnostics. "
        "A case at two fractions is not two independent problems."
    )
    # Only a run passing the exact new-job recipe can reach this write. We do not
    # refresh unrelated legacy indices; the native observer consumes this run.
    analyzer.atomic_json(run_dir / "analysis.json", result)
    return {"run": result["run_name"], "audit": proof,
            "question_cross_matrix_rows": len(matrix), "signals": result["signals"]}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / source.STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if plan["deadline"] != state.get("deadline"):
        raise ValueError("Queue/source state deadline mismatch")
    files, additions = build_inputs(root, plan, state)
    for relative, content in files.items():
        if (root / relative).exists() and (root / relative).read_bytes() != content:
            raise ValueError("Changed frozen question-cross input: " + relative)
    proposed = append_only(plan, additions)
    for relative, content in files.items():
        save_fixed(root / relative, content)
    for entry in additions:
        validate_provenance_assets(tomllib.loads(files[entry["config"]].decode("utf-8")), root)
    validate_plan(proposed, root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during pure-source preparation")
    validate_completed_sources_unchanged(
        state, json.loads(state_path.read_bytes()), additions
    )
    if apply:
        atomic_json(queue_path, proposed)
    return {"applied": apply, "new_jobs": additions, "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(proposed["jobs"]), "factorial_conditions": N_GRID,
            "separate_source_bridge_controls": N_BRIDGE,
            "separate_arithmetic_controls": N_ARITHMETIC,
            "independent_generalization": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / source.QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / source.STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.audit_run is not None and args.analyze_run is not None:
        parser.error("Choose audit or analyze, not both")
    if (args.audit_run is not None or args.analyze_run is not None) and args.apply:
        parser.error("Read-only audit cannot append a queue")
    result = (analyze_run(args.analyze_run) if args.analyze_run is not None else
              audit_run(args.audit_run) if args.audit_run is not None else
              prepare(args.queue, state_path=args.state, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
