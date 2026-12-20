"""Prepare reused-benchmark transfers from verified L31/L39/L63 DEV banks.

No layer, dose, bank or case is chosen by a transfer outcome. Only successful,
collected, analyzed discoveries with the prespecified MAIN greedy protocol can
produce immutable follow-up inputs. Empty type selections are retained. An
entirely empty source is explicitly unavailable for intervention, not a failure
to be replaced with a different feature selection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_layer_discovery_20261006 as discovery  # noqa: E402
from scripts.append_greedy_discovered_transfer_20261006 import (  # noqa: E402
    SourceUnavailable,
    run_directory,
    verified_artifacts,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    COHORT_PATH,
    QUEUE_PATH,
    append_only,
    frozen_cohort,
)
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402

LAYERS = discovery.LAYERS
SOURCE_IDS = {
    layer: f"research_20261006_greedy_new_types_l{layer}_discovery" for layer in LAYERS
}
STATE_PATH = "results/analysis/greedy_20261006/state.json"
FRESH_SHA256 = "a63ac11531b493b06091b7ddde678990d96a639499405f0e8cd5839c6378a62c"
ROLE = "exploratory_reused_synthetic_transfer_from_development"
WIDTH = 81920
TYPES = {"relation", "premise", "role", "familiar"}
EXTRA_FILES = (
    "artifact_manifest.json", "progress.json", "provenance_validation.json",
    "behavior_inventory.json",
)
LIMITATION = (
    "Fixed reused synthetic transfer benchmark, not an unseen independent final test. "
    "Support-one DEV candidates may describe only their associated semantic family. "
    "All verified nonempty banks, all three prespecified layers, all fixed doses and all "
    "42 cases are retained without outcome-based selection. Empty source types are preserved. "
    "No universal type mechanism, optimal layer, or answer-oracle routing is claimed."
)


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def selected_layers(layers):
    """Allow operational subsets of the already prespecified layers, not new layers."""
    layers = tuple(layers)
    if (not layers or any(type(layer) is not int or layer not in LAYERS for layer in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("Only unique prespecified layers 31, 39 and 63 are permitted")
    return tuple(layer for layer in LAYERS if layer in layers)


def verified_collection(run):
    values, hashes, receipt, receipt_sha = verified_artifacts(run)
    for name in EXTRA_FILES:
        path = run / "artifacts" / name
        recorded = receipt.get("json_files", {}).get(name)
        if not path.is_file() or not isinstance(recorded, dict):
            raise SourceUnavailable("verified_source_artifact_missing:" + name)
        content = path.read_bytes()
        if recorded.get("sha256") != sha256(content) or recorded.get("size") != len(content):
            raise ValueError("Collected source artifact SHA/size mismatch: " + name)
        values[name], hashes[name] = json.loads(content), sha256(content)
    for name in ("collection_status.json", "exec_status.json", "artifacts.zip"):
        if not (run / name).is_file():
            raise SourceUnavailable("source_collection_proof_missing:" + name)
    status = json.loads((run / "collection_status.json").read_bytes())
    execution = json.loads((run / "exec_status.json").read_bytes())
    if (status.get("status") != "collected"
            or status.get("compute_status") != "validated_complete"
            or execution.get("returncode") != 0 or execution.get("failure_codes")
            or execution.get("done_marker_seen") is not True
            or receipt.get("scope") not in {"full", "critical_json"}
            or values["artifact_manifest.json"].get("job_returncode") != 0):
        raise ValueError("Source requires complete computation and verified collection")
    archive = (run / "artifacts.zip").read_bytes()
    if sha256(archive) != receipt["archive_sha256"] or len(archive) != receipt["archive_bytes"]:
        raise ValueError("Collected archive SHA/size differs from its receipt")
    if (receipt["scope"] == "full"
            and execution.get("archive_sha256") != receipt["archive_sha256"]):
        raise ValueError("Full archive differs from the completed execution digest")
    manifest = {row["name"]: row for row in values["artifact_manifest.json"]["files"]}
    with zipfile.ZipFile(run / "artifacts.zip") as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Source ZIP CRC failed")
        for name in values:
            content = (run / "artifacts" / name).read_bytes()
            if bundle.read(name) != content:
                raise ValueError("Source ZIP and unpacked artifact disagree: " + name)
            if name != "artifact_manifest.json":
                entry = manifest.get(name, {})
                if entry.get("sha256") != hashes[name] or entry.get("size") != len(content):
                    raise ValueError("Remote source manifest disagrees with artifact: " + name)
    return values, hashes, receipt, receipt_sha


def check_selections(selections, inventory):
    """Preserve all four source types and their support-one metadata verbatim."""
    if not isinstance(selections, dict) or set(selections) != TYPES:
        raise ValueError("All four source types including empty selections must remain")
    eligible = {kind: set() for kind in TYPES}
    eligible_pairs = {kind: 0 for kind in TYPES}
    for row in inventory:
        if row["split"] == "discovery" and row["behavior_eligible"]:
            eligible[row["primary_type"]].add(row["semantic_group"])
            eligible_pairs[row["primary_type"]] += 1
    nonempty = 0
    for name, selection in selections.items():
        if (not isinstance(selection, dict) or selection.get("source_type") != name
                or selection.get("min_group_support") != 1 or selection.get("top_n") != 6
                or selection.get("require_behavior") is not True
                or set(selection.get("discovery_groups", [])) != eligible[name]
                or selection.get("n_discovery_groups") != len(eligible[name])
                or selection.get("n_discovery_pairs") != eligible_pairs[name]
                or not isinstance(selection.get("members"), list)):
            raise ValueError("Source associated-family selection metadata changed")
        ids = []
        for member in selection["members"]:
            if not isinstance(member, dict):
                raise ValueError("Source feature member must be an object")
            feature = member.get("feature_id")
            support = member.get("positive_group_support")
            if (type(feature) is not int or not 0 <= feature < WIDTH
                    or type(support) is not int or not 1 <= support <= len(eligible[name])
                    or member.get("n_discovery_groups") != len(eligible[name])):
                raise ValueError("Invalid source feature ID or semantic group support")
            for field in ("mean_group_contrast", "decoder_norm", "selection_score"):
                value = member.get(field)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value <= 0):
                    raise ValueError("Source positive-contrast feature score is invalid")
            ids.append(feature)
        if len(ids) > 6 or len(set(ids)) != len(ids):
            raise ValueError("Source feature list duplicated or exceeds prespecified top6")
        nonempty += bool(ids)
    return nonempty


def verified_source(root, layer, plan, state):
    identifier = SOURCE_IDS[layer]
    source_job = next((j for j in plan["jobs"] if j["id"] == identifier), None)
    prior = state.get("jobs", {}).get(identifier)
    if source_job is None:
        raise SourceUnavailable("source_job_not_in_queue")
    if not prior or prior.get("status") != "succeeded":
        raise SourceUnavailable("source_job_not_succeeded")
    if prior.get("fingerprint") != fingerprint(source_job):
        raise ValueError("Succeeded source fingerprint differs from its immutable queue job")
    expected_files, _ = discovery.build_inputs(root)
    expected_path = "experiments/configs/" + identifier + ".toml"
    if source_job.get("config") != expected_path:
        raise ValueError("Source job is not the prespecified layer configuration")
    current_bytes = (root / expected_path).read_bytes()
    if current_bytes != expected_files[expected_path].encode("utf-8"):
        raise ValueError("Authoritative prespecified source config bytes changed")
    run = run_directory(root, prior.get("run_dir"))
    if not (run / "config.toml").is_file():
        raise SourceUnavailable("submitted_source_config_missing")
    submitted_bytes = (run / "config.toml").read_bytes()
    if submitted_bytes != current_bytes:
        raise ValueError("Submitted source config bytes differ from the authoritative config")
    config = tomllib.loads(submitted_bytes.decode("utf-8"))
    values, hashes, receipt, receipt_sha = verified_collection(run)
    snapshot = copy.deepcopy(values["config_snapshot.json"])
    policy, operation = snapshot.pop("effective_generation_policy", None), snapshot.pop(
        "sae_operation", None
    )
    summary, runtime = values["summary.json"], values["runtime.json"]
    if (snapshot != config or config["generation"]["system_prompt"] != SYSTEM
            or config["model"]["id"] != discovery.MODEL or config["model"]["layer"] != layer
            or config["sae"]["repo_id"] != discovery.SAE_REPO
            or operation != "suppress" or summary.get("sae_operation") != "suppress"
            or runtime.get("sae_operation") != "suppress"
            or runtime.get("model_id") != discovery.MODEL
            or runtime.get("layer_zero_based") != layer
            or summary.get("layer") != layer or summary.get("selection_mode") != "discovery"
            or summary.get("evaluation_role") != "development"):
        raise ValueError("Source model/SAE/layer/operation/MAIN discovery protocol mismatched")
    if (not isinstance(policy, dict) or policy != runtime.get("effective_generation_policy")
            or policy != summary.get("effective_generation_policy")
            or policy.get("do_sample") is not False or policy.get("num_beams") != 1
            or policy.get("generation_seeds") != [SEED]
            or policy.get("model_training") is not False
            or policy.get("sampling_parameters_applied") is not False
            or policy.get("generation_kwargs") != {"num_beams": 1}):
        raise ValueError("Source effective greedy policy is not verified")
    source_validation = validate_provenance_assets(config, root)["cohort"]
    consumed = values["provenance_validation.json"].get("cohort", {})
    common = discovery.frozen_cohort(root)
    if (consumed.get("sha256") != source_validation["sha256"]
            or consumed.get("size_bytes") != source_validation["size_bytes"]
            or values["original_cohort.json"] != common):
        raise ValueError("Source consumed cohort differs from frozen DEV provenance")
    baseline, responses, identity = (
        values[name] for name in ("baselines.json", "responses.json", "identity_audit.json")
    )
    if (not isinstance(baseline, list) or len(baseline) != 66
            or len(baseline) != summary.get("n_baselines")
            or len(baseline) != receipt.get("baseline_rows")
            or not isinstance(responses, list) or len(responses) != summary.get("n_interventions")
            or len(responses) != receipt.get("intervention_rows")
            or summary.get("identity_mismatches") != 0 or identity.get("mismatches") != 0
            or identity.get("all_cases_all_seeds") is not True or identity.get("n") != 66):
        raise ValueError("Source baseline/intervention counts or all-case identity failed")
    expected_cases = {p[c]["case_id"] for p in common["pairs"] for c in ("trap", "clean")}
    baseline_ids = {r["case_id"] for r in baseline}
    if (len(baseline_ids) != 66 or not expected_cases <= baseline_ids
            or sum(r.get("condition") == "numeric_control" for r in baseline) != 6
            or any(r.get("seed") != SEED or r.get("model_id") != discovery.MODEL
                   or r.get("enable_thinking") is not False
                   or r.get("effective_generation_policy") != policy for r in baseline)):
        raise ValueError("Source must retain the exact paired inventory and six numeric controls")
    progress = values["progress.json"]
    if (progress.get("stage") != "complete" or progress.get("completed") != progress.get("total")
            or progress.get("n_baselines") != 66 or progress.get("n_responses") != len(responses)):
        raise ValueError("Source does not have matching complete checkpoint counts")
    inventory = values["behavior_inventory.json"]
    if (not isinstance(inventory, list) or len(inventory) != 30
            or {r["pair_id"] for r in inventory} != {p["pair_id"] for p in common["pairs"]}
            or inventory != summary.get("behavior_inventory")):
        raise ValueError("Source behavior gate inventory differs from the complete DEV cohort")
    by_case = {row["case_id"]: row for row in baseline}
    by_pair = {row["pair_id"]: row for row in inventory}
    for pair in common["pairs"]:
        item = by_pair[pair["pair_id"]]
        trap, clean = (by_case[pair[condition]["case_id"]] for condition in ("trap", "clean"))
        trap_lure, clean_correct = trap.get("answer_label") == "lure", (
            clean.get("answer_label") == "correct"
        )
        expected = {
            "primary_type": pair["primary_type"], "semantic_group": pair["semantic_group"],
            "split": pair["split"], "trap_n": 1, "clean_n": 1,
            "trap_correct": int(trap.get("answer_label") == "correct"),
            "trap_lure": int(trap_lure), "clean_correct": int(clean_correct),
            "behavior_eligible": trap_lure and clean_correct,
        }
        if any(item.get(field) != value for field, value in expected.items()):
            raise ValueError("Source gate inventory disagrees with its actual baseline responses")
    selections = values["selected_features.json"]
    nonempty = check_selections(selections, inventory)
    if selections != summary.get("selections"):
        raise ValueError("Source selected features differ from its completed summary")
    if not (run / "analysis.json").is_file():
        raise SourceUnavailable("source_analysis_missing")
    analysis_bytes = (run / "analysis.json").read_bytes()
    analysis = json.loads(analysis_bytes)
    if (analysis.get("run_name") != identifier or analysis.get("job") != "sae_type_intervention"
            or analysis.get("layer") != layer or analysis.get("feature_sets") != selections
            or analysis.get("feature_bank_sha256")
            != sha256(json.dumps(selections, sort_keys=True).encode())
            or analysis.get("counts", {}).get("baselines") != 66
            or analysis.get("counts", {}).get("interventions") != len(responses)
            or run_directory(root, analysis.get("run_dir")) != run):
        raise ValueError("Source analyzed feature sets/counts disagree with collected artifacts")
    generated = root / (
        "experiments/assets/overnight_generated/" + identifier + "_feature_bank.json"
    )
    if not generated.is_file():
        raise SourceUnavailable("generated_feature_bank_missing")
    generated_bytes = generated.read_bytes()
    bank = json.loads(generated_bytes)
    if (bank.get("model_id") != discovery.MODEL or bank.get("layer") != layer
            or bank.get("sae_repo_id") != discovery.SAE_REPO
            or bank.get("selections") != selections
            or run_directory(root, bank.get("source_run")) != run):
        raise ValueError("Generated source bank differs from verified discovery")
    if not nonempty:
        raise SourceUnavailable("verified_discovery_all_types_empty_no_intervention_candidate")
    provenance = {
        "source_job_id": identifier, "source_job_fingerprint": fingerprint(source_job),
        "source_run_directory": run.relative_to(root).as_posix(),
        "source_config_sha256": sha256(submitted_bytes),
        "source_collection_receipt_sha256": receipt_sha,
        "source_archive_sha256": receipt["archive_sha256"],
        "source_collection_scope": receipt["scope"],
        "source_selected_features_sha256": hashes["selected_features.json"],
        "source_summary_sha256": hashes["summary.json"],
        "source_runtime_sha256": hashes["runtime.json"],
        "source_cohort_sha256": discovery.COHORT_SHA256,
        "source_analysis_sha256": sha256(analysis_bytes),
        "source_generated_bank_sha256": sha256(generated_bytes),
        "source_discovery_system_prompt": SYSTEM, "source_target_system_prompt_identical": True,
        "source_min_group_support": 1, "source_top_n_per_type": 6,
        "source_feature_sets_nonempty": nonempty,
    }
    return bank, provenance


def build_inputs(root, plan, state, *, layers=LAYERS):
    root = Path(root).resolve()
    layers = selected_layers(layers)
    _, target_sha = frozen_cohort(root)
    if target_sha != FRESH_SHA256:
        raise ValueError("Reused transfer benchmark SHA256 changed")
    files, jobs, skipped = {}, [], []
    for layer in layers:
        try:
            source_bank, source = verified_source(root, layer, plan, state)
        except SourceUnavailable as error:
            skipped.append({"source_job_id": SOURCE_IDS[layer], "reason": str(error)})
            continue
        bank_path = f"experiments/assets/greedy_20261006_verified_layer_l{layer}_feature_bank.json"
        bank = copy.deepcopy(source_bank)
        bank.update(
            evaluation_role=ROLE, feature_selection_allowed=False, feature_reranking_allowed=False,
            source_provenance=copy.deepcopy(source), all_empty_types_retained=True,
            independent_final_test=False, evaluation_is_reused_benchmark=True,
        )
        rendered_bank = json.dumps(bank, ensure_ascii=False, indent=2) + "\n"
        files[bank_path] = rendered_bank
        name = f"research_20261006_greedy_discovered_l{layer}_reused_transfer"
        provenance = {
            **source, "cohort_path": COHORT_PATH, "cohort_sha256": target_sha,
            "additional_cases_path": COHORT_PATH, "additional_cases_sha256": target_sha,
            "feature_bank_path": bank_path,
            "feature_bank_sha256": sha256(rendered_bank.encode("utf-8")),
            "evaluation_role": ROLE, "feature_selection_allowed": False,
            "feature_reranking_allowed": False, "fresh_outcomes_read_for_selection": False,
            "posthoc_case_selection_allowed": False, "outcome_based_bank_selection_allowed": False,
            "outcome_based_layer_selection_allowed": False,
            "outcome_based_dose_selection_allowed": False,
            "prespecified_layers": list(LAYERS), "type_universal_claim": False,
            "layer_optimum_claim": False, "independent_final_test": False,
            "independent_generalization": False, "evaluation_is_reused_benchmark": True,
            "interpretation_limit": LIMITATION,
        }
        config = {
            "run": {"name": name, "job": "sae_type_intervention"},
            "model": {"id": discovery.MODEL, "layer": layer, "dtype": "auto", "device_map": "auto"},
            "sae": {"repo_id": discovery.SAE_REPO, "operation": "suppress",
                    "feature_bank_path": bank_path, "fractions": [0.25, 0.5, 1.0],
                    "encode_batch_size": 32, "random_seeds": [19101, 19102, 19103],
                    "random_match_attempts": 64},
            "generation": {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                           "system_prompt": SYSTEM, "max_new_tokens": 64},
            "probe": {"cohort_path": COHORT_PATH, "additional_cases_path": COHORT_PATH,
                      "include_numeric_controls": True, "include_transfer_probes": False,
                      "evaluate_discovery": False, "discovery_requires_behavior": False,
                      "token_site": "last", "evaluation_role": ROLE},
            "provenance": provenance,
            "colab": {"gpu": "G4"},
            "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                       "output_root": "/content/mindscopex_artifacts"},
        }
        path = "experiments/configs/" + name + ".toml"
        files[path] = discovery.render_toml(config)
        entry = job(
            name, path, "All verified L31/L39/L63 DEV bank selections on the entire fixed reused "
            "42-case benchmark and all three doses; not an unseen final test "
            "or a best-layer search.",
            timeout=3600, dependencies=[SOURCE_IDS[layer]],
        )
        entry.update(
            evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
            expected_pair_cases=24, expected_counterfactual_cases=12, expected_arithmetic_cases=6,
            expected_total_cases=42, feature_selection_allowed=False,
            feature_reranking_allowed=False, evaluation_is_reused_benchmark=True,
            independent_final_test=False, independent_generalization=False,
            prespecified_layers=list(LAYERS), operational_requested_layers=list(layers),
        )
        jobs.append(entry)
    return files, jobs, skipped


def save_fixed_inputs(root, files):
    # Preflight all targets before creating inputs; never replace a changed same-name input.
    for relative, text in files.items():
        target = root / relative
        if target.exists() and target.read_bytes() != text.encode("utf-8"):
            raise ValueError("Changed frozen layer transfer input: " + relative)
    discovery.save_new_inputs(root, files)


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False, layers=LAYERS):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before = queue_path.read_bytes()
    plan = json.loads(before)
    if not state_path.is_file():
        return {"applied": False, "new_jobs": [], "added_job_ids": [],
                "skipped": [{"reason": "source_state_missing"}],
                "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(plan["jobs"])}
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    if state.get("deadline") != plan["deadline"]:
        raise ValueError("Source queue/state deadlines disagree")
    files, additions, skipped = build_inputs(root, plan, state, layers=layers)
    save_fixed_inputs(root, files)
    for entry in additions:
        validate_provenance_assets(
            tomllib.loads((root / entry["config"]).read_text(encoding="utf-8")), root
        )
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != before or state_path.read_bytes() != state_bytes:
        raise ValueError("Queue/state changed during preparation; retry the current snapshot")
    if apply and additions:
        atomic_json(queue_path, updated)
    return {
        "applied": bool(apply and additions), "new_jobs": additions, "skipped": skipped,
        "added_job_ids": [entry["id"] for entry in additions], "prespecified_layers": list(LAYERS),
        "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(updated["jobs"]),
        "evaluation_role": ROLE, "evaluation_is_reused_benchmark": True,
        "independent_final_test": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS, choices=LAYERS,
                        help="Operational subset only; all three layers remain prespecified")
    parser.add_argument("--apply", action="store_true",
                        help="Explicitly append verified follow-ups")
    args = parser.parse_args()
    result = prepare(args.queue, state_path=args.state, apply=args.apply, layers=args.layers)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
