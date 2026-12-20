"""Prepare two DEV jobs covering the remaining 16 frozen cat24 components."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    REQUIRED,
    SOURCE,
    json_bytes,
    render_toml,
    resolve,
    save_fixed,
    sha256,
    verified_payloads,
)
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

ROLE = "exploratory_development_component_decomposition"
PREFIX = "research_20261006_greedy_cat_remaining"
ASSET_PREFIX = "experiments/assets/greedy_20261006_cat_remaining"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"


def source_inputs(root, source_run):
    """Use immutable source definitions and completeness, never fresh outcomes."""
    root = Path(root).resolve()
    run = resolve(root, source_run)
    required = (*REQUIRED, "runtime.json", "identity_audit.json")
    data, digests, receipt = verified_payloads(run, required)
    submitted_bytes = (run / "config.toml").read_bytes()
    config = tomllib.loads(submitted_bytes.decode("utf-8"))
    snapshot = copy.deepcopy(data["config_snapshot.json"])
    policy = snapshot.pop("effective_generation_policy", {})
    operation = snapshot.pop("sae_operation", None)
    runtime = data["runtime.json"]
    if (
        config != snapshot or operation != "suppress"
        or config["run"].get("job") != "sae_type_intervention"
        or config["model"].get("id") != "Qwen/Qwen3.5-27B"
        or config["model"].get("layer") != 55
        or config["sae"].get("repo_id") != SAE_REPO
        or config["sae"].get("operation", "suppress") != "suppress"
        or config["generation"].get("seeds") != [42]
        or config["generation"].get("do_sample") is not False
        or config["generation"].get("num_beams") != 1
        or policy.get("do_sample") is not False
        or policy.get("num_beams") != 1
        or policy.get("generation_seeds") != [42]
        or policy.get("model_training") is not False
        or runtime.get("effective_generation_policy") != policy
        or runtime.get("model_id") != config["model"]["id"]
        or runtime.get("layer_zero_based") != 55
    ):
        raise ValueError("Source must verify the original L55 greedy42 suppression execution")
    bank_path = resolve(root, config["sae"]["feature_bank_path"])
    bank_bytes = bank_path.read_bytes()
    bank = json.loads(bank_bytes)
    archived = data["feature_bank_source.json"]
    if (
        resolve(root, archived["path"]) != bank_path
        or bank != archived["bank"]
        or bank.get("selections") != data["selected_features.json"]
        or bank.get("model_id") != config["model"]["id"]
        or bank.get("layer") != 55 or bank.get("sae_repo_id") != SAE_REPO
    ):
        raise ValueError("Source frozen feature bank differs from archived coordinates/IDs")
    members = bank["selections"]["cat24"]["members"]
    ids = [member["feature_id"] for member in members]
    if (
        len(ids) != 24 or len(set(ids)) != 24
        or any(type(fid) is not int or not 0 <= fid < 81920 for fid in ids)
    ):
        raise ValueError("Expected 24 unique ordered IDs in the exact W80K SAE")
    original_names = {"cat24"}
    for fid in ids[:8]:
        for kind in ("single", "leave_out"):
            name = f"cat24__{kind}_{fid}"
            original_names.add(name)
            selection = bank["selections"].get(name, {})
            actual = [member["feature_id"] for member in selection.get("members", [])]
            expected = [fid] if kind == "single" else [other for other in ids if other != fid]
            if actual != expected:
                raise ValueError("Source first-eight single/LOO bank does not match ordered cat24")
    if set(bank["selections"]) != original_names:
        raise ValueError("Source must be exactly full24 plus the original first-eight components")
    selection = data["case_selection.json"]
    case_ids = selection["selection"]["case_ids"]
    baselines, rows, summary = data["baselines.json"], data["responses.json"], data["summary.json"]
    if (
        len(case_ids) != 11 or len(set(case_ids)) != 11
        or selection["selected_case_ids"] != case_ids
        or len(baselines) != 11 or {r["case_id"] for r in baselines} != set(case_ids)
        or summary.get("n_baselines") != len(baselines)
        or receipt.get("baseline_rows") != len(baselines)
        or summary.get("n_interventions") != len(rows)
        or receipt.get("intervention_rows") != len(rows)
        or summary.get("identity_mismatches") != 0
        or data["identity_audit.json"].get("mismatches") != 0
        or data["identity_audit.json"].get("all_cases_all_seeds") is not True
    ):
        raise ValueError("Source must preserve complete 11-case counts and identity")
    if any(r.get("seed") != 42 or r.get("enable_thinking") is not False
           or r.get("valid_complete_answer") is not True for r in baselines):
        raise ValueError("Source baselines must be complete, non-thinking, greedy42")
    expected_keys = {
        (case_id, name, fraction, 42)
        for case_id in case_ids for name in original_names
        for fraction in config["sae"]["fractions"]
    }
    actual_keys = [(r["case_id"], r["source_type"], r["fraction"], r.get("seed"))
                   for r in rows if r["arm"] == "suppress"]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        raise ValueError("Original first-eight component matrix is incomplete or duplicated")
    return {
        "config": config, "bank": bank, "members": members, "case_ids": case_ids,
        "original_cohort": data["original_cohort.json"],
        "case_selection": selection["selection"],
        "source_archive_sha256": receipt["archive_sha256"],
        "source_config_sha256": sha256(submitted_bytes),
        "source_bank_sha256": sha256(bank_bytes), "source_file_sha256": digests,
    }


def make_jobs(root=ROOT, source_run=SOURCE):
    root = Path(root).resolve()
    source = source_inputs(root, source_run)
    members = source["members"]
    cohort_path, case_path, audit_path = (
        ASSET_PREFIX + suffix for suffix in ("_cohort.json", "_cases.json", "_source_audit.json")
    )
    audit = {
        "evaluation_role": ROLE, "source_run": str(source_run),
        "source_run_name": source["config"]["run"]["name"],
        "source_archive_sha256": source["source_archive_sha256"],
        "source_config_sha256": source["source_config_sha256"],
        "source_bank_sha256": source["source_bank_sha256"],
        "source_file_sha256": source["source_file_sha256"],
        "original_ordered_feature_ids": [m["feature_id"] for m in members],
        "already_tested_feature_ids": [m["feature_id"] for m in members[:8]],
        "remaining_feature_ids": [m["feature_id"] for m in members[8:]],
        "selection_rule": "All remaining ordered components; no selection by their effects.",
        "new_feature_components": 16, "new_main_conditions": 32,
        "independent_target_cases": 1, "source_case_ids": source["case_ids"],
        "feature_selection_allowed": False, "independent_generalization": False,
        "limitation": (
            "All cases are known DEVELOPMENT material. A single feature can be tested alone, "
            "or excluded while the other 23 are suppressed. Neither establishes a minimum set "
            "or global necessity. Single/LOO edit norms differ; even count-matched LOO23 arms "
            "can differ in norm. Interpret composition-specific effects with separate norm "
            "diagnostics, recipient activations, normal cases and matched random controls."
        ),
    }
    save_fixed(root / cohort_path, json_bytes(source["original_cohort"]))
    save_fixed(root / case_path, json_bytes(source["case_selection"]))
    save_fixed(root / audit_path, json_bytes(audit))
    additions = []
    for chunk, start in enumerate((8, 16), 1):
        chosen = members[start:start + 8]
        selections = {}
        for member in chosen:
            fid = member["feature_id"]
            for kind in ("single", "leave_out"):
                name = f"cat24__{kind}_{fid}"
                selections[name] = {
                    "source_type": name,
                    "parent_type": source["bank"]["selections"]["cat24"].get(
                        "parent_type", "premise"
                    ),
                    "refinement_kind": kind, "target_feature_id": fid,
                    "ignored_fixed_source_coefficients": True,
                    "members": [copy.deepcopy(member)] if kind == "single" else [
                        copy.deepcopy(other) for other in members if other["feature_id"] != fid
                    ],
                }
        bank_path = f"{ASSET_PREFIX}_chunk{chunk:02d}_bank.json"
        bank = copy.deepcopy(source["bank"])
        bank.update(selections=selections, evaluation_role=ROLE,
                    feature_selection_allowed=False, independent_generalization=False)
        save_fixed(root / bank_path, json_bytes(bank))
        name = f"{PREFIX}_chunk{chunk:02d}"
        config = copy.deepcopy(source["config"])
        config["run"]["name"] = name
        config["sae"].update(feature_bank_path=bank_path, fractions=[1.0], operation="suppress")
        config["probe"].update(cohort_path=cohort_path, case_selection_path=case_path,
                               evaluate_discovery=True, evaluation_role=ROLE)
        config["provenance"] = {
            "cohort_path": cohort_path, "cohort_sha256": sha256((root / cohort_path).read_bytes()),
            "case_selection_path": case_path,
            "case_selection_sha256": sha256((root / case_path).read_bytes()),
            "feature_bank_path": bank_path,
            "feature_bank_sha256": sha256((root / bank_path).read_bytes()),
            "source_audit_path": audit_path,
            "source_audit_sha256": sha256((root / audit_path).read_bytes()),
            "source_archive_sha256": source["source_archive_sha256"],
            "source_bank_sha256": source["source_bank_sha256"],
            "same_legacy_system_prompt": True, "same_source_cases_and_seed": True,
            "feature_selection_allowed": False, "fresh_outcomes_read_for_selection": False,
            "independent_generalization": False, "minimum_set_claim_allowed": False,
            "norm_confounded_comparisons": True,
        }
        path = "experiments/configs/" + name + ".toml"
        save_fixed(root / path, render_toml(config))
        entry = job(
            name, path,
            "Systematic known-DEV decomposition: eight remaining components, each alone and "
            "left out of24, own active coefficients at alpha1; no minimal-set claim.",
            timeout=3600, dependencies=[source["config"]["run"]["name"]],
        )
        entry.update(
            evaluation_role=ROLE, provenance=copy.deepcopy(config["provenance"]),
            expected_total_cases=11, independent_target_cases=1,
            expected_feature_components=8, expected_selections=16,
            feature_selection_allowed=False, independent_generalization=False,
            minimum_set_claim_allowed=False,
        )
        additions.append(entry)
    return additions


def prepare(queue_path, *, root=ROOT, source_run=SOURCE, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    additions = make_jobs(root, source_run)
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during preparation; no concurrent overwrite allowed")
    if apply:
        atomic_json(queue_path, updated)
    return {"applied": apply, "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(updated["jobs"]), "new_jobs": additions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "experiments/queues/greedy_20261006.json")
    parser.add_argument("--source-run", default=SOURCE)
    parser.add_argument("--apply", action="store_true", help="Explicitly append; no GPU calls")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, source_run=args.source_run, apply=args.apply),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
