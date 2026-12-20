"""Pure recovered-typepilot ON8192 proposals; original FULL/workflow stay immutable."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_reasoning_budget_followup_v2 as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import append_targeted_reasoning_budget_followup_20261007 as frozen  # noqa: E402
from scripts import audit_targeted_typepilot_family_recovery_20261007 as recovery  # noqa: E402
from scripts import prepare_targeted_reasoning_budget_proposals_20261007 as routing  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

common, native = frozen.common, frozen.native
encoded = frozen.encoded
JOB_PATH = "experiments/jobs/targeted_reasoning_budget_followup_v2.py"
SCRIPT_PATH = "scripts/prepare_targeted_reasoning_budget_followup_v2_20261007.py"
PINNED_SUPPORT = {
    frozen.JOB_PATH: "b469aa2680797a8f7bf0b3a4e165dea986047bc8cfe85b9006f5967ad91fed1e",
    frozen.BUILDER_PATH: "7b6a1fd156493eab9cc10a74a3b7839b7e2d1a1a5645a39cad1589ae48ebbe06",
    "scripts/audit_targeted_typepilot_family_recovery_20261007.py": (
        "5d63370216ac7c52629d121b89dade6edf30c45b252afbec14199397eabc8ff7"
    ),
    recovery.original.JOB_PATH: recovery.JOB_SHA,
    recovery.original.BUILDER_PATH: recovery.HELPER_SHA,
}
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            *PINNED_SUPPORT,
            frozen.COMMON_PATH,
            frozen.MANIFEST_PATH,
            recovery.ASSET,
            "scripts/prepare_targeted_reasoning_budget_proposals_20261007.py",
            "experiments/jobs/greedy_counterfactual_behavior.py",
            "experiments/jobs/cohort_reasoning_behavior.py",
            "experiments/jobs/sae_precision_bridge.py",
            "src/mindscopex_analysis/generation.py",
            "src/mindscopex_analysis/models.py",
        )
    )
)
REQUIRED = frozen.REQUIRED
SELECTION = "lexicographic_eligible_DISC_case_IDs_at_most8_per_model_without_admitted_repeats"


def verify_frozen_support(root=ROOT):
    for path, sha in PINNED_SUPPORT.items():
        if common.digest((Path(root) / path).read_bytes()) != sha:
            raise ValueError("Original_budget_or_family_recovery_support_changed")


def workflow_evidence(run, config, *, root=ROOT, plan=None, state=None):
    if (plan is None) != (state is None):
        raise ValueError("Queue_and_state_must_be_supplied_together")
    if state is None:
        return {
            "status": "not_supplied",
            "original_state_modified": False,
            "controller_success_inferred": False,
        }
    entries = [j for j in plan.get("jobs", []) if j["id"] == config["run"]["name"]]
    if len(entries) != 1:
        raise ValueError("Unique_actual_source_queue_routing_required")
    entry = entries[0]
    prior = state.get("jobs", {}).get(entry["id"], {})
    if (
        prior.get("fingerprint") != fingerprint(entry)
        or routing.resolve_run(prior.get("run_dir"), root=root) != run
        or (Path(root) / entry["config"]).read_bytes() != (run / "config.toml").read_bytes()
        or entry.get("dataset_sha256") != recovery.ASSET_SHA
        or entry.get("model_id") != config["model"]["id"]
        or prior.get("status") not in {"failed", "succeeded"}
        or prior.get("status") == "failed"
        and prior.get("error") != "analysis returned 1"
    ):
        raise ValueError(
            "Actual_complete_source_routing_and_only_preserved_CPU_audit_failure_required"
        )
    return {
        "status": prior["status"],
        "error": prior.get("error"),
        "fingerprint": prior["fingerprint"],
        "original_state_modified": False,
        "controller_success_inferred": False,
        "failed_original_requires_fresh_scientific_recovery": prior["status"] == "failed",
    }


def audited_source(run_dir, root=ROOT, *, plan=None, state=None):
    """Exact asset/V1 only: fresh scientific FULL recovery, never a cached sidecar."""
    root = Path(root).resolve()
    run = routing.resolve_run(str(run_dir), root=root)
    verify_frozen_support(root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    recovery.exact_cases(config, root=root)
    workflow = workflow_evidence(run, config, root=root, plan=plan, state=state)
    audit = recovery.audit_run(run, root=root)
    if audit.get("status") != "verified_complete_multimodel_behavior":
        raise ValueError("Fresh_recovered_FULL_native_source_required")
    proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
    cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
    rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    model_id, revision = config["model"]["id"], config["model"].get("revision")
    manifest = json.loads((root / frozen.MANIFEST_PATH).read_bytes())["models"][model_id]
    if (
        revision != manifest["revision"]
        or proof.get("head_dtype") != "torch.bfloat16"
        or not isinstance(proof.get("transformers_version"), str)
        or proof.get("config_sha256") != manifest["config_sha256"]
        or not typed_equal(proof.get("verified_snapshot_shards"), manifest["shards"])
        or proof.get("native_consumed_files_attested") is not False
    ):
        raise ValueError("Actual_source_pinned_native_snapshot_and_package_identity_required")
    evidence = {
        "run_dir": run.relative_to(root).as_posix(),
        "source_job": config["run"]["job"],
        "archive_sha256": audit["archive_sha256"],
        "file_sha256": audit["file_sha256"],
        "config_sha256": common.digest((run / "config.toml").read_bytes()),
        "source_zip_sha256": common.digest((run / "source.zip").read_bytes()),
        "source_dataset_sha256": recovery.ASSET_SHA,
        "family_collision_recovery": audit["family_collision_recovery"],
        "original_workflow": workflow,
    }
    return {
        "status": "verified_FULL_source",
        "run_dir": str(run),
        "cases": cases,
        "rows": rows,
        "source_evidence": evidence,
        "model_manifest": manifest,
        "source_model_revision": revision,
        "source_loading_protocol": "targeted_common_immutable_snapshot",
        "source_transformers_version": proof["transformers_version"],
        "source_torch_version": proof.get("torch_version"),
    }


qualified_cases = frozen.qualified_cases


def config_for(asset, path, raw):
    return {
        "run": {"name": asset["run_name"], "job": science.JOB},
        "model": {
            "id": asset["model_manifest"]["id"],
            "revision": asset["source_model_revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seed": 42,
            "enable_thinking": True,
            "max_new_tokens": 8192,
            "system_prompt": native.MAIN_SYSTEM,
            "use_cache": True,
            "max_retries": 0,
        },
        "probe": {"cohort_path": path, "source_budget": 4096, "followup_budget": 8192},
        "provenance": {
            "cohort_path": path,
            "cohort_sha256": common.digest(raw),
            "model_revision": asset["source_model_revision"],
            "model_config_sha256": asset["model_manifest"]["config_sha256"],
            **{
                key + "_path": value
                for key, value in (
                    ("job_source", JOB_PATH),
                    ("builder_source", SCRIPT_PATH),
                    ("common_helper_source", frozen.COMMON_PATH),
                )
            },
            **{
                key + "_sha256": asset["source_code_sha256"][value]
                for key, value in (
                    ("job_source", JOB_PATH),
                    ("builder_source", SCRIPT_PATH),
                    ("common_helper_source", frozen.COMMON_PATH),
                )
            },
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    verify_frozen_support(root)
    raw = (root / config["probe"]["cohort_path"]).read_bytes()
    if common.digest(raw) != config["provenance"]["cohort_sha256"]:
        raise ValueError("Frozen_new_followup_original_source_rows_changed")
    asset = json.loads(raw)
    science.validate_asset(asset)
    science.validate_config(config, asset)
    if not typed_equal(config, config_for(asset, config["probe"]["cohort_path"], raw)):
        raise ValueError("Exact_new_native_budget_recipe_required")
    if set(asset.get("source_code_sha256", {})) != set(SOURCE_CLOSURE):
        raise ValueError("Exact_budget_source_closure_inventory_required")
    for path, sha in asset["source_code_sha256"].items():
        if common.digest((root / path).read_bytes()) != sha:
            raise ValueError("Frozen_new_budget_source_closure_changed")
    if (
        asset.get("selection_rule") != SELECTION
        or asset.get("max_eligible_cases_per_model") != 8
        or len(asset["cases"]) > 8
        or [c["case_id"] for c in asset["cases"]] != sorted(c["case_id"] for c in asset["cases"])
    ):
        raise ValueError("Prospective_lexicographic_bounded_DISC_selection_required")
    return asset


def admitted_cases(plan, *, root=ROOT):
    by_model = defaultdict(set)
    if plan is None:
        return by_model
    for entry in plan.get("jobs", []):
        if not entry["id"].startswith(science.PREFIX):
            continue
        config = tomllib.loads((Path(root) / entry["config"]).read_text(encoding="utf8"))
        asset = load_inputs(config, root=root)
        if config["run"]["name"] != entry["id"]:
            raise ValueError("Actual_admitted_budget_identity_changed")
        existing = by_model[config["model"]["id"]]
        requested = {c["case_id"] for c in asset["cases"]}
        if existing & requested:
            raise ValueError("Duplicate_model_case_8192_admission_forbidden")
        existing.update(requested)
    if any(len(values) > 8 for values in by_model.values()):
        raise ValueError("Previously_admitted_budget_exceeds_fixed_model_cap")
    return by_model


def verify_selection(asset, reader, *, root=ROOT):
    """Rebuild the prospectively frozen lexicographic pool, never from 8192 outcomes."""
    previous = asset.get("already_admitted_case_ids")
    if (
        not isinstance(previous, list)
        or previous != sorted(set(previous))
        or any(type(cid) is not str for cid in previous)
        or len(previous) > 8
    ):
        raise ValueError("Frozen_prior_admitted_case_inventory_required")
    candidates = {}
    directories = asset.get("selection_source_run_directories")
    if (
        not isinstance(directories, list)
        or not directories
        or len(set(directories)) != len(directories)
    ):
        raise ValueError("Frozen_unique_FULL_selection_source_inventory_required")
    for directory in directories:
        source = reader(directory, root=root)
        if source["model_manifest"]["id"] != asset["model_manifest"]["id"]:
            raise ValueError("No_model_mixing_in_conditional_selection")
        for case in qualified_cases(source):
            cid = case["case_id"]
            if cid in candidates:
                raise ValueError("Duplicate_actual_selection_candidate")
            candidates[cid] = case
    ids = sorted(candidates)
    selected = [cid for cid in ids if cid not in previous][: 8 - len(previous)]
    if not typed_equal(ids, asset.get("selection_candidate_case_ids")) or not typed_equal(
        [candidates[cid] for cid in selected], asset["cases"]
    ):
        raise ValueError("Actual_eligible_DISC_lexicographic_cap_selection_changed")
    return True


def build_inputs(source_runs, *, root=ROOT, plan=None, state=None, source_reader=None):
    root = Path(root).resolve()
    verify_frozen_support(root)
    reader = source_reader or (
        lambda path, root: audited_source(path, root=root, plan=plan, state=state)
    )
    admitted = admitted_cases(plan, root=root)
    groups, reports = defaultdict(list), []
    if len(set(map(str, source_runs))) != len(source_runs):
        raise ValueError("Duplicate_source_runs_not_allowed")
    seen = set()
    for directory in source_runs:
        source = reader(directory, root=root)
        selected = qualified_cases(source)
        reports.append(
            {
                "run_directory": source["source_evidence"]["run_dir"],
                "model_id": source["model_manifest"]["id"],
                "eligible_DISC_truncations": len(selected),
                "eligibility_coverage": "source_local_complete_DISC_pairs_only",
                "original_workflow": source["source_evidence"]["original_workflow"],
                "source_archive_sha256": source["source_evidence"]["archive_sha256"],
                "cases": [
                    routing.selected_summary(c)
                    for c in sorted(selected, key=lambda c: c["case_id"])
                ],
            }
        )
        for case in selected:
            key = (source["model_manifest"]["id"], case["case_id"])
            if key in seen:
                raise ValueError("Conflicting_duplicate_source_case_across_runs")
            seen.add(key)
            groups[key[0]].append((case, source))
    code_sha = {path: common.digest((root / path).read_bytes()) for path in SOURCE_CLOSURE}
    files, jobs = {}, []
    for model_id, values in sorted(groups.items()):
        selected = sorted(values, key=lambda p: p[0]["case_id"])
        part = [p for p in selected if p[0]["case_id"] not in admitted[model_id]][
            : 8 - len(admitted[model_id])
        ]
        if not part:
            continue
        source = part[0][1]
        regime = (
            source["source_model_revision"],
            source["source_transformers_version"],
            source["source_torch_version"],
        )
        if any(
            (
                s["source_model_revision"],
                s["source_transformers_version"],
                s["source_torch_version"],
            )
            != regime
            for _, s in part
        ):
            raise ValueError("One_exact_native_source_regime_per_model_followup_required")
        cases = [p[0] for p in part]
        asset = {
            "schema_version": 1,
            "evaluation_role": science.ROLE,
            "model_manifest": source["model_manifest"],
            "source_model_revision": regime[0],
            "source_loading_protocol": source["source_loading_protocol"],
            "source_transformers_version": regime[1],
            "source_torch_version": regime[2],
            "source_dataset_sha256": recovery.ASSET_SHA,
            "source_budget": 4096,
            "followup_budget": 8192,
            "cases": cases,
            "source_results_modified": False,
            "combine_with_full96_accuracy_allowed": False,
            "CF_heldout_used_for_selection": False,
            "eligibility_coverage": "source_local_complete_DISC_pairs_only",
            "whole96_eligibility_complete": False,
            "family_projection_protocol": science.FAMILY_PROTOCOL,
            "source_code_sha256": code_sha,
            "selection_rule": SELECTION,
            "max_eligible_cases_per_model": 8,
            "already_admitted_case_ids": sorted(admitted[model_id]),
            "selection_candidate_case_ids": [p[0]["case_id"] for p in selected],
            "selection_source_run_directories": [
                r["run_directory"] for r in reports if r["model_id"] == model_id
            ],
            "interpretation_limit": science.LIMIT,
        }
        tag = next(k for k, v in common.MODELS.items() if v == model_id).lower().replace("-", "")
        name = science.PREFIX + tag + "_" + common.digest(encoded(asset))[:12]
        asset["run_name"] = name
        raw = encoded(asset)
        ap, cp = "experiments/assets/" + name + ".json", "experiments/configs/" + name + ".toml"
        config = config_for(asset, ap, raw)
        science.validate_asset(asset)
        science.validate_config(config, asset)
        files.update({ap: raw, cp: render_toml(config).encode()})
        estimate = sum(2.0 * c["source_trap_ON4096"]["elapsed_seconds"] for c in cases)
        entry = job(name, cp, science.LIMIT, timeout=max(2400, int(estimate + 900)))
        entry.update(
            expected_generations=len(cases),
            source_budget=4096,
            followup_budget=8192,
            max_attempts=1,
            min_remaining_seconds=max(600, int(estimate + 300)),
            outcome_conditioned_followup=True,
            source_results_modified=False,
            combine_with_full96_accuracy_allowed=False,
            source_original_failures_preserved=True,
            evaluation_role=science.ROLE,
            source_dependencies_not_controller_success_gated=True,
            analysis=[
                {
                    "argv": [
                        frozen.CPU_PYTHON,
                        SCRIPT_PATH,
                        "--analyze-run",
                        "{run_dir}",
                        "--queue",
                        "experiments/queues/targeted_validation_20261007.json",
                        "--state",
                        "/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json",
                    ],
                    "timeout_seconds": 900,
                }
            ],
        )
        jobs.append(entry)
    return (
        files,
        jobs,
        {
            "status": "pure_recovered_source_ON8192_proposals",
            "proposals": len(jobs),
            "source_reports": reports,
            "GPU_calls": 0,
            "queue_writes": 0,
            "source_workflow_state_modified": False,
            "selected_subsets_are_not_common4model_accuracy": True,
        },
    )


def audit_run(run_dir, root=ROOT, *, plan=None, state=None):
    root = Path(root).resolve()
    run = routing.resolve_run(str(run_dir), root=root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset = load_inputs(config, root=root)
    values, all_hashes, receipt = verify_full_bundle(run, REQUIRED)

    def reader(path, root):
        return audited_source(path, root=root, plan=plan, state=state)

    verify_selection(asset, reader, root=root)
    # Original numeric/token/runtime/source-zip/scoring body, SAME code, isolated bindings only.
    original_body = science.isolated_function(
        frozen.audit_run,
        {
            "probe": science,
            "audited_source": reader,
            "qualified_cases": qualified_cases,
            "verified_files": verify_full_bundle,
        },
    )
    proof = original_body(run, root=root)
    if (
        not typed_equal(all_hashes, proof["file_sha256"])
        or receipt["archive_sha256"] != proof["archive_sha256"]
    ):
        raise ValueError("Whole_FULL_vs_original_numeric_auditor_identity_changed")
    if not typed_equal(values["cohort.json"], asset):
        raise ValueError("Actual_new_cohort_changed")
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        for path, sha in asset["source_code_sha256"].items():
            if uploaded.namelist().count(path) != 1 or common.digest(uploaded.read(path)) != sha:
                raise ValueError("All_uploaded_reused_and_new_scientific_sources_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    states = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    for row in values["baselines.json"]:
        case, old = cases[row["case_id"]], cases[row["case_id"]]["source_trap_ON4096"]
        for field, expected in (
            ("semantic_family", case["family"]),
            ("family", case["primary_type"]),
            ("evaluation_role", science.ROLE),
            ("family_projection_protocol", science.FAMILY_PROTOCOL),
            ("source_OFF_answer", case["source_trap_OFF64"]["answer"]),
            (
                "source_original_workflow_status",
                case["source_evidence"]["original_workflow"]["status"],
            ),
            ("first_head_logits", old["first_head_logits"]),
            ("multimodal_text_content", old["multimodal_text_content"]),
            ("ended_with_eos", row["generated_token_ids"][-1] in row["eos_token_ids"]),
            ("legacy_textual_thinking_fallback_used", False),
        ):
            if not typed_equal(row.get(field), expected):
                raise ValueError(
                    "Explicit_scorer_family_and_actual_original_native_head_metadata_changed"
                )
        if tensor_digest(states[row["case_id"]]) != old["first_head_input_sha256"]:
            raise ValueError("Original_ON_actual_head_input_identity_changed")
    for field in ("completed", "total", "n_baselines"):
        if not typed_equal(values["progress.json"].get(field), len(cases)):
            raise ValueError("Typed_complete_followup_counts_required")
    if not typed_equal(receipt.get("baseline_rows"), len(cases)) or not typed_equal(
        receipt.get("intervention_rows"), 0
    ):
        raise ValueError("Typed_full_once_per_case_collection_counts_required")
    return {
        **proof,
        "status": "verified_complete_recovered_typepilot_separate_ON8192_followup",
        "FULL_all_member_hashes_verified": True,
        "file_sha256": all_hashes,
        "original_numeric_audit_code_identical": original_body.__code__
        is frozen.audit_run.__code__,
        "original_frozen_module_globals_modified": False,
        "family_projection_protocol": science.FAMILY_PROTOCOL,
        "source_original_workflow_states_preserved": True,
        "counts": {"cases": len(cases), "baselines": len(cases), "interventions": 0},
        "signals": proof["summary"]["outcomes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", action="append", default=[])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        run = args.audit_run or args.analyze_run
        proof = audit_run(run, plan=plan, state=state)
        if args.analyze_run:
            save_fixed(run / "analysis.json", encoded(proof))
        print(json.dumps(proof, ensure_ascii=False))
        return
    files, jobs, status = build_inputs(args.source_run, plan=plan, state=state)
    pp = "experiments/plans/" + science.PREFIX + common.digest(encoded(jobs))[:12] + ".json"
    if args.prepare and jobs:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / pp, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {
                **status,
                "prepared": bool(args.prepare and jobs),
                "proposal_path": pp,
                "files": list(files),
                "jobs": jobs,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
