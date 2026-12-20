"""CPU-only finite DISC ON8192 proposals from actual, audited native FULL sources.

This does not dispatch, collect, change a queue, or rewrite the original results.
The frozen scientific builder/auditor remains the authoritative eligibility rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import append_targeted_reasoning_budget_followup_20261007 as frozen  # noqa: E402

SOURCE_PATTERN = re.compile(
    r"targeted_20261007_(?:structural96_(?:2b|35ba3b)|"
    r"typepilot96v2_(?:2b|9b|27b|35ba3b))_c[0-9]{2}\Z"
)
ALLOWED_ASSETS = {
    "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json",
    "experiments/assets/targeted_type_expansion_20261007_v2.json",
}
LIMIT = (
    "Outcome-conditioned DISC truncation diagnostic, not whole-dataset accuracy. "
    "Each ON8192 generation restarts from the original input; the complete first "
    "4096 generated token IDs must be identical to the actual source before a "
    "completed correct answer can count as recovery. Original OFF64/ON4096 "
    "results remain immutable. Computed/uncollected/failed sources are excluded. "
    "Unknown legacy27B native loading cannot be retrospectively repinned."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def resolve_run(value, *, root=ROOT):
    root = Path(root).resolve()
    if type(value) is not str or not value:
        raise ValueError("Actual_source_run_path_required")
    value = value.replace("\\", "/")
    for prefix in ("/mnt/d/dev/colab/", "D:/dev/colab/", "d:/dev/colab/"):
        if value.startswith(prefix):
            value = str(root / value.removeprefix(prefix))
            break
    path = Path(value)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root / "results/runs"):
        raise ValueError("Source_run_must_be_inside_repository_results")
    return path


def selected_summary(case):
    off = case["source_trap_OFF64"]
    clean = case["source_clean_OFF64"]
    on = case["source_trap_ON4096"]
    elapsed = on.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Actual_source_generation_timing_required")
    return {
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "primary_type": case.get("primary_type"),
        "semantic_group": case.get("semantic_group"),
        "split": case["split"],
        "gold": case["correct_answer"],
        "designated_foil": case["lure_answer"],
        "OFF_actual_answer": off["answer"],
        "OFF_actual_raw_text": off["raw_text"],
        "OFF_actual_label": off["answer_label"],
        "designated_foil_observed": off["answer_label"] == "lure",
        "clean_OFF_actual_answer": clean["answer"],
        "clean_OFF_actual_label": clean["answer_label"],
        "ON4096_actual_label": on["answer_label"],
        "ON4096_actual_generated_tokens": len(on["generated_token_ids"]),
        "ON4096_elapsed_seconds": elapsed,
        "ON8192_restart_generation_seconds_linear_estimate": 2 * elapsed,
        "model_loading_seconds_included_in_estimate": False,
        "estimate_not_runtime_guarantee": True,
        "source_archive_sha256": case["source_evidence"]["archive_sha256"],
    }


def prepare(plan, state, *, root=ROOT, source_reader=frozen.audited_source):
    """Read queue routing/state, audit actual FULL, and return unwritten inputs."""
    root = Path(root).resolve()
    jobs = plan.get("jobs")
    records = state.get("jobs")
    if not isinstance(jobs, list) or not isinstance(records, dict):
        raise ValueError("Actual_plan_and_state_jobs_required")
    if len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate_queue_ID")
    status_rows, cache = [], {}
    for entry in jobs:
        if not SOURCE_PATTERN.fullmatch(entry["id"]):
            continue
        prior = records.get(entry["id"], {})
        item = {"job_id": entry["id"], "state_status": prior.get("status", "not_started")}
        status_rows.append(item)
        if prior and prior.get("fingerprint") != fingerprint(entry):
            item.update(status="unavailable", reason="queue_state_fingerprint_mismatch")
            continue
        if prior.get("status") != "succeeded":
            item.update(status="waiting", reason="completed_collected_audited_FULL_required")
            continue
        try:
            run = resolve_run(prior.get("run_dir"), root=root)
            config_path = (root / entry["config"]).resolve()
            if not config_path.is_relative_to(root / "experiments/configs"):
                raise ValueError("Scoped_source_config_required")
            config_bytes = config_path.read_bytes()
            if config_bytes != (run / "config.toml").read_bytes():
                raise ValueError("Actual_run_config_differs_from_queue_config")
            config = tomllib.loads(config_bytes.decode("utf8"))
            # The asset suffix v2 does not imply the generic V2 runner.
            if config["run"]["job"] != "targeted_multimodel_behavior":
                raise ValueError("Approved_generic_V1_source_runner_required")
            asset_path = config["probe"]["cohort_path"]
            if asset_path not in ALLOWED_ASSETS:
                raise ValueError("Approved_structural_or_typepilot_asset_required")
            asset_sha = digest((root / asset_path).read_bytes())
            if (
                asset_sha != entry["dataset_sha256"]
                or asset_sha != config["provenance"]["cohort_sha256"]
                or entry["model_id"] != config["model"]["id"]
            ):
                raise ValueError("Source_model_dataset_routing_changed")
            source = source_reader(run, root=root)
            if source["status"] != "verified_FULL_source":
                raise ValueError("Official_FULL_scientific_audit_required")
            if source["source_evidence"]["source_job"] != config["run"]["job"]:
                raise ValueError("Actual_source_job_routing_mismatch")
            selected = frozen.qualified_cases(source)
            cache[str(run)] = source
            item.update(
                status="verified_FULL_source",
                run_dir=run.relative_to(root).as_posix(),
                config_sha256=digest(config_bytes),
                dataset_path=asset_path,
                dataset_sha256=asset_sha,
                model_id=source["model_manifest"]["id"],
                model_revision=source["source_model_revision"],
                source_job=config["run"]["job"],
                source_loading_protocol=source["source_loading_protocol"],
                actual_cases_in_FULL_chunk=len(source["cases"]),
                eligible_DISC_cases=len(selected),
                selected=[selected_summary(c) for c in selected],
                source_evidence=source["source_evidence"],
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            item.update(status="unavailable", reason=str(exc))

    def read_cached(run, *, root):
        return cache[str(Path(run).resolve())]

    files, proposed, builder_reports = frozen.build_inputs(
        list(cache), root=root, source_reader=read_cached
    )
    selected_by_case = {
        (r["model_id"], c["case_id"]): c
        for r in status_rows
        if r["status"] == "verified_FULL_source"
        for c in r["selected"]
    }
    estimates = []
    for entry in proposed:
        config = tomllib.loads(files[entry["config"]].decode("utf8"))
        asset = json.loads(files[config["probe"]["cohort_path"]])
        cases = [selected_by_case[(config["model"]["id"], c["case_id"])] for c in asset["cases"]]
        if not 1 <= len(cases) <= frozen.probe.MAX_CASES:
            raise ValueError("One_to_eight_actual_source_cases_per_followup_required")
        # New proposals only; already queued/frozen entries are never changed.
        seconds = sum(c["ON8192_restart_generation_seconds_linear_estimate"] for c in cases)
        entry["min_remaining_seconds"] = max(600, math.ceil(seconds + 300))
        estimates.append(
            {
                "job_id": entry["id"],
                "model_id": config["model"]["id"],
                "n_selected_DISC_cases": len(cases),
                "generation_seconds_linear_estimate": seconds,
                "loading_and_collection_reserve_seconds": 300,
                "min_remaining_seconds": entry["min_remaining_seconds"],
                "selected_cases": cases,
            }
        )
    return files, {
        "schema_version": 1,
        "status": "finite_unqueued_proposal" if proposed else "waiting_no_eligible_cases",
        "GPU_calls": 0,
        "queue_writes": 0,
        "collection_calls": 0,
        "source_results_modified": False,
        "combine_with_full96_accuracy_allowed": False,
        "prefix_comparison_required_generated_token_count": 4096,
        "max_cases_per_model_regime_chunk": frozen.probe.MAX_CASES,
        "excluded_legacy_sources": {
            "old_9B": "already audited eligible0; not reselected",
            "old_named_27B": "unknown historical HF revision/loading regime; not repinned",
        },
        "source_chunks": status_rows,
        "eligible_unique_cases": sum(j["expected_generations"] for j in proposed),
        "jobs": proposed,
        "cost_estimates": estimates,
        "builder_source_reports": builder_reports,
        "generated_file_sha256": {p: digest(raw) for p, raw in files.items()},
        "frozen_builder_sha256": digest(Path(frozen.__file__).read_bytes()),
        "interpretation_limit": LIMIT,
    }


def write_new(path, raw):
    """Generated inputs may be reused exactly, never overwritten with new content."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Existing_generated_file_is_immutable")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-inputs", action="store_true")
    args = parser.parse_args()
    queue_raw, state_raw = args.queue.read_bytes(), args.state.read_bytes()
    files, report = prepare(json.loads(queue_raw), json.loads(state_raw))
    report["queue_snapshot_sha256"] = digest(queue_raw)
    report["state_snapshot_sha256"] = digest(state_raw)
    report["proposal_helper_path"] = Path(__file__).resolve().relative_to(ROOT).as_posix()
    report["proposal_helper_sha256"] = digest(Path(__file__).read_bytes())
    report["generated_inputs_written"] = args.prepare_inputs
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "_workspace") and not out.is_relative_to(
        ROOT / "results/analysis"
    ):
        raise ValueError("Proposal_output_must_be_in_scoped_analysis_or_workspace")
    if args.prepare_inputs:
        for relative, raw in files.items():
            write_new(ROOT / relative, raw)
    write_new(out, frozen.encoded(report))
    print(
        json.dumps(
            {
                "output": str(out),
                "eligible_cases": report["eligible_unique_cases"],
                "jobs": len(report["jobs"]),
                "queue_writes": 0,
                "GPU_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
