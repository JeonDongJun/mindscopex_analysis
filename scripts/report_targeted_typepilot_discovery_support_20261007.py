"""Fresh whole96 behavior support and overlapping rejection reasons; no SAE load."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import export_targeted_causal_presentation_20261007 as reporting  # noqa: E402
from scripts import plan_targeted_feature_followups_recovered_20261007 as planner  # noqa: E402
from scripts import scan_targeted_type_features_recovered_20261007 as scanner  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

SCRIPT_PATH = "scripts/report_targeted_typepilot_discovery_support_20261007.py"


def require_terminal_sources(run_dirs, *, root=ROOT, plan, state):
    if len(run_dirs) != 3:
        raise ValueError("Three_terminal_source_jobs_required_before_fresh_audit")
    for relative in run_dirs:
        run = planner.repository_run(relative, Path(root).resolve())
        name = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))["run"]["name"]
        evidence = reporting.workflow_evidence(name, run, root=root, plan=plan, state=state)
        if evidence["original_controller_status"] not in {"failed", "succeeded"}:
            raise ValueError("Original_source_workflow_must_be_terminal_before_snapshot_freeze")
        if any(
            not (run / filename).is_file()
            for filename in (
                "artifacts.zip",
                "collection_receipt.json",
                "exec_status.json",
            )
        ):
            raise ValueError("Actual_FULL_collection_required_before_fresh_audit")


def summarize_behavior(report):
    if not scanner.whole_three_shards_ready(report):
        raise ValueError("Three_fresh_FULL_shards_and_exact_whole96_required")
    cohort = report["cohorts"][0]
    pairs = cohort["paired_gates"]
    if len(pairs) != 32 or any(p["complete_pair_inputs"] is not True for p in pairs):
        raise ValueError("All32_actual_same_answer_pairs_required")
    discovery = [p for p in pairs if p["split"] == "discovery"]
    held = [p for p in pairs if p["split"] == "internal_heldout_development"]
    if len(discovery) != 24 or len(held) != 8:
        raise ValueError("Frozen24discovery8held_pair_denominators_required")
    causes, support = [], []
    for kind in planner.TYPES:
        own = [p for p in discovery if p["primary_type"] == kind]
        if len(own) != 6:
            raise ValueError("Six_DISC_pairs_per_type_required")
        counts = Counter(reason for p in own for reason in p["ineligible_reasons"])
        support.append(
            {
                "primary_type": kind,
                "DISC_pairs": len(own),
                "eligible_designated_foil": sum(
                    p["behavior_gate"] == "A_designated_foil" for p in own
                ),
                "eligible_OTHER": sum(p["behavior_gate"] == "B_OTHER" for p in own),
                "eligible_DISC_pairs": sum(p["discovery_candidate"] for p in own),
                "trap_OFF_already_correct": sum(p["trap_OFF_label"] == "correct" for p in own),
                "trap_OFF_completed_error": sum(
                    p["trap_OFF_label"] in {"lure", "other"} for p in own
                ),
                "clean_OFF_not_correct": sum(p["clean_OFF_label"] != "correct" for p in own),
                "trap_ON_truncated": sum(p["trap_ON_label"] == "truncated" for p in own),
                "trap_ON_invalid": sum(p["trap_ON_label"] == "invalid" for p in own),
                "trap_ON_completed_error": sum(
                    p["trap_ON_label"] in {"lure", "other"} for p in own
                ),
            }
        )
        causes.extend(
            {
                "primary_type": kind,
                "reason": reason,
                "affected_DISC_pairs": n,
                "DISC_pair_denominator": len(own),
                "reasons_may_overlap": True,
            }
            for reason, n in sorted(counts.items())
        )
    eligible = sum(p["discovery_candidate"] for p in discovery)
    return {
        "status": "no_eligible_DISC_no_SAE_load"
        if eligible == 0
        else "eligible_DISC_for_own_layer_scan",
        "model_id": report["model_id"],
        "dataset_sha256": cohort["dataset_sha256"],
        "verified_cases": 96,
        "all_pairs": 32,
        "DISC_pairs": 24,
        "held_pairs_never_fit": 8,
        "CF_cases_never_fit": 32,
        "eligible_DISC_pairs": eligible,
        "eligible_held_pairs_not_used_for_fit": sum(p["behavior_gate"] is not None for p in held),
        "support_by_type": support,
        "overlapping_rejection_reasons": causes,
        "pairs_including_held_denominators": pairs,
        "source_archives": [
            {
                "run_name": s["run_name"],
                "archive_sha256": s["archive_sha256"],
                "original_workflow_evidence": s["original_workflow_evidence"],
            }
            for s in report["sources"]
        ],
        "SAE_loaded": False,
        "feature_banks_created": 0,
        "GPU_calls": 0,
        "queue_writes": 0,
        "heldout_or_CF_used_to_find_features": False,
        "rejection_reasons_mutually_exclusive": False,
        "independent_final_validation": False,
        "actual_behavior_plan_sha256": planner.digest(planner.encoded(report)),
    }


def save_summary(output_dir, report, summary, *, root=ROOT):
    root = Path(root).resolve()
    output = Path(output_dir)
    output = (output if output.is_absolute() else root / output).resolve()
    if not output.is_relative_to(root / "results/analysis/targeted_20261007"):
        raise ValueError("Separate_local_analysis_output_required")
    files = {
        "behavior_gate_plan.json": planner.encoded(report),
        "discovery_support.json": planner.encoded(
            {**summary, "source_script_sha256": planner.digest((root / SCRIPT_PATH).read_bytes())}
        ),
        "support_by_type.tsv": reporting.table_bytes(summary["support_by_type"]),
        "rejection_reasons.tsv": reporting.table_bytes(summary["overlapping_rejection_reasons"]),
        "all_pairs.tsv": reporting.table_bytes(summary["pairs_including_held_denominators"]),
    }
    for name, raw in files.items():
        save_fixed(output / name, raw)
    return [str(output / name) for name in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan, state = json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes())
    require_terminal_sources(args.run, plan=plan, state=state)
    report = planner.plan_runs(args.run, plan=plan, state=state)
    summary = summarize_behavior(report)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "eligible_DISC_pairs": summary["eligible_DISC_pairs"],
                "support_by_type": summary["support_by_type"],
                "saved": save_summary(args.output_dir, report, summary),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
