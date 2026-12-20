"""Finite, prospectively frozen transfer study using the unchanged Oct10 worker.

The worker date is its version, not today's run date. Old FULL data remain
immutable; a separately audited parent can supply OFF records without another
independent greedy repetition. This is contrast-direction exploration, NOT
J-Lens-guided steering and NOT proof of a universal intuition feature.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    utc_now,
    validate_plan,
)
from scripts import run_jlens_followup_20261010 as previous  # noqa: E402
from scripts import run_jlens_generalization_20261010 as transport  # noqa: E402

OUTPUT = ROOT / "results/analysis/lure_transfer_20261017"
QUEUE = ROOT / "experiments/queues/lure_transfer_20261017.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/lure_transfer_20261017")
SNAPSHOT = OUTPUT / "state.json"
SESSIONS = ["jfollow1017-a", "jfollow1017-b", "jfollow1017-c"]
ASSETS = ROOT / "experiments/assets/jlens_followup_20261010/transfer_20261017"
REPORTER = "scripts.report_lure_transfer_20261017"
CLI_PYTHON = previous.CLI_PYTHON
DEADLINE = datetime(2026, 10, 17, 9, 0, tzinfo=UTC)
MODELS = previous.MODELS
WORKER = ROOT / "experiments/jobs/jlens_followup_20261010.py"
WORKER_SHA = "f9ff6b1cf8c829a2a69411bf27931edaeb211490bba0d35dc045b2a0d26f70ef"
RUN_NAME = re.compile(
    r"research_20261017_jfollow_r\d{2}_(?:clean_screen|direction_transfer|feature_scan)_(?:2b|9b|27b|35ba3b)\Z"
)


def configure():
    """Configure only controller modules in this dedicated local process."""
    for module in (previous, transport):
        for key in ("OUTPUT", "QUEUE", "NATIVE", "SNAPSHOT", "SESSIONS"):
            setattr(module, key, globals()[key])
    previous.ASSETS = ASSETS
    previous.DEADLINE = DEADLINE
    previous.REPORTER = REPORTER
    # The inherited watchdog/start functions use their module's __file__ when
    # spawning. Point at THIS controller, never the expired Oct10 entrypoint.
    previous.__file__ = __file__
    previous.FollowupSupervisor = TransferSupervisor
    previous.refresh_report = refresh_report


def normalized_layers(count):
    if type(count) is not int or count < 4:
        raise ValueError("Explicit_native_layer_count_required")
    return sorted({count // 2 - 1, 3 * count // 4 - 1, count - 1})


def check_worker():
    if previous.sha(WORKER) != WORKER_SHA:
        raise ValueError("Frozen_science_worker_changed_refuse_dispatch")


def make_job(plan, size, round_index, phase, *, parent=None):
    check_worker()
    if phase not in {"clean_screen", "direction_transfer", "feature_scan"}:
        raise ValueError("Only_preregistered_transfer_phases")
    manifest_path = ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    model_id = "Qwen/Qwen3.5-" + size
    manifest = previous.read(manifest_path)["models"][model_id]
    layers = normalized_layers(manifest["num_hidden_layers"])
    name = f"research_20261017_jfollow_r{round_index:02d}_{phase}_{previous.slug(size)}"
    if not RUN_NAME.fullmatch(name):
        raise ValueError("Exact_new_run_prefix_required")
    dataset = ROOT / plan["round_assets"][str(round_index)]
    controls = ROOT / plan["controls_path"]
    probe = {
        "phase": phase,
        "round_index": round_index,
        "dataset_path": previous.relative(dataset),
        "dataset_sha256": previous.sha(dataset),
        "controls_path": previous.relative(controls),
        "controls_sha256": previous.sha(controls),
        "model_manifest_path": previous.relative(manifest_path),
        "model_manifest_sha256": previous.sha(manifest_path),
        "capture_layers": layers,
        "direction_layers": layers,
        "off_max_new_tokens": 64,
        "on_max_new_tokens": 1024,
        "on_retry_max_new_tokens": 2048,
        "max_solvability_pairs": 24,
        "max_causal_pairs": 6,
        "max_features": 2,
        "max_sae_sites": 1,
        "max_validation_cases": 24,
        "alphas": [0.5],
        "direction_alpha": 0.5,
        "random_direction_seeds": [19101, 19102, 19103],
    }
    provenance = {
        "cohort_path": previous.relative(dataset),
        "cohort_sha256": previous.sha(dataset),
        "model_manifest_path": previous.relative(manifest_path),
        "model_manifest_sha256": previous.sha(manifest_path),
        "job_source_sha256": WORKER_SHA,
        "jlens_helper_sha256": previous.sha(
            ROOT / "src/mindscopex_analysis/jlens_published_20261010.py"
        ),
        "development_job_source_sha256": previous.sha(
            ROOT / "experiments/jobs/jlens_generalization_20261010.py"
        ),
        "generation_adapter_sha256": previous.sha(
            ROOT / "experiments/jobs/jlens_generalization_v2_20261010.py"
        ),
    }
    dependencies = []
    if parent is not None:
        source = Path(parent["path"])
        if previous.sha(source) != parent["sha256"]:
            raise ValueError("Audited_parent_bytes_changed")
        frozen = ASSETS / f"r{round_index:02d}" / f"{previous.slug(size)}_{parent['phase']}.json"
        previous.immutable_json(frozen, previous.read(source))
        probe.update(
            parent_result_path=previous.relative(frozen), parent_result_sha256=previous.sha(frozen)
        )
        provenance.update(
            parent_source_run_dir=parent["source_run_dir"],
            parent_source_archive_sha256=parent["source_archive_sha256"],
        )
        if any(j["id"] == parent["job_id"] for j in plan["jobs"]):
            dependencies = [parent["job_id"]]
    config = {
        "run": {"name": name, "job": "jlens_followup_20261010"},
        "model": {
            "id": model_id,
            "revision": manifest["revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "probe": probe,
        "provenance": provenance,
        "colab": {"gpu": "G4"},
        "remote": {
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }
    content = (
        "\n".join(
            f"[{section}]\n"
            + "\n".join(f"{key} = {json.dumps(value)}" for key, value in values.items())
            for section, values in config.items()
        )
        + "\n"
    )
    path = ROOT / f"experiments/configs/{name}.toml"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Do_not_replace_frozen_config")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    return {
        "id": name,
        "config": previous.relative(path),
        "phase": phase,
        "round_index": round_index,
        "model_id": model_id,
        "dataset_sha256": previous.sha(dataset),
        "depends_on": dependencies,
        "timeout_seconds": 4800,
        "min_remaining_seconds": 2400 if phase != "clean_screen" else 2700,
        "max_attempts": 1,
        "collection_timeout_seconds": 600,
        "max_collection_attempts": 3,
        "analysis": [
            {
                "argv": [
                    str(CLI_PYTHON),
                    "scripts/report_lure_transfer_20261017.py",
                    "--audit-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 300,
            }
        ],
    }


def audited_external_parent(metadata):
    reporter = importlib.import_module(REPORTER)
    run_dir = ROOT / metadata["source_run_dir"]
    audit = reporter.audit_run(run_dir)
    if not all(
        audit.get(key) is True for key in ("verified", "FULL_verified", "native_proof_verified")
    ):
        raise ValueError("External_parent_failed_fresh_FULL_audit:" + str(audit.get("error_code")))
    source = run_dir / "artifacts/followup.json"
    if previous.sha(source) != metadata["sha256"]:
        raise ValueError("External_parent_changed_after_audit")
    return previous.read(source), {
        "path": str(source),
        "sha256": metadata["sha256"],
        "phase": "clean_screen",
        "source_run_dir": str(run_dir),
        "source_archive_sha256": previous.sha(run_dir / "artifacts.zip"),
        "job_id": metadata["job_id"],
    }


def prepare():
    configure()
    check_worker()
    if QUEUE.exists() or SNAPSHOT.exists() or (NATIVE / "state.json").exists():
        raise ValueError("Do_not_overwrite_new_or_old_research_state")
    if not utc_now() < DEADLINE:
        raise ValueError("Current_finite_deadline_required")
    from scripts.check_lure_transfer_readiness_20261017 import derive_eligible_protocol
    from scripts.prepare_lure_transfer_20261017 import prepare_assets

    assets = prepare_assets()
    old_plan = previous.read(ROOT / "experiments/queues/jlens_followup_20261010.json")
    old_dataset = ROOT / old_plan["round_assets"]["2"]
    plan = {
        "started_at_utc": utc_now().isoformat(),
        "deadline": DEADLINE.isoformat(),
        "session_prefix": "jfollow1017",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 180,
        "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 30,
        "session_retry_seconds": 300,
        "collection_retry_delay_seconds": 60,
        "remote_health_probes": True,
        "round_assets": {"2": previous.relative(old_dataset), "3": assets["dataset_path"]},
        "controls_path": assets["controls_path"],
        "max_rounds": 4,
        "frozen_worker_sha256": WORKER_SHA,
        "jobs": [],
        "protocol": {
            "OFF": "unchanged_native_BF16_greedy64_no_independent_replay_counting",
            "ON": "DISC_only1024_then2048_only_if_truncated_up_to24balanced_pairs",
            "prior_r02": "FULL_parent_OFF_reuse_not_fresh_independent_observations",
            "new_r03": "172_identical_inputs_and_SHA_for_all_four_models",
            "layers": "prespecified_native_half_three_quarters_last_not_VALID_selected",
            "direction_alpha": 0.5,
            "random_direction_seeds": [19101, 19102, 19103],
            "candidate_fit": "two_same_type_DISC_semantic_rules_completed_ON_correct",
            "error_strata": (
                "designated_lure_and_OTHER_separate_mixed_fit_is_general_error_exploration"
            ),
            "VALID": "unseen_fit_rules_but_development_ancestry_not_untouched_external_TEST",
            "policy_selection_on_VALID": False,
            "report": "each_candidate_layer_net_repairs_harms_ordinary_harm_matched_random",
            "scientific_boundaries": (
                "NOT_JLens_guided_NOT_universal_intuition_feature_NOT_full_circuit"
            ),
            "FINAL_TEST": "never_accessed_or_enqueued",
            "finite_work": (
                "r02_qualified_transfer_then_r03_fourmodel_screen_and_eligible_transfer_SAE_only"
            ),
            "final_report_at": DEADLINE.isoformat(),
            "no_chat_push_tool_available": True,
        },
    }
    eligibility = {}
    for size in MODELS:
        model_id = "Qwen/Qwen3.5-" + size
        value, parent = audited_external_parent(assets["source_parents"][model_id])
        readiness = derive_eligible_protocol(value, previous.read(old_dataset)["cases"])
        eligibility[model_id] = readiness
        if readiness["ready_types"]:
            plan["jobs"].append(make_job(plan, size, 2, "direction_transfer", parent=parent))
    for size in MODELS:
        plan["jobs"].append(make_job(plan, size, 3, "clean_screen"))
    plan["r02_preflight_all_four_models"] = eligibility
    validate_plan(plan, ROOT)
    atomic_json(QUEUE, plan)
    atomic_json(OUTPUT / "protocol.json", plan)
    return {
        "status": "prepared_not_started",
        "jobs": len(plan["jobs"]),
        "sessions": SESSIONS,
        "deadline": DEADLINE.isoformat(),
        "new_cohort_cases": assets["n_cases"],
        "GPU_calls": 0,
    }


class TransferSupervisor(previous.FollowupSupervisor):
    def extend_curriculum(self):
        check_worker()
        self.retry_cpu_audits()
        if (self.stop_at - utc_now()).total_seconds() < 2400:
            return
        from scripts.check_lure_transfer_readiness_20261017 import derive_eligible_protocol

        additions, decisions = [], []
        jobs = list(self.plan["jobs"])
        existing = {(j["round_index"], j["model_id"], j["phase"]) for j in jobs}
        for job in jobs:
            key = "branch_" + job["id"]
            if (
                job["phase"] != "clean_screen"
                or key in self.state
                or self.state["jobs"][job["id"]]["status"] != "succeeded"
            ):
                continue
            value, parent = self.audited_parent(job)
            cases = previous.read(ROOT / self.plan["round_assets"][str(job["round_index"])])[
                "cases"
            ]
            readiness = derive_eligible_protocol(value, cases)
            phases = ["direction_transfer", "feature_scan"] if readiness["ready_types"] else []
            for phase in phases:
                entry = (job["round_index"], job["model_id"], phase)
                if entry not in existing:
                    additions.append(
                        make_job(
                            self.plan,
                            job["model_id"].removeprefix("Qwen/Qwen3.5-"),
                            job["round_index"],
                            phase,
                            parent=parent,
                        )
                    )
                    existing.add(entry)
            decisions.append(
                (
                    key,
                    {
                        "at_utc": utc_now().isoformat(),
                        "next_phases": phases,
                        "readiness": readiness,
                        "no_forced_unsupported_candidate": not phases,
                    },
                )
            )
        if additions:
            plan = {**self.plan, "jobs": [*self.plan["jobs"], *additions]}
            validate_plan(plan, ROOT)
            atomic_json(QUEUE, plan)
            self.merge_plan(plan)
            self.event("prospective_transfer_followups_enqueued", jobs=[j["id"] for j in additions])
        for key, value in decisions:
            self.state[key] = value
        if decisions:
            self.save()


def refresh_report(*, final=False):
    if not SNAPSHOT.exists():
        return None
    NATIVE.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MINDSCOPEX_FOLLOWUP_FINAL": "1" if final else "0"}
    try:
        with (NATIVE / "report.log").open("a") as log:
            result = subprocess.run(
                [
                    str(CLI_PYTHON),
                    str(ROOT / "scripts/report_lure_transfer_20261017.py"),
                    "--state",
                    str(SNAPSHOT),
                    "--save",
                    "--output-root",
                    str(OUTPUT),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600 if final else 180,
                check=False,
            )
        return {"returncode": result.returncode, "final": final, "at_utc": utc_now().isoformat()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "bounded_CPU_report_retry", "error": type(exc).__name__, "final": final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("prepare", "start", "launch", "watch", "deadline-report", "stop"):
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    configure()
    if args.prepare:
        result = prepare()
    elif args.start:
        result = previous.start()
    elif args.launch:
        result = previous.launch()
    elif args.watch:
        result = previous.watch()
    elif args.stop:
        atomic_json(NATIVE / "stop_requested.json", {"requested_at_utc": utc_now().isoformat()})
        result = {"status": "scoped_stop_requested", "sessions": SESSIONS}
    else:
        result = previous.deadline_report()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
