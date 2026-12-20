"""Bounded four-model replication plus separately split SAE discovery.

No ON-success gate is retroactively changed: this is a NEW structural-contrast
protocol. Previous criteria/results remain immutable. CONFIRM outputs never
select the historical directions or DISC-only SAE candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    Supervisor,
    atomic_json,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts import run_jlens_followup_20261010 as previous  # noqa: E402
from scripts import run_jlens_generalization_20261010 as transport  # noqa: E402

OUTPUT = ROOT / "results/analysis/lure_features_20261018"
QUEUE = ROOT / "experiments/queues/lure_features_20261018.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/lure_features_20261018")
SNAPSHOT = OUTPUT / "state.json"
SESSIONS = ["jfeature1018-a", "jfeature1018-b", "jfeature1018-c"]
ASSETS = ROOT / "experiments/assets/jlens_followup_20261010/features_20261018"
REPORTER = "scripts.report_lure_features_20261018"
CLI_PYTHON = previous.CLI_PYTHON
JOB = "lure_features_20261018"
JOB_PATH = ROOT / f"experiments/jobs/{JOB}.py"
DEADLINE = datetime(2026, 10, 18, 13, 0, tzinfo=UTC)
MODELS = ("9B", "27B", "2B", "35B-A3B")
SAE_SITES = {"2B": [17, 20], "9B": [23, 27], "27B": [47, 55], "35B-A3B": [29, 34]}
CONTRACT_SOURCES = [
    "experiments/jobs/jlens_generalization_20261010.py",
    "experiments/jobs/jlens_generalization_v2_20261010.py",
    "experiments/jobs/jlens_generalization_final_20261010.py",
    "experiments/jobs/jlens_followup_20261010.py",
    "experiments/jobs/sae_precision_bridge.py",
    "src/mindscopex_analysis/native_local_jacobian.py",
    "src/mindscopex_analysis/qwen_scope.py",
    "src/mindscopex_analysis/generation_patching.py",
]


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def immutable_json(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("Refuse_to_replace_frozen_study_asset")
    else:
        atomic_json(path, value)
    return path


def configure():
    for module in (previous, transport):
        for key in ("OUTPUT", "QUEUE", "NATIVE", "SNAPSHOT", "SESSIONS"):
            setattr(module, key, globals()[key])
    previous.ASSETS, previous.DEADLINE, previous.REPORTER = ASSETS, DEADLINE, REPORTER
    previous.JOB, previous.JOB_PATH = JOB, JOB_PATH
    previous.__file__ = __file__
    previous.FollowupSupervisor = FeatureSupervisor
    previous.refresh_report = refresh_report


def make_job(plan, size, phase, parent=None):
    if phase not in {"frozen_confirmation", "sae_discovery"}:
        raise ValueError("Only_two_preregistered_phases")
    if sha(JOB_PATH) != plan["frozen_worker_sha256"]:
        raise ValueError("Frozen_worker_changed_refuse_dispatch")
    model_id = "Qwen/Qwen3.5-" + size
    manifest_path = ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest = read(manifest_path)["models"][model_id]
    depth = manifest["num_hidden_layers"]
    directions = [depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
    slug = size.lower().replace("-", "")
    name = f"research_20261018_lure_{phase}_{slug}"
    preparation = read(ASSETS / "preparation.json")
    probe = {
        "phase": phase,
        "dataset_path": preparation["dataset_path"],
        "dataset_sha256": preparation["dataset_sha256"],
        "model_manifest_path": rel(manifest_path),
        "model_manifest_sha256": sha(manifest_path),
        **preparation["banks"][model_id],
        "capture_layers": sorted(set(directions + SAE_SITES[size])),
        "direction_layers": directions,
        "sae_layers": SAE_SITES[size],
        "sae_regions": ["decisive_premise", "last_prefill"],
        "direction_alpha": 0.5,
        "random_direction_seeds": [19101, 19102, 19103],
        "max_sae_features": 2,
        "off_max_new_tokens": 64,
        "sae_alpha": 1.0,
    }
    contract = {path: sha(ROOT / path) for path in CONTRACT_SOURCES}
    provenance = {
        "job_source_sha256": sha(JOB_PATH),
        "development_job_source_sha256": contract[CONTRACT_SOURCES[0]],
        "generation_adapter_sha256": contract[CONTRACT_SOURCES[1]],
        "final_job_source_sha256": contract[CONTRACT_SOURCES[2]],
        "legacy_followup_source_sha256": contract[CONTRACT_SOURCES[3]],
        "worker_contract_sources": contract,
        "cohort_path": preparation["dataset_path"],
        "cohort_sha256": preparation["dataset_sha256"],
    }
    dependencies = []
    if parent is not None:
        source = Path(parent["path"])
        if sha(source) != parent["sha256"]:
            raise ValueError("Fresh_FULL_parent_changed")
        frozen = immutable_json(ASSETS / f"parents/{slug}_frozen_confirmation.json", read(source))
        probe.update(parent_result_path=rel(frozen), parent_result_sha256=sha(frozen))
        provenance.update(
            parent_source_run_dir=parent["source_run_dir"],
            parent_source_archive_sha256=parent["source_archive_sha256"],
        )
        dependencies = [parent["job_id"]]
    config = {
        "run": {"name": name, "job": JOB},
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

    def toml_value(value):
        if isinstance(value, dict):
            return (
                "{ "
                + ", ".join(json.dumps(k) + " = " + json.dumps(v) for k, v in value.items())
                + " }"
            )
        return json.dumps(value)

    content = (
        "\n".join(
            f"[{section}]\n"
            + "\n".join(f"{key} = {toml_value(value)}" for key, value in values.items())
            for section, values in config.items()
        )
        + "\n"
    )
    path = ROOT / f"experiments/configs/{name}.toml"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Never_replace_frozen_config")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    return {
        "id": name,
        "config": rel(path),
        "phase": phase,
        "model_id": model_id,
        "dataset_sha256": preparation["dataset_sha256"],
        "depends_on": dependencies,
        "timeout_seconds": 7200,
        "max_attempts": 1,
        "min_remaining_seconds": 3600,
        "collection_timeout_seconds": 600,
        "max_collection_attempts": 3,
        "analysis": [
            {
                "argv": [
                    str(CLI_PYTHON),
                    "scripts/report_lure_features_20261018.py",
                    "--audit-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 600,
            }
        ],
    }


def prepare():
    configure()
    if QUEUE.exists() or SNAPSHOT.exists() or (NATIVE / "state.json").exists():
        raise ValueError("Existing_research_state_must_not_be_overwritten")
    if not utc_now() < DEADLINE:
        raise ValueError("Today_finite_deadline_required")
    assets = read(ASSETS / "preparation.json")
    if sha(ROOT / assets["dataset_path"]) != assets["dataset_sha256"]:
        raise ValueError("Prepared_cohort_bytes_changed")
    plan = {
        "started_at_utc": utc_now().isoformat(),
        "deadline": DEADLINE.isoformat(),
        "session_prefix": "jfeature1018",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 180,
        "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 30,
        "session_retry_seconds": 300,
        "collection_retry_delay_seconds": 60,
        "remote_health_probes": True,
        "frozen_worker_sha256": sha(JOB_PATH),
        "jobs": [],
        "dataset_sha256": assets["dataset_sha256"],
        "protocol": {
            "goal": "separate_generalizable_role_features_from_literal_digit1_bias",
            "data": "DISC54_3rules_answers11to19_CONFIRM162_4rules_answers1to9_balanced",
            "all_four_models_same_inputs": True,
            "historical_direction": (
                "9B_exact_frozen_others_samehistoricalquestions_ownspace_structuralcontrast"
            ),
            "frozen_arms": "plus_half_reverse_half_RD3_digit1head_physically_normmatched",
            "layers": (
                "half_threequarters_last_prespecified_not_impact_rank_same_layer_norm_controls"
            ),
            "feature_discovery": "NEW_outcome_independent_DISC_structural_pairs_no_ON_gate",
            "SAE": "2_sites_2_regions_at_most2_global_DISC_features_support2of3_rules",
            "feature_controls": "ablation_amplification_normmatched_RD3",
            "random_SAE_control": "not_measured_no_equivalent_feature_specificity_claim",
            "fit_scope": "DISC_only_no_CONFIRM_outputs_for_candidate_selection_or_dose_tuning",
            "ON": "not_run_not_required_not_retroactive_claim_of_system1system2_validation",
            "comparisons": "core_and_counterfactual_and_ordinary_by_gold_digit_and_unique_world",
            "error_strata": "designated_lure_OTHER_baseline_correct_separate",
            "BF16_noop_or_unavailable": "not_positive_effect_not_imputed_failure",
            "family_novelty": (
                "locker_and_claim_known_rule_replication_owner_and_frame_new_authored_rules"
            ),
            "no_claims": "NOT_universal_feature_NOT_JLens_steering_NOT_multidimensional_space",
            "final_report_at": DEADLINE.isoformat(),
            "no_chat_push_tool_available": True,
        },
    }
    plan["jobs"] = [make_job(plan, size, "frozen_confirmation") for size in MODELS]
    validate_plan(plan, ROOT)
    atomic_json(QUEUE, plan)
    atomic_json(OUTPUT / "protocol.json", plan)
    return {
        "status": "prepared_not_started",
        "jobs": len(plan["jobs"]),
        "n_cases": assets["n_cases"],
        "deadline": DEADLINE.isoformat(),
        "GPU_calls": 0,
    }


class FeatureSupervisor(previous.FollowupSupervisor):
    def capture_partial(self, active):
        state = self.state["jobs"][active.job["id"]]
        directory = NATIVE / "checkpoints" / active.job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        files = []
        for filename in ("progress.json", "results.json", "timings.json", "summary.json"):
            pending = directory / (filename + ".pending")
            try:
                result = self.command(
                    [
                        "colab",
                        "download",
                        "-s",
                        active.session,
                        f"/content/mindscopex_artifacts/{active.job['id']}/{filename}",
                        str(pending),
                    ],
                    timeout=4,
                )
                if result.returncode == 0:
                    read(pending)
                    pending.replace(directory / filename)
                    files.append(filename)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)
        state["partial_dir"] = str(directory)
        self.event("safe_file_transfer_checkpoint", job=active.job["id"], files=files)

    def retry_preserved_collections(self):
        for session, identifier in list(self.state["protected_sessions"].items()):
            state = self.state["jobs"][identifier]
            if state.get("status") != "awaiting_remote_completion" or session in self.active:
                continue
            if utc_now() < parse_deadline(state["remote_poll_at"]):
                continue
            job = next(j for j in self.plan["jobs"] if j["id"] == identifier)
            pending = NATIVE / "checkpoints" / identifier / "progress.pending"
            pending.parent.mkdir(parents=True, exist_ok=True)
            try:
                result = self.command(
                    [
                        "colab",
                        "download",
                        "-s",
                        session,
                        f"/content/mindscopex_artifacts/{identifier}/progress.json",
                        str(pending),
                    ],
                    timeout=5,
                )
                if result.returncode == 0:
                    value = read(pending)
                    if value.get("stage") == "complete" or value.get("status") == "failed":
                        state["status"] = "awaiting_collection"
                        self.collect(session, job)
                        continue
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)
            state["remote_poll_at"] = (utc_now() + timedelta(seconds=60)).isoformat()
            if (
                utc_now() - parse_deadline(state["remote_wait_started_at"])
            ).total_seconds() > float(job["timeout_seconds"]):
                state.update(status="failed", error="bounded_remote_wait_expired")
        Supervisor.retry_preserved_collections(self)

    def audited_parent(self, job):
        state = self.state["jobs"][job["id"]]
        if state["status"] != "succeeded":
            raise ValueError("Only_FULL_audited_parent_can_enable_SAE")
        run = Path(state["run_dir"])
        audit = importlib.import_module(REPORTER).audit_run(run)
        if not all(
            audit.get(k) is True for k in ("verified", "FULL_verified", "native_proof_verified")
        ):
            raise ValueError("Fresh_FULL_parent_not_verified")
        source = run / "artifacts/results.json"
        return read(source), {
            "path": str(source),
            "sha256": sha(source),
            "phase": job["phase"],
            "job_id": job["id"],
            "source_run_dir": str(run),
            "source_archive_sha256": sha(run / "artifacts.zip"),
        }

    def extend_curriculum(self):
        if sha(JOB_PATH) != self.plan["frozen_worker_sha256"]:
            raise ValueError("Frozen_worker_changed_no_dispatch")
        self.retry_cpu_audits()
        if (self.stop_at - utc_now()).total_seconds() < 3600:
            return
        additions, decisions = [], []
        existing = {(j["model_id"], j["phase"]) for j in self.plan["jobs"]}
        for job in list(self.plan["jobs"]):
            key = "branch_" + job["id"]
            if (
                job["phase"] != "frozen_confirmation"
                or key in self.state
                or self.state["jobs"][job["id"]]["status"] != "succeeded"
            ):
                continue
            _, parent = self.audited_parent(job)
            if (job["model_id"], "sae_discovery") not in existing:
                additions.append(
                    make_job(
                        self.plan,
                        job["model_id"].removeprefix("Qwen/Qwen3.5-"),
                        "sae_discovery",
                        parent,
                    )
                )
                existing.add((job["model_id"], "sae_discovery"))
            decisions.append(key)
        if additions:
            plan = {**self.plan, "jobs": [*self.plan["jobs"], *additions]}
            validate_plan(plan, ROOT)
            atomic_json(QUEUE, plan)
            self.merge_plan(plan)
            self.event("DISC_only_SAE_followups_enqueued", jobs=[j["id"] for j in additions])
        for key in decisions:
            self.state[key] = {
                "at_utc": utc_now().isoformat(),
                "SAE_fitted_on_DISC_not_confirmation_outcomes": True,
            }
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
                    str(ROOT / "scripts/report_lure_features_20261018.py"),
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
        return {"status": "CPU_report_deferred", "error": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for option in ("prepare", "start", "launch", "watch", "deadline-report", "stop"):
        modes.add_argument("--" + option, action="store_true")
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
