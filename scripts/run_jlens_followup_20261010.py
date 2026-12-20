"""Deadline-bounded, owned-session follow-up curriculum with audited branching.

Run only fresh inputs or distinct physical interventions; never treat greedy
instrumentation replays as additional independent behavioral observations.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    StateLock,
    Supervisor,
    atomic_json,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts import run_jlens_generalization_20261010 as transport  # noqa: E402

OUTPUT = ROOT / "results/analysis/jlens_followup_20261010"
QUEUE = ROOT / "experiments/queues/jlens_followup_20261010.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/jlens_followup_20261010")
SNAPSHOT = OUTPUT / "state.json"
SESSIONS = ["jfollow1010-a", "jfollow1010-b", "jfollow1010-c"]
ASSETS = ROOT / "experiments/assets/jlens_followup_20261010"
JOB = "jlens_followup_20261010"
JOB_PATH = ROOT / f"experiments/jobs/{JOB}.py"
REPORTER = "scripts.report_jlens_followup_20261010"
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
DEADLINE = datetime(2026, 10, 10, 13, 0, tzinfo=UTC)
MODELS = ("27B", "2B", "9B", "35B-A3B")
MAX_ROUNDS = 12


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError("Source_asset_must_stay_inside_workspace")
    return resolved.relative_to(ROOT).as_posix()


def slug(size):
    return size.lower().replace("-", "")


def immutable_json(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("Refusing_to_replace_frozen_followup_asset")
    else:
        atomic_json(path, value)
    return path


def candidate_phases(cases, pairs, repairs):
    """Do not allocate a GPU for a direction with no same-type validation set."""
    if not repairs:
        return []
    lookup = {case["case_id"]: case for case in cases}
    typed = {}
    for pair in pairs:
        case = lookup[pair["trap"]]
        typed.setdefault(case["primary_type"], set()).add(case["semantic_lineage"])
    supported = {name: families for name, families in typed.items() if len(families) >= 2}
    if not supported:
        return []
    phases = ["feature_scan"]
    if any(
        case["split"] == "VALID"
        and case["primary_type"] in supported
        and case["semantic_lineage"] not in supported[case["primary_type"]]
        for case in cases
    ):
        phases.append("direction_transfer")
    return phases


def make_job(plan, size, round_index, phase, *, parent=None):
    mid = "Qwen/Qwen3.5-" + size
    manifest_path = ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest = read(manifest_path)["models"][mid]
    dataset = ROOT / plan["round_assets"][str(round_index)]
    name = f"research_20261010_jfollow_r{round_index:02d}_{phase}_{slug(size)}"
    config_path = ROOT / f"experiments/configs/{name}.toml"
    controls_path = ROOT / plan["controls_path"]
    probe = {
        "phase": phase,
        "round_index": round_index,
        "dataset_path": relative(dataset),
        "dataset_sha256": sha(dataset),
        "controls_path": relative(controls_path),
        "controls_sha256": sha(controls_path),
        "model_manifest_path": relative(manifest_path),
        "model_manifest_sha256": sha(manifest_path),
        "off_max_new_tokens": 64,
        "on_max_new_tokens": 1024,
        "on_retry_max_new_tokens": 2048,
        "max_solvability_pairs": 6,
        "max_causal_pairs": 6,
        "max_features": 4,
        "max_sae_sites": 2,
        "max_validation_cases": 24,
        "alphas": [0.5, 1.0],
        "direction_alpha": 0.5,
    }
    if parent is not None:
        parent_source = Path(parent["path"])
        if sha(parent_source) != parent["sha256"]:
            raise ValueError("Fresh_parent_result_SHA_mismatch")
        frozen = ASSETS / f"r{round_index:02d}" / f"{slug(size)}_{parent['phase']}.json"
        immutable_json(frozen, read(parent_source))
        probe.update(parent_result_path=relative(frozen), parent_result_sha256=sha(frozen))
        if phase == "direction_transfer":
            value = read(frozen)
            by_layer = {}
            for row in value.get("interventions", []):
                if (
                    row.get("arm") == "clean_to_trap_donor"
                    and row.get("region") == "last_prefill"
                    and row.get("repair") is True
                ):
                    by_layer.setdefault(row["layer"], set()).add(row.get("context"))
            ranked = sorted(by_layer, key=lambda layer: (-len(by_layer[layer]), layer))
            if ranked:
                probe["direction_layers"] = ranked[:3]
    model = {
        "id": mid,
        "revision": manifest["revision"],
        "dtype": "bfloat16",
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    provenance = {
        "cohort_path": relative(dataset),
        "cohort_sha256": sha(dataset),
        "model_manifest_path": relative(manifest_path),
        "model_manifest_sha256": sha(manifest_path),
        "job_source_sha256": sha(JOB_PATH),
        "jlens_helper_sha256": sha(ROOT / "src/mindscopex_analysis/jlens_published_20261010.py"),
        "development_job_source_sha256": sha(
            ROOT / "experiments/jobs/jlens_generalization_20261010.py"
        ),
        "generation_adapter_sha256": sha(
            ROOT / "experiments/jobs/jlens_generalization_v2_20261010.py"
        ),
    }
    if parent is not None:
        provenance.update(
            parent_source_run_dir=parent["source_run_dir"],
            parent_source_archive_sha256=parent["source_archive_sha256"],
        )
    sections = {
        "run": {"name": name, "job": JOB},
        "model": model,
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
            for section, values in sections.items()
        )
        + "\n"
    )
    if config_path.exists():
        if config_path.read_text(encoding="utf-8") != content:
            raise ValueError("Refusing_to_replace_frozen_config")
    else:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    return {
        "id": name,
        "config": relative(config_path),
        "phase": phase,
        "round_index": round_index,
        "model_id": mid,
        "dataset_sha256": sha(dataset),
        "depends_on": [] if parent is None else [parent["job_id"]],
        "timeout_seconds": 4800
        if phase in {"causal_screen", "feature_scan", "direction_transfer"}
        else 2400,
        "min_remaining_seconds": 900,
        "max_attempts": 1,
        "collection_timeout_seconds": 300,
        "max_collection_attempts": 3,
        "analysis": [
            {
                "argv": [
                    str(CLI_PYTHON),
                    "scripts/report_jlens_followup_20261010.py",
                    "--audit-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 300,
            }
        ],
    }


def prepare(dataset_path, controls_path, builder_module):
    if QUEUE.exists() or SNAPSHOT.exists() or (NATIVE / "state.json").exists():
        raise ValueError("Existing_followup_state_must_not_be_overwritten")
    if not utc_now() < DEADLINE <= utc_now() + timedelta(hours=12):
        raise ValueError("Today's_22KST_deadline_must_still_be_in_future")
    for path in (dataset_path, controls_path, JOB_PATH):
        if not Path(path).is_file():
            raise ValueError("Required_frozen_asset_missing:" + str(path))
    dataset = read(dataset_path)
    if not dataset.get("cases") or any(
        c.get("split") not in {"DISC", "VALID"} for c in dataset["cases"]
    ):
        raise ValueError("Only_new_development_cases_allowed_no_FINAL_TEST")
    plan = {
        "started_at_utc": utc_now().isoformat(),
        "deadline": DEADLINE.isoformat(),
        "session_prefix": "jfollow1010",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 150,
        "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 43200,
        "session_retry_seconds": 180,
        "collection_retry_delay_seconds": 30,
        "remote_health_probes": True,
        "round_assets": {"0": relative(dataset_path)},
        "controls_path": relative(controls_path),
        "round_builder_module": builder_module,
        "max_rounds": MAX_ROUNDS,
        "frozen_worker_sha256": sha(JOB_PATH),
        "protocol": {
            "OFF": "native_BF16_greedy_do_sample_false64_no_independent_replay_counting",
            "ON": "DISC_only1024_then2048_only_if_truncated_at_most6pairs_per_model_per_round",
            "all_models_same_inputs": True,
            "same_number_variants_are_not_new_mechanisms": True,
            "causal_screen": (
                "native_physical_clean_donor_with_identity_at_layers_and_semantic_positions"
            ),
            "candidate_rule": "DISC_only_shared_candidates_need2_mechanism_families",
            "VALID": "fixed_at_protocol_creation_no_output_based_prompt_selection",
            "JLens": "classic_published_only2B27B_readout_not_causal_proof",
            "FINAL_TEST": "not_present_followup_is_development_and_validation_only",
            "adaptive_branch": "fresh_audited_parent_ONLY_never_unverified_partial_results",
            "final_report_at": "2026-10-10T22:00:00+09:00",
            "no_chat_push_tool_available": True,
        },
        "jobs": [],
    }
    plan["jobs"] = [make_job(plan, size, 0, "clean_screen") for size in MODELS]
    validate_plan(plan, ROOT)
    atomic_json(QUEUE, plan)
    atomic_json(OUTPUT / "protocol.json", plan)
    return {
        "status": "prepared_not_started",
        "jobs": 4,
        "deadline": plan["deadline"],
        "sessions": SESSIONS,
    }


class FollowupSupervisor(transport.BoundedSupervisor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_report = 0.0
        self.last_producer = 0.0

    def capture_partial(self, active):
        state = self.state["jobs"][active.job["id"]]
        directory = NATIVE / "checkpoints" / active.job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        files = []
        for filename in ("progress.json", "followup.json", "timings.json", "summary.json"):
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
                if result.returncode == 0 and read(pending).get("status") in {
                    "completed_followup",
                    "failed",
                }:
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
                state.update(status="failed", error="bounded_followup_remote_wait_expired")
        Supervisor.retry_preserved_collections(self)

    def ready_jobs(self):
        if (NATIVE / "stop_requested.json").exists():
            raise KeyboardInterrupt
        if time.monotonic() - self.last_producer >= 30:
            self.last_producer = time.monotonic()
            try:
                self.extend_curriculum()
                if self.state.pop("producer_error", None) is not None:
                    self.event("adaptive_extension_recovered")
                    self.save()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
                error = type(exc).__name__ + ":" + str(exc)[:180]
                if error != self.state.get("producer_error"):
                    self.state["producer_error"] = error
                    self.event("adaptive_extension_deferred", error=error)
                    self.save()
        if time.monotonic() - self.last_report >= 300:
            self.last_report = time.monotonic()
            refresh_report()
        # Explicitly bypass the OLD pilot's sealed FINAL_TEST extension.
        return Supervisor.ready_jobs(self)

    def audited_parent(self, job):
        state = self.state["jobs"][job["id"]]
        if state["status"] != "succeeded":
            raise ValueError("Only_CPU_audited_success_can_enable_next_intervention")
        run_dir = Path(state["run_dir"])
        reporter = importlib.reload(importlib.import_module(REPORTER))
        audited = reporter.audit_run(run_dir)
        if audited.get("status") not in {
            "verified",
            "FULL",
            "FULL_verified",
            "verified_complete",
            "passed",
        } and not audited.get("verified", False):
            raise ValueError("Fresh_parent_artifact_audit_not_verified")
        source = run_dir / "artifacts/followup.json"
        value = read(source)
        return value, {
            "path": str(source),
            "sha256": sha(source),
            "phase": job["phase"],
            "job_id": job["id"],
            "source_run_dir": str(run_dir),
            "source_archive_sha256": sha(run_dir / "artifacts.zip"),
        }

    def retry_cpu_audits(self):
        """Recheck completed files after an auditor fix, never reexecute a model."""
        auditor_path = ROOT / (REPORTER.replace(".", "/") + ".py")
        auditor_sha = sha(auditor_path)
        reporter = None
        for job in self.plan["jobs"]:
            state = self.state["jobs"][job["id"]]
            if (
                state.get("status") != "failed"
                or state.get("error") != "analysis returned 1"
                or not state.get("run_dir")
                or state.get("cpu_reaudit_source_sha256") == auditor_sha
            ):
                continue
            if reporter is None:
                reporter = importlib.reload(importlib.import_module(REPORTER))
            audited = reporter.audit_run(Path(state["run_dir"]))
            state["cpu_reaudit_source_sha256"] = auditor_sha
            state.setdefault("cpu_reaudit_history", []).append(
                {
                    "at_utc": utc_now().isoformat(),
                    "auditor_sha256": auditor_sha,
                    "verified": audited.get("verified") is True,
                    "error_code": audited.get("error_code"),
                    "GPU_reexecuted": False,
                }
            )
            if (
                audited.get("verified") is True
                and audited.get("FULL_verified") is True
                and audited.get("native_proof_verified") is True
            ):
                state.update(status="succeeded", finished_at=utc_now().isoformat())
                state["recovered_analysis_error"] = state.pop("error")
                self.event("CPU_only_FULL_reaudit_recovered", job=job["id"])
            self.save()

    def extend_curriculum(self):
        if sha(JOB_PATH) != self.plan["frozen_worker_sha256"]:
            raise ValueError("Frozen_GPU_worker_changed_no_new_dispatch")
        self.retry_cpu_audits()
        if (self.stop_at - utc_now()).total_seconds() < 900:
            return
        jobs = list(self.plan["jobs"])
        existing = {(j["round_index"], j["model_id"], j["phase"]) for j in jobs}
        additions = []
        decisions = []
        for job in jobs:
            if self.state["jobs"][job["id"]]["status"] != "succeeded":
                continue
            decision_key = "branch_" + job["id"]
            if decision_key in self.state:
                continue
            value, parent = self.audited_parent(job)
            phase = job["phase"]
            next_phases = []
            if phase == "clean_screen" and value.get("eligible_pairs"):
                next_phases = ["causal_screen"]
            elif phase == "causal_screen" and value.get("phase_details", {}).get("repairs", 0):
                next_phases = candidate_phases(
                    read(ROOT / self.plan["round_assets"][str(job["round_index"])])["cases"],
                    value.get("eligible_pairs", []),
                    value["phase_details"]["repairs"],
                )
            if (
                phase == "clean_screen"
                and job["round_index"] == 0
                and job["model_id"] in {"Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-27B"}
            ):
                next_phases.append("lens_calibration")
            for next_phase in next_phases:
                next_key = (job["round_index"], job["model_id"], next_phase)
                if next_key not in existing:
                    size = job["model_id"].removeprefix("Qwen/Qwen3.5-")
                    additions.append(
                        make_job(self.plan, size, job["round_index"], next_phase, parent=parent)
                    )
                    existing.add(next_key)
            decisions.append(
                (
                    decision_key,
                    {
                        "next_phases": next_phases,
                        "parent_sha256": parent["sha256"],
                        "reason": "audited_DISC_signal"
                        if next_phases
                        else "no_eligible_signal_do_not_force_candidate",
                        "at_utc": utc_now().isoformat(),
                    },
                )
            )
        # Calibration is enqueued once, only from that model's audited r00
        # clean result; the worker verifies and instruments this exact parent.
        latest_round = max(j["round_index"] for j in jobs)
        current = [j for j in jobs if j["round_index"] == latest_round]
        if not additions and all(
            self.state["jobs"][j["id"]]["status"] in TERMINAL for j in current
        ):
            next_round = latest_round + 1
            if next_round < int(self.plan["max_rounds"]):
                builder = importlib.import_module(self.plan["round_builder_module"])
                built = builder.build_round(next_round)
                if isinstance(built, dict) and "cases" in built:
                    path = immutable_json(ASSETS / f"development_r{next_round:02d}.json", built)
                else:
                    path = Path(built if isinstance(built, (str, Path)) else built["dataset_path"])
                if not path.is_absolute():
                    path = ROOT / path
                value = read(path)
                if any(c.get("split") not in {"DISC", "VALID"} for c in value["cases"]):
                    raise ValueError("Followup_curriculum_must_never_open_FINAL_TEST")
                if sha(path) in {sha(ROOT / p) for p in self.plan["round_assets"].values()}:
                    raise ValueError("No_identical_greedy_cohort_repetition")
                self.plan["round_assets"][str(next_round)] = relative(path)
                additions.extend(make_job(self.plan, s, next_round, "clean_screen") for s in MODELS)
        if additions:
            updated = {**self.plan, "jobs": [*self.plan["jobs"], *additions]}
            validate_plan(updated, ROOT)
            atomic_json(QUEUE, updated)
            self.merge_plan(updated)
            self.event(
                "audited_next_experiment_designed_and_enqueued",
                jobs=[j["id"] for j in additions],
                cases_shared_across_all4=True,
            )
        for key, decision in decisions:
            self.state[key] = decision
        if decisions:
            self.save()


def refresh_report(*, final=False):
    if not SNAPSHOT.exists():
        return None
    env = {**os.environ, "MINDSCOPEX_FOLLOWUP_FINAL": "1" if final else "0"}
    try:
        with (NATIVE / "report.log").open("a") as stream:
            result = subprocess.run(
                [
                    str(CLI_PYTHON),
                    "scripts/report_jlens_followup_20261010.py",
                    "--state",
                    str(SNAPSHOT),
                    "--save",
                    "--output-root",
                    str(OUTPUT),
                ],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=600 if final else 120,
                check=False,
            )
        return {"returncode": result.returncode, "final": final, "at_utc": utc_now().isoformat()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "returncode": None,
            "final": final,
            "at_utc": utc_now().isoformat(),
            "status": "report_retry_next_interval",
            "error": type(exc).__name__,
        }


def launch():
    if not sys.platform.startswith("linux") or not CLI_PYTHON.exists():
        raise ValueError("Native_WSL_owned_Colab_environment_required")
    plan = validate_plan(read(QUEUE), ROOT)
    if (
        plan["sessions"] != SESSIONS
        or plan.get("adopt_sessions") != []
        or parse_deadline(plan["deadline"]) != DEADLINE
    ):
        raise ValueError("Exact_owned_names_and_today22KST_deadline_required")
    if sha(JOB_PATH) != plan["frozen_worker_sha256"]:
        raise ValueError("Frozen_worker_SHA_mismatch")
    transport.NATIVE = NATIVE
    transport.OUTPUT = OUTPUT
    transport.QUEUE = QUEUE
    transport.SNAPSHOT = SNAPSHOT
    transport.SESSIONS = SESSIONS
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPYCACHEPREFIX=str(NATIVE / "pycache")
    )
    signal.signal(signal.SIGTERM, lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()))
    NATIVE.mkdir(parents=True, exist_ok=True)
    with StateLock(NATIVE / "wrapper.lock"), (NATIVE / "credentials.log").open("a") as log:
        credentials = subprocess.Popen(
            [
                str(CLI_PYTHON),
                str(ROOT / "scripts/refresh_colab_proxy_tokens.py"),
                "--sessions",
                *SESSIONS,
                "--apply",
                "--watch-until",
                (DEADLINE + timedelta(minutes=5)).isoformat(),
                "--interval-seconds",
                "120",
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with StateLock(NATIVE / "state.lock"):
                FollowupSupervisor(
                    QUEUE, NATIVE / "state.json", root=ROOT, status_snapshot=SNAPSHOT
                ).run()
        finally:
            credentials.terminate()
            try:
                credentials.wait(timeout=10)
            except subprocess.TimeoutExpired:
                credentials.kill()
                credentials.wait(timeout=10)
            refresh_report()
    return {"status": "controller_ended", "report": str(OUTPUT / "final.html")}


def deadline_report():
    # Independent of controller survival: a failed scheduler cannot erase the
    # requested final report. A manual user stop never restarts GPU execution.
    NATIVE.mkdir(parents=True, exist_ok=True)
    with StateLock(NATIVE / "deadline_report.lock"):
        while utc_now() < DEADLINE:
            if (NATIVE / "stop_requested.json").exists():
                return {"status": "cancelled_by_user_stop_request", "chat_push": False}
            time.sleep(min(30, (DEADLINE - utc_now()).total_seconds()))
        try:
            result = refresh_report(final=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            result = {"status": "final_report_failed", "error": type(exc).__name__}
        atomic_json(
            OUTPUT / "deadline_report_receipt.json",
            {
                "scheduled_at": DEADLINE.isoformat(),
                "finished_at": utc_now().isoformat(),
                "result": result,
                "chat_push": False,
            },
        )
    return result


def watch():
    """Bounded restart of the exact custom controller, never a generic runner."""
    child = None
    with StateLock(NATIVE / "watchdog.lock"):
        try:
            for attempt in range(4):
                if utc_now() >= DEADLINE:
                    return {"status": "deadline"}
                child = subprocess.Popen([str(CLI_PYTHON), __file__, "--launch"], cwd=ROOT)
                while child.poll() is None:
                    if (NATIVE / "stop_requested.json").exists():
                        child.terminate()
                        child.wait(timeout=60)
                        return {"status": "interrupted"}
                    remaining = (DEADLINE - utc_now()).total_seconds()
                    if remaining <= 0:
                        child.terminate()
                        child.wait(timeout=60)
                        return {"status": "deadline"}
                    time.sleep(min(2, remaining))
                state = read(SNAPSHOT) if SNAPSHOT.exists() else {}
                if child.returncode == 0 and state.get("supervisor_status") in {
                    "deadline",
                    "interrupted",
                    "queue_exhausted",
                    "sessions_unavailable",
                }:
                    return {"status": state["supervisor_status"]}
                atomic_json(
                    OUTPUT / "watchdog_status.json",
                    {
                        "attempt": attempt,
                        "child_returncode": child.returncode,
                        "at_utc": utc_now().isoformat(),
                        "deadline": DEADLINE.isoformat(),
                    },
                )
                if attempt < 3:
                    time.sleep(min(30, max(0, (DEADLINE - utc_now()).total_seconds())))
        except KeyboardInterrupt:
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=60)
            return {"status": "interrupted"}
    return {"status": "bounded_restart_limit"}


def start():
    if not sys.platform.startswith("linux"):
        raise ValueError("Detached_start_requires_native_WSL")
    plan = validate_plan(read(QUEUE), ROOT)
    if parse_deadline(plan["deadline"]) != DEADLINE or not utc_now() < DEADLINE:
        raise ValueError("Today's_finite_deadline_required")
    NATIVE.mkdir(parents=True, exist_ok=True)
    if (NATIVE / "launch_pid.json").exists():
        raise ValueError("Existing_process_record_do_not_double_launch")
    env = {
        **os.environ,
        "PATH": (
            "/home/jdj98/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        ),
        "PYTHONPYCACHEPREFIX": str(NATIVE / "pycache"),
    }
    processes = {}
    for role, option in (
        ("controller_watchdog", "--watch"),
        ("deadline_report", "--deadline-report"),
    ):
        with (NATIVE / f"{role}.log").open("a") as log:
            child = subprocess.Popen(
                [str(CLI_PYTHON), __file__, option],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            processes[role] = child.pid
    atomic_json(
        NATIVE / "launch_pid.json",
        {
            "pids": processes,
            "started_at": utc_now().isoformat(),
            "deadline": DEADLINE.isoformat(),
            "sessions": SESSIONS,
        },
    )
    return {
        "status": "detached_processes_started",
        "pids": processes,
        "deadline": DEADLINE.isoformat(),
        "sessions": SESSIONS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("prepare", "start", "launch", "watch", "deadline-report", "stop"):
        mode.add_argument("--" + option, action="store_true")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--controls-path", type=Path)
    parser.add_argument(
        "--round-builder-module", default="scripts.prepare_jlens_followup_dataset_20261010"
    )
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.dataset_path, args.controls_path, args.round_builder_module)
    elif args.start:
        result = start()
    elif args.launch:
        result = launch()
    elif args.watch:
        result = watch()
    elif args.stop:
        atomic_json(NATIVE / "stop_requested.json", {"requested_at_utc": utc_now().isoformat()})
        result = {"status": "scoped_stop_requested", "sessions": SESSIONS}
    else:
        result = deadline_report()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
