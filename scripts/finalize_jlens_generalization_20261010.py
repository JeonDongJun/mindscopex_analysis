"""Fresh final-only bridge after four independently audited development runs.

The old scheduler/state/results are read-only. A scheduler transport failure
does not authorize recomputation. This bridge waits for its termination, proves
all four complete scientific artifacts, freezes all eight policy/vector files,
and only then releases the 34 family-test inputs to three new owned sessions.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    StateLock,
    Supervisor,
    atomic_json,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts import run_jlens_generalization_20261010 as controller  # noqa: E402
from scripts.report_jlens_generalization_20261010 import (  # noqa: E402
    MODELS,
    audit_job,
    canonical_run,
    sha_file,
)

SOURCE = ROOT / "results/analysis/jlens_generalization_20261010_v2/state.json"
SOURCE_QUEUE = ROOT / "experiments/queues/jlens_generalization_20261010_v2.json"
OUTPUT = ROOT / "results/analysis/jlens_generalization_20261010_final_bridge"
QUEUE = ROOT / "experiments/queues/jlens_generalization_20261010_final_bridge.json"
SEALED = ROOT / "experiments/assets/jlens_generalization_20261010_final_bridge_frozen"
NATIVE = Path("/home/jdj98/mindscopex_supervision/jlens_generalization_20261010_final_bridge")
SNAPSHOT = OUTPUT / "state.json"
COMBINED = OUTPUT / "combined_state.json"
SESSIONS = ["jgenfinal1010-a", "jgenfinal1010-b", "jgenfinal1010-c"]
TERMINAL = {"queue_exhausted", "deadline", "interrupted", "sessions_unavailable"}
CLI_PYTHON = controller.CLI_PYTHON


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def audited_development():
    source = read(SOURCE)
    if source.get("supervisor_status") not in TERMINAL:
        raise ValueError("Original_supervisor_must_be_terminal_before_final_bridge")
    if source.get("active_sessions") or source.get("cpu_analysis_active_job_ids"):
        raise ValueError("Original_supervisor_active_work_must_be_empty")
    plan = read(SOURCE_QUEUE)
    jobs = [j for j in plan["jobs"] if j.get("phase", "development") == "development"]
    if len(jobs) != 4 or {j["model_id"] for j in jobs} != set(MODELS):
        raise ValueError("Exactly_four_original_development_models_required")
    checked = {}
    for job in jobs:
        state = source["jobs"][job["id"]]
        result = audit_job(job["id"], state, source, root=ROOT)
        if (
            result.get("FULL_verified") is not True
            or result.get("native_proof_verified") is not True
            or result.get("scope") != "DISC_VALID"
            or result.get("scientific_status") != "completed_development_FINAL_TEST_sealed"
            or result.get("final_test_opened") is not False
        ):
            raise ValueError("All_four_fresh_FULL_native_development_audits_required")
        checked[job["id"]] = result
    return source, plan, jobs, checked


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare():
    if QUEUE.exists() or SEALED.exists() or SNAPSHOT.exists() or (NATIVE / "state.json").exists():
        raise ValueError("Never_replace_an_existing_final_bridge_queue_freeze_or_state")
    source, previous, development, checked = audited_development()
    SEALED.mkdir(parents=True)
    freeze = {"passed": True, "frozen_at_utc": utc_now().isoformat(), "models": {}}
    recovery = {}
    for job in development:
        state, audited = source["jobs"][job["id"]], checked[job["id"]]
        artifact = canonical_run(state["run_dir"], root=ROOT) / "artifacts"
        entry = {}
        for kind, filename in (("policy", "policy.json"), ("candidate", "frozen_candidate.pt")):
            target = SEALED / (job["id"] + "_" + filename)
            with (artifact / filename).open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            digest = sha_file(target)
            if digest != audited["artifact_sha256"][filename]:
                raise ValueError("Copied_frozen_file_must_match_audited_FULL_member")
            entry[kind + "_path"] = target.relative_to(ROOT).as_posix()
            entry[kind + "_sha256"] = digest
        policy = read(SEALED / (job["id"] + "_policy.json"))
        if policy["frozen_candidate_sha256"] != entry["candidate_sha256"]:
            raise ValueError("Frozen_policy_candidate_identity_mismatch")
        freeze["models"][job["model_id"]] = entry
        recovery[job["id"]] = {
            "scheduler_status_preserved": state["status"],
            "scientific_FULL_verified": True,
            "native_proof_verified": True,
            "archive_sha256": audited["archive_sha256"],
            "note": "Scientific FULL recovered; scheduler transport status is not rewritten.",
            "GPU_recomputation": False,
        }
    freeze_path = SEALED / "global_freeze.json"
    exclusive_json(freeze_path, freeze)
    # All eight deployment-file SHA records exist before TEST bytes are selected.
    full = ROOT / "experiments/assets/jlens_generalization_20261010_v1.json"
    cases = [c for c in read(full)["cases"] if c["split"] == "FINAL_TEST"]
    if len(cases) != 34 or len({c["case_id"] for c in cases}) != 34:
        raise ValueError("Exactly34_untouched_final_inputs_required")
    final_path = SEALED / "final_test.json"
    exclusive_json(
        final_path,
        {
            "cases": cases,
            "n_cases": 34,
            "full100_sha256": sha_file(full),
            "role": "FINAL_TEST_after_all4_audited_policies_globally_frozen",
        },
    )
    model_relative = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    development_source_sha = sha_file(ROOT / "experiments/jobs/jlens_generalization_20261010.py")
    jobs = []
    for job in development:
        mid = job["model_id"]
        size = mid.split("Qwen3.5-")[1].lower().replace("-", "")
        name = "research_20261010_jgen_bridge_final_" + size
        relative = f"experiments/configs/{name}.toml"
        original_config = tomllib.loads((ROOT / job["config"]).read_text(encoding="utf-8-sig"))
        config = f'''[run]
name = "{name}"
job = "jlens_generalization_final_20261010"
[model]
id = "{mid}"
revision = "{original_config["model"]["revision"]}"
dtype = "bfloat16"
device_map = "auto"
attn_implementation = "sdpa"
[probe]
phase = "FINAL_TEST"
global_freeze_path = "{freeze_path.relative_to(ROOT).as_posix()}"
global_freeze_sha256 = "{sha_file(freeze_path)}"
dataset_path = "{final_path.relative_to(ROOT).as_posix()}"
dataset_sha256 = "{sha_file(final_path)}"
model_manifest_path = "{model_relative}"
model_manifest_sha256 = "{sha_file(ROOT / model_relative)}"
[provenance]
cohort_path = "{final_path.relative_to(ROOT).as_posix()}"
cohort_sha256 = "{sha_file(final_path)}"
job_source_sha256 = "{sha_file(ROOT / "experiments/jobs/jlens_generalization_final_20261010.py")}"
development_job_source_sha256 = "{development_source_sha}"
model_manifest_sha256 = "{sha_file(ROOT / model_relative)}"
[colab]
gpu = "G4"
[remote]
repo_dir = "/content/mindscopex_analysis"
output_root = "/content/mindscopex_artifacts"
'''
        with (ROOT / relative).open("x", encoding="utf-8") as stream:
            stream.write(config)
        jobs.append(
            {
                "id": name,
                "phase": "FINAL_TEST",
                "config": relative,
                "model_id": mid,
                "depends_on": [],
                "timeout_seconds": 2400,
                "max_attempts": 1,
                "collection_timeout_seconds": 300,
                "max_collection_attempts": 3,
                "min_remaining_seconds": 600,
                "analysis": [
                    {
                        "argv": [
                            str(CLI_PYTHON),
                            "scripts/report_jlens_generalization_20261010.py",
                            "--audit-run",
                            "{run_dir}",
                        ],
                        "timeout_seconds": 300,
                    }
                ],
            }
        )
    barrier = {
        "passed": True,
        "frozen_at_utc": freeze["frozen_at_utc"],
        "policies_sha256": {mid: item["policy_sha256"] for mid, item in freeze["models"].items()},
        "global_freeze_sha256": sha_file(freeze_path),
    }
    now = utc_now()
    plan = {
        "started_at_utc": now.isoformat(),
        "deadline": (now + timedelta(minutes=90)).isoformat(),
        "session_prefix": "jgenfinal1010",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 150,
        "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 0,
        "session_retry_seconds": 300,
        "collection_retry_delay_seconds": 30,
        "remote_health_probes": True,
        "dataset_sha256": previous["dataset_sha256"],
        "final_dataset_sha256": sha_file(final_path),
        "global_freeze_barrier": barrier,
        "development_artifact_recovery": recovery,
        "source_state_path": SOURCE.relative_to(ROOT).as_posix(),
        "source_state_sha256_at_freeze": sha_file(SOURCE),
        "source_development_jobs": [j["id"] for j in development],
        "preregistration": previous.get("preregistration", {}),
        "jobs": jobs,
    }
    validate_plan(plan, ROOT)
    exclusive_json(QUEUE, plan)
    exclusive_json(OUTPUT / "protocol.json", plan)
    return {
        "status": "fresh_final_only_queue_prepared",
        "deadline": plan["deadline"],
        "sessions": SESSIONS,
        "models": len(jobs),
        "GPU_recomputation": False,
        "FINAL_TEST_model_outputs_accessed": False,
    }


class FinalSupervisor(controller.BoundedSupervisor):
    def capture_partial(self, active):
        directory = NATIVE / "checkpoints" / active.job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ("progress.json", "final.json", "policy.json", "timings.json"):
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
                    timeout=5,
                )
                if result.returncode == 0:
                    read(pending)
                    pending.replace(directory / filename)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)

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
                    "completed_FINAL_TEST_frozen_policy",
                    "completed_FINAL_TEST_identity_only",
                    "failed",
                }:
                    state["status"] = "awaiting_collection"
                    self.collect(session, job)
                    continue
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)
            state["remote_poll_at"] = (utc_now() + timedelta(seconds=30)).isoformat()
            if (utc_now() - parse_deadline(state["remote_wait_started_at"])).total_seconds() > 2400:
                state.update(status="failed", error="bounded_final_remote_wait_expired")
        Supervisor.retry_preserved_collections(self)


def combined_report():
    source, final, plan = read(SOURCE), read(SNAPSHOT), read(QUEUE)
    merged_jobs = dict(source["jobs"])
    if set(merged_jobs) & set(final["jobs"]):
        raise ValueError("Final_bridge_must_not_replace_development_job_ids")
    merged_jobs.update(final["jobs"])
    combined = {
        "jobs": merged_jobs,
        "supervisor_status": final.get("supervisor_status"),
        "dataset_sha256": plan["dataset_sha256"],
        "final_dataset_sha256": plan["final_dataset_sha256"],
        "global_freeze_barrier": plan["global_freeze_barrier"],
        "development_artifact_recovery": plan["development_artifact_recovery"],
        "source_state_path": str(SOURCE),
        "final_state_path": str(SNAPSHOT),
        "combined_at_utc": utc_now().isoformat(),
        "original_states_modified": False,
    }
    atomic_json(COMBINED, combined)
    report = importlib.import_module("scripts.report_jlens_generalization_20261010")
    result = report.report(COMBINED, root=ROOT)
    report.save_report(result, OUTPUT)
    return {
        "status": result["status"],
        "five_line_summary": result["five_line_summary"],
        "report": str(OUTPUT / "report.html"),
        "combined_state": str(COMBINED),
    }


def launch():
    if not sys.platform.startswith("linux") or not CLI_PYTHON.exists():
        raise ValueError("Native_WSL_owned_Colab_runtime_required")
    audited_development()  # Fresh audit again; never replace the historical state.
    plan = validate_plan(read(QUEUE), ROOT)
    if plan["sessions"] != SESSIONS or plan.get("adopt_sessions") != []:
        raise ValueError("Only_three_fresh_final_bridge_owned_sessions_allowed")
    deadline = parse_deadline(plan["deadline"])
    if not utc_now() < deadline <= utc_now() + timedelta(minutes=90):
        raise ValueError("Finite_90_minute_final_bridge_deadline_required")
    NATIVE.mkdir(parents=True, exist_ok=True)
    controller.NATIVE, controller.SNAPSHOT, controller.QUEUE = NATIVE, SNAPSHOT, QUEUE
    controller.OUTPUT, controller.SESSIONS = OUTPUT, SESSIONS
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPYCACHEPREFIX=str(NATIVE / "pycache")
    )
    signal.signal(signal.SIGTERM, lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with StateLock(NATIVE / "wrapper.lock"), (NATIVE / "credentials.log").open("a") as log:
        credentials = subprocess.Popen(
            [
                str(CLI_PYTHON),
                str(ROOT / "scripts/refresh_colab_proxy_tokens.py"),
                "--sessions",
                *SESSIONS,
                "--apply",
                "--watch-until",
                (deadline + timedelta(minutes=5)).isoformat(),
                "--interval-seconds",
                "120",
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with StateLock(NATIVE / "state.lock"):
                FinalSupervisor(
                    QUEUE, NATIVE / "state.json", root=ROOT, status_snapshot=SNAPSHOT
                ).run()
        finally:
            credentials.terminate()
            try:
                credentials.wait(timeout=10)
            except subprocess.TimeoutExpired:
                credentials.kill()
                credentials.wait(timeout=10)
            if SNAPSHOT.exists():
                combined_report()
    return {"status": "bounded_final_bridge_ended", "report": str(OUTPUT / "report.html")}


def watch():
    source_deadline = parse_deadline(read(SOURCE_QUEUE)["deadline"]) + timedelta(minutes=5)
    stop = min(source_deadline, utc_now() + timedelta(hours=3, minutes=15))
    with StateLock(NATIVE / "waiter.lock"):
        while utc_now() < stop:
            source = read(SOURCE)
            if source.get("supervisor_status") in TERMINAL:
                prepare()
                return launch()
            atomic_json(
                OUTPUT / "bridge_progress.json",
                {
                    "status": "waiting_for_original_supervisor_terminal_and_full_audits",
                    "checked_at_utc": utc_now().isoformat(),
                    "wait_deadline": stop.isoformat(),
                    "original_status": source.get("supervisor_status"),
                    "GPU_calls": 0,
                    "original_state_modified": False,
                },
            )
            time.sleep(30)
    raise ValueError("Bounded_wait_expired_no_final_GPU_allocated")


def start():
    if not sys.platform.startswith("linux"):
        raise ValueError("Detached_watch_requires_native_WSL")
    NATIVE.mkdir(parents=True, exist_ok=True)
    if (NATIVE / "bridge_pid.json").exists():
        raise ValueError("Never_double_start_final_bridge_watcher")
    env = {
        **os.environ,
        "PATH": "/home/jdj98/.local/bin:/usr/local/sbin:/usr/local/bin:"
        "/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONPYCACHEPREFIX": str(NATIVE / "pycache"),
    }
    with (NATIVE / "bridge.log").open("a") as log:
        process = subprocess.Popen(
            [str(CLI_PYTHON), __file__, "--watch"],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    result = {
        "status": "bounded_final_bridge_watcher_started",
        "pid": process.pid,
        "sessions_after_guard_only": SESSIONS,
        "GPU_calls_now": 0,
        "progress": str(OUTPUT / "bridge_progress.json"),
    }
    exclusive_json(NATIVE / "bridge_pid.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("prepare", "launch", "watch", "start", "report"):
        group.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    fn = (
        prepare
        if args.prepare
        else launch
        if args.launch
        else watch
        if args.watch
        else (start if args.start else combined_report)
    )
    try:
        result = fn()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        atomic_json(
            OUTPUT / "bridge_failure.json",
            {
                "status": "blocked_fail_closed_no_development_recompute",
                "error_class": type(exc).__name__,
                "error_code": str(exc)[:180],
                "at_utc": utc_now().isoformat(),
                "original_state_modified": False,
            },
        )
        raise
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
