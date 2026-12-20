"""Bounded three-owned-session pilot, preserving compute across CLI disconnects."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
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

OUTPUT = ROOT / "results/analysis/jlens_generalization_20261010"
QUEUE = ROOT / "experiments/queues/jlens_generalization_20261010.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/jlens_generalization_20261010")
SNAPSHOT = OUTPUT / "state.json"
SESSIONS = ["jgen1010-a", "jgen1010-b", "jgen1010-c"]
JOB = "jlens_generalization_20261010"
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    if QUEUE.exists() or SNAPSHOT.exists() or (NATIVE / "state.json").exists():
        raise ValueError("Never_overwrite_existing_queue_or_state")
    dataset_path = ROOT / "experiments/assets/jlens_generalization_20261010_v1.json"
    dataset = json.loads(dataset_path.read_bytes())
    cases = [c for c in dataset["cases"] if c["split"] in ("DISC", "VALID")]
    if len(cases) != 66:
        raise ValueError("Exactly66_family_separated_development_inputs_required")
    development = {
        **{k: v for k, v in dataset.items() if k != "cases"},
        "cases": cases,
        "n_cases": 66,
        "role": "DISC_VALID_only_TEST_not_in_job_asset",
        "full100_sha256": sha(dataset_path),
        "split_counts": {"DISC": 49, "VALID": 17},
    }
    revision_suffix = "_v2" if JOB == "jlens_generalization_v2_20261010" else ""
    dev_relative = (
        f"experiments/assets/jlens_generalization_20261010_development{revision_suffix}.json"
    )
    dev_path = ROOT / dev_relative
    if dev_path.exists():
        raise ValueError("Never_replace_frozen_development_asset")
    atomic_json(dev_path, development)
    dev_sha = sha(dev_path)
    controls_relative = "experiments/assets/jlens_positive_controls_20261010_v1.json"
    manifest_relative = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest = json.loads((ROOT / manifest_relative).read_bytes())["models"]
    jobs = []
    # 27B main causal model first; small models can finish and free the fourth job's slot.
    for size in ("27B", "2B", "9B", "35B-A3B"):
        model_id = "Qwen/Qwen3.5-" + size
        name = "research_20261010_jgen" + revision_suffix + "_" + size.lower().replace("-", "")
        relative = f"experiments/configs/{name}.toml"
        job_source_path = ROOT / "experiments/jobs" / (JOB + ".py")
        config = f'''[run]
name = "{name}"
job = "{JOB}"
[model]
id = "{model_id}"
revision = "{manifest[model_id]["revision"]}"
dtype = "bfloat16"
device_map = "auto"
attn_implementation = "sdpa"
[probe]
phase = "development"
dataset_path = "{dev_relative}"
dataset_sha256 = "{dev_sha}"
controls_path = "{controls_relative}"
controls_sha256 = "{sha(ROOT / controls_relative)}"
model_manifest_path = "{manifest_relative}"
[provenance]
cohort_path = "{dev_relative}"
cohort_sha256 = "{dev_sha}"
model_manifest_path = "{manifest_relative}"
model_manifest_sha256 = "{sha(ROOT / manifest_relative)}"
job_source_sha256 = "{sha(job_source_path)}"
jlens_helper_sha256 = "{sha(ROOT / "src/mindscopex_analysis/jlens_published_20261010.py")}"
[colab]
gpu = "G4"
[remote]
repo_dir = "/content/mindscopex_analysis"
output_root = "/content/mindscopex_artifacts"
'''
        path = ROOT / relative
        if path.exists():
            raise ValueError("Never_replace_frozen_config")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(config)
        jobs.append(
            {
                "id": name,
                "config": relative,
                "model_id": model_id,
                "depends_on": [],
                "timeout_seconds": 5100,
                "max_attempts": 1,
                "collection_timeout_seconds": 300,
                "max_collection_attempts": 3,
                "min_remaining_seconds": 900,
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
    now = utc_now()
    plan = {
        "started_at_utc": now.isoformat(),
        "deadline": (now + timedelta(hours=3)).isoformat(),
        "session_prefix": SESSIONS[0].rsplit("-", 1)[0],
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 150,
        "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 0,
        "session_retry_seconds": 300,
        "collection_retry_delay_seconds": 30,
        "remote_health_probes": True,
        "dataset_sha256": dev_sha,
        "full100_sha256": sha(dataset_path),
        "jobs": jobs,
        "preregistration": {
            "OFF": "native_BF16_greedy42_OFF64_one_actual_generation_no_sampling_repeats",
            "ON": "DISC_solvability1024_only_truncated_rerun2048",
            "fit": "DISC_only_at_least2_semantic_families_equal_family_weight",
            "VALID": "17_inputs_net_repairs>=1_no_baseline_correct_nontrap_harm",
            "candidate_limit": "3_causal_screen_layers_direction_and2_prespecified_SAE_sites",
            "alpha_grid": [0.25, 0.5, 1.0],
            "ties": "largest_VALID_netgain_then_smallest_alpha_then_layer_then_candidateID",
            "no_safe_candidate": "freeze_identity_not_choose_unsafe_best",
            "FINAL_TEST": "34_inputs_unopened_until_all4_policies_frozen_and_transport_audited",
            "final_exploratory_signal": "family_macro_accuracy_gain>=0.05_no_correct_nontrap_harm",
            "final_random_controls": "5_seeds_own_BF16_norm_within2pct_or_unavailable",
            "multiple_comparisons": "development_search_only_one_frozen_policy_per_model",
            "JLens_scope": "2B27B_published_classic_nominalrevision_unverified_9B35B_unavailable",
            "generalization_claim": "2_new_families_exploratory_not_universal_feature_proof",
            "gradient_stage": "not_in_first_execution_cannot_claim_full_circuit",
        },
    }
    validate_plan(plan, ROOT)
    atomic_json(QUEUE, plan)
    atomic_json(OUTPUT / "protocol.json", plan)
    return {
        "status": "frozen_development_queue",
        "queue": str(QUEUE),
        "sessions": SESSIONS,
        "jobs": len(jobs),
        "deadline": plan["deadline"],
        "GPU_calls": 0,
        "FINAL_TEST_opened": False,
    }


class BoundedSupervisor(Supervisor):
    """Count TOTAL collection attempts and never kill live compute on stream loss."""

    def capture_partial(self, active):
        state = self.state["jobs"][active.job["id"]]
        directory = NATIVE / "checkpoints" / active.job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        collected = []
        for filename in ("progress.json", "development.json", "policy.json", "timings.json"):
            target = directory / filename
            pending = target.with_suffix(target.suffix + ".pending")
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
                    json.loads(pending.read_bytes())
                    pending.replace(target)
                    collected.append(filename)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)
        state["partial_dir"] = str(directory)
        self.event("safe_file_transfer_checkpoint", job=active.job["id"], files=collected)

    def failed(self, active, reason, *, timed_out=False):
        if active.phase != "launch" or timed_out:
            return super().failed(active, reason, timed_out=timed_out)
        self.capture_partial(active)
        state = self.state["jobs"][active.job["id"]]
        try:
            state["run_dir"] = str(self.locate_run(active))
            from experiments.runners.artifact_transport import probe_existing_kernel

            health = probe_existing_kernel(active.session, timeout=10)
            if health.get("execution_state") in ("busy", "starting", "idle"):
                active.handle.close()
                self.active.pop(active.session, None)
                state.update(
                    status="awaiting_remote_completion",
                    error=reason,
                    remote_wait_started_at=utc_now().isoformat(),
                    remote_poll_at=utc_now().isoformat(),
                )
                self.state["protected_sessions"][active.session] = active.job["id"]
                self.save()
                self.event(
                    "CLI_disconnect_compute_preserved",
                    job=active.job["id"],
                    kernel_state=health.get("execution_state"),
                )
                return
        except (OSError, ValueError, RuntimeError):
            pass
        return super().failed(active, reason, timed_out=False)

    def collection_failed(self, active, reason):
        state = self.state["jobs"][active.job["id"]]
        if int(state.get("collection_attempts", 0)) >= 3:
            active.handle.close()
            self.active.pop(active.session, None)
            state.update(status="failed", error="bounded_TOTAL_FULL_collection_limit:" + reason)
            self.state["protected_sessions"][active.session] = active.job["id"]
            self.save()
            self.event("TOTAL_collection_limit_no_compute_rerun", job=active.job["id"])
            return
        return super().collection_failed(active, reason)

    def retry_preserved_collections(self):
        for session, identifier in list(self.state["protected_sessions"].items()):
            state = self.state["jobs"][identifier]
            if state.get("status") != "awaiting_remote_completion" or session in self.active:
                continue
            if utc_now() < parse_deadline(state["remote_poll_at"]):
                continue
            job = next(j for j in self.plan["jobs"] if j["id"] == identifier)
            progress = NATIVE / "checkpoints" / identifier / "progress.json"
            progress.parent.mkdir(parents=True, exist_ok=True)
            pending = progress.with_suffix(".pending")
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
                    value = json.loads(pending.read_bytes())
                    pending.replace(progress)
                    if value.get("status") in ("completed_development_FINAL_TEST_sealed", "failed"):
                        state["status"] = "awaiting_collection"
                        self.collect(session, job)
                        continue
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                pending.unlink(missing_ok=True)
            state["remote_poll_at"] = (utc_now() + timedelta(seconds=30)).isoformat()
            if (utc_now() - parse_deadline(state["remote_wait_started_at"])).total_seconds() > 4800:
                state.update(status="failed", error="bounded_remote_wait_expired")
        super().retry_preserved_collections()

    def save(self):
        result = super().save()
        # Human-readable report is regenerated by the wrapper between phases/end.
        return result

    def ready_jobs(self):
        ready = super().ready_jobs()
        development_jobs = [
            j for j in self.plan["jobs"] if j.get("phase", "development") == "development"
        ]
        if (
            not self.state.get("final_extension_started")
            and len(development_jobs) == 4
            and all(self.state["jobs"][j["id"]]["status"] == "succeeded" for j in development_jobs)
        ):
            self.state["final_extension_started"] = True
            self.save()
            try:
                self.extend_final(development_jobs)
                ready = super().ready_jobs()
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                self.state["final_extension_error"] = type(exc).__name__ + ":" + str(exc)[:200]
                self.save()
                self.event(
                    "final_test_not_opened_extension_failed",
                    error=self.state["final_extension_error"],
                )
        return ready

    def extend_final(self, development_jobs):
        """Immutable global barrier before any model may inspect TEST outcomes."""
        if (self.stop_at - utc_now()).total_seconds() < 1200:
            raise ValueError("Insufficient_bounded_time_for_final_test_no_TEST_opened")
        from scripts.report_jlens_generalization_20261010 import audit_job

        freeze = {"passed": True, "frozen_at_utc": utc_now().isoformat(), "models": {}}
        sealed = ROOT / "experiments/assets/jlens_generalization_20261010_frozen"
        if sealed.exists():
            raise ValueError("Never_overwrite_existing_global_freeze_directory")
        sealed.mkdir()
        for job in development_jobs:
            state = self.state["jobs"][job["id"]]
            checked = audit_job(job["id"], state, self.state, root=ROOT)
            if not checked.get("FULL_verified") or not checked.get("native_proof_verified"):
                raise ValueError("All_four_development_policies_require_fresh_FULL_native_audit")
            model_id = checked["model_id"]
            artifact = Path(state["run_dir"]) / "artifacts"
            item = {}
            for label, filename in (
                ("policy", "policy.json"),
                ("candidate", "frozen_candidate.pt"),
            ):
                target = sealed / (job["id"] + "_" + filename)
                shutil.copyfile(artifact / filename, target)
                item[label + "_path"] = target.relative_to(ROOT).as_posix()
                item[label + "_sha256"] = sha(target)
            freeze["models"][model_id] = item
        if len(freeze["models"]) != 4:
            raise ValueError("Exactly_four_frozen_model_policies_required")
        freeze_path = sealed / "global_freeze.json"
        atomic_json(freeze_path, freeze)
        self.state["global_freeze_barrier"] = {
            "passed": True,
            "frozen_at_utc": freeze["frozen_at_utc"],
            "policies_sha256": {
                mid: item["policy_sha256"] for mid, item in freeze["models"].items()
            },
            "global_freeze_sha256": sha(freeze_path),
        }
        self.save()
        full = ROOT / "experiments/assets/jlens_generalization_20261010_v1.json"
        dataset = json.loads(full.read_bytes())
        cases = [c for c in dataset["cases"] if c["split"] == "FINAL_TEST"]
        if len(cases) != 34:
            raise ValueError("Exactly34_untouched_inputs_required")
        final_path = sealed / "final_test.json"
        atomic_json(
            final_path,
            {
                "cases": cases,
                "n_cases": 34,
                "full100_sha256": sha(full),
                "role": "FINAL_TEST_sealed_until_all_model_policies_fixed",
            },
        )
        jobs = []
        for previous in development_jobs:
            mid = previous["model_id"]
            size = mid.rsplit("/", 1)[-1].removeprefix("Qwen3.5-")
            name = "research_20261010_jgen_final_" + size.lower().replace("-", "")
            relative = f"experiments/configs/{name}.toml"
            import tomllib

            model = tomllib.loads((ROOT / previous["config"]).read_text())["model"]
            model_manifest_sha = sha(
                ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
            )
            config = f'''[run]
name = "{name}"
job = "jlens_generalization_final_20261010"
[model]
id = "{mid}"
revision = "{model["revision"]}"
dtype = "bfloat16"
device_map = "auto"
attn_implementation = "sdpa"
[probe]
phase = "FINAL_TEST"
global_freeze_path = "{freeze_path.relative_to(ROOT).as_posix()}"
global_freeze_sha256 = "{sha(freeze_path)}"
dataset_path = "{final_path.relative_to(ROOT).as_posix()}"
dataset_sha256 = "{sha(final_path)}"
model_manifest_path = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
model_manifest_sha256 = "{model_manifest_sha}"
[provenance]
cohort_path = "{final_path.relative_to(ROOT).as_posix()}"
cohort_sha256 = "{sha(final_path)}"
job_source_sha256 = "{sha(ROOT / "experiments/jobs/jlens_generalization_final_20261010.py")}"
development_job_source_sha256 = "{sha(ROOT / "experiments/jobs/jlens_generalization_20261010.py")}"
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
                    "depends_on": [j["id"] for j in development_jobs],
                    "timeout_seconds": 2400,
                    "max_attempts": 1,
                    "collection_timeout_seconds": 300,
                    "max_collection_attempts": 3,
                    "min_remaining_seconds": 900,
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
        plan = {
            **self.plan,
            "jobs": [*self.plan["jobs"], *jobs],
            "final_dataset_sha256": sha(final_path),
        }
        validate_plan(plan, ROOT)
        atomic_json(self.plan_path, plan)
        self.state["final_dataset_sha256"] = sha(final_path)
        self.merge_plan(plan)
        self.save()
        self.event(
            "all4_policies_globally_frozen_final_queue_enabled",
            jobs=4,
            FINAL_TEST_model_outputs_accessed=False,
        )


def launch():
    if not sys.platform.startswith("linux") or not CLI_PYTHON.exists():
        raise ValueError("Launch_only_on_owned_native_WSL_Colab_runtime")
    plan = validate_plan(json.loads(QUEUE.read_bytes()), ROOT)
    if plan["sessions"] != SESSIONS or plan.get("adopt_sessions") != []:
        raise ValueError("Exact_new_session_allowlist_required")
    deadline = parse_deadline(plan["deadline"])
    if deadline <= utc_now() or deadline > utc_now() + timedelta(hours=3):
        raise ValueError("Aware_finite_three_hour_deadline_required")
    NATIVE.mkdir(parents=True, exist_ok=True)
    credentials = None
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPYCACHEPREFIX=str(NATIVE / "pycache")
    )
    signal.signal(signal.SIGTERM, lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with StateLock(NATIVE / "wrapper.lock"):
        with (NATIVE / "credentials.log").open("a") as log:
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
                    BoundedSupervisor(
                        QUEUE, NATIVE / "state.json", root=ROOT, status_snapshot=SNAPSHOT
                    ).run()
            finally:
                credentials.terminate()
                try:
                    credentials.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    credentials.kill()
                    credentials.wait(timeout=10)
                report = importlib.import_module("scripts.report_jlens_generalization_20261010")
                subprocess.run(
                    [str(CLI_PYTHON), report.__file__, "--state", str(SNAPSHOT), "--save"],
                    cwd=ROOT,
                    timeout=300,
                    check=False,
                )
    return {"status": "bounded_queue_ended", "report": str(OUTPUT / "report.html")}


def main():
    global OUTPUT, QUEUE, NATIVE, SNAPSHOT, SESSIONS, JOB
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--start", action="store_true")
    parser.add_argument("--revision2", action="store_true")
    args = parser.parse_args()
    if args.revision2:
        OUTPUT = ROOT / "results/analysis/jlens_generalization_20261010_v2"
        QUEUE = ROOT / "experiments/queues/jlens_generalization_20261010_v2.json"
        NATIVE = Path("/home/jdj98/mindscopex_supervision/jlens_generalization_20261010_v2")
        SNAPSHOT = OUTPUT / "state.json"
        SESSIONS = ["jgen1010v2-a", "jgen1010v2-b", "jgen1010v2-c"]
        JOB = "jlens_generalization_v2_20261010"
    if args.start:
        if not sys.platform.startswith("linux"):
            raise ValueError("Detached_start_requires_native_WSL")
        NATIVE.mkdir(parents=True, exist_ok=True)
        if (NATIVE / "launch_pid.json").exists():
            raise ValueError("Existing_task_process_record_do_not_double_launch")
        env = {
            **os.environ,
            "PATH": "/home/jdj98/.local/bin:/usr/local/sbin:/usr/local/bin:"
            "/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONPYCACHEPREFIX": str(NATIVE / "pycache"),
        }
        with (NATIVE / "controller.log").open("a") as log:
            process = subprocess.Popen(
                [
                    str(CLI_PYTHON),
                    __file__,
                    "--launch",
                    *(["--revision2"] if args.revision2 else []),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        result = {
            "status": "bounded_pilot_process_started",
            "pid": process.pid,
            "sessions": SESSIONS,
            "state": str(SNAPSHOT),
            "deadline": json.loads(QUEUE.read_bytes())["deadline"],
        }
        atomic_json(NATIVE / "launch_pid.json", result)
    else:
        result = prepare() if args.prepare else launch()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
