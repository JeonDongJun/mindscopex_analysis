"""Finite, four-slot factorial research through 2026-11-01 17:00 Asia/Seoul.

The frozen October 24 scheduler supplies journalled transitions and transport
recovery, not its scientific data or selection criteria. All new observations
use the new worker, independently pinned sources and a new non-renewing lease.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import signal
import subprocess
import sys
import time
import types
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners import overnight_research as queue_runtime  # noqa: E402
from scripts.runtime_factorial_recovery_20261031 import IdleRuntimeRecoveryMixin  # noqa: E402
from scripts.runtime_factorial_slots_20261031 import FactorialModelSlotMixin  # noqa: E402

TEMPLATE_PATH = ROOT / "scripts/run_weekend_mechanism_20261024.py"
TEMPLATE_SHA = "add6f51f212c7ab4249fe19c3a0ea8edd18b67004263bd305f43b88cb079928a"
ORIGINAL_VALIDATE = queue_runtime.validate_plan
SESSIONS = [f"jfactor1031-{suffix}" for suffix in "abcd"]
SOURCE_RUN = "results/runs/20261024-164210_research_20261024_weekend_c12_mechanism_discovery_35ba3b"


def load_controller():
    raw = TEMPLATE_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Frozen_scheduler_template_changed")
    source = raw.decode("utf-8")
    replacements = {
        "prepare_weekend_mechanism_dataset_20261024": (
            "prepare_factorial_mechanism_dataset_20261031"
        ),
        "report_weekend_mechanism_20261024": "report_factorial_mechanism_20261031",
        "weekend_mechanism_20261024": "factorial_mechanism_20261031",
        "lure_mechanism_search_v2_20261024": "lure_mechanism_factorial_v3_20261031",
        "research_20261024_weekend": "research_20261031_factorial",
        "jweek1024": "jfactor1031",
        "datetime(2026, 10, 25, 23, 59, tzinfo=KST)": "datetime(2026, 11, 1, 17, 0, tzinfo=KST)",
        "user_20261024_continue_until_this_weekend_end_Asia_Seoul": (
            "user_20261031_continue_until_Nov01_1700_Asia_Seoul"
        ),
        "Sunday2359KST_max256cycles_no_paid_model_API_max3_owned_sessions": (
            "Nov01_1700KST_max256cycles_no_paid_model_API_max4_owned_sessions"
        ),
        '"max_diagnostic_pairs": 6,': '"max_diagnostic_pairs": 6,\n        "max_fit_pairs": 81,',
        '"min_remaining_seconds": 5400,': '"min_remaining_seconds": 1800,',
        'total_seconds() < 5400:': 'total_seconds() < 1800:',
    }
    for old, new in replacements.items():
        if old not in source:
            raise ValueError("Pinned_scheduler_adaptation_anchor_missing")
        source = source.replace(old, new)
    module = types.ModuleType("factorial_1031_private_scheduler")
    module.__file__ = __file__
    module.__package__ = "scripts"
    sys.modules[module.__name__] = module
    exec(compile(source, __file__, "exec"), module.__dict__)
    module.SESSIONS = list(SESSIONS)
    module.EXTRA_FROZEN_SOURCES.update({
        "experiments/jobs/lure_mechanism_search_v2_20261024.py":
            "da21199605d8857d7a2e6a4c3a19ecc6e1a7b72b33ec7d4c4071eaff5fd2d70c",
        "scripts/prepare_weekend_mechanism_dataset_20261024.py":
            "fe12a3c9abf324ae7c2b34372d8271c480ccf7824a7c4dfc77640dd92f9d48c3",
    })
    return module


control = load_controller()
_template_new_cycle = control.new_cycle
_template_prepare = control.prepare
_template_configure = control.configure


def validate_plan(plan, root=ROOT):
    """Four slots only for this exact scope; retain legacy limits everywhere else."""
    if plan.get("session_prefix") == "jfactor1031" and plan.get("sessions") == SESSIONS:
        if plan.get("adopt_sessions", []) != []:
            raise ValueError("Foreign_runtime_adoption_not_authorized")
        ORIGINAL_VALIDATE({**plan, "sessions": SESSIONS[:3]}, root)
        return plan
    return ORIGINAL_VALIDATE(plan, root)


def original_policy():
    reporter = importlib.import_module("scripts.report_weekend_mechanism_20261024")
    audited = reporter.audit_run(ROOT / SOURCE_RUN)
    if not all(audited.get(key) is True for key in
               ("verified", "FULL_verified", "native_proof_verified")):
        raise ValueError("Historical_c12_must_be_fresh_FULL_verified")
    candidates = audited["selected_policy"]["candidates"]
    if len(candidates) != 1 or any(candidates[0].get(key) != expected for key, expected in {
        "kind": "dense_direction", "layer": 34, "region": "last_prefill", "alpha": 0.5,
    }.items()):
        raise ValueError("Prespecified_c12_policy_not_found")
    policy = {
        "model_id": audited["model_id"],
        "model_revision": audited["model_revision"],
        "training_rule": audited["training_rule"],
        "candidates": candidates,
        "source_provenance": {
            "source_run_dir": audited["run_dir"],
            "source_archive_sha256": audited["archive_sha256"],
            "results_sha256": audited["artifact_sha256"]["results.json"],
            "job_source_sha256": audited["source_job_sha256"],
        },
    }
    policy["policy_id"] = hashlib.sha256(json.dumps(
        policy, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()[:20]
    return policy


def new_cycle(plan, index, policies):
    # c00/c01 are two prospective, unchanged-policy replications, not rediscovery.
    if index == 0 and not policies:
        policies = [original_policy()]
    cycle, jobs = _template_new_cycle(plan, index, policies)
    cycle["method_variant"] = "factorial_cue_controlled_neutral_clean_and_fixed_policy"
    cycle["scientific_scope"] = "known_relation_rules_not_natural_CRT_or_universal_feature_proof"
    jobs.sort(key=lambda job: (
        job["phase"] != "mechanism_confirmation",
        ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-2B",
         "Qwen/Qwen3.5-35B-A3B"].index(job["model_id"]),
    ))
    return cycle, jobs


def prepare(deadline=control.DEFAULT_DEADLINE):
    result = _template_prepare(deadline)
    plan = control.read(control.QUEUE)
    first = plan["cycles"][0]
    second, additions = new_cycle(plan, 1, first["fixed_policies"])
    predecessors = {j["model_id"]: j["id"] for j in plan["jobs"]}
    for job in additions:
        job["depends_on"] = [predecessors[job["model_id"]]]
    plan.update(cycles=[first, second], jobs=[*plan["jobs"], *additions])
    plan["protocol"].update({
        "initial_pipeline": "two_fresh_batches_same_c12_policy_own_model_dependencies",
        "feature_fit": "up_to81_pairs_multiworld_support_diagnostics6",
        "candidate_promotion": "trap_specific_weak_replication_signal_separate_from_final_gate",
        "primary_metric": "actual_trap_lure_repairs_and_trap_harms_CF_and_ordinary_separate",
        "candidate_evidence_meaning": "replicated_local_signal_NOT_universal_feature",
        "slot_policy": "try_four_exact_owned_slots_allocator_denial_backoff_healthy_continue",
        "recovery": "verified_missing_owned_runtime_retire_local_registration_never_rerun_old_GPU",
        "model_local_streaming": True,
        "stream_training_rule": "inverse_relation_composition",
        "model_slot_hardware": "2B_T4_BF16_dtype_emulated_others_G4_separate_strata",
    })
    # Old Notion page is a historical snapshot, not an automatic write target.
    plan["protocol"].pop("Notion_snapshot_page_id", None)
    validate_plan(plan, ROOT)
    control.atomic_json(control.QUEUE, plan)
    control.atomic_json(control.OUTPUT / "protocol.json", plan)
    result.update(jobs=len(plan["jobs"]), initial_batches=2)
    return result


class CampaignSupervisor(
    FactorialModelSlotMixin, IdleRuntimeRecoveryMixin, control.CampaignSupervisor
):
    def ready_jobs(self):
        ready = super().ready_jobs()
        if self.plan.get("protocol", {}).get("model_local_streaming") is True:
            from scripts.model_local_factorial_stream_20261031 import filter_ready_jobs

            # The slot mixin and dispatcher share this mutable list.
            ready[:] = filter_ready_jobs(self, ready)
        return ready

    def extend_curriculum(self):
        if self.plan.get("protocol", {}).get("model_local_streaming") is True:
            from scripts.model_local_factorial_stream_20261031 import extend_curriculum

            return extend_curriculum(self, control)
        # The prefetched c00 is audited before c01, without blocking free GPU
        # slots on the same model's already-prepared second batch.
        reporter = importlib.import_module(control.REPORTER)
        for cycle in self.plan["cycles"][:-1]:
            marker = "prefetched_cycle_reviewed_" + str(cycle["index"])
            normal_review = "cycle_decision_" + str(cycle["index"])
            rows = [self.state["jobs"][j["id"]] for j in self.plan["jobs"]
                    if j["cycle_index"] == cycle["index"]]
            # A normal review appends the next cycle and moves its predecessor
            # into this prefix. That batch has already contributed its gate
            # exactly once; prefix status alone must never count it again.
            if self.state.get(marker) or normal_review in self.state or not rows or not all(
                row["status"] in queue_runtime.TERMINAL for row in rows
            ):
                continue
            summary = reporter.summarize_cycle(ROOT / cycle["state_path"])
            control.atomic_json(ROOT / cycle["report_path"], summary)
            prior = copy.deepcopy(self.state.get("policy_confirmation_successes", {}))
            successes = dict(prior)
            for policy in cycle.get("fixed_policies", []):
                if reporter.confirmation_gate(summary, policy):
                    successes[policy["policy_id"]] = successes.get(policy["policy_id"], 0) + 1
            self.state["policy_confirmation_successes"] = successes
            self.state[marker] = {
                "decision": summary.get("decision"),
                "three_lines": summary.get("three_lines"),
                "fresh_batch_counted_once": True,
            }
            try:
                if self.save() is False:
                    raise OSError("Prefetched_cycle_review_save_deferred")
            except (OSError, RuntimeError):
                self.state["policy_confirmation_successes"] = prior
                self.state.pop(marker, None)
                raise
        return super().extend_curriculum()


def configure():
    queue_runtime.validate_plan = validate_plan
    control.validate_plan = validate_plan
    control.CampaignSupervisor = CampaignSupervisor
    for module in (control.base, control.base.previous, control.base.transport):
        if hasattr(module, "validate_plan"):
            module.validate_plan = validate_plan
    _template_configure()
    control.base.previous.launch = launch


def credential_watch():
    """The old refresher deliberately allows at most three names per call."""
    from scripts.refresh_colab_proxy_tokens import refresh_once

    until = control.lease_deadline() + timedelta(minutes=5)
    while queue_runtime.utc_now() < until:
        if (control.NATIVE / "stop_requested.json").exists():
            return {"status": "stopped"}
        for start in range(0, len(SESSIONS), 2):
            try:
                refresh_once(SESSIONS[start:start + 2], apply=True)
            except (OSError, ValueError, RuntimeError) as exc:
                print(json.dumps({"status": "token_refresh_deferred",
                                  "error_class": type(exc).__name__}), flush=True)
        time.sleep(min(120, max(0, (until - queue_runtime.utc_now()).total_seconds())))
    return {"status": "deadline"}


def launch():
    plan = validate_plan(control.read(control.QUEUE), ROOT)
    control.worker_guard(plan)
    if (plan["sessions"] != SESSIONS
            or queue_runtime.parse_deadline(plan["deadline"]) != control.lease_deadline()):
        raise ValueError("Exact_new_lease_and_owned_slots_required")
    control.NATIVE.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PYTHONPYCACHEPREFIX=str(control.NATIVE / "pycache"))
    signal.signal(signal.SIGTERM, lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with queue_runtime.StateLock(control.NATIVE / "wrapper.lock"), (
        control.NATIVE / "credentials.log"
    ).open("a") as log:
        proc = subprocess.Popen([str(control.CLI_PYTHON), __file__, "--credential-watch"],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            with queue_runtime.StateLock(control.NATIVE / "state.lock"):
                CampaignSupervisor(control.QUEUE, control.NATIVE / "state.json", root=ROOT,
                                   status_snapshot=control.SNAPSHOT).run()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            control.refresh_report()
    return {"status": "controller_ended"}


def owned_recovery_is_idle():
    from experiments.runners.artifact_transport import probe_existing_kernel

    state = control.read(control.SNAPSHOT) if control.SNAPSHOT.exists() else {}
    owned = state.get("owned_sessions", [])
    if not set(owned).issubset(SESSIONS):
        return False, {"scope": "foreign_owned_name_refused"}
    health = {}
    for name in owned:
        try:
            code = probe_existing_kernel(name, timeout=10).get("health_code")
            health[name] = code if code in {
                "remote_idle", "remote_busy", "local_session_missing", "remote_kernel_missing"
            } else "unverified"
        except (OSError, ValueError, RuntimeError):
            health[name] = "unverified"
    # Restarting the local collector is safe for a missing kernel. The scoped
    # recovery mixin still requires independent proof before retiring a cache.
    return all(code in {"remote_idle", "local_session_missing", "remote_kernel_missing"}
               for code in health.values()), health


def resume_stopped_campaign():
    """Archive stopped-process receipts; never renew the finite lease or touch GPUs."""
    if not sys.platform.startswith("linux"):
        raise ValueError("Detached_resume_requires_native_WSL")
    configure()
    plan = validate_plan(control.read(control.QUEUE), ROOT)
    control.worker_guard(plan)
    if queue_runtime.utc_now() >= control.lease_deadline():
        raise ValueError("Expired_lease_cannot_resume")
    record_path = control.NATIVE / "launch_pid.json"
    stop_path = control.NATIVE / "stop_requested.json"
    if not record_path.is_file() or not stop_path.is_file():
        raise ValueError("Explicit_scoped_stop_and_process_record_required")
    state = control.read(control.SNAPSHOT)
    if state.get("active_sessions") or state.get("cpu_analysis_active_job_ids"):
        raise ValueError("Active_local_work_must_not_be_restarted")
    record = control.read(record_path)
    for pid in record.get("pids", {}).values():
        if type(pid) is not int or pid <= 0:
            raise ValueError("Invalid_recorded_process_identity")
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if any(Path(item.decode(errors="replace")).name == Path(__file__).name
               for item in cmdline if item):
            raise ValueError("Recorded_campaign_process_still_running")
    safe, _health = owned_recovery_is_idle()
    if not safe:
        raise ValueError("Owned_runtime_busy_or_unverified_preserve_remote_work")
    stamp = queue_runtime.utc_now().strftime("%Y%m%dT%H%M%S%fZ")
    with ExitStack() as locks:
        for name in ("watchdog.lock", "wrapper.lock", "state.lock", "deadline_report.lock"):
            locks.enter_context(queue_runtime.StateLock(control.NATIVE / name))
        record_path.rename(record_path.with_name(f"launch_pid.before_resume_{stamp}.json"))
        stop_path.rename(stop_path.with_name(f"stop_requested.before_resume_{stamp}.json"))
    result = control.base.previous.start()
    with (control.NATIVE / "report_watch.log").open("a") as stream:
        proc = subprocess.Popen(
            [str(control.CLI_PYTHON), __file__, "--report-watch"], cwd=ROOT,
            stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    new_record = control.read(record_path)
    new_record["pids"]["cycle_report_watch"] = proc.pid
    new_record["resumed_without_lease_extension"] = True
    control.atomic_json(record_path, new_record)
    result.update(report_watch_pid=proc.pid, lease_renewed=False)
    return result


def enable_model_stream():
    """Append scheduling metadata, preserving every prepared scientific input."""
    configure()
    plan = validate_plan(control.read(control.QUEUE), ROOT)
    control.worker_guard(plan)
    if queue_runtime.utc_now() >= control.lease_deadline():
        raise ValueError("Expired_lease_cannot_enable_new_work")
    if control.read(control.SNAPSHOT).get("pending_cycle_transition") is not None:
        raise ValueError("Existing_global_transition_must_finish_first")
    plan["protocol"].update(
        model_local_streaming=True,
        stream_training_rule="inverse_relation_composition",
        stream_progress="model_local_FULL_review_same_shared_cohorts_all_four_models",
        stream_late_policy="future_unprepared_cohorts_only_existing_configs_immutable",
        model_slot_hardware="2B_T4_BF16_dtype_emulated_others_G4_separate_strata",
    )
    validate_plan(plan, ROOT)
    control.atomic_json(control.QUEUE, plan)
    control.atomic_json(control.OUTPUT / "protocol.json", plan)
    return {"status": "stream_metadata_enabled_controller_rollout_required",
            "lease_renewed": False, "prepared_jobs_rewritten": False,
            "deadline": plan["deadline"]}


control.new_cycle = new_cycle
control.prepare = prepare
control.configure = configure
control.owned_recovery_is_idle = owned_recovery_is_idle


def main():
    if "--enable-model-stream" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--enable-model-stream", action="store_true", required=True)
        parser.parse_args()
        print(json.dumps(enable_model_stream()), flush=True)
    elif "--resume" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--resume", action="store_true", required=True)
        parser.parse_args()
        print(json.dumps(resume_stopped_campaign()), flush=True)
    elif "--credential-watch" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--credential-watch", action="store_true", required=True)
        parser.parse_args()
        print(json.dumps(credential_watch()), flush=True)
    else:
        control.main()


if __name__ == "__main__":
    main()
