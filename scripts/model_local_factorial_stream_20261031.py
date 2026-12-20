"""Model-local progress over a shared, finite factorial cohort catalogue.

No kernels are allocated here. A completed small-model job can extend the
catalogue while capacity-blocked models retain the identical cohort/configs for
later catch-up. Existing jobs, cohorts, lease and source pins are never rewritten.
The caller must select this producer *instead of* the global-cycle producer.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
from collections import defaultdict
from pathlib import Path

TRAINING_RULE = "inverse_relation_composition"
STATE_KEY = "model_local_stream"
JOURNAL_KEY = "pending_model_stream_transition"
TERMINAL = frozenset({
    "succeeded", "failed", "skipped_condition", "blocked_dependency", "skipped_deadline",
})
BUSY = frozenset({
    "running", "launching", "collecting", "analyzing", "awaiting_collection",
    "awaiting_remote_completion", "analysis_wait", "analysis_waiting",
})
PROJECTED_KEYS = (
    STATE_KEY, "policy_confirmation_successes", "policy_confirmation_hardware_counts",
    "retired_policies", "model_failure_streaks", "quarantined_models", "campaign_status",
)


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def plan_identity(plan):
    """Ignore only publication status, never scientific inputs or queue scope."""
    value = copy.deepcopy(plan)
    for cycle in value.get("cycles", []):
        cycle.pop("status", None)
        cycle.pop("decision", None)
    return fingerprint(value)


def _empty_ledger():
    return {"schema_version": 1, "training_rule": TRAINING_RULE, "reviews": {}}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _job_policy(plan, job):
    cycle = next(c for c in plan["cycles"] if c["index"] == job["cycle_index"])
    policies = [p for p in cycle.get("fixed_policies", []) if p["model_id"] == job["model_id"]]
    _require(len(policies) <= 1, "One_frozen_policy_per_model_per_shared_cohort")
    return policies[0] if policies else None


def _seeds(plan):
    # Only policies declared before any new observation are seeds. Subsequent
    # catalogue policies are consequences of receipts, not independent evidence.
    first = min(plan["cycles"], key=lambda c: c["index"])
    return {p["model_id"]: p for p in first.get("fixed_policies", [])}


def _hardware(entry, control, job):
    run = Path(entry["run_dir"])
    run = run if run.is_absolute() else Path(control.ROOT) / run
    path = run / "artifacts/native_proof.json"
    expected = entry.get("artifact_sha256", {}).get("native_proof.json")
    _require(expected and control.sha(path) == expected, "Audited_native_hardware_proof_required")
    proof = control.read(path)
    inventory = proof.get("gpu")
    _require(isinstance(inventory, list) and inventory,
             "Actual_gpu_inventory_list_required_for_replication_stratum")
    indices, names = set(), []
    for gpu in inventory:
        _require(isinstance(gpu, dict) and type(gpu.get("index")) is int
                 and gpu["index"] >= 0 and gpu["index"] not in indices
                 and isinstance(gpu.get("name"), str) and bool(gpu["name"].strip())
                 and type(gpu.get("total_memory_bytes")) is int
                 and gpu["total_memory_bytes"] > 0,
                 "Actual_typed_unique_gpu_inventory_required_for_replication_stratum")
        indices.add(gpu["index"])
        names.append(gpu["name"])
    dtype = proof.get("head_dtype")
    _require(dtype in {"torch.bfloat16", "bfloat16"}, "Actual_BF16_replication_stratum_required")
    return {
        "gpu_names": sorted(names),
        "dtype": "bfloat16",
        "numerical_mode": "T4_hardware_emulated_BF16"
        if all("T4" in name.upper() for name in names) else "observed_GPU_family_BF16",
        "declared_mode": job.get("hardware_stratum", "observed_GPU_family_not_pooled"),
    }


def _review(job, row, reporter, control, plan):
    receipt = {
        "job_id": job["id"], "model_id": job["model_id"],
        "cycle_index": job["cycle_index"], "phase": job["phase"],
        "dataset_sha256": job["dataset_sha256"], "scheduler_status": row["status"],
        "verified": False, "result_missing": True,
        "failure_kind": row.get("failure_kind"),
        "old_GPU_work_will_not_be_reexecuted": True,
    }
    if row["status"] != "succeeded":
        return receipt
    _require(bool(row.get("run_dir")), "Succeeded_stream_job_needs_collected_run")
    entry = reporter.audit_run(row["run_dir"])
    _require(all(entry.get(k) is True for k in
                 ("verified", "FULL_verified", "native_proof_verified")),
             "Every_stream_success_needs_fresh_FULL_native_audit")
    _require(entry.get("model_id") == job["model_id"]
             and entry.get("phase") == job["phase"]
             and entry.get("dataset_sha256") == job["dataset_sha256"]
             and entry.get("training_rule") == TRAINING_RULE,
             "Stream_audit_must_match_exact_job_model_dataset_phase_and_roles")
    gate = reporter.gate_policy(entry)
    entry["policy_gate"] = gate
    receipt.update(
        verified=True, result_missing=False, policy_gate=gate,
        archive_sha256=entry["archive_sha256"],
        hardware_stratum=_hardware(entry, control, job),
        source_run_dir=entry["run_dir"],
    )
    if job["phase"] == "mechanism_confirmation":
        fixed = _job_policy(plan, job)
        _require(fixed is not None and (entry.get("fixed_policy") or {}).get("policy_id")
                 == fixed["policy_id"], "Exact_frozen_confirmation_policy_required")
        receipt["fixed_policy"] = fixed
        receipt["weak_confirmation_passed"] = reporter.confirmation_gate(
            {"runs": [entry]}, fixed
        ) is True
    else:
        nominations = reporter.select_frozen_policy({"runs": [entry]})
        _require(len(nominations) <= 1, "At_most_one_new_policy_per_model_job")
        if nominations:
            chosen = nominations[0]
            _require(chosen.get("model_id") == job["model_id"]
                     and chosen.get("training_rule") == TRAINING_RULE,
                     "Nominated_policy_must_keep_model_and_training_roles")
            receipt["nominated_policy"] = chosen
    return receipt


def derive_registry(plan, ledger):
    """Recompute from receipts, so a recovered audit cannot double-increment."""
    _require(ledger.get("schema_version") == 1 and ledger.get("training_rule") == TRAINING_RULE,
             "Exact_stream_ledger_version_and_training_rule_required")
    active = dict(_seeds(plan))
    retired, observations, policies = {}, defaultdict(dict), {}
    failures, last_failed, nominations = {}, {}, defaultdict(list)
    for policy in active.values():
        policies[policy["policy_id"]] = policy
    reviews = sorted(ledger["reviews"].values(), key=lambda r: (r["cycle_index"], r["job_id"]))
    for receipt in reviews:
        mid = receipt["model_id"]
        if not receipt["verified"]:
            if receipt["scheduler_status"] == "failed":
                failures[mid] = failures.get(mid, 0) + 1
                last_failed[mid] = receipt["job_id"]
            continue
        failures[mid] = 0
        nominee = receipt.get("nominated_policy")
        if nominee:
            policies[nominee["policy_id"]] = nominee
            nominations[mid].append(nominee)
            if mid not in active and nominee["policy_id"] not in retired:
                active[mid] = nominee
        fixed = receipt.get("fixed_policy")
        if fixed:
            pid = fixed["policy_id"]
            policies[pid] = fixed
            if receipt.get("weak_confirmation_passed"):
                stratum = fingerprint(receipt["hardware_stratum"])
                # One dataset supplies at most one independent observation,
                # even if a queue bug produced two different job identifiers.
                key = mid + "::" + receipt["dataset_sha256"]
                observations[pid].setdefault(key, {
                    "job_id": receipt["job_id"], "dataset_sha256": receipt["dataset_sha256"],
                    "model_id": mid, "hardware_key": stratum,
                    "hardware_stratum": receipt["hardware_stratum"],
                })
            else:
                retired[pid] = {
                    "policy_id": pid, "failed_job_id": receipt["job_id"],
                    "failed_cycle": receipt["cycle_index"],
                    "reason": "fresh_FULL_verified_weak_gate_not_met_not_replayed",
                }
                if active.get(mid, {}).get("policy_id") == pid:
                    active.pop(mid)
                    replacement = next((p for p in nominations[mid]
                                        if p["policy_id"] not in retired), None)
                    if replacement is not None:
                        active[mid] = replacement
    quarantine = {
        mid: {"last_failed_job_id": last_failed[mid], "failure_streak": count,
              "action": "healthy_models_continue_failure_is_missing_not_zero"}
        for mid, count in failures.items() if count >= 2
    }
    active = {mid: p for mid, p in active.items()
              if mid not in quarantine and p["policy_id"] not in retired}
    counts, hardware_counts = {}, {}
    for pid, values in observations.items():
        by_hardware = defaultdict(int)
        for observation in values.values():
            by_hardware[observation["hardware_key"]] += 1
        hardware_counts[pid] = dict(by_hardware)
        # Never pool a T4 BF16-emulation observation with a different GPU family.
        counts[pid] = max(by_hardware.values(), default=0)
    return {
        "active_policies": active, "retired_policies": retired,
        "policy_observations": dict(observations), "policies": policies,
        "confirmation_counts": counts, "hardware_counts": hardware_counts,
        "model_failure_streaks": failures, "quarantined_models": quarantine,
    }


def make_cycle(plan, index, policies, *, control):
    """Append one shared cohort; future roles stay fixed even without a policy."""
    from scripts.prepare_factorial_mechanism_dataset_20261031 import build_cycle, validate_cycle

    _require(all(p.get("training_rule") == TRAINING_RULE for p in policies),
             "One_fixed_training_rule_across_async_model_streams")
    identity = "+".join(sorted(p["policy_id"] for p in policies)) if policies else None
    kind = "confirmation" if policies else "discovery"
    value = build_cycle(index, kind, identity, target_rule=TRAINING_RULE)
    validate_cycle(value)
    path = control.immutable_json(control.ASSETS / f"c{index:02d}/cohort.json", value)
    digest = control.sha(path)
    _require(digest not in {c["dataset_sha256"] for c in plan["cycles"]},
             "No_identical_cohort_reexecution")
    cycle = {
        "index": index, "kind": kind, "policy_id": identity,
        "dataset_path": control.relative(path), "dataset_sha256": digest,
        "state_path": control.relative(control.OUTPUT / f"cycles/c{index:02d}/state.json"),
        "report_path": control.relative(control.OUTPUT / f"cycles/c{index:02d}/cycle_report.json"),
        "status": "pending", "decision": "PENDING", "n_cases": len(value["cases"]),
        "training_rule": TRAINING_RULE, "fixed_policies": copy.deepcopy(policies),
        "method_variant": "model_local_stream_same_cohort_all_models_fixed_role_catalogue",
        "rules_are_new_only_on_first_use": False,
        "scientific_scope": "known_controlled_cue_tasks_not_external_CRT_or_universal_proof",
        "stream_note": "late_model_policies_apply_only_to_future_unprepared_shared_cohorts",
    }
    by_model = {p["model_id"]: p for p in policies}
    jobs = [control.make_job(plan, size, cycle, by_model.get("Qwen/Qwen3.5-" + size))
            for size in control.MODELS]
    for job in jobs:
        prior = [j for j in plan["jobs"] if j["model_id"] == job["model_id"]]
        previous = max(prior, key=lambda j: j["cycle_index"])
        job.update(depends_on=[], stream_predecessor_id=previous["id"],
                   stream_policy_id=by_model.get(job["model_id"], {}).get("policy_id"),
                   min_remaining_seconds=1800)
    _require(len(jobs) == 4 and len({j["dataset_sha256"] for j in jobs}) == 1,
             "All_four_models_must_reserve_the_same_new_cohort")
    return cycle, jobs


def _project(registry, ledger, status):
    return {
        STATE_KEY: ledger,
        "policy_confirmation_successes": registry["confirmation_counts"],
        "policy_confirmation_hardware_counts": registry["hardware_counts"],
        "retired_policies": list(registry["retired_policies"].values()),
        "model_failure_streaks": registry["model_failure_streaks"],
        "quarantined_models": registry["quarantined_models"],
        "campaign_status": status,
    }


def _materialize(pending, control, new_cycle):
    """A durable intent freezes policy selection before any asset is written."""
    target = copy.deepcopy(pending["plan"])
    before = plan_identity(target)
    request = pending["build_request"]
    if new_cycle is None:
        cycle, additions = make_cycle(
            target, request["index"], request["policies"], control=control
        )
    else:
        cycle, additions = new_cycle(target, request["index"], request["policies"])
    _require(plan_identity(target) == before, "Cycle_builder_must_not_mutate_existing_plan")
    _require(cycle.get("index") == request["index"]
             and cycle.get("training_rule") == TRAINING_RULE and len(additions) == 4
             and {j["model_id"] for j in additions} == set(request["tails"])
             and len({j["dataset_sha256"] for j in additions}) == 1
             and {j["dataset_sha256"] for j in additions} == {cycle.get("dataset_sha256")}
             and all(j["cycle_index"] == request["index"] for j in additions)
             and len({j["id"] for j in additions}) == 4
             and not {j["id"] for j in additions} & {j["id"] for j in target["jobs"]},
             "New_stream_cohort_must_keep_roles_and_all_four_models")
    for job in additions:
        job.update(depends_on=[], stream_predecessor_id=request["tails"][job["model_id"]],
                   min_remaining_seconds=1800)
        fixed = next((p for p in request["policies"] if p["model_id"] == job["model_id"]), None)
        job["stream_policy_id"] = fixed["policy_id"] if fixed else None
    target["cycles"].append(cycle)
    target["jobs"].extend(additions)
    control.validate_plan(target, control.ROOT)
    pending.update(plan=target, materialized=True)


def _commit(supervisor, control, new_cycle=None):
    pending = supervisor.state[JOURNAL_KEY]
    target = pending["plan"]
    _require(plan_identity(supervisor.plan) in {pending["base_plan_sha256"], plan_identity(target)},
             "Only_the_exact_journalled_queue_transition_can_resume")
    control.worker_guard(target)
    control.validate_plan(target, control.ROOT)
    if supervisor.save() is False:
        raise OSError("Model_stream_journal_save_deferred")
    if pending["append"] and not pending["materialized"]:
        _materialize(pending, control, new_cycle)
        target = pending["plan"]
        if supervisor.save() is False:
            raise OSError("Model_stream_materialized_journal_save_deferred")
    if pending["append"]:
        control.atomic_json(control.QUEUE, target)
        supervisor.merge_plan(target)
        if getattr(supervisor, "persistence_ok", True) is False:
            raise OSError("Model_stream_merge_save_deferred")
    prior = {k: copy.deepcopy(supervisor.state[k]) for k in PROJECTED_KEYS if k in supervisor.state}
    supervisor.state.update(copy.deepcopy(pending["projection"]))
    supervisor.state.pop(JOURNAL_KEY)
    try:
        if supervisor.save() is False:
            raise OSError("Model_stream_final_save_deferred")
    except (OSError, RuntimeError):
        for key in PROJECTED_KEYS:
            if key in prior:
                supervisor.state[key] = prior[key]
            else:
                supervisor.state.pop(key, None)
        supervisor.state[JOURNAL_KEY] = pending
        raise
    # This is a report about durable, already verified observations, not a new
    # state transition. A report error must not recount or execute old work.
    try:
        registry = derive_registry(target, supervisor.state[STATE_KEY])
        evidence = []
        for pid, count in registry["confirmation_counts"].items():
            if count >= 2:
                evidence.append({
                    "policy": registry["policies"][pid],
                    "independent_confirmation_batches_same_hardware": count,
                    "observations": list(registry["policy_observations"][pid].values()),
                    "hardware_counts": registry["hardware_counts"][pid],
                    "evidence_level": "replicated_local_weak_signal_not_universal_feature",
                    "not_universal_feature_proof": True,
                })
        control.atomic_json(control.OUTPUT / "stream_candidate_evidence.json", {
            "candidates": evidence, "updated_at_utc": control.utc_now().isoformat(),
            "no_pooled_hardware_confirmation_count": True,
        })
    except (OSError, RuntimeError) as exc:
        supervisor.event("model_stream_evidence_report_deferred", error=type(exc).__name__)
    supervisor.event("model_stream_transition_committed", appended=pending["append"],
                     new_cycle_index=pending.get("new_cycle_index"))


def extend_curriculum(supervisor, control, new_cycle=None):
    """Review each terminal model independently, append on a fast-model frontier."""
    _require(supervisor.state.get("pending_cycle_transition") is None,
             "Cannot_mix_global_and_model_local_transition_journals")
    if JOURNAL_KEY in supervisor.state:
        return _commit(supervisor, control, new_cycle)
    control.worker_guard(supervisor.plan)
    if callable(getattr(supervisor, "retry_cpu_audits", None)):
        supervisor.retry_cpu_audits()
    reporter = importlib.import_module(control.REPORTER)
    ledger = copy.deepcopy(supervisor.state.get(STATE_KEY, _empty_ledger()))
    for job in supervisor.plan["jobs"]:
        row = supervisor.state["jobs"][job["id"]]
        previous = ledger["reviews"].get(job["id"])
        if row["status"] not in TERMINAL or (
            previous and previous["scheduler_status"] == row["status"]
        ):
            continue
        ledger["reviews"][job["id"]] = _review(job, row, reporter, control, supervisor.plan)
    registry = derive_registry(supervisor.plan, ledger)
    ledger["registry"] = registry
    tails = {}
    for job in supervisor.plan["jobs"]:
        prior = tails.get(job["model_id"])
        if prior is None or job["cycle_index"] > prior["cycle_index"]:
            tails[job["model_id"]] = job
    trigger = [job for mid, job in tails.items()
               if mid not in registry["quarantined_models"]
               and supervisor.state["jobs"][job["id"]]["status"] in TERMINAL
               and job["id"] in ledger["reviews"]]
    target = copy.deepcopy(supervisor.plan)
    next_index = max(c["index"] for c in target["cycles"]) + 1
    remaining = (supervisor.stop_at - control.utc_now()).total_seconds()
    status = "model_local_stream_running"
    append = bool(trigger)
    if len(registry["quarantined_models"]) >= len(tails):
        status, append = "all_models_quarantined_requires_review", False
    elif next_index >= min(int(target["max_cycles"]), 256):
        status, append = "curriculum_exhausted_no_discovery_claim", False
    elif remaining < 1800:
        status, append = "lease_ending_results_saved", False
    request = None
    if append:
        request = {
            "index": next_index,
            "policies": sorted(registry["active_policies"].values(), key=lambda p: p["model_id"]),
            "tails": {mid: job["id"] for mid, job in tails.items()},
        }
    projection = _project(registry, ledger, status)
    if not append and all(supervisor.state.get(k) == v for k, v in projection.items()):
        return
    _require(target["deadline"] == supervisor.plan["deadline"]
             and target["sessions"] == supervisor.plan["sessions"]
             and target.get("adopt_sessions", []) == supervisor.plan.get("adopt_sessions", []),
             "A_stream_transition_cannot_change_lease_or_session_scope")
    control.validate_plan(target, control.ROOT)
    supervisor.state[JOURNAL_KEY] = {
        "schema_version": 1, "base_plan_sha256": plan_identity(supervisor.plan),
        "plan": target, "projection": projection, "append": append,
        "build_request": request, "materialized": not append,
        "new_cycle_index": next_index if append else None,
    }
    return _commit(supervisor, control, new_cycle)


def filter_ready_jobs(supervisor, ready):
    """Order per model after terminal receipts, not success-only dependencies."""
    if supervisor.state.get(JOURNAL_KEY) is not None:
        return []
    ledger = supervisor.state.get(STATE_KEY, _empty_ledger())
    registry = ledger.get("registry") or derive_registry(supervisor.plan, ledger)
    jobs = {j["id"]: j for j in supervisor.plan["jobs"]}
    active_models = {
        jobs[job_id]["model_id"]
        for job_id, row in supervisor.state["jobs"].items()
        if job_id in jobs and row["status"] in BUSY
    }
    accepted, changed = [], False
    for job in ready:
        mid = job["model_id"]
        fixed = _job_policy(supervisor.plan, job)
        retired = fixed is not None and fixed["policy_id"] in registry["retired_policies"]
        if mid in registry["quarantined_models"] or retired:
            supervisor.state["jobs"][job["id"]].update(
                status="skipped_condition", scientific_result_missing=True,
                failure_kind="stream_policy_retired" if retired else "model_stream_quarantined",
                error="Not executed; missing, not zero performance or a scientific failure",
            )
            changed = True
            continue
        previous_id = job.get("stream_predecessor_id")
        if previous_id:
            previous = jobs.get(previous_id)
            _require(previous and previous["model_id"] == mid and previous_id != job["id"],
                     "Exact_same_model_stream_predecessor_required")
            row = supervisor.state["jobs"].get(previous_id, {})
            if row.get("status") not in TERMINAL or previous_id not in ledger["reviews"]:
                continue
        if mid in active_models:
            continue
        accepted.append(job)
        active_models.add(mid)
    if changed and supervisor.save() is False:
        return []
    return accepted
