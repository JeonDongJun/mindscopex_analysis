"""Prospective weekend causal diagnostics, signed SAE groups, and fixed transfer.

The user-authorized deadline is Sunday 2026-10-25 23:59 Asia/Seoul. At most
three exactly owned Colab sessions are used, without paid model-generation APIs.
Frozen-policy confirmations retain their original training/held-out rule roles.
Known collection failures retry transport, never repeat an old GPU observation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    TERMINAL,
    StateLock,
    atomic_json,
    parse_deadline,
    utc_now,
    validate_plan,
)
from scripts import run_lure_features_20261018 as base  # noqa: E402

OUTPUT = ROOT / "results/analysis/weekend_mechanism_20261024"
QUEUE = ROOT / "experiments/queues/weekend_mechanism_20261024.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/weekend_mechanism_20261024")
SNAPSHOT = OUTPUT / "state.json"
CAMPAIGN = OUTPUT / "campaign_state.json"
ASSETS = ROOT / "experiments/assets/jlens_followup_20261010/weekend_mechanism_20261024"
SESSIONS = ["jweek1024-a", "jweek1024-b", "jweek1024-c"]
JOB = "lure_mechanism_search_v2_20261024"
JOB_PATH = ROOT / f"experiments/jobs/{JOB}.py"
REPORTER = "scripts.report_weekend_mechanism_20261024"
CLI_PYTHON = base.CLI_PYTHON
MODELS = base.MODELS
LEASE_FILE = OUTPUT / "lease.json"
MAX_CYCLES = 256
KST = timezone(timedelta(hours=9), "Asia/Seoul")
DEFAULT_DEADLINE = datetime(2026, 10, 25, 23, 59, tzinfo=KST)
HARD_RULES = {
    "inverse_relation_composition",
    "alias_identity_resolution",
    "role_resource_authorization",
}
V1_SOURCE_SHA = "1ca6d08aed9b36edcf85b46cfdddda470f928d3345c9198ec62b64a37910e1da"
CONSTRUCTOR_SHA = "fa8eea89f452fad85f45beaf05f629ac8831df1c1f4528c5faea1c2c430330da"
EXTRA_FROZEN_SOURCES = {
    "experiments/jobs/lure_feature_iteration_v1.py": V1_SOURCE_SHA,
    "scripts/prepare_feature_iteration_dataset.py": CONSTRUCTOR_SHA,
}
PUBLIC_SAE_LAYERS = {
    "2B": [17, 20, 23],
    "9B": [23, 27, 31],
    "27B": [47, 55, 63],
    "35B-A3B": [29, 34, 39],
}


read, sha, immutable_json = base.read, base.sha, base.immutable_json


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lease_deadline():
    """Persisted lease, never utc_now()+24h during restart or recovery."""
    return parse_deadline(read(LEASE_FILE)["deadline"])


def configure():
    for module in (base, base.previous, base.transport):
        for key in (
            "OUTPUT",
            "QUEUE",
            "NATIVE",
            "SNAPSHOT",
            "SESSIONS",
            "ASSETS",
            "REPORTER",
            "JOB",
            "JOB_PATH",
        ):
            setattr(module, key, globals()[key])
    base.previous.DEADLINE = base.DEADLINE = lease_deadline()
    base.previous.__file__ = __file__
    base.previous.FollowupSupervisor = CampaignSupervisor
    base.previous.refresh_report = refresh_report


def worker_guard(plan):
    if sha(JOB_PATH) != plan["frozen_worker_sha256"]:
        raise ValueError("Frozen_worker_changed_stop_new_dispatch")
    if (
        sha(ROOT / "scripts/prepare_weekend_mechanism_dataset_20261024.py")
        != plan["frozen_builder_sha256"]
    ):
        raise ValueError("Frozen_curriculum_builder_changed")
    for path, expected in EXTRA_FROZEN_SOURCES.items():
        if sha(ROOT / path) != expected:
            raise ValueError("Frozen_indirect_worker_or_world_constructor_changed")


def sae_sites(size, cycle_index):
    return list(PUBLIC_SAE_LAYERS[size])


def make_job(plan, size, cycle, fixed_policy=None):
    worker_guard(plan)
    model_id = "Qwen/Qwen3.5-" + size
    manifest_path = ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
    manifest = read(manifest_path)["models"][model_id]
    preparation = read(
        ROOT / "experiments/assets/jlens_followup_20261010/features_20261018/preparation.json"
    )
    direction_layers = [
        manifest["num_hidden_layers"] // 2 - 1,
        3 * manifest["num_hidden_layers"] // 4 - 1,
        manifest["num_hidden_layers"] - 1,
    ]
    phase = "mechanism_confirmation" if fixed_policy else "mechanism_discovery"
    name = (
        f"research_20261024_weekend_c{cycle['index']:02d}_{phase}_{size.lower().replace('-', '')}"
    )
    dataset_path = ROOT / cycle["dataset_path"]
    probe = {
        "phase": phase,
        "cycle_index": cycle["index"],
        "dataset_path": relative(dataset_path),
        "dataset_sha256": sha(dataset_path),
        "model_manifest_path": relative(manifest_path),
        "model_manifest_sha256": sha(manifest_path),
        **preparation["banks"][model_id],
        "capture_layers": sorted(set(direction_layers + sae_sites(size, cycle["index"]))),
        "direction_layers": direction_layers,
        "sae_layers": sae_sites(size, cycle["index"]),
        "sae_regions": ["last_prefill", "question_target", "decisive_premise"],
        "mechanism_regions": ["last_prefill", "question_target", "decisive_premise"],
        "direction_alpha": 0.5,
        "random_direction_seeds": [19101, 19102, 19103],
        "max_sae_features": 16,
        "max_disc_candidates": 24,
        "max_diagnostic_pairs": 6,
        "max_pool_features": 24,
        "single_features": 8,
        "group_sizes": [4, 8, 16],
        "sae_alphas": [0.25, 0.5, 1.0],
        "screen_pair_limit": 4,
        "full_screen_limit": 3,
        "off_max_new_tokens": 64,
        "sae_alpha": 1.0,
    }
    contract = {path: sha(ROOT / path) for path in base.CONTRACT_SOURCES}
    provenance = {
        "job_source_sha256": sha(JOB_PATH),
        "development_job_source_sha256": contract[base.CONTRACT_SOURCES[0]],
        "generation_adapter_sha256": contract[base.CONTRACT_SOURCES[1]],
        "final_job_source_sha256": contract[base.CONTRACT_SOURCES[2]],
        "legacy_followup_source_sha256": contract[base.CONTRACT_SOURCES[3]],
        "worker_contract_sources": contract,
        "cohort_path": relative(dataset_path),
        "cohort_sha256": sha(dataset_path),
        "iteration_dataset_builder_sha256": plan["frozen_builder_sha256"],
        "indirect_runtime_sources": dict(EXTRA_FROZEN_SOURCES),
    }
    if fixed_policy:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", fixed_policy["policy_id"]):
            raise ValueError("Safe_fixed_policy_ID_required")
        # A confirmation never changes the winning site when the discovery
        # curriculum rotates. Capture the original site's activation as well.
        fixed_layer = fixed_policy["candidates"][0]["layer"]
        if fixed_layer not in PUBLIC_SAE_LAYERS[size]:
            raise ValueError("Fixed_policy_layer_must_have_a_pinned_public_checkpoint")
        # Keep the worker's prespecified three-site contract in confirmation.
        # The frozen policy still edits only fixed_layer; narrowing the list
        # would fail constructor validation before any model is loaded.
        probe["capture_layers"] = sorted(set(probe["capture_layers"] + [fixed_layer]))
        policy_path = immutable_json(
            ASSETS / "policies" / (fixed_policy["policy_id"] + ".json"), fixed_policy
        )
        probe.update(fixed_policy_path=relative(policy_path), fixed_policy_sha256=sha(policy_path))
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

    def value(item):
        if isinstance(item, dict):
            return (
                "{ "
                + ", ".join(json.dumps(k) + " = " + json.dumps(v) for k, v in item.items())
                + " }"
            )
        return json.dumps(item)

    content = (
        "\n".join(
            f"[{section}]\n" + "\n".join(f"{key} = {value(item)}" for key, item in values.items())
            for section, values in config.items()
        )
        + "\n"
    )
    path = ROOT / f"experiments/configs/{name}.toml"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Never_replace_frozen_cycle_config")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    return {
        "id": name,
        "config": relative(path),
        "model_id": model_id,
        "phase": phase,
        "cycle_index": cycle["index"],
        "dataset_sha256": sha(dataset_path),
        "depends_on": [],
        "timeout_seconds": 10800,
        "min_remaining_seconds": 5400,
        "max_attempts": 1,
        "max_collection_attempts": 3,
        "collection_timeout_seconds": 600,
        "analysis": [
            {
                "argv": [
                    str(CLI_PYTHON),
                    "scripts/report_weekend_mechanism_20261024.py",
                    "--audit-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 600,
            }
        ],
    }


def new_cycle(plan, index, policies):
    from scripts.prepare_weekend_mechanism_dataset_20261024 import build_cycle, validate_cycle

    kind = "confirmation" if policies else "discovery"
    identity = "+".join(sorted(p["policy_id"] for p in policies)) if policies else None
    targets = set()
    for policy in policies:
        target = policy.get("training_rule")
        if "training_rule" in policy and target not in HARD_RULES:
            raise ValueError("Explicit_fixed_training_rule_must_be_a_known_hard_rule")
        hard = (
            {target}
            if target in HARD_RULES
            else set(policy["candidates"][0]["families"]) & HARD_RULES
        )
        if len(hard) != 1:
            raise ValueError("Fixed_policy_must_bind_exactly_one_original_hard_training_rule")
        targets.update(hard)
    if len(targets) > 1:
        raise ValueError("Do_not_mix_different_fixed_training_rule_cohorts")
    dataset = build_cycle(
        index, kind=kind, policy_id=identity, target_rule=next(iter(targets)) if targets else None
    )
    validate_cycle(dataset)
    path = immutable_json(ASSETS / f"c{index:02d}/cohort.json", dataset)
    previous_hashes = {c["dataset_sha256"] for c in plan.get("cycles", [])}
    if sha(path) in previous_hashes:
        raise ValueError("No_identical_greedy_cohort_repetition")
    cycle = {
        "index": index,
        "kind": kind,
        "policy_id": identity,
        "dataset_path": relative(path),
        "dataset_sha256": sha(path),
        "state_path": relative(OUTPUT / f"cycles/c{index:02d}/state.json"),
        "report_path": relative(OUTPUT / f"cycles/c{index:02d}/cycle_report.json"),
        "status": "pending",
        "decision": "PENDING",
        "n_cases": len(dataset["cases"]),
        "training_rule": dataset["training_rule"],
        "fixed_policies": policies,
        "rules_are_new_only_on_first_use": False,
        "method_variant": "behavior_verified_donor_then_signed_groups_and_shared_direction",
    }
    by_model = {p["model_id"]: p for p in policies}
    jobs = [make_job(plan, size, cycle, by_model.get("Qwen/Qwen3.5-" + size)) for size in MODELS]
    return cycle, jobs


def prepare(deadline=DEFAULT_DEADLINE):
    deadline = parse_deadline(deadline) if isinstance(deadline, str) else deadline
    started = utc_now()
    if not started < deadline <= DEFAULT_DEADLINE or deadline - started > timedelta(hours=48):
        raise ValueError(
            "Explicit_weekend_deadline_must_be_future_within48h_and_user_authorized_end"
        )
    if (
        QUEUE.exists()
        or SNAPSHOT.exists()
        or LEASE_FILE.exists()
        or (NATIVE / "state.json").exists()
    ):
        raise ValueError("Never_overwrite_existing_campaign_or_extend_lease_silently")
    atomic_json(
        LEASE_FILE,
        {
            "started_at_utc": started.isoformat(),
            "deadline": deadline.isoformat(),
            "max_cycles": MAX_CYCLES,
            "renewal_requires_explicit_action": True,
            "authorization": "user_20261024_continue_until_this_weekend_end_Asia_Seoul",
        },
    )
    configure()
    plan = {
        "started_at_utc": started.isoformat(),
        "deadline": lease_deadline().isoformat(),
        "session_prefix": "jweek1024",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 180,
        "checkpoint_interval_seconds": 120,
        "queue_extension_grace_seconds": 600,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 60,
        "remote_health_probes": True,
        "frozen_worker_sha256": sha(JOB_PATH),
        "frozen_builder_sha256": sha(
            ROOT / "scripts/prepare_weekend_mechanism_dataset_20261024.py"
        ),
        "indirect_runtime_sources": dict(EXTRA_FROZEN_SOURCES),
        "max_cycles": MAX_CYCLES,
        "cycles": [],
        "jobs": [],
        "protocol": {
            "goal": "cross_rule_causal_policy_then_interpretable_feature_not_universal_proof",
            "lease": "Sunday2359KST_max256cycles_no_paid_model_API_max3_owned_sessions",
            "DISC_CONFIRM_same_answer_format": "balanced_digits1to9_both_splits",
            "DISC_causal_selection": "behavior_pairs_then_DISC_screen_promote3_fullDISC_freeze1",
            "candidate_regions": "last_prefill_question_target_decisive_premise",
            "site_curriculum": "three_public_SAE_sites_answer_aware_localization",
            "candidate_classes": "signed_SAE_single_groups4_8_16_or_distinct_dense_direction",
            "dose_grid": [0.25, 0.5, 1.0],
            "confirmation": "frozen_policy_and_family_roles_two_fresh_batches_no_refit",
            "gates": (
                "designated_lure_atleast3repairedworlds_2unseenfitrules_3goldvalues_"
                "net_better_RD_and_sham_no_ordinary_or_counterfactual_harm"
            ),
            "repeated_rule_pool": "fresh_worlds_not_new_mechanism_each_cycle",
            "failure_policy": "transport_only_retries_model_quarantine_after2_healthy_continue",
            "allocation_denied": "10min_cooldown_no_parallel_session_stealing",
            "search_exhaustion": "explicit_status_never_relax_threshold_or_claim_discovery",
            "no_chat_push_tool_available": True,
            "Notion_snapshot_page_id": "4030df78-43fe-8147-a2b9-fcf412ee6b58",
        },
    }
    cycle, jobs = new_cycle(plan, 0, [])
    plan.update(cycles=[cycle], jobs=jobs)
    validate_plan(plan, ROOT)
    atomic_json(QUEUE, plan)
    atomic_json(OUTPUT / "protocol.json", plan)
    return {
        "status": "prepared_not_started",
        "deadline": plan["deadline"],
        "max_cycles": MAX_CYCLES,
        "jobs": len(jobs),
        "sessions": SESSIONS,
    }


class CampaignSupervisor(base.FeatureSupervisor):
    def save(self):
        result = super().save()
        if result is False:
            return False
        if not hasattr(self, "plan") or not hasattr(self, "state"):
            return result
        cycles = []
        for original in self.plan.get("cycles", []):
            cycle = dict(original)
            ids = [j["id"] for j in self.plan["jobs"] if j["cycle_index"] == cycle["index"]]
            jobs = {
                identifier: self.state["jobs"][identifier]
                for identifier in ids
                if identifier in self.state["jobs"]
            }
            snapshot = {
                "jobs": jobs,
                "supervisor_status": self.state.get("supervisor_status"),
                "deadline": self.plan["deadline"],
                "cycle_index": cycle["index"],
                "cycle": cycle,
                "updated_at": utc_now().isoformat(),
            }
            atomic_json(ROOT / cycle["state_path"], snapshot)
            cycle["status"] = (
                "complete"
                if len(jobs) == 4 and all(j["status"] in TERMINAL for j in jobs.values())
                else "running"
            )
            cycles.append(cycle)
        atomic_json(
            CAMPAIGN,
            {
                "schema_version": 1,
                "updated_at_utc": utc_now().isoformat(),
                "deadline": self.plan["deadline"],
                "status": self.state.get(
                    "campaign_status", self.state.get("supervisor_status", "running")
                ),
                "cycles": cycles,
                "active_sessions": self.state.get("active_sessions", {}),
                "max_cycles": self.plan["max_cycles"],
                "protocol": self.plan["protocol"],
            },
        )
        return result

    def ready_jobs(self):
        ready = super().ready_jobs()
        # An error handler may save successfully after a failed transition.
        # That alone must not dispatch the appended cycle before its decision
        # and confirmation counters have been durably committed.
        if self.state.get("pending_cycle_transition") is not None:
            return []
        quarantined = self.state.get("quarantined_models", {})
        accepted = []
        for job in ready:
            reason = quarantined.get(job["model_id"])
            if reason:
                failed = self.state["jobs"].get(reason["last_failed_job_id"], {})
                if failed.get("status") == "succeeded":
                    # A later CPU-only audit may recover valid collected files.
                    quarantined.pop(job["model_id"])
                    self.state.setdefault("model_failure_streaks", {})[job["model_id"]] = 0
                    accepted.append(job)
                    continue
                self.state["jobs"][job["id"]].update(
                    status="skipped_condition",
                    failure_kind="model_quarantined",
                    error="Two prior model failures; retained as missing, not zero performance",
                )
            else:
                accepted.append(job)
        if len(accepted) != len(ready):
            self.save()
        return accepted

    def extend_curriculum(self):
        worker_guard(self.plan)
        self.retry_cpu_audits()
        if self.state.get("pending_cycle_transition") is not None:
            self.commit_cycle_transition()
            return
        current = self.plan["cycles"][-1]
        key = "cycle_decision_" + str(current["index"])
        if key in self.state:
            return
        jobs = [j for j in self.plan["jobs"] if j["cycle_index"] == current["index"]]
        if not all(self.state["jobs"][j["id"]]["status"] in TERMINAL for j in jobs):
            return
        reporter = importlib.reload(importlib.import_module(REPORTER))
        summary = reporter.summarize_cycle(ROOT / current["state_path"])
        atomic_json(ROOT / current["report_path"], summary)
        # Same ID and feature policy only: fresh confirmation cannot refit.
        policies = current.get("fixed_policies", [])
        next_policies = []
        # A failed builder/write/merge must not count a confirmation twice.
        # Only the final commit replaces these snapshots in shared state.
        successes = dict(self.state.get("policy_confirmation_successes", {}))
        retired = list(self.state.get("retired_policies", []))
        streaks = dict(self.state.get("model_failure_streaks", {}))
        quarantine = dict(self.state.get("quarantined_models", {}))
        for job in jobs:
            status = self.state["jobs"][job["id"]]
            model = job["model_id"]
            if status["status"] == "succeeded":
                streaks[model] = 0
            elif status["status"] == "failed":
                streaks[model] = streaks.get(model, 0) + 1
                if streaks[model] >= 2:
                    quarantine[model] = {
                        "last_failed_job_id": job["id"],
                        "failed_cycle": current["index"],
                        "action": "isolate_model_healthy_models_continue_no_criteria_relaxation",
                    }
        campaign_status = self.state.get("campaign_status")
        evidence = None
        if policies:
            for policy in policies:
                passed = reporter.confirmation_gate(summary, policy)
                if passed:
                    count = successes.get(policy["policy_id"], 0) + 1
                    successes[policy["policy_id"]] = count
                    if count >= 2:
                        evidence = {
                            "policy": policy,
                            "independent_confirmation_batches": count,
                            "cycle_index": current["index"],
                            "not_universal_feature_proof": True,
                        }
                    # Keep measuring a replicated candidate through the user's
                    # deadline rather than falsely labelling it universal.
                    next_policies.append(policy)
                else:
                    retired.append(
                        {
                            "policy_id": policy["policy_id"],
                            "failed_cycle": current["index"],
                            "not_retried_on_seen_CONFIRM": True,
                        }
                    )
        else:
            next_policies = reporter.select_frozen_policy(summary)
        if policies:
            bound_models = {p["model_id"] for p in policies}
            next_policies.extend(
                p
                for p in reporter.select_frozen_policy(summary)
                if p["model_id"] not in bound_models
            )
        next_policies = [p for p in next_policies if p["model_id"] not in quarantine]
        decision = {
            "at_utc": utc_now().isoformat(),
            "decision": summary.get("decision"),
            "three_lines": summary.get("three_lines", []),
            "next_fixed_policy_ids": [p["policy_id"] for p in next_policies],
        }
        next_index = current["index"] + 1
        completed = summary.get("completed_models", [])
        completed_count = completed if type(completed) is int else len(completed)
        if len(quarantine) >= len(MODELS):
            stop_reason = "all_models_quarantined_requires_review"
        elif next_index >= self.plan["max_cycles"]:
            stop_reason = "curriculum_exhausted_no_discovery_claim"
        elif (self.stop_at - utc_now()).total_seconds() < 5400:
            stop_reason = "lease_ending_results_saved"
        else:
            stop_reason = None
        amended_cycles = [
            dict(c, status="complete", decision=summary.get("decision"))
            if c["index"] == current["index"]
            else c
            for c in self.plan["cycles"]
        ]
        plan = {**self.plan, "cycles": amended_cycles}
        if stop_reason is None:
            cycle, additions = new_cycle(plan, next_index, next_policies)
            plan.update(cycles=[*amended_cycles, cycle], jobs=[*self.plan["jobs"], *additions])
        else:
            campaign_status = stop_reason
        validate_plan(plan, ROOT)
        # Evidence is an idempotent statement about already audited results.
        # Failure here leaves decision/counters untouched and retries normally.
        if evidence is not None:
            atomic_json(OUTPUT / "candidate_evidence.json", evidence)
        self.state["pending_cycle_transition"] = {
            "cycle_index": current["index"],
            "decision_key": key,
            "decision": decision,
            "plan": plan,
            "policy_confirmation_successes": successes,
            "retired_policies": retired,
            "campaign_status": campaign_status,
            "candidate_evidence": evidence,
            "stop_reason": stop_reason,
            "model_failure_streaks": streaks,
            "quarantined_models": quarantine,
            "verified_model_count": completed_count,
        }
        self.commit_cycle_transition()

    def commit_cycle_transition(self):
        """Resume an append-only queue transition without recounting its gates.

        merge_plan assigns self.plan before saving. A persistence failure there
        can therefore move the in-memory cycle pointer before the decision is
        committed. This journal survives that failure and controller restarts;
        success counters are assigned from the staged snapshot, not incremented.
        """
        pending = self.state["pending_cycle_transition"]
        plan = pending["plan"]
        worker_guard(plan)
        validate_plan(plan, ROOT)
        # Supervisor.save reports an OSError by returning False, not raising.
        # Persist the journal on both first entry and recovery before touching
        # the queue; a previous unsuccessful save is not a durable journal.
        if self.save() is False:
            raise OSError("Campaign_transition_journal_save_deferred")
        if pending["candidate_evidence"] is not None:
            atomic_json(OUTPUT / "candidate_evidence.json", pending["candidate_evidence"])
        atomic_json(QUEUE, plan)
        self.merge_plan(plan)
        if getattr(self, "persistence_ok", True) is False:
            raise OSError("Campaign_transition_merge_save_deferred")
        tracked = (
            "policy_confirmation_successes",
            "retired_policies",
            pending["decision_key"],
            "campaign_status",
            "model_failure_streaks",
            "quarantined_models",
        )
        previous = {key: self.state[key] for key in tracked if key in self.state}
        self.state["policy_confirmation_successes"] = pending["policy_confirmation_successes"]
        self.state["retired_policies"] = pending["retired_policies"]
        self.state["model_failure_streaks"] = pending["model_failure_streaks"]
        self.state["quarantined_models"] = pending["quarantined_models"]
        self.state[pending["decision_key"]] = pending["decision"]
        if pending["campaign_status"] is not None:
            self.state["campaign_status"] = pending["campaign_status"]
        self.state.pop("pending_cycle_transition")
        try:
            if self.save() is False:
                raise OSError("Campaign_transition_final_save_deferred")
        except (OSError, RuntimeError):
            for key in tracked:
                if key in previous:
                    self.state[key] = previous[key]
                else:
                    self.state.pop(key, None)
            self.state["pending_cycle_transition"] = pending
            raise
        self.event(
            "research_cycle_reviewed",
            cycle=pending["cycle_index"],
            decision=pending["decision"]["decision"],
            stop_reason=pending["stop_reason"],
        )


def refresh_report(*, final=False):
    if not CAMPAIGN.exists():
        return None
    NATIVE.mkdir(parents=True, exist_ok=True)
    try:
        with (NATIVE / "report.log").open("a") as stream:
            result = subprocess.run(
                [
                    str(CLI_PYTHON),
                    str(ROOT / "scripts/report_weekend_mechanism_20261024.py"),
                    "--campaign-state",
                    str(CAMPAIGN),
                    "--save",
                    "--output-root",
                    str(OUTPUT),
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=600 if final else 180,
                check=False,
            )
        return {"returncode": result.returncode, "at_utc": utc_now().isoformat(), "final": final}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "bounded_report_deferred", "error": type(exc).__name__}


def report_watch():
    while utc_now() < lease_deadline() + timedelta(minutes=5):
        if (NATIVE / "stop_requested.json").exists():
            return {"status": "stopped_by_user"}
        refresh_report()
        if CAMPAIGN.exists() and read(CAMPAIGN).get("status") in {
            "generalization_evidence_found_pending_review",
            "curriculum_exhausted_no_discovery_claim",
            "lease_ending_results_saved",
            "queue_exhausted",
            "interrupted",
            "cycle_incomplete_requires_recovery_no_gpu_rerun",
            "all_models_quarantined_requires_review",
        }:
            return {"status": "campaign_ended_report_saved"}
        time.sleep(60)
    return {"status": "lease_expired"}


def owned_recovery_is_idle():
    """A surviving GPU/collector is never interrupted by a controller restart."""
    from experiments.runners.artifact_transport import probe_existing_kernel

    state = read(SNAPSHOT) if SNAPSHOT.exists() else {}
    owned = state.get("owned_sessions", [])
    if not set(owned).issubset(SESSIONS):
        return False, {"scope": "foreign_owned_name_refused"}
    health = {}
    for name in owned:
        try:
            code = probe_existing_kernel(name, timeout=10).get("health_code")
            health[name] = (
                code
                if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,70}", code)
                else "unverified"
            )
        except (OSError, ValueError, RuntimeError):
            health[name] = "probe_unavailable"
    # Missing registered kernels need the collector's explicit recovery route;
    # do not invent a new session or restart a completed observation here.
    return all(code == "remote_idle" for code in health.values()), health


def watch():
    child = None
    NATIVE.mkdir(parents=True, exist_ok=True)
    with StateLock(NATIVE / "watchdog.lock"):
        try:
            for attempt in range(12):
                if (NATIVE / "stop_requested.json").exists():
                    return {"status": "interrupted"}
                if utc_now() >= lease_deadline():
                    return {"status": "deadline"}
                if attempt:
                    while utc_now() < lease_deadline():
                        if (NATIVE / "stop_requested.json").exists():
                            return {"status": "interrupted"}
                        safe, health = owned_recovery_is_idle()
                        atomic_json(
                            OUTPUT / "watchdog_status.json",
                            {
                                "attempt": attempt,
                                "at_utc": utc_now().isoformat(),
                                "status": "safe_controller_restart"
                                if safe
                                else "waiting_for_owned_gpu_or_verified_idle",
                                "health_codes": health,
                                "GPU_reexecuted": False,
                            },
                        )
                        if safe:
                            break
                        time.sleep(30)
                    if utc_now() >= lease_deadline():
                        return {"status": "deadline"}
                child = subprocess.Popen([str(CLI_PYTHON), __file__, "--launch"], cwd=ROOT)
                while child.poll() is None:
                    stopped = (NATIVE / "stop_requested.json").exists()
                    expired = utc_now() >= lease_deadline()
                    if stopped or expired:
                        child.terminate()
                        child.wait(timeout=60)
                        return {"status": "interrupted" if stopped else "deadline"}
                    time.sleep(2)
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
                        "status": "controller_exited_pending_safe_recovery",
                    },
                )
                time.sleep(min(30, max(0, (lease_deadline() - utc_now()).total_seconds())))
        except KeyboardInterrupt:
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=60)
            return {"status": "interrupted"}
    atomic_json(
        OUTPUT / "watchdog_status.json",
        {
            "status": "controller_restart_limit_requires_review",
            "at_utc": utc_now().isoformat(),
        },
    )
    refresh_report(final=True)
    return {"status": "controller_restart_limit_requires_review"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for option in (
        "prepare",
        "start",
        "launch",
        "watch",
        "deadline-report",
        "report-watch",
        "stop",
    ):
        modes.add_argument("--" + option, action="store_true")
    parser.add_argument("--deadline", default=DEFAULT_DEADLINE.isoformat())
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.deadline)
    else:
        configure()
        if args.start:
            result = base.previous.start()
            with (NATIVE / "report_watch.log").open("a") as stream:
                proc = subprocess.Popen(
                    [str(CLI_PYTHON), __file__, "--report-watch"],
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            record = read(NATIVE / "launch_pid.json")
            record["pids"]["cycle_report_watch"] = proc.pid
            atomic_json(NATIVE / "launch_pid.json", record)
            result["report_watch_pid"] = proc.pid
        elif args.launch:
            result = base.previous.launch()
        elif args.watch:
            result = watch()
        elif args.report_watch:
            result = report_watch()
        elif args.stop:
            atomic_json(NATIVE / "stop_requested.json", {"requested_at_utc": utc_now().isoformat()})
            result = {"status": "scoped_campaign_stop_requested", "sessions": SESSIONS}
        else:
            result = base.previous.deadline_report()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
