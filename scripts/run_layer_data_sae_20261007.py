"""Finite, exclusively owned SAE intervention batch; dry preparation is read-only."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    validate_plan,
)
from scripts.run_layer_data_20261007 import typed_equal  # noqa: E402
from scripts.run_opus_behavior_batch_20261007 import finish_owned  # noqa: E402

PLAN = ROOT / "experiments/queues/layer_data_sae_20261007.json"
OUTPUT = ROOT / "results/analysis/layer_data_sae_20261007"
SNAPSHOT = OUTPUT / "state.json"
NATIVE = Path("/home/jdj98/mindscopex_supervision/layer_data_sae_20261007")
CLI_PYTHON = Path("/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python")
CPU_PYTHON = Path("/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python")
SESSIONS = ["lds1007-a", "lds1007-b", "lds1007-c"]
LAYERS = [47, 55, 63]
MODEL = "Qwen/Qwen3.5-27B"
BANK_GROUPS = ["fresh_route", "fresh_warranty", "known_premise_pooled"]
PREFIX = "research_20261007_layer_data_sae_"
JOB = "layer_data_sae_intervention_20261007"
HELPER = "scripts.prepare_layer_data_sae_intervention_20261007"


def helper():
    return importlib.import_module(HELPER)


def plan_for(jobs, *, now=None):
    now = now or datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Aware_batch_start_required")
    return {
        "started_at_utc": now.astimezone(UTC).isoformat(),
        "deadline": (now + timedelta(hours=6)).isoformat(),
        "session_prefix": "lds1007",
        "sessions": list(SESSIONS),
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "checkpoint_interval_seconds": 300,
        "queue_extension_grace_seconds": 0,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "planned_models": [MODEL],
        "prespecified_layers_zero_based": list(LAYERS),
        "prespecified_bank_groups": list(BANK_GROUPS),
        "evaluation_role": "posthoc_development_SAE_suppression_same100",
        "decoding": "greedy",
        "batch_scope": "27B_same100_OFF64_three_layers_three_bank_groups",
        "jobs": json.loads(json.dumps(jobs)),
    }


def validate_owned(plan, *, now=None, allow_expired=False):
    now = now or datetime.now(UTC)
    start = datetime.fromisoformat(plan["started_at_utc"].replace("Z", "+00:00"))
    deadline = datetime.fromisoformat(plan["deadline"].replace("Z", "+00:00"))
    if (
        any(v.tzinfo is None or v.utcoffset() is None for v in (start, deadline, now))
        or deadline - start != timedelta(hours=6)
        or start > now + timedelta(seconds=60)
        or (not allow_expired and not now < deadline <= now + timedelta(hours=6))
    ):
        raise ValueError("Finite_aware_six_hour_deadline_required")
    exact = {
        "session_prefix": "lds1007",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "cleanup_reserve_seconds": 300,
        "checkpoint_interval_seconds": 300,
        "queue_extension_grace_seconds": 0,
        "session_retry_seconds": 600,
        "collection_retry_delay_seconds": 120,
        "remote_health_probes": True,
        "planned_models": [MODEL],
        "prespecified_layers_zero_based": LAYERS,
        "prespecified_bank_groups": BANK_GROUPS,
    }
    if any(not typed_equal(plan.get(k), v) for k, v in exact.items()):
        raise ValueError("Exact_owned_sessions_and_finite_safety_policy_required")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or len(jobs) != 9:
        raise ValueError("Exactly_nine_prespecified_SAE_jobs_required")
    expected = {(layer, bank) for layer in LAYERS for bank in BANK_GROUPS}
    if (
        len({j["id"] for j in jobs}) != 9
        or {(j.get("layer_zero_based"), j.get("bank_group")) for j in jobs} != expected
    ):
        raise ValueError("Exact_three_layers_by_three_banks_inventory_required")
    for entry in jobs:
        if (
            not entry["id"].startswith(PREFIX)
            or entry.get("model_id") != MODEL
            or type(entry.get("layer_zero_based")) is not int
            or not typed_equal(entry.get("max_attempts"), 1)
            or not typed_equal(entry.get("collection_timeout_seconds"), 600)
            or not typed_equal(entry.get("max_collection_attempts"), 3)
            or entry.get("depends_on", []) != []
        ):
            raise ValueError("Exact_one_compute_attempt_FULL_collection_jobs_required")
    return deadline


def input_path(relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Canonical_relative_experiment_path_required")
    rel = Path(relative)
    path = (ROOT / rel).resolve()
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or not path.is_relative_to(ROOT.resolve() / "experiments")
        or any(
            p.is_symlink() for p in [ROOT / rel, *(ROOT / rel).parents] if p.is_relative_to(ROOT)
        )
    ):
        raise ValueError("Only_regular_explicit_experiment_inputs")
    return path


def check_inputs(files, jobs):
    if not isinstance(files, dict) or not files:
        raise ValueError("Immutable_protocol_and_config_byte_inventory_required")
    if sum(p.endswith(".toml") for p in files) != 9:
        raise ValueError("Exactly_nine_configs_required")
    for relative, raw in files.items():
        path = input_path(relative)
        if not isinstance(raw, bytes) or path.suffix not in {".json", ".toml", ".pt"}:
            raise ValueError("Immutable_byte_input_required")
        if path.exists() and (not path.is_file() or path.read_bytes() != raw):
            raise ValueError("Existing_input_must_remain_byte_exact")
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode("utf-8"))
        if (
            config["run"]["name"] != entry["id"]
            or config["run"]["job"] != JOB
            or config["model"]["id"] != entry["model_id"]
        ):
            raise ValueError("Helper_job_and_config_identity_changed")


def seal_inputs(files):
    # Check every target before creating any new immutable input.
    for relative, raw in files.items():
        path = input_path(relative)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Existing_input_must_remain_byte_exact")
    for relative, raw in files.items():
        path = input_path(relative)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)


def prepare(*, apply=False, now=None):
    files, jobs, info = helper().build_inputs(root=ROOT)
    plan = plan_for(jobs, now=now)
    validate_owned(plan, now=now)
    check_inputs(files, jobs)
    if apply:
        if not sys.platform.startswith("linux"):
            raise ValueError("Apply_only_in_owned_WSL")
        import fcntl

        NATIVE.mkdir(parents=True, exist_ok=True)
        with (NATIVE / "wrapper.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any(p.exists() for p in (PLAN, SNAPSHOT, NATIVE / "state.json")):
                raise ValueError("Never_replace_existing_batch_queue_or_state")
            seal_inputs(files)
            validate_plan(plan, root=ROOT)
            if any(p.exists() for p in (PLAN, SNAPSHOT, NATIVE / "state.json")):
                raise ValueError("Batch_appeared_during_prepare")
            atomic_json(PLAN, plan)
    return {
        **info,
        "applied": apply,
        "new_jobs": jobs,
        "deadline": plan["deadline"],
        "queue": str(PLAN),
        "old_state_writes": 0,
        "GPU_or_API_calls": 0,
        "proposed_files": {
            p: {"sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)} for p, v in files.items()
        },
    }


def commands(plan, *, now=None):
    deadline = validate_owned(plan, now=now)
    return {
        "controller": [
            str(CLI_PYTHON),
            str(ROOT / "experiments/runners/overnight_research.py"),
            "--plan",
            str(PLAN),
            "--state",
            str(NATIVE / "state.json"),
            "--status-snapshot",
            str(SNAPSHOT),
            "--watchdog",
        ],
        "credentials": [
            str(CLI_PYTHON),
            str(ROOT / "scripts/refresh_colab_proxy_tokens.py"),
            "--sessions",
            *SESSIONS,
            "--apply",
            "--watch-until",
            (deadline + timedelta(minutes=10)).isoformat(),
            "--interval-seconds",
            "120",
            "--expiry-margin-seconds",
            "600",
        ],
        "report": [
            str(CPU_PYTHON),
            str(ROOT / "scripts/report_layer_data_sae_20261007.py"),
            "--save",
        ],
    }


def report(*, fresh=True):
    module = importlib.import_module("scripts.report_layer_data_sae_20261007")
    return module.report(fresh=fresh)


def run(*, dry_run=False):
    plan = json.loads(PLAN.read_bytes())
    argv = commands(plan)
    if dry_run:
        return {"dry_run": True, "commands": argv, "GPU_or_API_calls": 0}
    if not sys.platform.startswith("linux") or not CLI_PYTHON.is_file():
        raise ValueError("Owned_Colab_enabled_WSL_required")
    import fcntl

    NATIVE.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        PATH="/home/jdj98/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPYCACHEPREFIX=str(NATIVE / "cpu_pycache"),
    )
    controller = refresher = None
    with (NATIVE / "wrapper.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            (NATIVE / "controller.log").open("a") as log,
            (NATIVE / "credentials.log").open("a") as cred_log,
        ):
            try:
                controller = subprocess.Popen(
                    argv["controller"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                refresher = subprocess.Popen(
                    argv["credentials"],
                    cwd=ROOT,
                    env=env,
                    stdout=cred_log,
                    stderr=subprocess.STDOUT,
                )
                print(
                    json.dumps(
                        {
                            "status": "finite_layer_data_sae_batch_started",
                            "sessions": SESSIONS,
                            "deadline": plan["deadline"],
                            "controller_pid": controller.pid,
                        }
                    ),
                    flush=True,
                )
                timeout = max(1, (validate_owned(plan) - datetime.now(UTC)).total_seconds()) + 600
                try:
                    code = controller.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    code = 124
            finally:
                finish_owned(controller)
                finish_owned(refresher)
        result = subprocess.run(argv["report"], cwd=ROOT, env=env, timeout=3600, check=False)
    return {
        "controller_returncode": code,
        "report_returncode": result.returncode,
        "report": str(OUTPUT / "report.html"),
        "final_report_requires_fresh_FULL_audit": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--preview-report", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.apply and not args.prepare:
        parser.error("--apply requires --prepare")
    if args.dry_run and (args.apply or args.report or args.preview_report):
        parser.error("--dry-run cannot write or report")
    result = (
        prepare(apply=args.apply)
        if args.prepare
        else report(fresh=not args.preview_report)
        if args.report or args.preview_report
        else run(dry_run=args.dry_run)
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
