"""Launch configured experiments on Google Colab through google-colab-cli."""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.artifact_transport import (  # noqa: E402
    COLLECTION_EXIT_CODE,
    ArtifactCollectionError,
    ArtifactCollector,
    CollectionPolicy,
    KernelRecoveryBlocked,
    _kernel_health_command,
    json_collection_receipt,
)
from experiments.runners.collect_artifacts import (  # noqa: E402
    factorial_required_assets,
    make_source_archive,
    unpack_archive,
)
from experiments.runners.config import job_name, load_toml, run_name, table  # noqa: E402
from experiments.runners.remote_bootstrap import render_bootstrap  # noqa: E402
from experiments.runners.source_upload import CHUNK_BYTES, upload_source_archive  # noqa: E402

JOB_PATHS = {
    "trap_readability_behavior_20261031": "experiments/jobs/trap_readability_behavior_20261031.py",
    "lure_mechanism_factorial_v3_20261031": "experiments/jobs/lure_mechanism_factorial_v3_20261031.py",
    "lure_mechanism_search_v2_20261024": "experiments/jobs/lure_mechanism_search_v2_20261024.py",
    "lure_feature_iteration_v1": "experiments/jobs/lure_feature_iteration_v1.py",
    "lure_features_20261018": "experiments/jobs/lure_features_20261018.py",
    "jlens_followup_20261010": "experiments/jobs/jlens_followup_20261010.py",
    "jlens_generalization_v2_20261010": "experiments/jobs/jlens_generalization_v2_20261010.py",
    "jlens_generalization_final_20261010": (
        "experiments/jobs/jlens_generalization_final_20261010.py"
    ),
    "jlens_generalization_20261010": "experiments/jobs/jlens_generalization_20261010.py",
    "layer_data_causal_screen_20261007": "experiments/jobs/layer_data_causal_screen_20261007.py",
    "layer_data_sae_intervention_20261007": "experiments/jobs/layer_data_sae_intervention_20261007.py",
    "multisize_sae_transfer_20261008": "experiments/jobs/multisize_sae_transfer_20261008.py",
    "focused_route_phases_20261007": "experiments/jobs/focused_route_phases_20261007.py",
    "focused_route_phases_v2_20261007": "experiments/jobs/focused_route_phases_v2_20261007.py",
    "targeted_opus_precedence_off_causal_20261007": (
        "experiments/jobs/targeted_opus_precedence_off_causal_20261007.py"
    ),
    "targeted_numeral45_fixed_bank_causal": (
        "experiments/jobs/targeted_numeral45_fixed_bank_causal.py"
    ),
    "targeted_route_p02_first_decode": (
        "experiments/jobs/targeted_route_p02_first_decode.py"
    ),
    "targeted_route_first_decode_strength": (
        "experiments/jobs/targeted_route_first_decode_strength.py"
    ),
    "targeted_route_family_decode_transfer": (
        "experiments/jobs/targeted_route_family_decode_transfer.py"
    ),
    "targeted_warranty_fixed_bank_causal_v2": (
        "experiments/jobs/targeted_warranty_fixed_bank_causal_v2.py"
    ),
    "targeted_route_temporal_transfer": (
        "experiments/jobs/targeted_route_temporal_transfer.py"
    ),
    "targeted_cat_pair_sufficiency": (
        "experiments/jobs/targeted_cat_pair_sufficiency.py"
    ),
    "targeted_route_decode_position_causal": (
        "experiments/jobs/targeted_route_decode_position_causal.py"
    ),
    "targeted_warranty_fixed_bank_causal": (
        "experiments/jobs/targeted_warranty_fixed_bank_causal.py"
    ),
    "targeted_cat_v4_leave_one_out_v2": (
        "experiments/jobs/targeted_cat_v4_leave_one_out_v2.py"
    ),
    "targeted_conditional_sae_sensitivity": (
        "experiments/jobs/targeted_conditional_sae_sensitivity.py"
    ),
    "targeted_cat_v4_leave_one_out": (
        "experiments/jobs/targeted_cat_v4_leave_one_out.py"
    ),
    "targeted_route_temporal_causal": (
        "experiments/jobs/targeted_route_temporal_causal.py"
    ),
    "targeted_fixed_bank_transfer_l63_v2": (
        "experiments/jobs/targeted_fixed_bank_transfer_l63_v2.py"
    ),
    "targeted_type_bank_generic_causal_budget_v3": (
        "experiments/jobs/targeted_type_bank_generic_causal_budget_v3.py"
    ),
    "targeted_earlier_residual_layer_grid": (
        "experiments/jobs/targeted_earlier_residual_layer_grid.py"
    ),
    "targeted_type_bank_generic_causal_v2": (
        "experiments/jobs/targeted_type_bank_generic_causal_v2.py"
    ),
    "targeted_fixed_bank_transfer": "experiments/jobs/targeted_fixed_bank_transfer.py",
    "targeted_whole_clean_residual_patch": (
        "experiments/jobs/targeted_whole_clean_residual_patch.py"
    ),
    "targeted_type_bank_causal": "experiments/jobs/targeted_type_bank_causal.py",
    "targeted_sae_local_jacobian": "experiments/jobs/targeted_sae_local_jacobian.py",
    "targeted_type_bank_layer_causal": "experiments/jobs/targeted_type_bank_layer_causal.py",
    "targeted_j_guided_bank_causal": "experiments/jobs/targeted_j_guided_bank_causal.py",
    "targeted_type_bank_generic_causal": "experiments/jobs/targeted_type_bank_generic_causal.py",
    "targeted_j_guided_disc_dose": "experiments/jobs/targeted_j_guided_disc_dose.py",
    "greedy_cat_bank_generalization_v4": "experiments/jobs/greedy_cat_bank_generalization_v4.py",
    "greedy_cat_bank_generalization_v3": "experiments/jobs/greedy_cat_bank_generalization_v3.py",
    "targeted_reasoning_budget_followup": "experiments/jobs/targeted_reasoning_budget_followup.py",
    "targeted_reasoning_budget_followup_v2": (
        "experiments/jobs/targeted_reasoning_budget_followup_v2.py"
    ),
    "targeted_multimodel_behavior_v2": "experiments/jobs/targeted_multimodel_behavior_v2.py",
    "targeted_opus_common_budget_20261007": (
        "experiments/jobs/targeted_opus_common_budget_20261007.py"
    ),
    "targeted_multimodel_behavior": "experiments/jobs/targeted_multimodel_behavior.py",
    "cohort_reasoning_behavior": "experiments/jobs/cohort_reasoning_behavior.py",
    "sae_group_refinement": "experiments/jobs/sae_group_refinement.py",
    "sae_type_intervention": "experiments/jobs/sae_type_intervention.py",
    "sae_output_sensitivity": "experiments/jobs/sae_output_sensitivity.py",
    "sae_precision_bridge": "experiments/jobs/sae_precision_bridge.py",
    "sae_strength_precision_curve": "experiments/jobs/sae_strength_precision_curve.py",
    "greedy_counterfactual_behavior": "experiments/jobs/greedy_counterfactual_behavior.py",
    "greedy_clean_clarification": "experiments/jobs/greedy_clean_clarification.py",
    "greedy_structural_numeric_screen": "experiments/jobs/greedy_structural_numeric_screen.py",
    "greedy_structural_numeric_screen_v2": (
        "experiments/jobs/greedy_structural_numeric_screen_v2.py"
    ),
    "greedy_structural_numeric_screen_27b": (
        "experiments/jobs/greedy_structural_numeric_screen_27b.py"
    ),
    "greedy_cat_component_precision": "experiments/jobs/greedy_cat_component_precision.py",
    "greedy_structural_sae_pipeline": "experiments/jobs/greedy_structural_sae_pipeline.py",
    "sae_cached_type_preflight": "experiments/jobs/sae_cached_type_preflight.py",
    "sae_cached_type_causal": "experiments/jobs/sae_cached_type_causal.py",
    "fixed_direction_type_transfer": "experiments/jobs/fixed_direction_type_transfer.py",
    "sae_domain_transfer_preflight": "experiments/jobs/sae_domain_transfer_preflight.py",
    "greedy_prompt_budget_cross": "experiments/jobs/greedy_prompt_budget_cross.py",
    "pinned_model_loader_diagnostic": "experiments/jobs/pinned_model_loader_diagnostic.py",
    "sae_state_decomposition": "experiments/jobs/sae_state_decomposition.py",
    "sae_causal_screen": "experiments/jobs/sae_causal_screen.py",
    "free_generation_sae_falsification": "experiments/jobs/free_generation_sae_falsification.py",
    "free_generation_layer_patching": "experiments/jobs/free_generation_layer_patching.py",
    "inference_runtime_benchmark": "experiments/jobs/inference_runtime_benchmark.py",
    "choice_layer_patching": "experiments/jobs/choice_layer_patching.py",
    "canonical_subspace_patching": "experiments/jobs/canonical_subspace_patching.py",
    "crt_choice_margins": "experiments/jobs/crt_choice_margins.py",
    "crt_text_responses": "experiments/jobs/crt_text_responses.py",
    "cross_layer_siblings": "experiments/jobs/cross_layer_siblings.py",
    "feature_diagnostics": "experiments/jobs/feature_diagnostics.py",
    "feature_falsification": "experiments/jobs/feature_falsification.py",
    "feature_modules": "experiments/jobs/feature_modules.py",
    "jacobian_lens_crt": "experiments/jobs/jacobian_lens_crt.py",
    "jlens_taxonomy_transfer": "experiments/jobs/jlens_taxonomy_transfer.py",
    "jlens_dataset_sweep": "experiments/jobs/jlens_dataset_sweep.py",
    "jlens_token_map": "experiments/jobs/jlens_token_map.py",
    "jlens_guided_steering": "experiments/jobs/jlens_guided_steering.py",
    "jlens_direct_steering": "experiments/jobs/jlens_direct_steering.py",
    "jlens_token_patching": "experiments/jobs/jlens_token_patching.py",
    "jlens_window_patching": "experiments/jobs/jlens_window_patching.py",
    "multisite_ablation": "experiments/jobs/multisite_ablation.py",
    "reasoning_trajectory": "experiments/jobs/reasoning_trajectory.py",
    "residual_direction_transfer": "experiments/jobs/residual_direction_transfer.py",
    "residual_direction_token_controls": ("experiments/jobs/residual_direction_token_controls.py"),
    "research_experiments": "experiments/jobs/research_experiments.py",
    "retrieval_direction": "experiments/jobs/retrieval_direction.py",
    "semantic_token_patching": "experiments/jobs/semantic_token_patching.py",
    "taxonomy_sae_probe": "experiments/jobs/taxonomy_sae_probe.py",
}
HARDWARE_RE = re.compile(r"\bHardware:\s*([^|]+)", re.IGNORECASE)
JOB_FAILURE_RE = re.compile(r"\bJOB_FAILED\s+returncode\s*=\s*(-?\d+)\b")
SUMMARY_REQUIRED_JOBS = {
    "trap_readability_behavior_20261031",
    "lure_mechanism_factorial_v3_20261031",
    "lure_mechanism_search_v2_20261024",
    "lure_feature_iteration_v1",
    "lure_features_20261018",
    "jlens_generalization_v2_20261010",
    "jlens_followup_20261010",
    "jlens_generalization_final_20261010",
    "jlens_generalization_20261010",
    "layer_data_causal_screen_20261007",
    "layer_data_sae_intervention_20261007",
    "multisize_sae_transfer_20261008",
    "focused_route_phases_20261007",
    "focused_route_phases_v2_20261007",
    "targeted_opus_precedence_off_causal_20261007",
    "targeted_numeral45_fixed_bank_causal",
    "targeted_route_p02_first_decode",
    "targeted_route_first_decode_strength",
    "targeted_route_family_decode_transfer",
    "targeted_warranty_fixed_bank_causal_v2",
    "targeted_route_temporal_transfer",
    "targeted_cat_pair_sufficiency",
    "targeted_route_decode_position_causal",
    "targeted_warranty_fixed_bank_causal",
    "targeted_cat_v4_leave_one_out_v2",
    "targeted_conditional_sae_sensitivity",
    "targeted_cat_v4_leave_one_out",
    "targeted_route_temporal_causal",
    "targeted_fixed_bank_transfer_l63_v2",
    "targeted_type_bank_generic_causal_budget_v3",
    "targeted_earlier_residual_layer_grid",
    "targeted_type_bank_generic_causal_v2",
    "targeted_fixed_bank_transfer",
    "targeted_whole_clean_residual_patch",
    "targeted_type_bank_causal",
    "targeted_sae_local_jacobian",
    "targeted_type_bank_layer_causal",
    "targeted_j_guided_bank_causal",
    "targeted_type_bank_generic_causal",
    "targeted_j_guided_disc_dose",
    "greedy_cat_bank_generalization_v4",
    "greedy_cat_bank_generalization_v3",
    "targeted_reasoning_budget_followup",
    "targeted_reasoning_budget_followup_v2",
    "targeted_multimodel_behavior_v2",
    "targeted_opus_common_budget_20261007",
    "targeted_multimodel_behavior",
    "greedy_structural_numeric_screen_27b",
    "greedy_structural_numeric_screen_v2",
    "greedy_cat_component_precision",
    "greedy_structural_sae_pipeline",
    "greedy_structural_numeric_screen",
    "greedy_clean_clarification",
    "sae_cached_type_causal",
    "fixed_direction_type_transfer",
    "sae_cached_type_preflight",
    "sae_strength_precision_curve",
    "greedy_counterfactual_behavior",
    "artifact_collection_smoke",
    "sae_state_decomposition",
    "sae_causal_screen",
    "sae_group_refinement",
    "sae_type_intervention",
    "sae_output_sensitivity",
    "sae_precision_bridge",
    "sae_domain_transfer_preflight",
    "greedy_prompt_budget_cross",
    "pinned_model_loader_diagnostic",
    "cohort_reasoning_behavior",
}


# These protocols audit every remote manifest member, including cached tensors.
# A critical-JSON recovery is a useful checkpoint, not a complete experiment.
FULL_ARCHIVE_REQUIRED_JOBS = {
    "trap_readability_behavior_20261031",
    "lure_mechanism_factorial_v3_20261031",
    "lure_mechanism_search_v2_20261024",
    "lure_feature_iteration_v1",
    "lure_features_20261018",
    "jlens_followup_20261010",
    "jlens_generalization_v2_20261010",
    "jlens_generalization_final_20261010",
    "jlens_generalization_20261010",
    "layer_data_causal_screen_20261007",
    "layer_data_sae_intervention_20261007",
    "multisize_sae_transfer_20261008",
    "focused_route_phases_20261007",
    "focused_route_phases_v2_20261007",
    "targeted_opus_precedence_off_causal_20261007",
    "targeted_numeral45_fixed_bank_causal",
    "targeted_route_p02_first_decode",
    "targeted_route_first_decode_strength",
    "targeted_route_family_decode_transfer",
    "targeted_warranty_fixed_bank_causal_v2",
    "targeted_route_temporal_transfer",
    "targeted_cat_pair_sufficiency",
    "targeted_route_decode_position_causal",
    "targeted_warranty_fixed_bank_causal",
    "targeted_cat_v4_leave_one_out_v2",
    "targeted_conditional_sae_sensitivity",
    "targeted_cat_v4_leave_one_out",
    "targeted_route_temporal_causal",
    "targeted_fixed_bank_transfer_l63_v2",
    "targeted_type_bank_generic_causal_budget_v3",
    "targeted_earlier_residual_layer_grid",
    "targeted_type_bank_generic_causal_v2",
    "targeted_fixed_bank_transfer",
    "targeted_whole_clean_residual_patch",
    "targeted_type_bank_causal",
    "targeted_sae_local_jacobian",
    "targeted_type_bank_layer_causal",
    "targeted_j_guided_bank_causal",
    "targeted_type_bank_generic_causal",
    "targeted_j_guided_disc_dose",
    "greedy_cat_bank_generalization_v4",
    "greedy_cat_bank_generalization_v3",
    "targeted_reasoning_budget_followup",
    "targeted_reasoning_budget_followup_v2",
    "targeted_multimodel_behavior_v2",
    "targeted_opus_common_budget_20261007",
    "targeted_multimodel_behavior",
    "greedy_structural_numeric_screen_27b",
    "greedy_structural_numeric_screen_v2",
    "greedy_cat_component_precision",
    "greedy_structural_sae_pipeline",
    "greedy_structural_numeric_screen",
    "greedy_clean_clarification",
    "sae_cached_type_causal",
    "fixed_direction_type_transfer",
    "sae_cached_type_preflight",
    "sae_strength_precision_curve",
    "greedy_counterfactual_behavior",
    "sae_precision_bridge",
    "sae_domain_transfer_preflight",
    "greedy_prompt_budget_cross",
    "pinned_model_loader_diagnostic",
}


def repo_root() -> Path:
    result = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True)
    return Path(result.strip()).resolve()


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    timeout: float = 45.0,
) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, timeout=timeout)


def run_cmd_retry(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    attempts: int = 6,
    delay: float = 5.0,
    command_timeout: float = 45.0,
    total_timeout: float = 180.0,
) -> subprocess.CompletedProcess:
    """Run a flaky file-transfer command, retrying on non-zero exit.

    ``colab upload``/``download`` intermittently report a just-created remote
    file as "not found" right after ``colab exec`` finishes; a short retry loop
    lets the remote filesystem settle and makes the transfer reliable.
    """

    if attempts < 1 or delay < 0 or command_timeout <= 0 or total_timeout <= 0:
        raise ValueError("invalid bounded command retry policy")
    started = time.monotonic()
    result: subprocess.CompletedProcess | None = None
    for attempt in range(1, attempts + 1):
        remaining = total_timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(cmd, total_timeout)
        print(f"+ {' '.join(cmd)}  (attempt {attempt}/{attempts})", flush=True)
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd,
                check=False,
                text=True,
                timeout=min(command_timeout, remaining),
            )
        except subprocess.TimeoutExpired:
            if attempt >= attempts:
                raise
            result = subprocess.CompletedProcess(cmd, 124)
        if result.returncode == 0:
            return result
        if attempt < attempts:
            print(
                f"  command failed (exit {result.returncode}); retrying in {delay:.0f}s",
                flush=True,
            )
            remaining = total_timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(cmd, total_timeout)
            time.sleep(min(delay, remaining))
    raise subprocess.CalledProcessError(result.returncode if result else 1, cmd)


def run_cmd_tee(cmd: list[str], *, output_path: Path) -> subprocess.CompletedProcess:
    """Keep remote output visible and capture failure markers despite Colab's exit status."""
    print("+ " + " ".join(cmd), flush=True)
    tail: deque[str] = deque(maxlen=4096)
    with output_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            tail.append(line)
        returncode = process.wait()
    return subprocess.CompletedProcess(cmd, returncode, stdout="".join(tail))


def validate_remote_completion(
    job: str,
    artifacts: Path,
    *,
    exec_returncode: int,
    exec_output: str,
) -> None:
    """Colab may report success even when IPython caught the job's SystemExit."""
    failed_codes = [int(match) for match in JOB_FAILURE_RE.findall(exec_output) if int(match) != 0]
    if exec_returncode != 0 or failed_codes:
        raise RuntimeError(
            f"remote job {job!r} failed (CLI returncode={exec_returncode}, "
            f"JOB_FAILED={failed_codes}); inspect collected artifacts/job.log"
        )
    if job not in SUMMARY_REQUIRED_JOBS:
        return
    path = artifacts / "summary.json"
    if not path.is_file():
        raise RuntimeError(f"remote job {job!r} has no completed summary.json; inspect {artifacts}")
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"remote job {job!r} has unreadable summary.json: {exc}") from exc
    if not isinstance(summary, dict) or not summary:
        raise RuntimeError(f"remote job {job!r} has an invalid completed summary.json")
    if summary.get("identity_mismatches"):
        raise RuntimeError(f"remote job {job!r} failed its identity control")
    progress_path = artifacts / "progress.json"
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        # This dated pilot preserves the final scientific phase in `stage` and
        # records completion separately in `status`. Do not rewrite its sealed
        # GPU source/outputs, or weaken the completion contract of older jobs.
        dated_development_complete = (
            job in {"jlens_generalization_20261010", "jlens_generalization_v2_20261010"}
            and summary.get("status") == "completed_development_FINAL_TEST_sealed"
            and progress.get("status") == summary["status"]
            and summary.get("failure") is None and progress.get("failure") is None
            and summary.get("FINAL_TEST_opened") is False
            and progress.get("FINAL_TEST_opened") is False
            and summary.get("n_cases") == 66 and progress.get("n_cases") == 66
            and summary.get("development_baseline", {}).get("generated") == 66
            and progress.get("development_baseline", {}).get("generated") == 66
            and summary.get("identity_check_count", 0) >= 3
        )
        if progress.get("stage") != "complete" and not dated_development_complete:
            raise RuntimeError(
                f"remote job {job!r} left incomplete progress: {progress.get('stage')!r}"
            )


def check_colab_cli() -> None:
    if shutil.which("colab") is None:
        raise SystemExit(
            "Could not find `colab`. Install it in WSL with "
            "`uv tool install google-colab-cli` or `pipx install google-colab-cli`."
        )


def git_value(args: list[str], root: Path) -> str:
    try:
        return subprocess.check_output(
            [
                "git",
                "-c",
                "filter.nbstripout.clean=cat",
                "-c",
                "filter.nbstripout.smudge=cat",
                "-c",
                "filter.nbstripout.required=false",
                *args,
            ],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def resolve_configs(path: Path) -> list[Path]:
    config = load_toml(path)
    suite = config.get("suite")
    if not isinstance(suite, dict):
        return [path]
    raw_configs = suite.get("configs")
    if not isinstance(raw_configs, list) or not all(isinstance(item, str) for item in raw_configs):
        raise ValueError("[suite].configs must be a list of config paths")
    base = path.parent
    return [
        (base / item).resolve() if not Path(item).is_absolute() else Path(item)
        for item in raw_configs
    ]


def session_hardware(status_output: str) -> str | None:
    match = HARDWARE_RE.search(status_output)
    return match.group(1).strip().upper() if match else None


def requested_hardware(gpu: str | None, tpu: str | None) -> str:
    return (gpu or tpu or "CPU").upper()


def local_session_status_command(session: str) -> list[str]:
    """Read one cached record; CLI status synchronizes and prunes other records.

    This is deliberately local metadata, not a claim of remote kernel health.
    The supervising controller probes the exact remote kernel before dispatch.
    Use the CLI's Python interpreter so its StateStore is available.
    """
    command = _kernel_health_command(session, 10)
    command[-1] = """\
import sys
from colab_cli.state import StateStore
state = StateStore().get(@SESSION@)
if state is None or state.name != @SESSION@:
    print('Session not found')
    sys.exit(1)
hardware = str(state.accelerator).upper()
if hardware == 'NONE':
    hardware = 'CPU'
print('Hardware: ' + hardware + ' | Local Status: ' + ('BUSY' if state.running else 'IDLE'))
""".replace("@SESSION@", repr(session))
    return command


def ensure_session(
    session: str,
    gpu: str | None,
    tpu: str | None,
    *,
    allocation_attempts: int,
    allocation_retry_delay: float,
) -> None:
    cmd = local_session_status_command(session)
    print(f"+ read-only local session metadata -s {session}", flush=True)
    status = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=15,
    )
    if status.stdout:
        print(status.stdout, end="" if status.stdout.endswith("\n") else "\n", flush=True)
    if status.returncode == 0 and "not found" not in status.stdout.lower():
        actual = session_hardware(status.stdout)
        requested = requested_hardware(gpu, tpu)
        if actual == requested:
            return
        print(
            f"[launch] session {session!r} has {actual or 'unknown hardware'}, "
            f"but this run requires {requested}; replacing the session.",
            flush=True,
        )
        run_cmd(["colab", "stop", "-s", session])

    cmd = ["colab", "new", "-s", session]
    if gpu:
        cmd.extend(["--gpu", gpu])
    if tpu:
        cmd.extend(["--tpu", tpu])
    result: subprocess.CompletedProcess | None = None
    for attempt in range(1, allocation_attempts + 1):
        print(
            f"+ {' '.join(cmd)}  (allocation attempt {attempt}/{allocation_attempts})",
            flush=True,
        )
        result = subprocess.run(cmd, check=False, text=True)
        if result.returncode == 0:
            return
        if attempt < allocation_attempts:
            print(
                f"[launch] accelerator allocation failed (exit {result.returncode}); "
                f"retrying in {allocation_retry_delay:.0f}s",
                flush=True,
            )
            time.sleep(allocation_retry_delay)
    raise subprocess.CalledProcessError(result.returncode if result else 1, cmd)


def write_local_manifest(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.05 * 2**attempt, 0.5))


def collect_existing_run(
    run_dir: Path,
    *,
    session: str,
    total_timeout: float = 600.0,
    command_timeout: float = 45.0,
    kernel_full_archive: bool = False,
    kernel_only: bool = False,
    kernel_chunk_bytes: int = 196608,
    max_archive_bytes: int = 512 * 1024 * 1024,
) -> Path:
    """Recover existing outputs, without creating/stopping a VM or running a model."""
    manifest = json.loads((run_dir / "launcher_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("session") != session:
        raise ValueError("collect-only requires the exact session from launcher_manifest.json")
    payload = manifest["payload"]
    name = payload["run_name"]
    remote_root = str(payload["remote_output_root"]).rstrip("/")
    exec_path = run_dir / "exec_status.json"
    exec_status = json.loads(exec_path.read_text(encoding="utf-8")) if exec_path.is_file() else {}
    compute_status = (
        "failed"
        if exec_status.get("returncode", 0) or exec_status.get("failure_codes")
        else "completed_log_only"
        if exec_status.get("done_marker_seen")
        else "unknown"
    )
    status: dict[str, Any] = {
        "status": "collecting",
        "compute_status": compute_status,
        "session": session,
        "run_dir": str(run_dir),
        "remote_run_dir": f"{remote_root}/{name}",
        "failure_kind": None,
        "model_reexecuted": False,
    }
    collector = ArtifactCollector(
        run_dir=run_dir,
        session=session,
        remote_run_dir=f"{remote_root}/{name}",
        remote_archives=(f"{remote_root}/{name}.zip", f"/content/{name}_artifacts.zip"),
        policy=CollectionPolicy(
            command_timeout=command_timeout,
            total_timeout=total_timeout,
            kernel_full_archive=(
                kernel_full_archive or payload.get("job") in FULL_ARCHIVE_REQUIRED_JOBS
            ),
            kernel_only=kernel_only,
            chunk_bytes=kernel_chunk_bytes,
            max_archive_bytes=max_archive_bytes,
        ),
        expected_sha256=exec_status.get("archive_sha256"),
    )
    try:
        write_local_manifest(run_dir / "collection_status.json", status)
        result = collector.collect()
        if payload.get("job") in FULL_ARCHIVE_REQUIRED_JOBS and result.get("scope") != "full":
            raise ValueError("Full archive required; retain the VM and retry retrieval only")
        # Validate in a unique staging directory. A bad JSON/hash/count receipt
        # cannot corrupt an earlier verified archive or artifact directory.
        staging = run_dir / (".artifacts-staging-" + str(os.getpid()) + "-" + str(time.time_ns()))
        unpack_archive(Path(result["archive"]), staging)
        receipt = json_collection_receipt(staging, result.get("members", []))
        result["receipt"] = receipt
        target = run_dir / "artifacts"
        backup = run_dir / (".artifacts-previous-" + str(time.time_ns()))
        candidate = Path(result["archive"])
        final_archive = run_dir / "artifacts.zip"
        old_archive = run_dir / (".artifacts-previous-" + str(time.time_ns()) + ".zip")
        if candidate != final_archive and final_archive.is_file():
            shutil.copy2(final_archive, old_archive)
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(staging, target)
            if candidate != final_archive:
                os.replace(candidate, final_archive)
        except OSError:
            if backup.exists():
                if target.exists():
                    os.replace(target, staging)
                os.replace(backup, target)
            if old_archive.exists():
                os.replace(old_archive, final_archive)
            raise
        result["archive"] = str(final_archive)
        write_local_manifest(
            run_dir / "collection_receipt.json",
            {
                "transport": result["transport"],
                "scope": result["scope"],
                "archive_sha256": result["sha256"],
                "archive_bytes": result["size"],
                **receipt,
            },
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.TimeoutExpired,
        KeyError,
        TypeError,
    ) as exc:
        status.update(
            status="collection_failed",
            failure_kind="artifact_collection",
            error_class=type(exc).__name__,
            preserve_remote_session=True,
            recovery_state=(
                "needs_session_reconciliation"
                if isinstance(exc, KernelRecoveryBlocked)
                else "retry_collection_only"
            ),
            health_code=(exc.health_code if isinstance(exc, KernelRecoveryBlocked) else None),
            events=collector.events,
        )
        try:
            write_local_manifest(run_dir / "collection_status.json", status)
        except OSError:
            pass
        raise ArtifactCollectionError(
            f"artifact collection failed for {name!r}; keep session {session!r} "
            "and use --collect-only",
            run_dir=run_dir,
            metadata=status,
        ) from exc
    status.update(status="collected", events=collector.events, **result)
    try:
        write_local_manifest(run_dir / "collection_status.json", status)
    except OSError as exc:
        status.update(failure_kind="artifact_collection", preserve_remote_session=True)
        raise ArtifactCollectionError(
            "verified artifacts collected but collection status could not be saved",
            run_dir=run_dir,
            metadata=status,
        ) from exc
    # Keep original compute evidence: collection helper executions must never
    # replace the original job's completion/returncode checks.
    output_path = run_dir / "remote_exec.log"
    original_output = (
        output_path.read_text(encoding="utf-8", errors="replace") if output_path.is_file() else ""
    )
    original_output += "\n" + "\n".join(
        f"JOB_FAILED returncode={code}" for code in exec_status.get("failure_codes", [])
    )
    try:
        validate_remote_completion(
            payload["job"],
            run_dir / "artifacts",
            exec_returncode=int(exec_status.get("returncode", 0)),
            exec_output=original_output,
        )
    except RuntimeError:
        status.update(compute_status="failed_or_incomplete", failure_kind="remote_computation")
        write_local_manifest(run_dir / "collection_status.json", status)
        raise
    status.update(compute_status="validated_complete")
    try:
        write_local_manifest(run_dir / "collection_status.json", status)
    except OSError as exc:
        raise ArtifactCollectionError(
            "verified outputs remain local but completion status could not be saved",
            run_dir=run_dir,
            metadata=status,
        ) from exc
    print(
        f"[collect] verified transport={status['transport']} scope={status['scope']} "
        f"bytes={status['size']} sha256={status['sha256']} "
        f"baseline_rows={receipt['baseline_rows']} "
        f"intervention_rows={receipt['intervention_rows']}",
        flush=True,
    )
    return run_dir


def prepare_collection_smoke(
    run_dir: Path,
    *,
    session: str,
    probe_bytes: int = 262144,
) -> Path:
    """Write a tiny stdlib-only helper; this function never calls Colab."""
    import secrets

    if not 0 <= probe_bytes <= 1048576:
        raise ValueError("smoke probe must be 0..1 MiB of nonsecret dummy data")
    name = "collection_smoke_" + secrets.token_hex(8)
    remote_root = "/content/mindscopex_artifacts"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": name,
        "job": "artifact_collection_smoke",
        "remote_output_root": remote_root,
        "probe_bytes": probe_bytes,
    }
    write_local_manifest(
        run_dir / "launcher_manifest.json", {"session": session, "payload": payload}
    )
    write_local_manifest(
        run_dir / "exec_status.json",
        {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": False,
        },
    )
    helper = run_dir / "collection_smoke.py"
    helper.write_text(
        """\
import hashlib
import base64
import json
import random
import shutil
from pathlib import Path
payload = json.loads(@PAYLOAD_JSON@)
root = Path(payload["remote_output_root"])
out = root / payload["run_name"]
out.mkdir(parents=True, exist_ok=True)
rows = [{"case_id": "artifact_smoke", "correct": True, "mode": mode} for mode in (False, True)]
for name, value in {
    "baselines.json": rows,
    "summary.json": {"n_cases": 1, "n_baselines": 2, "smoke_id": payload["run_name"]},
    "progress.json": {"stage": "complete", "completed": 2, "total": 2},
    "runtime.json": {"purpose": "artifact_transfer_only", "model_loaded": False},
    "cohort.json": {
        "purpose": "nonsecret_transfer_size_probe", "dummy_bytes": payload["probe_bytes"],
        "dummy_payload": base64.b64encode(
            random.Random(20261005).randbytes(payload["probe_bytes"])
        ).decode("ascii"),
    },
}.items():
    (out / name).write_text(json.dumps(value), encoding="utf-8")
archive = Path(shutil.make_archive(str(out), "zip", str(out)))
fallback = Path("/content") / (payload["run_name"] + "_artifacts.zip")
shutil.copy2(archive, fallback)
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
print("DONE artifact collection smoke: 2 rows; no model loaded", flush=True)
print(f"REMOTE_ARTIFACT_ZIP={archive} size={archive.stat().st_size} sha256={digest}", flush=True)
""".replace("@PAYLOAD_JSON@", repr(json.dumps(payload)), 1),
        encoding="utf-8",
    )
    return helper


def launch_one(
    config_path: Path,
    *,
    root: Path,
    session: str,
    keep_session: bool,
    default_gpu: str | None,
    default_tpu: str | None,
    exec_timeout: float,
    allocation_attempts: int,
    allocation_retry_delay: float,
    dry_run: bool,
    collection_timeout: float = 600.0,
    transfer_timeout: float = 45.0,
    kernel_full_archive: bool = False,
    kernel_only: bool = False,
    kernel_chunk_bytes: int = 196608,
    max_archive_bytes: int = 512 * 1024 * 1024,
) -> Path:
    config = load_toml(config_path)
    name = run_name(config)
    job = job_name(config)
    if job not in JOB_PATHS:
        valid = ", ".join(sorted(JOB_PATHS))
        raise ValueError(f"Unknown job {job!r}; choose one of: {valid}")

    colab_cfg = table(config, "colab")
    remote_cfg = table(config, "remote")
    source = str(remote_cfg.get("source", "archive"))
    remote_repo_dir = str(remote_cfg.get("repo_dir", "/content/mindscopex_analysis"))
    remote_output_root = str(remote_cfg.get("output_root", "/content/mindscopex_artifacts"))
    remote_config_path = f"/content/{name}_config.toml"
    remote_source_archive = f"/content/{name}_source.zip"
    gpu = default_gpu if default_gpu is not None else colab_cfg.get("gpu")
    tpu = default_tpu if default_tpu is not None else colab_cfg.get("tpu")

    local_run_dir = root / "results" / "runs" / f"{timestamp()}_{name}"
    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_config = local_run_dir / "config.toml"
    shutil.copyfile(config_path, local_config)

    payload = {
        "run_name": name,
        "job": job,
        "job_path": JOB_PATHS[job],
        "source": source,
        "remote_repo_dir": remote_repo_dir,
        "remote_output_root": remote_output_root,
        "remote_config_path": remote_config_path,
        "remote_source_archive": remote_source_archive,
        "repo_url": remote_cfg.get(
            "repo_url",
            git_value(["config", "--get", "remote.origin.url"], root),
        ),
        "repo_ref": remote_cfg.get("repo_ref", git_value(["rev-parse", "HEAD"], root) or "main"),
    }

    write_local_manifest(
        local_run_dir / "launcher_manifest.json",
        {
            "config": str(config_path),
            "session": session,
            "gpu": gpu,
            "tpu": tpu,
            "keep_session": keep_session,
            "payload": payload,
            "git_commit": git_value(["rev-parse", "HEAD"], root),
            "git_status": git_value(["status", "--short"], root),
        },
    )

    bootstrap = local_run_dir / "remote_bootstrap.py"
    bootstrap.write_text(render_bootstrap(payload), encoding="utf-8")

    if source == "archive":
        if job == "trap_readability_behavior_20261031":
            required_assets = [config["probe"]["cohort_path"],
                               config["provenance"]["model_manifest_path"]]
            make_source_archive(
                root, local_run_dir / "source.zip",
                scoped_asset_directory="experiments/assets",
                required_scoped_assets=required_assets,
                asset_scope_job=job,
            )
        elif job == "lure_mechanism_factorial_v3_20261031":
            required_assets = factorial_required_assets(config, root)
            make_source_archive(
                root, local_run_dir / "source.zip",
                scoped_asset_directory="experiments/assets",
                required_scoped_assets=required_assets,
                asset_scope_job=job,
            )
        elif job in {
            "jlens_followup_20261010", "lure_features_20261018", "lure_feature_iteration_v1",
            "lure_mechanism_search_v2_20261024",
        }:
            asset_scope = "experiments/assets/jlens_followup_20261010"
            required_assets = [
                path for key in (
                    "dataset_path", "controls_path", "parent_result_path",
                    "bank_path", "bank_manifest_path", "fixed_policy_path",
                )
                if isinstance(path := config.get("probe", {}).get(key), str)
                and Path(path).is_relative_to(Path(asset_scope))
            ]
            make_source_archive(
                root, local_run_dir / "source.zip",
                scoped_asset_directory=asset_scope,
                required_scoped_assets=required_assets,
            )
        else:
            make_source_archive(root, local_run_dir / "source.zip")
    elif source != "git":
        raise ValueError(f"Unknown [remote].source={source!r}")

    if dry_run:
        print(f"Dry run prepared {local_run_dir}")
        return local_run_dir

    ensure_session(
        session,
        str(gpu) if gpu else None,
        str(tpu) if tpu else None,
        allocation_attempts=allocation_attempts,
        allocation_retry_delay=allocation_retry_delay,
    )
    run_cmd_retry(["colab", "upload", "-s", session, str(local_config), remote_config_path])
    if source == "archive":
        archive = local_run_dir / "source.zip"
        if archive.stat().st_size > CHUNK_BYTES:
            upload_source_archive(
                archive, remote_source_archive, session=session, run_dir=local_run_dir
            )
        else:
            run_cmd_retry(
                ["colab", "upload", "-s", session, str(archive), remote_source_archive]
            )
    exec_result = run_cmd_tee(
        [
            "colab",
            "exec",
            "-s",
            session,
            "--timeout",
            str(exec_timeout),
            "-f",
            str(bootstrap),
        ],
        output_path=local_run_dir / "remote_exec.log",
    )

    original_output = exec_result.stdout or ""
    digest_match = re.search(
        r"^REMOTE_ARTIFACT_ZIP=\S+ size=\d+ sha256=([0-9a-f]{64})$",
        original_output,
        re.MULTILINE,
    )
    write_local_manifest(
        local_run_dir / "exec_status.json",
        {
            "returncode": exec_result.returncode,
            "failure_codes": [
                int(value) for value in JOB_FAILURE_RE.findall(original_output) if int(value)
            ],
            "done_marker_seen": bool(re.search(r"^DONE\b", original_output, re.MULTILINE)),
            "archive_sha256": digest_match.group(1) if digest_match else None,
        },
    )
    try:
        return collect_existing_run(
            local_run_dir,
            session=session,
            total_timeout=collection_timeout,
            command_timeout=transfer_timeout,
            kernel_full_archive=kernel_full_archive,
            kernel_only=kernel_only,
            kernel_chunk_bytes=kernel_chunk_bytes,
            max_archive_bytes=max_archive_bytes,
        )
    finally:
        # Diagnostic export is best-effort and bounded; it must not turn a
        # verified collection into a failed model run.
        for suffix in ("md", "jsonl"):
            try:
                run_cmd(
                    [
                        "colab",
                        "log",
                        "-s",
                        session,
                        "-o",
                        str(local_run_dir / f"colab_log.{suffix}"),
                    ],
                    check=False,
                    timeout=transfer_timeout,
                )
            except (OSError, subprocess.TimeoutExpired):
                print(f"[collect] diagnostic log export timed out/failed ({suffix})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_or_suite", type=Path, nargs="?")
    parser.add_argument("--collect-only", type=Path, metavar="RUN_DIR")
    parser.add_argument("--prepare-collection-smoke", type=Path, metavar="RUN_DIR")
    parser.add_argument("--smoke-probe-bytes", type=int, default=262144)
    parser.add_argument("--session", "-s", default="mindscopex")
    parser.add_argument("--gpu", "-g", default=None)
    parser.add_argument("--tpu", default=None)
    parser.add_argument("--keep", action="store_true", help="Leave the Colab VM running.")
    parser.add_argument("--collection-timeout", type=float, default=600.0)
    parser.add_argument("--transfer-timeout", type=float, default=45.0)
    parser.add_argument(
        "--kernel-only", action="store_true", help="Force verified kernel recovery."
    )
    parser.add_argument("--kernel-chunk-bytes", type=int, default=196608)
    parser.add_argument("--max-archive-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument(
        "--kernel-full-archive",
        action="store_true",
        help="After Contents API failure, try full-ZIP kernel recovery before critical JSON.",
    )
    parser.add_argument(
        "--exec-timeout",
        default=3600.0,
        type=float,
        help="Seconds to wait for `colab exec` to finish.",
    )
    parser.add_argument(
        "--allocation-attempts",
        default=6,
        type=int,
        help="Attempts to allocate the requested Colab accelerator.",
    )
    parser.add_argument(
        "--allocation-retry-delay",
        default=30.0,
        type=float,
        help="Seconds between Colab accelerator allocation attempts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare files but do not call Colab.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help=(
            "In a suite, keep going to the next config if one fails "
            "(log it, reset the session, and continue instead of aborting)."
        ),
    )
    args = parser.parse_args()
    if args.allocation_attempts < 1:
        parser.error("--allocation-attempts must be at least 1")
    if args.allocation_retry_delay < 0:
        parser.error("--allocation-retry-delay must be non-negative")
    if args.collection_timeout <= 0 or args.transfer_timeout <= 0:
        parser.error("collection and transfer timeouts must be positive")
    if not 1 <= args.kernel_chunk_bytes <= 262144:
        parser.error("--kernel-chunk-bytes must be 1..262144")
    if args.max_archive_bytes <= 0:
        parser.error("--max-archive-bytes must be positive")
    if (
        sum(
            bool(item)
            for item in (args.config_or_suite, args.collect_only, args.prepare_collection_smoke)
        )
        != 1
    ):
        parser.error("provide a config/suite, --collect-only, or --prepare-collection-smoke")
    if args.prepare_collection_smoke:
        helper = prepare_collection_smoke(
            args.prepare_collection_smoke.resolve(),
            session=args.session,
            probe_bytes=args.smoke_probe_bytes,
        )
        print(f"Prepared collection smoke helper (not executed): {helper}")
        return
    if args.collect_only:
        if args.dry_run:
            parser.error("--collect-only does not support --dry-run")
        check_colab_cli()
        try:
            path = collect_existing_run(
                args.collect_only.resolve(),
                session=args.session,
                total_timeout=args.collection_timeout,
                command_timeout=args.transfer_timeout,
                kernel_full_archive=args.kernel_full_archive,
                kernel_only=args.kernel_only,
                kernel_chunk_bytes=args.kernel_chunk_bytes,
                max_archive_bytes=args.max_archive_bytes,
            )
        except ArtifactCollectionError as exc:
            print(
                f"[collect] collection-only retry needed: {exc}; run_dir={exc.run_dir}", flush=True
            )
            raise SystemExit(COLLECTION_EXIT_CODE) from None
        print(f"Prepared runs:\n- {path}")
        return

    root = repo_root()
    configs = resolve_configs(args.config_or_suite.resolve())
    if not args.dry_run:
        check_colab_cli()

    launched: list[Path] = []
    failed: list[str] = []
    preserve_after_collection_error = False
    try:
        for config_path in configs:
            try:
                launched.append(
                    launch_one(
                        config_path,
                        root=root,
                        session=args.session,
                        keep_session=args.keep,
                        default_gpu=args.gpu,
                        default_tpu=args.tpu,
                        exec_timeout=args.exec_timeout,
                        allocation_attempts=args.allocation_attempts,
                        allocation_retry_delay=args.allocation_retry_delay,
                        dry_run=args.dry_run,
                        collection_timeout=args.collection_timeout,
                        transfer_timeout=args.transfer_timeout,
                        kernel_full_archive=args.kernel_full_archive,
                        kernel_only=args.kernel_only,
                        kernel_chunk_bytes=args.kernel_chunk_bytes,
                        max_archive_bytes=args.max_archive_bytes,
                    )
                )
            except ArtifactCollectionError as exc:
                preserve_after_collection_error = True
                print(f"[collect] preserve session; retry --collect-only {exc.run_dir}", flush=True)
                raise SystemExit(COLLECTION_EXIT_CODE) from None
            except Exception as exc:  # noqa: BLE001
                if not args.continue_on_error:
                    raise
                print(f"[launch] config {config_path.name} failed: {exc}", flush=True)
                print("[launch] --continue-on-error: resetting session, moving on", flush=True)
                failed.append(config_path.name)
                if not args.dry_run:
                    # Drop the (possibly dead) session so the next config gets a fresh VM.
                    run_cmd(["colab", "stop", "-s", args.session], check=False)
    finally:
        if not args.keep and not args.dry_run and not preserve_after_collection_error:
            run_cmd(["colab", "stop", "-s", args.session], check=False)

    print("Prepared runs:")
    for path in launched:
        print(f"- {path}")
    if failed:
        print("Failed configs (see per-run dirs / streamed log):")
        for name in failed:
            print(f"- {name}")


if __name__ == "__main__":
    main()
