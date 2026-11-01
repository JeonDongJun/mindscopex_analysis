"""Startup-only v2: reuse every frozen v1 scientific definition unchanged."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen as science  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor, write_json  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402

JOB = "greedy_structural_numeric_screen_v2"
PREFIX = "research_20261006_greedy_9b_structural_numeric_screen_v2"
ROLE = science.ROLE
ASSET_PATH = science.ASSET_PATH
MAIN_SYSTEM = science.MAIN_SYSTEM
RUNTIME_SUFFIX = science.RUNTIME_SUFFIX
TEMPLATES = science.TEMPLATES
HELDOUT = science.HELDOUT
SPLIT_RECIPE = science.SPLIT_RECIPE
LIMITATION = science.LIMITATION
PARAMETERS = science.PARAMETERS
number = science.number
shortest_path = science.shortest_path
bridge_reference = science.bridge_reference
scenario = science.scenario
reference = science.reference
clock = science.clock
wording = science.wording
hypothesized_foil = science.hypothesized_foil
dataset = science.dataset
asset_bytes = science.asset_bytes
chunk_cases = science.chunk_cases

SCIENCE_JOB_PATH = "experiments/jobs/greedy_structural_numeric_screen.py"
SCIENCE_BUILDER_PATH = "scripts/append_greedy_structural_numeric_screen_20261006.py"
BOOTSTRAP_PATH = "experiments/runners/remote_bootstrap.py"
SCIENCE_JOB_SHA = "a9899ddd27b44edf5f511c13f86427770588b63762b7c133292a7310dd8c886c"
SCIENCE_BUILDER_SHA = "cb1216bf751d847a8e570c0441144b117e3438f73c6412347e31839a406217fd"
BOOTSTRAP_SHA = "5b47e00ab7459ce3022e73d77ae97546a98ff4ea83ec24426d139b1cbaa14f12"
EMPTY_SHA = hashlib.sha256(b"").hexdigest()
STARTUP_CONTRACT = {
    "revision_scope": "startup_directory_only",
    "allowed_preexisting_regular_files": ["job.log"],
    "allowed_preexisting_files": [{"name": "job.log", "size_bytes": 0, "sha256": EMPTY_SHA}],
    "empty_directory_allowed": True,
    "existing_scientific_checkpoint_reuse_allowed": False,
    "original_scientific_definitions_reused_exactly": True,
    "scientific_recipe_changed": False,
    "source_bootstrap_sha256": BOOTSTRAP_SHA,
}


def validate_startup_directory(destination):
    """Bootstrap opens only an empty job.log before starting the child job."""
    destination = Path(destination)
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("Regular_startup_directory_required")
    files = []
    for entry in sorted(destination.iterdir(), key=lambda p: p.name):
        before = entry.lstat()
        if entry.name != "job.log" or not stat.S_ISREG(before.st_mode) or entry.is_symlink():
            raise ValueError("Existing_structural_checkpoint_overwrite_forbidden")
        raw = entry.read_bytes()
        after = entry.lstat()
        if (
            (before.st_dev, before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns)
            or len(raw) != 0
            or before.st_size != 0
            or hashlib.sha256(raw).hexdigest() != EMPTY_SHA
        ):
            raise ValueError("Bootstrap_initial_job_log_must_be_exact_empty_regular_file")
        files.append({"name": "job.log", "size_bytes": 0, "sha256": EMPTY_SHA})
    return {
        "schema_version": 1,
        "status": "validated_initial_bootstrap_directory",
        "contract": STARTUP_CONTRACT,
        "preexisting_files": files,
        "existing_scientific_checkpoint_reused": False,
    }


def validate_startup_receipt(receipt):
    expected = {
        "schema_version": 1,
        "status": "validated_initial_bootstrap_directory",
        "contract": STARTUP_CONTRACT,
        "preexisting_files": receipt.get("preexisting_files") if type(receipt) is dict else None,
        "existing_scientific_checkpoint_reused": False,
    }
    allowed = [[], [{"name": "job.log", "size_bytes": 0, "sha256": EMPTY_SHA}]]
    if not native.typed_equal(receipt, expected) or not any(
        native.typed_equal(receipt["preexisting_files"], candidate) for candidate in allowed
    ):
        raise ValueError("Exact_startup_only_receipt_required")
    return True


def summary(rows, cases, *, complete=False):
    result = science.summary(rows, cases, complete=complete)
    result["job"] = JOB
    return result


def run(config_path, output_root):
    from scripts import append_greedy_structural_numeric_screen_v2_20261006 as builder

    config = load_toml(config_path)
    chunk = config["probe"]["chunk"]
    expected = builder.config_recipe(chunk, ROOT)
    if not native.typed_equal(config, expected):
        raise ValueError("Fixed_structural_screen_config_mismatch")
    validated = validate_provenance_assets(config, ROOT)
    raw = (ROOT / ASSET_PATH).read_bytes()
    if raw != asset_bytes():
        raise ValueError("Frozen_structural_96_case_asset_mismatch")
    cases = chunk_cases(json.loads(raw), chunk)
    name = config["run"]["name"]
    destination = Path(output_root) / name
    destination.mkdir(parents=True, exist_ok=True)
    startup = validate_startup_directory(destination)
    write_json(destination / "startup_validation.json", startup)
    rows, states, prompt_ids = [], {}, {}
    started, stage = time.perf_counter(), "verified_model_load"
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", json.loads(raw))
    write_json(destination / "case_metadata.json", cases)
    write_json(destination / "provenance_validation.json", validated)

    def publish(complete=False, failure=None):
        write_json(destination / "baselines.json", rows)
        write_json(destination / "responses.json", [])
        write_json(destination / "prompt_token_ids.json", prompt_ids)
        save_tensor(states, destination / "off_prefill_states.pt")
        result = summary(rows, cases, complete=complete)
        if failure:
            result.update(
                status="failed_structural_numeric_screen",
                failure_stage=stage,
                failure_reason_code=failure,
            )
        write_json(destination / "summary.json", result)
        write_json(
            destination / "progress.json",
            {
                "stage": "complete" if complete else stage,
                "completed": len(rows),
                "total": 64,
                "complete": complete,
                "failed": failure is not None,
                "n_baselines": len(rows),
                "n_responses": 0,
                "off_captured_cases": len(states),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )

    publish()
    try:
        from mindscopex_analysis.pinned_qwen35_9b import load_verified_model

        model, processor, proof = load_verified_model(
            config, receipt_path=destination / "model_proof.json"
        )
        native.require_model_proof(model, proof)
        write_json(destination / "model_proof.json", proof)
        write_json(destination / "runtime.json", builder.runtime_recipe(config, proof))
        for thinking in (False, True):
            stage = "ON_behavior" if thinking else "OFF_four_layer_capture"
            for case in cases:
                row, captured = native.generate_case(model, processor, case, thinking)
                rows.append(row)
                prompt_ids[case["case_id"] + ("::ON" if thinking else "::OFF")] = row[
                    "prompt_token_ids"
                ]
                if not thinking:
                    if set(captured) != set(native.LAYERS):
                        raise ValueError("All_four_actual_OFF_layers_required")
                    states[case["case_id"]] = captured
                publish()
        if len(rows) != 64 or len(states) != 32:
            raise ValueError("Full_structural_chunk_matrix_required")
        publish(complete=True)
        print(
            "DONE structural numeric screen: 64 actual generations; 32 OFF four-layer captures",
            flush=True,
        )
    except Exception as exc:
        publish(failure="Structural_screen_failed_" + stage + "_" + type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="/content/mindscopex_artifacts")
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
