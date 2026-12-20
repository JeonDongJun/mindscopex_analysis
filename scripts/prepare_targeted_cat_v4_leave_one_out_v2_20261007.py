"""LOFO v2: sealed remote inputs, fresh native source FULL on prepare/completion."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tomllib
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_cat_v4_leave_one_out_v2 as science  # noqa: E402
from scripts import prepare_targeted_cat_v4_leave_one_out_20261007 as frozen  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_cat_v4_leave_one_out_v2.py"
SCRIPT_PATH = "scripts/prepare_targeted_cat_v4_leave_one_out_v2_20261007.py"
SOURCE_CLOSURE = (*frozen.SOURCE_CLOSURE, JOB_PATH, SCRIPT_PATH)
FROZEN_HELPER_SHA = "869a587c4c07ac2ab85e76bb25e84f6acd8421699e00cb90a31b156140fbe97c"
ORIGINAL_ASSET_SHA = "fc8e640b776b1b6b3f95ba10e15647f90d660509c2d0d5830181aa86a7cf801a"
ORIGINAL_ANCHOR_SHA = "489a09a00600778c7fdd6f3ffd4b2264f36e0ddf72fc2f4a1946c32eba4da107"
TRANSPORT = "sealed_remote_static_native_full_prepare_and_completion_v2"
REQUIRED = frozen.REQUIRED
encoded, digest = frozen.encoded, frozen.digest
save_fixed = frozen.save_fixed


def verify_support(root=ROOT):
    root = Path(root)
    for path, expected in (
        (frozen.JOB_PATH, science.FROZEN_DRIVER_SHA),
        (frozen.SCRIPT_PATH, FROZEN_HELPER_SHA),
    ):
        if digest((root / path).read_bytes()) != expected:
            raise ValueError("Frozen_original_LOFO_sources_changed")


def transport_asset(original, *, root=ROOT):
    if digest(encoded(original)) != ORIGINAL_ASSET_SHA:
        raise ValueError("Exact_prepared_original_LOFO_asset_required")
    closure = {p: digest((Path(root) / p).read_bytes()) for p in SOURCE_CLOSURE}
    stem = digest(encoded({"original": ORIGINAL_ASSET_SHA, "source_code_sha256": closure}))[:12]
    return {
        **original,
        "run_name": science.PREFIX + stem,
        "source_code_sha256": closure,
        "transport_protocol": TRANSPORT,
        "original_prepared_asset": original,
        "original_prepared_asset_sha256": ORIGINAL_ASSET_SHA,
        "original_anchor_sha256": ORIGINAL_ANCHOR_SHA,
        "remote_source_FULL_reaudit_performed": False,
        "native_source_FULL_required_at_prepare_and_completion": True,
        "original_failed_transport_not_overwritten": True,
    }


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = frozen.config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config["run"]["job"] = science.JOB
    config["provenance"]["transport_protocol"] = TRANSPORT
    return config


def validate_static(asset, anchors, *, root=ROOT):
    """No results/runs access, full SAE load, source collector, or model inference."""
    verify_support(root)
    original = asset.get("original_prepared_asset")
    expected = transport_asset(original, root=root)
    if not frozen.science.v4.typed_equal(asset, expected):
        raise ValueError("Exact_v2_sealed_transport_projection_required")
    if set(anchors) != {
        "states",
        "directions",
        "RD_directions",
        "encoding_reference_case_ids",
        "encoding_reference_states",
        "archive_posts",
    }:
        raise ValueError("Exact_original_own_states_and_14row_anchor_inventory_required")
    if set(anchors["states"]) != set(frozen.science.v4.CASE_IDS):
        raise ValueError("All_four_original_recipient_own_h0_required")
    for state in anchors["states"].values():
        frozen.science.v4.checked_vector(state, torch.bfloat16)
    if set(anchors["directions"]) != set(frozen.science.FEATURES):
        raise ValueError("All24_original_decoder_directions_required")
    for direction in anchors["directions"].values():
        frozen.science.v4.checked_vector(direction, torch.float32)
    posts, geometry = frozen.science.make_posts(
        anchors["states"][frozen.science.TRAP],
        frozen.science.own_sparse(asset, frozen.science.TRAP),
        anchors["directions"],
        anchors["RD_directions"],
    )
    plan = frozen.science.scheduling_plan(asset["cases"], posts, geometry, anchors["archive_posts"])
    if not frozen.science.v4.typed_equal(plan, asset["planned_execution"]):
        raise ValueError("Exact_original_127_prospective_physical_schedule_required")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    """Generation boundary: byte-pinned transported inputs, not native history."""
    root = Path(root)
    p = config["provenance"]
    asset_raw = (root / p["cohort_path"]).read_bytes()
    anchor_raw = (root / p["anchor_path"]).read_bytes()
    if (
        digest(asset_raw) != p["cohort_sha256"]
        or digest(anchor_raw) != p["anchor_sha256"]
        or digest(anchor_raw) != ORIGINAL_ANCHOR_SHA
    ):
        raise ValueError("Exact_transport_asset_and_original_anchor_bytes_required")
    asset = json.loads(asset_raw)
    anchors = torch.load(io.BytesIO(anchor_raw), weights_only=True, map_location="cpu")
    if not frozen.science.v4.typed_equal(
        config, config_for(asset, p["cohort_path"], asset_raw, p["anchor_path"], anchor_raw)
    ):
        raise ValueError("Exact_original_native_OFF64_generation_and_v2_transport_required")
    return validate_static(asset, anchors, root=root)


def verify_native_source(asset, anchors, *, root=ROOT):
    """Prepare/completion ONLY: rerun the unchanged source audit on native files."""
    original_files, _, original = frozen.build_inputs(root=root)
    if digest(encoded(original)) != ORIGINAL_ASSET_SHA or not frozen.science.v4.typed_equal(
        original, asset["original_prepared_asset"]
    ):
        raise ValueError("Fresh_original_v4_FULL_source_authority_required")
    old_path = "experiments/assets/" + original["run_name"] + ".pt"
    original_anchors = torch.load(
        io.BytesIO(original_files[old_path]), weights_only=True, map_location="cpu"
    )
    if digest(original_files[old_path]) != ORIGINAL_ANCHOR_SHA or not frozen.tensor_tree_equal(
        original_anchors, anchors
    ):
        raise ValueError("Fresh_native_original_v4_anchors_required")
    return True


def build_inputs(*, root=ROOT):
    root = Path(root).resolve()
    verify_support(root)
    old_files, _, original = frozen.build_inputs(root=root)
    asset = transport_asset(original, root=root)
    old_pt = "experiments/assets/" + original["run_name"] + ".pt"
    anchor_raw = old_files[old_pt]
    if digest(anchor_raw) != ORIGINAL_ANCHOR_SHA:
        raise ValueError("Original_prepared_anchor_SHA_changed")
    raw = encoded(asset)
    anchors = torch.load(io.BytesIO(anchor_raw), weights_only=True, map_location="cpu")
    validate_static(asset, anchors, root=root)
    name = asset["run_name"]
    ap, pp, cp = (
        "experiments/assets/" + name + ".json",
        "experiments/assets/" + name + ".pt",
        "experiments/configs/" + name + ".toml",
    )
    config = config_for(asset, ap, raw, pp, anchor_raw)
    files = {ap: raw, pp: anchor_raw, cp: frozen.render_toml(config).encode()}
    entry = frozen.job(name, cp, science.LIMIT, timeout=5400, dependencies=[])
    entry.update(
        evaluation_role=science.ROLE,
        expected_unique_inputs=4,
        independent_causal_inputs=1,
        expected_condition_slots=127,
        expected_actual_current_generations=121,
        feature_selection_allowed=False,
        independent_final_validation=False,
        transport_protocol=TRANSPORT,
        min_remaining_seconds=600,
        max_attempts=1,
        analysis=[
            {
                "argv": [frozen.original.NATIVE_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 900,
            }
        ],
    )
    return files, [entry], asset


def audit_run(run, *, root=ROOT):
    """All frozen physical/native gates, plus new completion/source attestation."""
    run, root = Path(run).resolve(), Path(root).resolve()

    def native_load(config, *, root=root):
        asset, anchors = load_inputs(config, root=root)
        verify_native_source(asset, anchors, root=root)
        return asset, anchors

    namespace = {**vars(frozen), "load_inputs": native_load}
    original_audit = FunctionType(
        frozen.audit_run.__code__,
        namespace,
        frozen.audit_run.__name__,
        frozen.audit_run.__defaults__,
        frozen.audit_run.__closure__,
    )
    original_audit.__kwdefaults__ = dict(frozen.audit_run.__kwdefaults__ or {})
    proof = original_audit(run, root=root)
    values, hashes, receipt = frozen.verify_full_bundle(run, REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset = values["original_cohort.json"]
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("job") != science.JOB
        or manifest.get("run_name") != asset["run_name"]
        or not frozen.science.v4.typed_equal(manifest.get("job_returncode"), 0)
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Exact_actual_v2_LOFO_job_identity_required")
    marker = (
        f"DONE native cat-v4 LOFO24: {len(values['response_ledger.json'])} collected conditions"
    )
    log = (run / "artifacts/job.log").read_text(encoding="utf8")
    if re.search("^" + re.escape(marker) + "$", log, re.M) is None:
        raise ValueError("Exact_native_v2_LOFO_DONE_required")
    return {
        **proof,
        "status": "verified_FULL_native_cat_v4_prospective_LOFO24_transport_v2",
        "transport_protocol": TRANSPORT,
        "native_original_source_FULL_reaudited_at_completion": True,
        "remote_source_FULL_reaudit_claimed": False,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "exact_manifest_and_DONE_verified": True,
        "original_transport_failure_overwritten": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.analyze_run:
        proof = audit_run(args.analyze_run)
        save_fixed(args.analyze_run / "analysis.json", encoded(proof))
        print(json.dumps(proof, ensure_ascii=False))
        return
    files, jobs, asset = build_inputs()
    proposal = "experiments/plans/" + asset["run_name"] + ".json"
    result = {
        "version": 1,
        "jobs": jobs,
        "GPU_calls": 0,
        "queue_writes": 0,
        "transport_protocol": TRANSPORT,
        "logical_slots": 127,
        "actual_current_generations": 121,
        "archived_references": 4,
        "exact_aliases": 2,
    }
    if args.prepare:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal, encoded(result))
    print(
        json.dumps(
            {**result, "prepared": args.prepare, "proposal": proposal, "files": list(files)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
