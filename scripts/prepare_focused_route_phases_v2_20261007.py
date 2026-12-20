"""Seal the unchanged route12/bank evidence under a new two-timing protocol."""

from __future__ import annotations

import argparse
import ast
import copy
import inspect
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import focused_route_phases_v2_20261007 as science  # noqa: E402
from scripts import prepare_targeted_route_family_decode_transfer_20261007 as old  # noqa: E402

JOB_PATH = "experiments/jobs/focused_route_phases_v2_20261007.py"
SCRIPT_PATH = "scripts/prepare_focused_route_phases_v2_20261007.py"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *old.SOURCE_CLOSURE)))
RECIPIENT = "results/runs/20261007-061541_targeted_20261007_routefactorial12_27b_c01"
OLD_QUEUE = "experiments/queues/targeted_validation_20261007.json"
OLD_STATE = "/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json"
STATUS = "verified_FULL_fixed_route12_K24_two_timing_exploratory"
typed_equal, core, encoded, digest = old.typed_equal, old.core, old.encoded, old.digest
REQUIRED, CPU_PYTHON = old.REQUIRED, old.CPU_PYTHON
verify_baseline, verify_identity = old.verify_baseline, old.verify_identity
verify_model_continuity = old.verify_model_continuity
verify_unmodified_prefill = old.verify_unmodified_prefill
source_builder = old.source_builder
SUPERSEDES_FAILED_JOB = "research_20261007_focused_route_phases_0a398a54c687_all12_v1"


def source_context(root=ROOT):
    root = Path(root)
    return json.loads((root / OLD_QUEUE).read_bytes()), json.loads(Path(OLD_STATE).read_bytes())


def expanded_asset(original, *, root=ROOT):
    result = copy.deepcopy(original)
    result.update(
        run_name=science.PREFIX
        + original["bank_authority"]["source_run"]["archive_sha256"][:12]
        + "_all12_v2",
        evaluation_role=science.ROLE,
        interpretation_limit=science.LIMIT,
        phases=list(science.PHASES),
        expected_condition_slots=120,
        original_protocol_asset=copy.deepcopy(original),
        original_decode_authority_modified=False,
        timing_choice_conditioned_on_original_first_digit_errors=True,
        independent_final_test=False,
        source_code_sha256={p: core.file_sha(Path(root) / p) for p in SOURCE_CLOSURE},
    )
    return result


def validate_asset(asset, anchors, *, root=ROOT):
    original = asset["original_protocol_asset"]
    old.validate_asset(original, anchors, root=root)
    if not typed_equal(asset, expanded_asset(original, root=root)):
        raise ValueError("Exact_prospective_two_timing_expansion_required")
    return asset, anchors


def config_for(asset, asset_path, raw, anchor_path, pt):
    config = old.config_for(asset["original_protocol_asset"], asset_path, raw, anchor_path, pt)
    config["run"] = {"name": asset["run_name"], "job": science.JOB}
    config["causal"].update(
        stage="same_known_family_fixed_bank_two_timing_exploration",
        phases=list(science.PHASES),
        maximum_condition_slots=120,
    )
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def load_inputs(config, *, root=ROOT):
    p = config["provenance"]
    raw, pt = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if digest(raw) != p["cohort_sha256"] or digest(pt) != p["anchor_sha256"]:
        raise ValueError("Frozen_focused_route_inputs_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)
    if not typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_focused_route_native_config_required")
    return validate_asset(asset, anchors, root=root)


def build_inputs(*, root=ROOT):
    plan, state = source_context(root)
    files, _, status = old.build_inputs(recipient_run=RECIPIENT, root=root, plan=plan, state=state)
    if status.get("proposals") != 1 or len(files) != 3:
        raise ValueError("Whole_frozen_route12_and_original_success_bank_required")
    original = json.loads(next(raw for p, raw in files.items() if p.endswith(".json")))
    anchor_raw = next(raw for p, raw in files.items() if p.endswith(".pt"))
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    asset = expanded_asset(original, root=root)
    validate_asset(asset, anchors, root=root)
    name = asset["run_name"]
    asset_path, anchor_path = (
        "experiments/assets/" + name + ".json",
        "experiments/assets/" + name + ".pt",
    )
    if (Path(root) / anchor_path).exists():
        saved = (Path(root) / anchor_path).read_bytes()
        if not old.support.tensor_tree_equal(
            torch.load(io.BytesIO(saved), map_location="cpu", weights_only=True), anchors
        ):
            raise ValueError("Existing_frozen_route_anchors_changed")
        anchor_raw = saved
    raw = encoded(asset)
    config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config_path = "experiments/configs/" + name + ".toml"
    proposed = {
        asset_path: raw,
        anchor_path: anchor_raw,
        config_path: old.support.render_toml(config).encode(),
    }
    for path, contents in proposed.items():
        if (Path(root) / path).exists() and (Path(root) / path).read_bytes() != contents:
            raise ValueError("Frozen_focused_route_inputs_immutable")
    entry = old.support.job(name, config_path, science.LIMIT, timeout=3600)
    entry.update(
        supersedes_failed_job=SUPERSEDES_FAILED_JOB,
        max_attempts=1,
        min_remaining_seconds=1200,
        expected_unique_inputs=12,
        expected_condition_slots=120,
        layer_zero_based=55,
        evaluation_role=science.ROLE,
        analysis=[
            {
                "argv": [CPU_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 1200,
            }
        ],
    )
    return (
        proposed,
        [entry],
        {
            "status": "sealed_route_phases_v2_interface_repair",
            "proposals": 1,
            "planned_conditions": 120,
            "GPU_calls": 0,
            "queue_writes": 0,
            "science_recipe_unchanged": True,
            "supersedes_failed_job": SUPERSEDES_FAILED_JOB,
        },
    )


def verify_source_link(asset, anchors, *, root=ROOT, **unused):
    plan, state = source_context(root)
    old.verify_source_link(
        asset["original_protocol_asset"], anchors, root=root, plan=plan, state=state
    )
    validate_asset(asset, anchors, root=root)
    return True


def audit_function():
    frozen = old.support.frozen
    namespace = {
        **vars(frozen),
        **vars(old),
        "ROOT": ROOT,
        "science": science,
        "load_inputs": load_inputs,
        "validate_asset": validate_asset,
        "verify_source_link": verify_source_link,
        "SOURCE_CLOSURE": SOURCE_CLOSURE,
    }
    tree = old.support._AuditCounts().visit(ast.parse(inspect.getsource(frozen.audit_run)))
    body = tree.body[0].body
    insertions = markers = 0
    for index, node in enumerate(body):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "load_inputs"
        ):
            body[index + 1 : index + 1] = ast.parse(
                "n_inputs=len(asset['cases']); expected_slots=10*n_inputs"
            ).body
            insertions += 1
            break
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "marker" for t in node.targets
        ):
            node.value = ast.parse(
                "f'DONE focused route phases: {expected_slots}/{expected_slots} "
                "actual generations; ' "
                "f\"{summary['forward_calls']} native forwards\"",
                mode="eval",
            ).body
            markers += 1
    if (insertions, markers) != (1, 1):
        raise ValueError("Exact_frozen_temporal_audit_bindings_required")
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace["audit_run"]


_AUDIT = audit_function()


def audit_run(run_dir, *, root=ROOT):
    proof = _AUDIT(run_dir, root=root)
    config = tomllib.loads((Path(run_dir) / "config.toml").read_text(encoding="utf8"))
    asset, _ = load_inputs(config, root=root)
    folder = Path(run_dir) / "artifacts"
    rows = json.loads((folder / "response_ledger.json").read_bytes())
    traces = json.loads((folder / "trajectory_ledger.json").read_bytes())
    states = torch.load(folder / "trajectory_states.pt", map_location="cpu", weights_only=True)
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    verify_model_continuity(json.loads((folder / "model_proof.json").read_bytes()), asset)
    for row in rows:
        if row["arm"] == "identity" or row["arm"].startswith("decode_only:"):
            baseline = lookup[row["case_id"], "baseline"]
            verify_unmodified_prefill(
                row,
                traces[row["condition_key"]],
                states[row["condition_key"]],
                baseline,
                traces[baseline["condition_key"]],
                states[baseline["condition_key"]],
            )
    return {
        **proof,
        "status": STATUS,
        "all12_outcome_unselected": True,
        "new_feature_fit": False,
        "independent_final_validation": False,
        "timing_choice_conditioned_on_original_first_digit_errors": True,
        "original_decode_authority_modified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--analyze-run", type=Path)
    group.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    args = parser.parse_args()
    if args.analyze_run:
        result = audit_run(args.analyze_run)
        old.support.atomic_json(args.analyze_run / "analysis.json", result)
    else:
        files, jobs, result = build_inputs()
        if args.prepare:
            for path, raw in files.items():
                old.support.save_fixed(ROOT / path, raw)
        result = {
            **result,
            "applied": args.prepare,
            "new_jobs": jobs,
            "proposed_files": {p: {"bytes": len(b), "sha256": digest(b)} for p, b in files.items()},
        }
        if args.proposal_path:
            if not args.prepare:
                parser.error("--proposal-path requires --prepare")
            old.support.save_fixed(args.proposal_path, encoded(result))
    print(json.dumps(result, ensure_ascii=False))
