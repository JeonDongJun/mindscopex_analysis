"""Sealed posthoc pair18; fresh actual LOFOv2 authority on native prepare/audit."""

from __future__ import annotations

import argparse
import copy
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_cat_pair_sufficiency as science  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from scripts import prepare_targeted_cat_v4_leave_one_out_v2_20261007 as lofo  # noqa: E402

frozen = lofo.frozen
JOB_PATH = "experiments/jobs/targeted_cat_pair_sufficiency.py"
SCRIPT_PATH = "scripts/prepare_targeted_cat_pair_sufficiency_20261007.py"
SOURCE_RUN = "results/runs/20261007-045951_research_20261007_cat_v4_lofo_v2_5e5b3ba8dd9a"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *lofo.SOURCE_CLOSURE)))
LOFO_PINS = {
    lofo.JOB_PATH: "90ebb54433e8250fba7e1ea0c5a0472d86233a4bfea6d5666c8bbbe86ef4fbca",
    lofo.SCRIPT_PATH: "5b6402f69fdd3e0b36e676d984466506914e9617facaab24c5966e47c3b8e83a",
}
encoded, digest, save_fixed = lofo.encoded, lofo.digest, lofo.save_fixed
tensor_tree_equal, REQUIRED = frozen.tensor_tree_equal, frozen.REQUIRED
v4 = science.v4
ORIGINAL_ANCHOR_KEYS = {
    "states",
    "directions",
    "RD_directions",
    "encoding_reference_case_ids",
    "encoding_reference_states",
    "archive_posts",
}


def read_source(*, root=ROOT):
    root = Path(root).resolve()
    for path, sha in LOFO_PINS.items():
        if digest((root / path).read_bytes()) != sha:
            raise ValueError("Frozen_actual_LOFOv2_source_changed")
    run = root / SOURCE_RUN
    proof = lofo.audit_run(run, root=root)
    if (
        proof.get("status") != "verified_FULL_native_cat_v4_prospective_LOFO24_transport_v2"
        or proof.get("causal_protocol_gate") is not True
        or proof.get("FULL_all_member_hashes_verified") is not True
        or proof.get("native_original_source_FULL_reaudited_at_completion") is not True
    ):
        raise ValueError("Actual_fresh_FULL_LOFOv2_native_source_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    old, anchors = lofo.load_inputs(config, root=root)
    values, hashes, receipt = frozen.verify_full_bundle(run, REQUIRED)
    source_rows = {
        r["arm"]: r for r in values["response_ledger.json"] if r["case_id"] == science.TRAP
    }
    captured = torch.load(
        run / "artifacts/captured_states.pt", map_location="cpu", weights_only=True
    )
    posts = torch.load(run / "artifacts/applied_states.pt", map_location="cpu", weights_only=True)
    heads = torch.load(run / "artifacts/head_inputs.pt", map_location="cpu", weights_only=True)
    anchors = copy.deepcopy(anchors)
    anchors["source_head_inputs"] = {}
    for arm in ("baseline", "bridge_full24"):
        row = source_rows[arm]
        key = row["condition_key"]
        if (
            row["generation_origin"] != "actual_current_generation"
            or not v4.typed_equal(row["actual_capture_calls_this_condition"], 1)
            or not torch.equal(captured[key], anchors["states"][science.TRAP])
            or row["first_head_input_sha256"] != v4.tensor_digest(heads[key])
        ):
            raise ValueError("Actual_current_LOFO_native_baseline_and_full_head_required")
        expected = (
            anchors["states"][science.TRAP]
            if arm == "baseline"
            else anchors["archive_posts"]["full24"]
        )
        if not torch.equal(posts[key], expected):
            raise ValueError("Actual_current_LOFO_native_full_post_changed")
        anchors["source_head_inputs"][arm] = heads[key]
    evidence = {
        "run_directory": SOURCE_RUN,
        "FULL_archive_sha256": receipt["archive_sha256"],
        "FULL_all_member_sha256": hashes,
        "source_zip_sha256": digest((run / "source.zip").read_bytes()),
        "config_sha256": digest((run / "config.toml").read_bytes()),
        "fresh_scientific_proof_sha256": digest(encoded(proof)),
        "native_current_head_available": True,
        "older_original_v4_head_available": False,
        "source_current_actual_generations": proof["n_actual_current_generations"],
        "source_original_evidence": old["source_evidence"],
        "source_generation_replays": 0,
    }
    return old, anchors, source_rows, evidence


def recipe_asset(old, anchors, source_rows, evidence, *, root=ROOT):
    case = next(c for c in old["cases"] if c["case_id"] == science.TRAP)
    posts, geometry = science.make_posts(
        anchors["states"][science.TRAP],
        science.own_sparse(old, science.TRAP),
        anchors["directions"],
        anchors["RD_directions"],
    )
    plan = science.scheduling_plan([case], posts, geometry, {})
    closure = {p: digest((Path(root) / p).read_bytes()) for p in SOURCE_CLOSURE}
    name = (
        science.PREFIX
        + digest(
            encoded({"source": evidence, "plan": plan, "banks": science.BANKS, "closure": closure})
        )[:12]
    )
    return {
        "run_name": name,
        "evaluation_role": science.ROLE,
        "cases": [case],
        "source_lofo_asset": old,
        "source_evidence": evidence,
        "source_baselines": {science.TRAP: source_rows["baseline"]},
        "source_archive_rows": {"full24": source_rows["bridge_full24"]},
        "source_current_head_rows": {
            arm: source_rows[arm] for arm in ("baseline", "bridge_full24")
        },
        "own_positive_sparse": {science.TRAP: old["own_positive_sparse"][science.TRAP]},
        "source_named_weight_snapshot": old["source_named_weight_snapshot"],
        "ordered_feature_ids": list(science.FEATURES),
        "banks": {k: list(v) for k, v in science.BANKS.items()},
        "alpha": science.ALPHA,
        "random_seeds": list(science.SEEDS),
        "planned_execution": plan,
        "max_actual_current_generations": sum(
            s["planned_execution"] == "actual_current_generation" for s in plan
        ),
        "planned_archived_references": 0,
        "planned_current_exact_aliases": sum(
            s["planned_execution"] == "current_exact_alias" for s in plan
        ),
        "planned_unavailable": sum(s["planned_execution"] == "unavailable" for s in plan),
        "feature_selection_allowed": False,
        "posthoc_selection": True,
        "selection_source": "actual_LOFO_context_only_not_independent_discovery",
        "old_FP32_single_feature_outcome_reused": False,
        "minimum_set_claim_allowed": False,
        "independent_final_validation": False,
        "normal_condition_effects_tested": False,
        "source_code_sha256": closure,
        "interpretation_limit": science.LIMIT,
    }


_CONFIG = science.clone(frozen.config_for, {**vars(frozen), "science": science})


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = _CONFIG(asset, asset_path, raw, anchor_path, anchor_raw)
    config["provenance"]["source_FULL_archive_sha256"] = asset["source_evidence"][
        "FULL_archive_sha256"
    ]
    return config


def validate_static(asset, anchors, *, root=ROOT):
    if set(anchors) != ORIGINAL_ANCHOR_KEYS | {"source_head_inputs"}:
        raise ValueError("Original14row_FP64_anchors_plus_current_native_heads_required")
    original = {k: anchors[k] for k in ORIGINAL_ANCHOR_KEYS}
    lofo.validate_static(asset["source_lofo_asset"], original, root=root)
    if (
        asset["evaluation_role"] != science.ROLE
        or not v4.typed_equal(asset["banks"], {k: list(v) for k, v in science.BANKS.items()})
        or not v4.typed_equal(asset["alpha"], 1.25)
        or asset.get("posthoc_selection") is not True
        or asset.get("old_FP32_single_feature_outcome_reused") is not False
        or asset.get("minimum_set_claim_allowed") is not False
    ):
        raise ValueError("Prespecified_posthoc_pair_individuals_protocol_required")
    old = asset["source_lofo_asset"]
    rows = {
        "baseline": asset["source_baselines"][science.TRAP],
        "bridge_full24": asset["source_archive_rows"]["full24"],
    }
    expected = recipe_asset(old, anchors, rows, asset["source_evidence"], root=root)
    if not v4.typed_equal(asset, expected):
        raise ValueError("Exact_static_pair18_recipe_required")
    for arm, head in anchors["source_head_inputs"].items():
        v4.checked_vector(head, torch.bfloat16)
        if (
            v4.tensor_digest(head)
            != asset["source_current_head_rows"][arm]["first_head_input_sha256"]
        ):
            raise ValueError("Current_LOFO_native_head_anchor_SHA_changed")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    p = config["probe"]
    raw, pt = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if (
        digest(raw) != config["provenance"]["cohort_sha256"]
        or digest(pt) != config["provenance"]["anchor_sha256"]
    ):
        raise ValueError("Sealed_pair_inputs_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)
    if not v4.typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_native_OFF64_BF16_pair_config_required")
    return validate_static(asset, anchors, root=root)


def verify_source_bridge(row, captured, asset, anchors, arm):
    expected = asset["source_current_head_rows"][arm]
    if not torch.equal(captured["head_input"], anchors["source_head_inputs"][arm]) or any(
        not v4.typed_equal(row[k], expected[k])
        for k in ("raw_text", "generated_token_ids", "prompt_token_ids", "first_head_logits")
    ):
        raise ValueError("Exact_current_LOFO_native_full_head_and_output_bridge_required")


def build_inputs(*, root=ROOT):
    root = Path(root).resolve()
    old, anchors, rows, evidence = read_source(root=root)
    asset = recipe_asset(old, anchors, rows, evidence, root=root)
    validate_static(asset, anchors, root=root)
    name = asset["run_name"]
    ap, pp, cp = (
        "experiments/assets/" + name + ".json",
        "experiments/assets/" + name + ".pt",
        "experiments/configs/" + name + ".toml",
    )
    raw, stream = encoded(asset), io.BytesIO()
    torch.save(anchors, stream)
    pt = stream.getvalue()
    if (root / pp).exists():
        if not tensor_tree_equal(
            torch.load(root / pp, map_location="cpu", weights_only=True), anchors
        ):
            raise ValueError("Existing_pair_anchors_immutable")
        pt = (root / pp).read_bytes()
    config = config_for(asset, ap, raw, pp, pt)
    files = {ap: raw, pp: pt, cp: frozen.render_toml(config).encode()}
    entry = frozen.job(name, cp, science.LIMIT, timeout=2400, dependencies=[])
    entry.update(
        expected_unique_inputs=1,
        independent_causal_inputs=1,
        expected_condition_slots=18,
        min_remaining_seconds=600,
        max_attempts=1,
        expected_actual_current_generations=asset["max_actual_current_generations"],
        evaluation_role=science.ROLE,
        feature_selection_allowed=False,
        analysis=[
            {
                "argv": [frozen.original.NATIVE_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 900,
            }
        ],
    )
    return files, [entry], asset


def audit_run(run, *, root=ROOT):
    root, run = Path(root).resolve(), Path(run).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Actual_repository_pair_run_only")

    def native_inputs(config, *, root=root):
        asset, anchors = load_inputs(config, root=root)
        old, current, rows, evidence = read_source(root=root)
        if not v4.typed_equal(
            asset, recipe_asset(old, current, rows, evidence, root=root)
        ) or not tensor_tree_equal(anchors, current):
            raise ValueError("Fresh_actual_LOFO_source_authority_changed")
        return asset, anchors

    namespace = {**vars(frozen), "science": science, "load_inputs": native_inputs}
    original = science.clone(frozen.audit_run, namespace)
    proof = original(run, root=root)
    values, hashes, receipt = frozen.verify_full_bundle(run, REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, anchors = load_inputs(config, root=root)
    validate_provenance_assets(config, root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("job") != science.JOB
        or manifest.get("run_name") != asset["run_name"]
        or not v4.typed_equal(manifest.get("job_returncode"), 0)
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
        or not v4.typed_equal(receipt.get("baseline_rows"), 1)
        or not v4.typed_equal(
            receipt.get("intervention_rows"), len(values["response_ledger.json"]) - 1
        )
    ):
        raise ValueError("Exact_pair18_remote_job_and_actual_collection_counts_required")
    marker = (
        f"DONE native cat-v4 LOFO24: {len(values['response_ledger.json'])} collected conditions"
    )
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Actual_complete_restored_pair_DONE_required")
    heads = torch.load(run / "artifacts/head_inputs.pt", map_location="cpu", weights_only=True)
    for row in values["response_ledger.json"]:
        if row["arm"] == "bridge_full24":
            verify_source_bridge(
                row, {"head_input": heads[row["condition_key"]]}, asset, anchors, "bridge_full24"
            )
    return {
        **proof,
        "status": "verified_FULL_native_FP64_cat_context_pair_sufficiency",
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "source_actual_LOFO_FULL_archive_sha256": asset["source_evidence"]["FULL_archive_sha256"],
        "fresh_actual_LOFO_authority_reaudited": True,
        "source_current_baseline_and_full_heads_verified": True,
        "older_original_v4_head_missing_scope_preserved": True,
        "old_FP32_single_feature_efficacy_reused": False,
        "posthoc_known_context_only": True,
        "normal_condition_effects_tested": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.analyze_run:
        result = audit_run(args.analyze_run)
        save_fixed(args.analyze_run / "analysis.json", encoded(result))
        print(json.dumps(result, ensure_ascii=False))
        return
    files, jobs, asset = build_inputs()
    proposal = "experiments/plans/" + asset["run_name"] + ".json"
    result = {
        "version": 1,
        "jobs": jobs,
        "GPU_calls": 0,
        "queue_writes": 0,
        "logical_slots": 18,
        "actual_current_generations": asset["max_actual_current_generations"],
        "archived_references": 0,
        "exact_current_aliases": asset["planned_current_exact_aliases"],
        "unavailable": asset["planned_unavailable"],
    }
    if args.prepare:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal, encoded(result))
    print(
        json.dumps({**result, "prepared": args.prepare, "proposal": proposal}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
