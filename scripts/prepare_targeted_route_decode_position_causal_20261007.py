"""Fresh all-decode FULL authority; sealed runtime first/later30 and exact audit."""

from __future__ import annotations

import copy
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_route_decode_position_causal as science  # noqa: E402
from scripts import prepare_targeted_route_temporal_causal_20261007 as frozen  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_route_decode_position_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_route_decode_position_causal_20261007.py"
SOURCE_RUN = "results/runs/20261007-045355_research_20261007_route_temporal_668d6450198f"
TEMPORAL_JOB_SHA = "5db2aa0c44cba265960de1551b24fb85288211cb8acc89bbb45fd882366d2908"
TEMPORAL_HELPER_SHA = "7f340ce4b8320b44b348c225511685a19f9aa9ffc5aa285d03db4c871c1afbcd"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *frozen.SOURCE_CLOSURE)))
core, encoded, digest = frozen.core, frozen.encoded, frozen.digest
source_builder, base = frozen.source_builder, science.base
typed_equal, tensor_digest = frozen.typed_equal, frozen.tensor_digest
tensor_tree_equal = frozen.tensor_tree_equal
REQUIRED = frozen.REQUIRED


def verify_support(root=ROOT):
    frozen.verify_support(root)
    for path, sha in ((frozen.JOB_PATH, TEMPORAL_JOB_SHA),
                      (frozen.SCRIPT_PATH, TEMPORAL_HELPER_SHA)):
        if core.file_sha(Path(root) / path) != sha:
            raise ValueError("Frozen_all_decode_temporal_source_changed")


def read_source(run_dir=SOURCE_RUN, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = source_builder.planner.repository_run(run_dir, root)
    if run != (root / SOURCE_RUN).resolve():
        raise ValueError("Only_predeclared_actual_all_decode_temporal_FULL")
    verify_support(root)
    proof = frozen.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if (proof.get("status") != "verified_FULL_fixed_K24_temporal_coverage_diagnostic"
            or proof.get("causal_protocol_gate") is not True
            or proof.get("FULL_all_member_hashes_verified") is not True
            or not typed_equal(proof.get("n_completed_generations"), 30)):
        raise ValueError("Actual_fresh_complete_all_decode_temporal_science_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    temporal, anchors = frozen.load_inputs(config, root=root)
    values, hashes, receipt = frozen.verify_full_bundle(run, REQUIRED)
    rows = {r["case_id"]: r for r in values["baselines.json"]}
    events = values["trajectory_ledger.json"]
    references = [r for r in values["response_ledger.json"]
                  if r["arm"].startswith("decode_only:")]
    if len(rows) != 3 or len(references) != 12:
        raise ValueError("Three_actual_baselines_and_12_all_decode_references_required")
    initial = values["runtime.json"]["loaded_initial_weight_snapshot"]
    if (not typed_equal(initial, temporal["source_named_weight_snapshot"])
            or not typed_equal(initial, values["runtime.json"]["final_weight_snapshot"])
            or values["runtime.json"]["restoration"].get("passed") is not True):
        raise ValueError("All_decode_actual_whole_named_weight_restoration_required")
    source = {
        "run_directory": SOURCE_RUN,
        "run_name": temporal["run_name"],
        "archive_sha256": receipt["archive_sha256"],
        "config_sha256": core.file_sha(run / "config.toml"),
        "source_zip_sha256": core.file_sha(run / "source.zip"),
        "artifact_file_sha256": hashes,
        "scientific_proof_sha256": digest(encoded(proof)),
        "source_actual_generated_conditions": 30,
        "source_condition_slots": 30,
        "source_aliases": 0,
        "source_new_generations": 0,
        "baseline_trajectory_events_by_case": {
            cid: copy.deepcopy(events[row["condition_key"]]) for cid, row in rows.items()
        },
        "all_decode_reference_rows": references,
        "all_decode_reference_new_generations": 0,
        "current_named_snapshot_scope": "fresh_temporal_initial_final_not_historical_behavior",
    }
    return (temporal["source_asset"], anchors, rows, temporal["bank"], initial,
            source, temporal["old_prefill_references"])


_BOUND = dict(vars(frozen))
_BOUND.update(ROOT=ROOT, science=science, JOB_PATH=JOB_PATH, SCRIPT_PATH=SCRIPT_PATH,
              SOURCE_RUN=SOURCE_RUN, SOURCE_CLOSURE=SOURCE_CLOSURE, verify_support=verify_support,
              read_source=read_source)
for _name in ("recipe_asset", "validate_asset", "config_for", "load_inputs",
              "verify_source_link", "check_logits", "main"):
    _BOUND[_name] = science.clone(getattr(frozen, _name), _BOUND)
recipe_asset = _BOUND["recipe_asset"]
_FROZEN_VALIDATE = _BOUND["validate_asset"]
_FROZEN_CONFIG = _BOUND["config_for"]


def validate_asset(asset, anchors, *, root=ROOT):
    _FROZEN_VALIDATE(asset, anchors, root=root)
    source = asset["source_run"]
    cases = {c["case_id"] for c in asset["cases"]}
    if (source.get("run_directory") != SOURCE_RUN
            or not typed_equal(source.get("source_new_generations"), 0)
            or not typed_equal(source.get("all_decode_reference_new_generations"), 0)
            or set(source.get("baseline_trajectory_events_by_case", {})) != cases
            or len(source.get("all_decode_reference_rows", [])) != 12):
        raise ValueError("Sealed_actual_all_decode_reference_and_three_baseline_chains_required")
    for cid, events in source["baseline_trajectory_events_by_case"].items():
        science.validate_trajectory_tokens(asset["source_baselines"][cid], events)
        for event in events:
            if (event["control_geometry"]["applied"] is not False
                    or any(not isinstance(event.get(k), str) or len(event[k]) != 64
                           for k in ("h0_sha256", "post_sha256", "head_input_sha256",
                                     "raw_head_logits_sha256"))):
                raise ValueError("Unedited_current_source_native_chain_SHA_required")
    return asset, anchors


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    result = _FROZEN_CONFIG(asset, asset_path, raw, anchor_path, anchor_raw)
    result["causal"]["stage"] = "first_vs_later_actual_decode_position_isolation"
    return result


def verify_baseline(row, events, tensors, asset, anchors):
    frozen.verify_baseline(row, events, tensors, asset, anchors)
    expected = asset["source_run"]["baseline_trajectory_events_by_case"][row["case_id"]]
    if len(events) != len(expected) or len(tensors) != len(expected):
        raise ValueError("Current_baseline_matches_complete_archived_native_decode_chain_required")
    for actual, reference, saved in zip(events, expected, tensors, strict=True):
        if not typed_equal(actual, reference):
            raise ValueError("Current_baseline_entire_native_chain_changed")
        for field, sha in (("h0", "h0_sha256"), ("post", "post_sha256"),
                           ("head_input", "head_input_sha256"),
                           ("raw_head_logits", "raw_head_logits_sha256")):
            if tensor_digest(saved[field]) != reference[sha]:
                raise ValueError("Current_baseline_native_chain_tensor_SHA_changed")
    return True


verify_identity = frozen.verify_identity
_BOUND.update(validate_asset=validate_asset, config_for=config_for,
              verify_baseline=verify_baseline, verify_identity=verify_identity)
load_inputs = _BOUND["load_inputs"]
verify_source_link = _BOUND["verify_source_link"]
check_logits = _BOUND["check_logits"]
_BUILD = science.clone(frozen.build_inputs, _BOUND)
_AUDIT = science.clone(frozen.audit_run, _BOUND)


def build_inputs(*, source_run=SOURCE_RUN, root=ROOT, checkpoint=None, plan=None, state=None):
    return _BUILD(source_run=source_run, root=root, checkpoint=checkpoint, plan=plan, state=state)


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    result = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    # Unlike all-decode/prefill-and-decode, these arms ALL preserve the prefill.
    # Require the measured unchanged native prefix, not just a matching h0 hash.
    run = source_builder.planner.repository_run(run_dir, Path(root).resolve())
    values, _, _ = frozen.verify_full_bundle(run, REQUIRED)
    states = frozen.torch.load(run / "artifacts/trajectory_states.pt",
                               map_location="cpu", weights_only=True)
    rows = values["response_ledger.json"]
    traces = values["trajectory_ledger.json"]
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    for row in rows:
        if row["arm"] in ("baseline", "identity"):
            continue
        baseline = lookup[row["case_id"], "baseline"]
        key, baseline_key = row["condition_key"], baseline["condition_key"]
        first_edit = 1 if row["temporal_phase"] == "first_decode_only" else 2
        if len(states[key]) < min(first_edit, len(states[baseline_key])):
            raise ValueError("Native_unchanged_prefix_cannot_end_before_baseline_required_steps")
        for step in range(min(first_edit, len(states[baseline_key]))):
            if (not tensor_tree_equal(states[key][step], states[baseline_key][step])
                    or not typed_equal(traces[key][step]["input_token_ids"],
                                       traces[baseline_key][step]["input_token_ids"])
                    or not typed_equal(row["generated_token_ids"][step],
                                       baseline["generated_token_ids"][step])):
                raise ValueError("Unedited_native_prefill_and_prior_decode_chain_changed")
        # At the first edited step its input/prefill history is still baseline's.
        if first_edit < len(states[key]) and first_edit < len(states[baseline_key]):
            if (not frozen.torch.equal(states[key][first_edit]["h0"],
                                       states[baseline_key][first_edit]["h0"])
                    or not typed_equal(traces[key][first_edit]["input_token_ids"],
                                       traces[baseline_key][first_edit]["input_token_ids"])):
                raise ValueError("First_edited_native_decode_own_input_state_changed")
    return {**result,
            "status": "verified_FULL_fixed_K24_first_vs_later_decode_position_diagnostic",
            "all_decode_reference_new_generations": 0,
            "runtime_sealed_inputs_only": True,
            "native_forward_ordinal_rules": {"first_decode_only": [1],
                                            "later_decode_only": ">=2"},
            "frozen_numerical_audit_body_identical": True,
            "unchanged_native_prefix_and_first_edit_input_verified": True}


_BOUND.update(build_inputs=build_inputs, audit_run=audit_run)
main = _BOUND["main"]


if __name__ == "__main__":
    main()
