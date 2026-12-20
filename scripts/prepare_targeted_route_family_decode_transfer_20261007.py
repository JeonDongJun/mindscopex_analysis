"""Separate all12 known-family posthoc recipe; never weaken the frozen HELD adapter."""

from __future__ import annotations

import argparse
import ast
import inspect
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_route_family_decode_transfer as science  # noqa: E402
from scripts import append_targeted_multimodel_behavior_20261007 as behavior  # noqa: E402
from scripts import prepare_targeted_route_temporal_transfer_20261007 as support  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_route_family_decode_transfer.py"
SCRIPT_PATH = "scripts/prepare_targeted_route_family_decode_transfer_20261007.py"
ASSET_PATH = "experiments/assets/targeted_route_factorial_20261007_v1.json"
ASSET_SHA = "7bb33d754882f262000b895c83163344b649b8e0a5005e2e34b656e9919d7ada"
SCOPE = "known_route_family_posthoc_all12_replication"
STATUS = "verified_FULL_fixed_L55_K24_decode_only_known_route_family_all12_diagnostic"
SOURCE_RUN = support.SOURCE_RUN
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, ASSET_PATH, behavior.BUILDER_PATH,
                                    behavior.JOB_PATH, *support.SOURCE_CLOSURE)))
SUPPORT_PINS = {
    support.JOB_PATH: "3b6caf07212c658ab01747c3f819e5e18f4381d69e901a04215340c5215635da",
    support.SCRIPT_PATH: "d494c4f805d460d7015d4e5338ceec283bfc11c8b94ef5df9a18daadaf68580d",
}
core, digest, encoded = support.core, support.digest, support.encoded
typed_equal = support.typed_equal
REQUIRED, CPU_PYTHON = support.REQUIRED, support.CPU_PYTHON
source_builder, frozen = support.source_builder, support.frozen
verify_model_continuity = support.verify_model_continuity
verify_unmodified_prefill = support.verify_unmodified_prefill
verify_baseline, verify_identity = support.verify_baseline, support.verify_identity


def verify_support(root=ROOT):
    support.verify_support(root)
    if any(core.file_sha(Path(root) / path) != expected
           for path, expected in SUPPORT_PINS.items()):
        raise ValueError("Frozen_transfer_numerics_and_native_support_changed")
    return True


def recipient_source(run_dir, *, root=ROOT):
    root = Path(root).resolve()
    run = source_builder.planner.repository_run(run_dir, root)
    if not isinstance(ASSET_SHA, str) or len(ASSET_SHA) != 64:
        raise ValueError("Separately_frozen_route12_dataset_SHA_required_before_proposal")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if (config["run"]["job"] != "targeted_multimodel_behavior"
            or config["model"]["id"] != science.base.MODEL
            or config["probe"]["cohort_path"] != ASSET_PATH
            or config["provenance"]["cohort_sha256"] != ASSET_SHA
            or core.file_sha(root / ASSET_PATH) != ASSET_SHA):
        raise ValueError("Exact_frozen_27B_route12_generic_V1_source_required")
    proof = behavior.audit_run(run, root=root)
    if proof.get("status") != "verified_complete_multimodel_behavior":
        raise ValueError("Whole_route12_actual_FULL_native_behavior_required")
    cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
    rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    progress = json.loads((run / "artifacts/progress.json").read_bytes())
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    for actual, wanted in ((len(cases), 12), (len(rows), 24), (progress.get("completed"), 24),
                           (progress.get("total"), 24), (receipt.get("baseline_rows"), 24),
                           (receipt.get("intervention_rows"), 0)):
        if not typed_equal(actual, wanted):
            raise ValueError("Actual_complete_typed_12input_24_OFF_ON_source_required")
    expected_ids = {f"route_factorial_r{index}__{condition}" for index in range(1, 5)
                    for condition in ("trap", "clean", "counterfactual")}
    if (len({c["case_id"] for c in cases}) != 12
            or {c["case_id"] for c in cases} != expected_ids
            or any(c["primary_type"] != "premise" or c["family"] != "premise"
                   or c["semantic_group"] != "resource_constrained_path" for c in cases)):
        raise ValueError("All_four_fact_sets_and_12_prespecified_conditions_required")
    off = {row["case_id"]: row for row in rows if row["enable_thinking"] is False}
    if set(off) != expected_ids:
        raise ValueError("Every_original_OFF_recipient_required_without_behavior_selection")
    cache = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    h0s, heads = {}, {}
    for cid in sorted(expected_ids):
        saved = cache[cid + "::OFF"]
        h0s[cid], heads[cid] = saved["residuals"][55], saved["head_input"]
        for tensor in (h0s[cid], heads[cid]):
            science.base.checked_vector(tensor, torch.bfloat16)
        if (support.tensor_digest(h0s[cid]) != off[cid]["residual_sha256"]["55"]
                or support.tensor_digest(heads[cid]) != off[cid]["first_head_input_sha256"]
                or not isinstance(off[cid].get("first_head_logits"), dict)):
            raise ValueError("Actual_source_OFF_native_h0_head_and_row_SHA_required")
    record = {"kind": "explicit_generic_V1_known_route_family_all12",
              "run_directory": run.relative_to(root).as_posix(), "proof": proof,
              "source_job": "targeted_multimodel_behavior", "asset_path": ASSET_PATH,
              "dataset_sha256": ASSET_SHA,
              "source_config_sha256": core.file_sha(run / "config.toml"),
              "source_zip_sha256": core.file_sha(run / "source.zip"),
              "cache_file_sha256": core.file_sha(run / "artifacts/prefill_states.pt"),
              "all12_recipients_used": True, "behavior_or_CF_selection": False,
              "known_same_family_not_independent": True, "new_feature_fit": False}
    return record, cases, off, h0s, heads


class _ScopeRecipe(ast.NodeTransformer):
    removed = widened = scopes = 0

    def visit_If(self, node):
        text = ast.unparse(node.test)
        if ("asset['recipient_scope'] == 'normal_math'" in text
                or "asset['recipient_scope'] == 'whole_family_HELD_development'" in text):
            self.removed += 1
            return None
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 8:
            self.widened += 1
            return ast.copy_location(ast.Constant(value=12), node)
        return node

    def visit_Tuple(self, node):
        if [e.value if isinstance(e, ast.Constant) else None for e in node.elts] == [
                "normal_math", "whole_family_HELD_development"]:
            self.scopes += 1
            return ast.copy_location(ast.Tuple(
                elts=[ast.Constant(value=SCOPE)], ctx=ast.Load()), node)
        return self.generic_visit(node)


_NS = {**vars(support), "science": science, "ROOT": ROOT, "JOB_PATH": JOB_PATH,
       "SCRIPT_PATH": SCRIPT_PATH, "SOURCE_CLOSURE": SOURCE_CLOSURE,
       "verify_support": verify_support}
recipe_asset = science.support._clone(support.recipe_asset, _NS)
config_for = science.support._clone(support.config_for, _NS)
_TREE = ast.parse(inspect.getsource(support.validate_asset))
_SCOPE_RECIPE = _ScopeRecipe()
_TREE = _SCOPE_RECIPE.visit(_TREE)
if (_SCOPE_RECIPE.removed, _SCOPE_RECIPE.widened, _SCOPE_RECIPE.scopes) != (2, 1, 1):
    raise ValueError("Only_explicit_recipient_scope_and_12input_cap_rebindings_required")
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _NS)
_VALIDATE = _NS["validate_asset"]


def validate_asset(asset, anchors, *, root=ROOT):
    _VALIDATE(asset, anchors, root=root)
    source_path = Path(root) / ASSET_PATH
    if core.file_sha(source_path) != ASSET_SHA:
        raise ValueError("Separately_frozen_known_route12_literal_dataset_changed")
    expected = behavior.probe.cases_from_asset(json.loads(source_path.read_bytes()))
    expected = sorted(expected, key=lambda case: case["case_id"])
    if (len(asset["cases"]) != 12 or asset["recipient_scope"] != SCOPE
            or not typed_equal(asset["cases"], expected)
            or not typed_equal(asset.get("expected_condition_slots"), 72)
            or asset["recipient_source"].get("dataset_sha256") != ASSET_SHA
            or asset["recipient_source"].get("known_same_family_not_independent") is not True
            or asset["recipient_source"].get("all12_recipients_used") is not True
            or asset["recipient_source"].get("behavior_or_CF_selection") is not False
            or asset["recipient_source"].get("new_feature_fit") is not False):
        raise ValueError("Twelve_all_case_known_family_replication_not_HELD_transfer_required")
    return asset, anchors


_NS.update(validate_asset=validate_asset, config_for=config_for)
load_inputs = science.support._clone(support.load_inputs, _NS)


def build_inputs(*, recipient_run=None, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    if recipient_run is None or not (source_builder.planner.repository_run(
            recipient_run, root) / "artifacts.zip").is_file():
        return {}, [], {"status": "waiting_actual_FULL_all12_route_source", "proposals": 0}
    template, bank_anchors, authority = support.read_source(root=root, checkpoint=checkpoint,
                                                          plan=plan, state=state)
    if authority is None:
        return {}, [], {"status": "no_qualifying_DISC_decode_rescue", "proposals": 0}
    record, cases, rows, h0s, heads = recipient_source(recipient_run, root=root)
    ordered = sorted(cases, key=lambda case: case["case_id"])
    asset, anchors = recipe_asset(template, bank_anchors, authority, SCOPE, record,
                                  ordered, rows, h0s, heads, 1, root=root)
    validate_asset(asset, anchors, root=root)
    raw, pt = encoded(asset), io.BytesIO()
    torch.save(anchors, pt)
    asset_path = "experiments/assets/" + asset["run_name"] + ".json"
    anchor_path = "experiments/assets/" + asset["run_name"] + ".pt"
    anchor_raw = pt.getvalue()
    if (root / anchor_path).exists():
        if not support.tensor_tree_equal(torch.load(root / anchor_path, map_location="cpu",
                                                   weights_only=True), anchors):
            raise ValueError("Existing_known_family_anchors_immutable")
        anchor_raw = (root / anchor_path).read_bytes()
    config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config_path = "experiments/configs/" + asset["run_name"] + ".toml"
    files = {asset_path: raw, anchor_path: anchor_raw,
             config_path: support.render_toml(config).encode()}
    for path, contents in files.items():
        if (root / path).exists() and (root / path).read_bytes() != contents:
            raise ValueError("Existing_known_family_inputs_immutable")
    entry = support.job(asset["run_name"], config_path, science.LIMIT, timeout=3600)
    entry.update(depends_on=[], max_attempts=1, min_remaining_seconds=1200,
                 expected_unique_inputs=12, expected_condition_slots=72,
                 layer_zero_based=55, evaluation_role=science.ROLE,
                 source_full_preconditions_validated_at_prepare=True,
                 feature_selection_allowed=False, recipient_outcome_selection=False,
                 analysis=[{"argv": [CPU_PYTHON, "-X", "pycache_prefix=/home/jdj98/"
                                     "mindscopex_supervision/targeted_validation_20261007/cpu_pycache",
                                     SCRIPT_PATH, "--analyze-run", "{run_dir}", "--queue",
                                     "experiments/queues/targeted_validation_20261007.json",
                                     "--state",
                                     "/home/jdj98/mindscopex_supervision/"
                                     "targeted_validation_20261007/state.json"],
                            "timeout_seconds": 900}])
    return files, [entry], {"status": "sealed_same_known_family_all12_proposal",
                            "proposals": 1, "actual_planned_conditions": 72, "GPU_calls": 0}


def verify_source_link(asset, anchors, *, root=ROOT, checkpoint=None, plan=None, state=None):
    template, bank_anchors, authority = support.read_source(root=root, checkpoint=checkpoint,
                                                          plan=plan, state=state)
    record, cases, rows, h0s, heads = recipient_source(
        asset["recipient_source"]["run_directory"], root=root)
    if authority is None:
        raise ValueError("Original_fixed_DISC_decode_source_authority_missing")
    expected, current = recipe_asset(template, bank_anchors, authority, SCOPE, record,
        sorted(cases, key=lambda c: c["case_id"]), rows, h0s, heads, 1, root=root)
    if not typed_equal(asset, expected) or not support.tensor_tree_equal(anchors, current):
        raise ValueError("Exact_actual_FULL_all12_sources_and_fixed_bank_required")
    return True


_NS.update(verify_source_link=verify_source_link, verify_baseline=verify_baseline,
           verify_identity=verify_identity, load_inputs=load_inputs)
# Same original temporal numerical audit with only inventory, role, source and DONE binding.
_TREE = support._AuditCounts().visit(ast.parse(inspect.getsource(support.frozen.audit_run)))
_BODY = _TREE.body[0].body
for _index, _node in enumerate(_BODY):
    if isinstance(_node, ast.Assign) and isinstance(_node.value, ast.Call) and isinstance(
            _node.value.func, ast.Name) and _node.value.func.id == "load_inputs":
        _BODY[_index + 1:_index + 1] = ast.parse(
            "n_inputs=len(asset['cases']); expected_slots=6*n_inputs").body
        break
for _node in ast.walk(_TREE):
    if isinstance(_node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "marker"
                                             for t in _node.targets):
        _node.value = ast.parse(
            "f'DONE route family decode: {expected_slots}/{expected_slots} actual generations; ' "
            "f\"{summary['forward_calls']} native forwards\"", mode="eval").body
_AUDIT_NS = {**vars(support.frozen), **_NS}
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _AUDIT_NS)
_AUDIT = _AUDIT_NS["audit_run"]


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    proof = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    config = tomllib.loads((Path(run_dir) / "config.toml").read_text(encoding="utf8"))
    asset, _ = load_inputs(config, root=root)
    rows = json.loads((Path(run_dir) / "artifacts/response_ledger.json").read_bytes())
    traces = json.loads((Path(run_dir) / "artifacts/trajectory_ledger.json").read_bytes())
    states = torch.load(Path(run_dir) / "artifacts/trajectory_states.pt", map_location="cpu",
                        weights_only=True)
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    verify_model_continuity(json.loads((Path(run_dir) / "artifacts/model_proof.json").read_bytes()),
                            asset)
    for row in rows:
        if row["arm"] != "baseline":
            baseline = lookup[row["case_id"], "baseline"]
            key, previous = row["condition_key"], baseline["condition_key"]
            verify_unmodified_prefill(row, traces[key], states[key], baseline,
                                      traces[previous], states[previous])
    return {**proof, "status": STATUS, "recipient_scope": SCOPE,
            "known_same_family_posthoc_replication": True, "independent_final_validation": False,
            "all12_outcome_unselected": True, "new_feature_fit": False,
            "recipient_type_strata": support.recipient_statistics(rows, asset["cases"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipient-run")
    parser.add_argument("--checkpoint")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run", type=Path)
    actions.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run, checkpoint=args.checkpoint,
                           plan=plan, state=state)
        if args.analyze_run:
            support.atomic_json(args.analyze_run / "analysis.json", result)
    else:
        files, jobs, result = build_inputs(recipient_run=args.recipient_run,
                                           checkpoint=args.checkpoint, plan=plan, state=state)
        if args.prepare:
            for path, raw in files.items():
                support.save_fixed(ROOT / path, raw)
        result = {**result, "new_jobs": jobs, "applied": False}
        if args.proposal_path:
            if not args.prepare:
                parser.error("--proposal-path requires --prepare")
            support.save_fixed(args.proposal_path, encoded(result))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
