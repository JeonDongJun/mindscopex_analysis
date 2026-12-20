"""Bounded original-p0218, fresh POSITION and original metadata-recovered FULL."""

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

from experiments.jobs import targeted_route_p02_first_decode as science  # noqa: E402
from scripts import append_targeted_multimodel_behavior_20261007 as behavior  # noqa: E402
from scripts import plan_targeted_feature_followups_recovered_20261007 as recovered  # noqa: E402
from scripts import prepare_targeted_route_decode_position_causal_20261007 as position  # noqa: E402
from scripts import prepare_targeted_route_temporal_transfer_20261007 as support  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_route_p02_first_decode.py"
SCRIPT_PATH = "scripts/prepare_targeted_route_p02_first_decode_20261007.py"
ASSET_PATH = "experiments/assets/targeted_type_expansion_20261007_v2.json"
ASSET_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
PAIR = "key_bound_shortest_route__p02"
RECIPIENT_RUN = "results/runs/20261007-021631_targeted_20261007_typepilot96v2_27b_c01"
POSITION_RUN = "results/runs/20261007-053212_research_20261007_route_decode_position_0a398a54c687"
SCOPE = "original_known_DISC_route_p02_numeral_bias_safety"
STATUS = "verified_FULL_fixed_L55_K24_original_p02_first_decode_bias_diagnostic"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            ASSET_PATH,
            *support.SOURCE_CLOSURE,
            *position.SOURCE_CLOSURE,
            *recovered.SOURCE_CLOSURE,
        )
    )
)
PINS = {
    support.JOB_PATH: "3b6caf07212c658ab01747c3f819e5e18f4381d69e901a04215340c5215635da",
    support.SCRIPT_PATH: "d494c4f805d460d7015d4e5338ceec283bfc11c8b94ef5df9a18daadaf68580d",
    position.JOB_PATH: "64fa60b7bd90049279bcd33a3b585b8293f948d97ea29da9d957b7d396b3676a",
    position.SCRIPT_PATH: "fc5bdea2ba785a4a618694e7573a986142fbdf808015b28aea0cccbbe9801d54",
}
core, encoded, digest, typed_equal = (
    support.core,
    support.encoded,
    support.digest,
    support.typed_equal,
)
source_builder, frozen = support.source_builder, support.frozen
REQUIRED, CPU_PYTHON = support.REQUIRED, support.CPU_PYTHON
verify_model_continuity = support.verify_model_continuity
verify_unmodified_prefill = support.verify_unmodified_prefill
verify_baseline, verify_identity = support.verify_baseline, support.verify_identity


def verify_support(root=ROOT):
    support.verify_support(root)
    recovered.adapter_provenance(root=root)
    if core.file_sha(Path(root) / ASSET_PATH) != ASSET_SHA or any(
        core.file_sha(Path(root) / p) != h for p, h in PINS.items()
    ):
        raise ValueError("Frozen_known_p02_POSITION_and_all_decode_source_required")


def expected_cases(root=ROOT):
    raw = json.loads((Path(root) / ASSET_PATH).read_bytes())
    cases = [c for c in behavior.probe.cases_from_asset(raw) if c["pair_id"] == PAIR]
    return sorted(cases, key=lambda c: c["case_id"])


def recipient_source(*, root=ROOT, plan=None, state=None):
    record, contents = recovered.collect_source(RECIPIENT_RUN, root=root, plan=plan, state=state)
    if contents is None:
        raise ValueError("Actual_original_c01_FULL_and_fresh_recovery_required")
    cases = expected_cases(root)
    source_cases = {c["case_id"]: c for c in contents["cases"]}
    if any(not typed_equal(source_cases.get(c["case_id"]), c) for c in cases):
        raise ValueError("Original_p02_all_three_facts_prompts_semantic_family_exact")
    run = recovered.repository_run(RECIPIENT_RUN, Path(root).resolve())
    off = {r["case_id"]: r for r in contents["rows"] if r["enable_thinking"] is False}
    cache = torch.load(
        run / "artifacts" / record["cache"]["file"], weights_only=True, map_location="cpu"
    )
    rows, h0s, heads = {}, {}, {}
    for case in cases:
        cid = case["case_id"]
        rows[cid] = off[cid]
        h0s[cid], heads[cid] = (
            cache[cid + "::OFF"]["residuals"][55],
            cache[cid + "::OFF"]["head_input"],
        )
        for vector in (h0s[cid], heads[cid]):
            science.base.checked_vector(vector, torch.bfloat16)
        if (
            support.tensor_digest(h0s[cid]) != rows[cid]["residual_sha256"]["55"]
            or support.tensor_digest(heads[cid]) != rows[cid]["first_head_input_sha256"]
            or not isinstance(rows[cid].get("first_head_logits"), dict)
        ):
            raise ValueError("Every_original_p02_actual_OFF_h0_head_row_SHA_required")
    result = {
        "kind": "original_known_p02_three_inputs_recovered_V1_FULL",
        "run_directory": RECIPIENT_RUN,
        "original_FULL_source": record,
        "all_original_three_cases_without_outcome_selection": True,
        "dataset_sha256": ASSET_SHA,
        "original_source_family_preserved": True,
    }
    return result, cases, rows, h0s, heads


def read_bank(*, root=ROOT, checkpoint=None, plan=None, state=None):
    template, anchors, authority = support.read_source(
        root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    if authority is None:
        raise ValueError("Original_p01_positive_decode_source_required")
    run = recovered.repository_run(POSITION_RUN, Path(root).resolve())
    proof = position.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if (
        proof.get("status") != "verified_FULL_fixed_K24_first_vs_later_decode_position_diagnostic"
        or proof.get("causal_protocol_gate") is not True
        or proof.get("FULL_all_member_hashes_verified") is not True
    ):
        raise ValueError("Actual_first_decode_POSITION_FULL_science_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    old, old_anchors = position.load_inputs(config, root=root)
    values, hashes, receipt = support.verify_full_bundle(run, REQUIRED)
    if (
        not typed_equal(template["bank"], old["bank"])
        or not typed_equal(
            template["source_named_weight_snapshot"], old["source_named_weight_snapshot"]
        )
        or not typed_equal(template["sae_checkpoint_receipt"], old["sae_checkpoint_receipt"])
        or not support.tensor_tree_equal(anchors, old_anchors)
    ):
        raise ValueError("Same_exact_p01_bank_SAE_namedweights_all_decode_POSITION_required")
    lookup = {(r["condition"], r["arm"]): r for r in values["response_ledger.json"]}
    for condition in ("trap", "clean"):
        row = lookup[condition, "first_decode_only:K24"]
        if row["valid_complete_answer"] is not True or row["answer_label"] != "correct":
            raise ValueError(
                "Actual_prespecified_first_decode_trap_rescue_and_clean_preservation_required"
            )
    result = copy.deepcopy(authority)
    result.update(
        timing="first_decode_only",
        first_decode_position_source={
            "run_directory": POSITION_RUN,
            "fresh_scientific_audit": proof,
            "FULL_collection_receipt": receipt,
            "FULL_all_member_sha256": hashes,
            "source_zip_sha256": core.file_sha(run / "source.zip"),
            "same_original_all_decode_bank_verified": True,
        },
        recipient_outcomes_used_for_selection=False,
        question="second_digit_zero_bias_known_p02_safety",
    )
    result["authority_sha256"] = digest(
        encoded({k: v for k, v in result.items() if k != "authority_sha256"})
    )
    return template, anchors, result


_NS = {
    **vars(support),
    "science": science,
    "ROOT": ROOT,
    "JOB_PATH": JOB_PATH,
    "SCRIPT_PATH": SCRIPT_PATH,
    "SOURCE_CLOSURE": SOURCE_CLOSURE,
    "verify_support": verify_support,
}
recipe_asset = science.clone(support.recipe_asset, _NS)


class Boundary(ast.NodeTransformer):
    removed = scopes = phases = 0

    def visit_If(self, node):
        text = ast.unparse(node.test)
        if (
            "asset['recipient_scope'] == 'normal_math'" in text
            or "asset['recipient_scope'] == 'whole_family_HELD_development'" in text
        ):
            self.removed += 1
            return None
        return self.generic_visit(node)

    def visit_Tuple(self, node):
        if [getattr(e, "value", None) for e in node.elts] == [
            "normal_math",
            "whole_family_HELD_development",
        ]:
            self.scopes += 1
            return ast.copy_location(ast.Tuple(elts=[ast.Constant(SCOPE)], ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if node.value == "decode_only":
            self.phases += 1
            return ast.copy_location(ast.Constant("first_decode_only"), node)
        return node


_BOUNDARY = Boundary()
_TREE = _BOUNDARY.visit(ast.parse(inspect.getsource(support.validate_asset)))
if (_BOUNDARY.removed, _BOUNDARY.scopes, _BOUNDARY.phases) != (2, 1, 2):
    raise ValueError("Only_scope_and_first_decode_phase_validation_boundaries_required")
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _NS)
_VALIDATE = _NS["validate_asset"]


def validate_asset(asset, anchors, *, root=ROOT):
    _VALIDATE(asset, anchors, root=root)
    if (
        not typed_equal(asset["cases"], expected_cases(root))
        or asset["recipient_scope"] != SCOPE
        or asset["expected_condition_slots"] != 18
        or asset["bank_authority"].get("timing") != "first_decode_only"
        or asset["bank_authority"].get("recipient_outcomes_used_for_selection") is not False
        or asset["bank_authority"]["first_decode_position_source"]["run_directory"] != POSITION_RUN
        or asset["recipient_source"]["run_directory"] != RECIPIENT_RUN
        or asset["recipient_source"]["all_original_three_cases_without_outcome_selection"]
        is not True
    ):
        raise ValueError("Only_original_p02_all_three_and_fixed_first_decode18_allowed")
    return asset, anchors


_CONFIG_TREE = Boundary().visit(ast.parse(inspect.getsource(support.config_for)))
exec(compile(ast.fix_missing_locations(_CONFIG_TREE), __file__, "exec"), _NS)
config_for = _NS["config_for"]
_NS.update(validate_asset=validate_asset, config_for=config_for)
load_inputs = science.clone(support.load_inputs, _NS)


def build_inputs(*, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    if not (root / RECIPIENT_RUN / "artifacts.zip").is_file():
        return {}, [], {"status": "waiting_actual_original_p02_FULL", "proposals": 0}
    record, cases, rows, h0s, heads = recipient_source(root=root, plan=plan, state=state)
    template, bank_anchors, authority = read_bank(
        root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    asset, anchors = recipe_asset(
        template, bank_anchors, authority, SCOPE, record, cases, rows, h0s, heads, 1, root=root
    )
    validate_asset(asset, anchors, root=root)
    ap, pp, cp = (
        "experiments/assets/" + asset["run_name"] + ".json",
        "experiments/assets/" + asset["run_name"] + ".pt",
        "experiments/configs/" + asset["run_name"] + ".toml",
    )
    raw, pt = encoded(asset), io.BytesIO()
    torch.save(anchors, pt)
    pr = pt.getvalue()
    if (root / pp).exists():
        if not support.tensor_tree_equal(torch.load(root / pp, weights_only=True), anchors):
            raise ValueError("Original_p02_proposed_anchors_immutable")
        pr = (root / pp).read_bytes()
    config = config_for(asset, ap, raw, pp, pr)
    files = {ap: raw, pp: pr, cp: support.render_toml(config).encode()}
    entry = support.job(asset["run_name"], cp, science.LIMIT, timeout=3600)
    entry.update(
        depends_on=[],
        max_attempts=1,
        min_remaining_seconds=1200,
        expected_unique_inputs=3,
        expected_condition_slots=18,
        feature_selection_allowed=False,
        analysis=[
            {
                "argv": [
                    CPU_PYTHON,
                    "-X",
                    "pycache_prefix=/home/jdj98/mindscopex_supervision/"
                    "targeted_validation_20261007/cpu_pycache",
                    SCRIPT_PATH,
                    "--analyze-run",
                    "{run_dir}",
                    "--queue",
                    "experiments/queues/targeted_validation_20261007.json",
                    "--state",
                    "/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json",
                ],
                "timeout_seconds": 900,
            }
        ],
    )
    return (
        files,
        [entry],
        {
            "status": "original_p02_first_decode18_ready",
            "proposals": 1,
            "planned_actual_conditions": 18,
            "GPU_calls": 0,
            "queue_writes": 0,
        },
    )


def verify_source_link(asset, anchors, *, root=ROOT, checkpoint=None, plan=None, state=None):
    record, cases, rows, h0s, heads = recipient_source(root=root, plan=plan, state=state)
    template, bank_anchors, authority = read_bank(
        root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    expected, current = recipe_asset(
        template, bank_anchors, authority, SCOPE, record, cases, rows, h0s, heads, 1, root=root
    )
    if not typed_equal(expected, asset) or not support.tensor_tree_equal(current, anchors):
        raise ValueError("Fresh_original_p02_FULL_POSITION_bank_recipe_and_anchors_exact")


_NS.update(
    load_inputs=load_inputs,
    verify_source_link=verify_source_link,
    verify_baseline=verify_baseline,
    verify_identity=verify_identity,
)
_AUDIT = science.clone(support._AUDIT, {**support._AUDIT.__globals__, **_NS})
_old_marker = "DONE route decode transfer: "
if _AUDIT.__code__.co_consts.count(_old_marker) != 1:
    raise ValueError("Exactly_one_native_completed_marker_binding_required")
_AUDIT.__code__ = _AUDIT.__code__.replace(
    co_consts=tuple(
        "DONE route p02 first-decode: " if value == _old_marker else value
        for value in _AUDIT.__code__.co_consts
    )
)


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    proof = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    config = tomllib.loads((Path(run_dir) / "config.toml").read_text(encoding="utf8"))
    asset, _ = load_inputs(config, root=root)
    values, _, _ = support.verify_full_bundle(Path(run_dir), REQUIRED)
    verify_model_continuity(values["model_proof.json"], asset)
    traces = values["trajectory_ledger.json"]
    tensors = torch.load(
        Path(run_dir) / "artifacts/trajectory_states.pt", weights_only=True, map_location="cpu"
    )
    lookup = {(r["case_id"], r["arm"]): r for r in values["response_ledger.json"]}
    for row in values["response_ledger.json"]:
        if row["arm"] != "baseline":
            baseline = lookup[row["case_id"], "baseline"]
            a, b = row["condition_key"], baseline["condition_key"]
            verify_unmodified_prefill(row, traces[a], tensors[a], baseline, traces[b], tensors[b])
    return {
        **proof,
        "status": STATUS,
        "known_DISC_same_family_not_generalization": True,
        "source_p02_outcomes_used_for_selection": False,
        "recipient_statistics": support.recipient_statistics(
            values["response_ledger.json"], asset["cases"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.analyze_run:
        result = audit_run(args.analyze_run, checkpoint=args.checkpoint, plan=plan, state=state)
        support.atomic_json(args.analyze_run / "analysis.json", result)
    else:
        files, jobs, result = build_inputs(checkpoint=args.checkpoint, plan=plan, state=state)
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
