"""Posthoc known-context pair versus two individuals, literal frozen FP64 recipe."""

from __future__ import annotations

import argparse
import ast
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_cat_v4_leave_one_out as frozen  # noqa: E402

JOB = "targeted_cat_pair_sufficiency"
PREFIX = "research_20261007_cat_pair_"
ROLE = "posthoc_known_cat_DISC_pair_sufficiency_not_global_minimum"
v4, causal = frozen.v4, frozen.causal
TRAP, ALPHA, FEATURES, SEEDS = frozen.TRAP, frozen.ALPHA, frozen.FEATURES, frozen.SEEDS
BANKS = {"pair80014_35159": (80014, 35159), "single80014": (80014,), "single35159": (35159,)}
LIMIT = (
    "Posthoc after actual LOFO on one already known cat DISC input: whether the "
    "fixed pair80014/35159 or either individual suffices in this context. Not a "
    "global minimum, semantic intuition label or independent validation. Original "
    "v4 fourteen-row FP64 signed-positive coefficients and decoder directions, "
    "native BF16, fixed alpha1.25. Older FP32 single-feature experiments are NOT "
    "exact-condition negative evidence and are not reused. Each bank has its own "
    "same-realized-norm full24 and prespecified RD3 controls. Current actual LOFOv2 "
    "whole named weights, own h0, native prompt/output IDs and baseline/full bridge "
    "head evidence are exact. Older original v4 missing-head scope is preserved. "
    "At most18 current actual calls; only same physical post from an earlier actual "
    "current call can alias, with exact observed head/token/output proof. "
    "No archive aliases, strength selection or new clean/generalization claim."
)


def clone(function, namespace):
    result = types.FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def make_posts(h0, sparse, directions, random_directions):
    v4.checked_vector(h0, torch.bfloat16)
    full, _ = v4.canonical_unit(h0, sparse, directions, FEATURES)
    full_delta = (full.float() - h0.float()).contiguous()
    posts = {"identity": h0.clone(), "bridge_full24": v4.scaled_post(h0, full_delta, ALPHA)}
    geometry = {
        arm: {"available": True, "actual_l2": v4.physical_norm(post.float() - h0.float())}
        for arm, post in posts.items()
    }
    for name, ids in BANKS.items():
        unit, active = v4.canonical_unit(h0, sparse, directions, ids)
        delta = (unit.float() - h0.float()).contiguous()
        posts[name] = v4.scaled_post(h0, delta, ALPHA)
        target = v4.physical_norm(posts[name].float() - h0.float())
        geometry[name] = {
            "available": True,
            "nominal_feature_ids": list(ids),
            "active_features": active,
            "alpha": ALPHA,
            "alpha1_actual_delta_sha256": v4.tensor_digest(delta),
            "alpha1_actual_l2": v4.physical_norm(delta),
            "actual_l2": target,
            "selection_role": ROLE,
            "old_FP32_single_feature_outcome_reused": False,
        }
        arm = name + "__matched_full"
        posts[arm], geometry[arm] = v4.match_norm(h0, full_delta, target, max_scale=ALPHA)
        geometry[arm].update(
            target_arm=name, active_count_matched=False, source_direction="original_full24"
        )
        for seed in SEEDS:
            arm = name + "__RD_" + str(seed)
            direction = v4.checked_vector(random_directions[seed], torch.float32)
            posts[arm], geometry[arm] = v4.match_norm(
                h0, direction, target, max_scale=float(max(1.0, 2.0 * target))
            )
            geometry[arm].update(
                target_arm=name, random_seed=seed, direction_sha256=v4.tensor_digest(direction)
            )
    return posts, geometry


def planned_attempts(cases):
    if len(cases) != 1 or cases[0]["case_id"] != TRAP:
        raise ValueError("One_known_original_cat_DISC_recipient_required")
    arms = (
        "baseline",
        "identity",
        "bridge_full24",
        *(
            arm
            for name in BANKS
            for arm in (name, name + "__matched_full", *(name + "__RD_" + str(s) for s in SEEDS))
        ),
    )
    return [{"case_id": TRAP, "arm": arm, "status": "not_run"} for arm in arms]


def scheduling_plan(cases, posts, geometry, archive_posts):
    cache, result = {}, []
    for slot in planned_attempts(cases):
        arm = slot["arm"]
        if arm == "baseline":
            result.append({**slot, "planned_execution": "actual_current_generation"})
            continue
        if geometry[arm].get("available") is not True:
            result.append({**slot, "planned_execution": "unavailable"})
            continue
        post, sha = posts[arm], v4.tensor_digest(posts[arm])
        previous = cache.get(sha)
        mandatory = arm in ("identity", "bridge_full24")
        if not mandatory and previous and torch.equal(post, previous[1]):
            result.append(
                {**slot, "planned_execution": "current_exact_alias", "reference_arm": previous[0]}
            )
        else:
            result.append({**slot, "planned_execution": "actual_current_generation"})
            cache[sha] = (arm, post)
    return result


def verify_source_baseline(row, captured, archived, h0):
    frozen.verify_source_baseline(row, captured, archived, h0)
    if row["first_head_input_sha256"] != archived["first_head_input_sha256"] or not v4.typed_equal(
        row["first_head_logits"], archived["first_head_logits"]
    ):
        raise ValueError("Actual_current_LOFO_baseline_native_head_changed")


def evaluate(rows, attempts, asset, *, complete, source, identity, weights, restored):
    valid = bool(
        complete
        and len(attempts) == 18
        and all(
            a["status"] in ("completed", "current_exact_alias", "unavailable") for a in attempts
        )
    )
    lookup = {r["arm"]: r for r in rows}
    results = []
    for name, ids in BANKS.items():
        result = {"bank": name, "nominal_feature_ids": list(ids)}
        for label, arm in (
            ("candidate", name),
            ("matched_full", name + "__matched_full"),
            *(("RD_" + str(s), name + "__RD_" + str(s)) for s in SEEDS),
        ):
            row = lookup.get(arm)
            result[label] = {
                "available": row is not None,
                "answer": row["answer"] if row else None,
                "label": row["evaluation_label"] if row else None,
                "origin": row["generation_origin"] if row else None,
                "actual_edit_l2": row["actual_edit_l2"] if row else None,
            }
        results.append(result)
    return {
        "evaluation_role": ROLE,
        "technical_completed": valid,
        "causal_protocol_gate": bool(valid and source and identity and weights and restored),
        "source_replay_passed": source,
        "identity_passed": identity,
        "source_weight_identity_passed": weights,
        "restoration_passed": restored,
        "n_planned_conditions": 18,
        "n_actual_current_generations": sum(a["status"] == "completed" for a in attempts),
        "n_archived_references": 0,
        "n_current_exact_aliases": sum(a["status"] == "current_exact_alias" for a in attempts),
        "n_unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "independent_causal_inputs": 1,
        "source_baseline_bridge_inputs": 1,
        "minimum_bank_established": False,
        "independent_final_validation": False,
        "SAE_loaded_in_current_generation": False,
        "results": results,
        "interpretation_limit": LIMIT,
    }


_BOUND = dict(vars(frozen))
_BOUND.update(
    ROOT=ROOT,
    JOB=JOB,
    PREFIX=PREFIX,
    ROLE=ROLE,
    LIMIT=LIMIT,
    make_posts=make_posts,
    planned_attempts=planned_attempts,
    scheduling_plan=scheduling_plan,
    verify_source_baseline=verify_source_baseline,
    evaluate=evaluate,
)
for _name in ("load_generation_model", "own_sparse", "generate_actual"):
    _BOUND[_name] = clone(getattr(frozen, _name), _BOUND)
load_generation_model = _BOUND["load_generation_model"]
own_sparse = _BOUND["own_sparse"]
generate_actual = _BOUND["generate_actual"]


class _BoundedRun(ast.NodeTransformer):
    imports = slices = bridge = 0

    def visit_ImportFrom(self, node):
        if node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_cat_v4_leave_one_out_20261007":
                    alias.name = "prepare_targeted_cat_pair_sufficiency_20261007"
                    self.imports += 1
        return node

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in ("plan", "attempts")
            and isinstance(node.slice, ast.Slice)
            and isinstance(node.slice.lower, ast.Constant)
            and node.slice.lower.value == 4
        ):
            node.slice.lower.value = 1
            self.slices += 1
        return node

    def visit_If(self, node):
        self.generic_visit(node)
        if ast.unparse(node.test) == "arm.startswith('bridge_')":
            node.body.append(
                ast.parse("builder.verify_source_bridge(row, captured, asset, anchors, arm)").body[
                    0
                ]
            )
            self.bridge += 1
        return node


_MODULE = ast.parse(Path(frozen.__file__).read_text(encoding="utf8"))
_RUNS = [node for node in _MODULE.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
if len(_RUNS) != 1:
    raise ValueError("One_run_definition_in_actual_frozen_module_bytes_required")
_TREE = ast.Module(body=_RUNS, type_ignores=[])
_REWRITE = _BoundedRun()
_TREE = _REWRITE.visit(_TREE)
if (_REWRITE.imports, _REWRITE.slices, _REWRITE.bridge) != (1, 2, 1):
    raise ValueError("Exactly_import_two_baseline_count_slices_and_native_bridge_gate_required")
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _BOUND)
run = _BOUND["run"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
