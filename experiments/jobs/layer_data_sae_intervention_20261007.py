"""Frozen DISC SAE banks applied to every layer/data input, with native OFF replay.

Only the source boundary and explicit scientific scope differ from the frozen
executor. Encoding, physical suppression, RD controls, identity, and restoration
retain the original implementation in a private namespace.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_type_bank_generic_causal_v2 as frozen  # noqa: E402

JOB = "layer_data_sae_intervention_20261007"
PREFIX = "research_20261007_layer_data_sae_"
ROLE = "layer_data_OFF_only_DISC_own_layer_SAE_causal"
FAMILY_PROTOCOL = frozen.FAMILY_PROTOCOL
ALPHA, SEEDS = frozen.ALPHA, frozen.SEEDS
FROZEN_JOB_PATH = "experiments/jobs/targeted_type_bank_generic_causal_v2.py"
FROZEN_JOB_SHA = "4b344b5d43c481305ba5ebe7847ddf1b226f8052c1d52ef3d324e6b56ce84a4e"
WEIGHT_SCOPE = "source_FULL_and_this_run_exact_named_weights"
LIMIT = (
    "OFF-only exploratory SAE suppression, not a reasoning-success-gated claim. "
    "Fit positive trap-minus-clean contrasts only on behavior-eligible original "
    "known probes or fresh DISC trap/clean; never CF, numeric controls or HELD. "
    "Freeze each own-layer feature bank before intervention, then apply it to "
    "ALL100 inputs without answer-aware routing or test clean-state donors. "
    "Each layer uses its own pinned official SAE namespace and signed TopK50. "
    "K8/K24 at fixed alpha1.25 preserve SAE bias, reconstruction error and "
    "nonpositive coefficients. RD3 match the actual recipient K24 BF16 edit "
    "norm ONLY; K8 has no K8-matched RD superiority claim. "
    "Only the last native prefill token is changed; subsequent decode unmodified. "
    "L47/L55 are upstream screens; L63 is a separate direct-readout diagnostic. "
    "Fresh HELD parameters are same-family variants, not independent new families. "
    "Known probes are posthoc, and pooled premise labels do not imply a common "
    "semantic feature. Activation contrasts do not establish feature causality. "
    "Keep all wrong, unavailable, inactive, physical alias, invalid and damaged "
    "cases in denominators. No reranking by heldout outcomes or sampled repeats. "
    "Source FULL initial/final named-weight snapshots exist and are matched to "
    "this run; consumed model files are not independently attested."
)
base, native_layer = frozen.base, frozen.native_layer
checked_layer = frozen.checked_layer


def verify_frozen_execution(root=ROOT):
    actual = hashlib.sha256((Path(root) / FROZEN_JOB_PATH).read_bytes()).hexdigest()
    if actual != FROZEN_JOB_SHA:
        raise ValueError("Frozen_native_SAE_executor_changed")
    return True


def clone(function, namespace):
    result = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def evaluate(rows, attempts, asset, **gates):
    normalized = [
        {**a, "status": "completed" if a["status"] == "aliased" else a["status"]} for a in attempts
    ]
    result = base.evaluate(rows, normalized, asset, **gates)
    result.update(
        evaluation_role=ROLE,
        layer_zero_based=checked_layer(asset["layer_zero_based"]),
        bank_group=asset["bank_group"],
        n_generated_conditions=sum(r["generation_calls"] == 1 for r in rows),
        n_aliased_conditions=sum(a["status"] == "aliased" for a in attempts),
        n_response_conditions=len(rows),
        DISC_pair_ids_tested=asset["tested_pair_ids"],
        feature_fit_pair_ids=asset["fit_pair_ids"],
        independent_final_validation=False,
        normal_arithmetic_preservation_tested=bool(gates.get("completed") and gates.get("source")),
        source_named_weight_snapshot_available=(
            asset.get("source_named_weight_snapshot") is not None
        ),
        source_named_weight_snapshot_matched=bool(gates.get("source") and gates.get("weights")),
        reasoning_success_required=False,
        reasoning_solvability_verified=False,
        OFF_only_feature_fit=True,
        counterfactual_used_for_fit=False,
        heldout_used_for_fit=False,
        numeric_controls_used_for_fit=False,
        RD_norm_reference_arm="K24",
        scope="direct_readout_diagnostic" if asset["layer_zero_based"] == 63 else "upstream_SAE",
        intervention_position="last_actual_native_prefill_token",
        interpretation_limit=LIMIT,
    )
    return result


def done_marker(summary):
    return (
        f"DONE layer/data SAE L{summary['layer_zero_based']} {summary['bank_group']}: "
        f"{summary['n_generated_conditions']}/{summary['n_planned_conditions']} generated; "
        f"{summary['n_unavailable_conditions']} unavailable"
    )


def emit_verified_done(destination, summary):
    if (
        summary.get("technical_completed") is not True
        or summary.get("causal_protocol_gate") is not True
    ):
        raise ValueError("Complete_layer_data_SAE_protocol_required")
    print(done_marker(summary), flush=True)
    return destination


class RuntimeBinding(ast.NodeTransformer):
    """Change exactly one import and one descriptive weight-continuity string."""

    def __init__(self):
        self.imports = 0
        self.scopes = 0

    def visit_ImportFrom(self, node):
        if node.module == "scripts" and any(
            n.name == "prepare_targeted_type_bank_generic_causal_v2_20261007"
            and n.asname == "builder"
            for n in node.names
        ):
            if len(node.names) != 1:
                raise ValueError("Unique_builder_import_required")
            node.names[0].name = "prepare_layer_data_sae_intervention_20261007"
            self.imports += 1
        return node

    def visit_Constant(self, node):
        if node.value == "this_run_initial_to_final_not_historical":
            self.scopes += 1
            node.value = WEIGHT_SCOPE
        return node


verify_frozen_execution()
_BOUND = {
    **vars(frozen),
    "ROOT": ROOT,
    "JOB": JOB,
    "PREFIX": PREFIX,
    "ROLE": ROLE,
    "LIMIT": LIMIT,
    "evaluate": evaluate,
    "emit_verified_done": emit_verified_done,
}
generate_native = clone(frozen.generate_native, _BOUND)
_BOUND["generate_native"] = generate_native
_BINDING = RuntimeBinding()
_TREE = _BINDING.visit(ast.parse(inspect.getsource(frozen.run)))
if (_BINDING.imports, _BINDING.scopes) != (1, 1):
    raise ValueError("Exactly_one_builder_and_weight_scope_binding_required")
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _BOUND)
run = _BOUND["run"]


if __name__ == "__main__":
    # The canonical encoder is CPU single-row GEMV. Avoid CPU oversubscription
    # in Colab without changing its frozen FP64 -> FP32 numeric recipe.
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
