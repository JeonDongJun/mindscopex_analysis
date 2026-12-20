"""Opus precedence: OFF-only discovery, native own-layer prefill intervention.

This is a separate development experiment, not permission obtained from reasoning
success. It privately binds the frozen native causal executor and never mutates
that executor's globals or the original source observations.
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

JOB = "targeted_opus_precedence_off_causal_20261007"
PREFIX = "research_20261007_focus_precedence_"
ROLE = "posthoc_Opus_precedence_OFF_only_DISC_own_layer_prefill_causal"
PAIR_ID = "opus1007_premise_precedence_chain_vs_parallel_crews"
GATE = "OFF_designated_foil_clean_correct_reasoning_unverified"
FAMILY_PROTOCOL = frozen.FAMILY_PROTOCOL
ALPHA, SEEDS = frozen.ALPHA, frozen.SEEDS
FROZEN_JOB_PATH = "experiments/jobs/targeted_type_bank_generic_causal_v2.py"
FROZEN_JOB_SHA = "4b344b5d43c481305ba5ebe7847ddf1b226f8052c1d52ef3d324e6b56ce84a4e"
LIMIT = (
    "One posthoc Opus precedence family, three literal trap/clean/CF inputs. "
    "Original OFF trap5/gold10, clean10 and CF5 are the discovery boundary. "
    "Reasoning ON4096 and ON8192 are truncated, not evidence of solvability. "
    "Fit only the original OFF trap/clean prefill states, never CF or ON states. "
    "Each of L47/L55/L63 uses its own official SAE namespace and positive signed "
    "TopK50 trap-minus-clean contrasts; K8/K24, fixed alpha1.25, identity and "
    "RD3 matched to actual recipient K24 edit norm. "
    "RD3 control K24 only; K8 is exploratory, without a K8-matched superiority claim. "
    "Last native prefill token only: first output token may change, "
    "subsequent decode is unmodified. "
    "Preserve SAE bias/reconstruction error and nonpositive coefficients. "
    "Physical no-op/duplicate banks may alias only exactly identical BF16 "
    "states, with explicit denominators. Wrong, invalid, truncated and "
    "unavailable results stay visible. No retries, head precision crossing, "
    "outcome-driven layer/strength tuning, intuition-feature claim, independent "
    "heldout validation or historical named-weight fabrication. "
    "Trap/clean differ in multiple textual cues, not one isolated semantic axis."
)
base, native_layer = frozen.base, frozen.native_layer


def verify_frozen_execution(root=ROOT):
    if hashlib.sha256((Path(root) / FROZEN_JOB_PATH).read_bytes()).hexdigest() != FROZEN_JOB_SHA:
        raise ValueError("Frozen_native_own_layer_executor_changed")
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
        layer_zero_based=native_layer.checked_layer(asset["layer_zero_based"]),
        n_generated_conditions=sum(r["generation_calls"] == 1 for r in rows),
        n_aliased_conditions=sum(a["status"] == "aliased" for a in attempts),
        n_response_conditions=len(rows),
        DISC_pair_ids_tested=[PAIR_ID],
        independent_final_validation=False,
        normal_arithmetic_preservation_tested=False,
        historical_named_snapshot_claimed=False,
        reasoning_success_required=False,
        reasoning_solvability_verified=False,
        OFF_only_feature_fit=True,
        counterfactual_used_for_fit=False,
        intervention_position="last_actual_native_prefill_token",
        interpretation_limit=LIMIT,
    )
    return result


def emit_verified_done(destination, summary):
    if (
        summary.get("technical_completed") is not True
        or summary.get("causal_protocol_gate") is not True
    ):
        raise ValueError("Complete_Opus_OFF_only_native_protocol_required")
    print(
        f"DONE Opus OFF-only precedence L{summary['layer_zero_based']}: "
        f"{summary['n_generated_conditions']}/{summary['n_planned_conditions']} generated; "
        f"{summary['n_unavailable_conditions']} unavailable",
        flush=True,
    )
    return destination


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
_TREE = ast.parse(inspect.getsource(frozen.run))
_IMPORTS = [
    n
    for n in ast.walk(_TREE)
    if isinstance(n, ast.ImportFrom)
    and n.module == "scripts"
    and any(
        a.name == "prepare_targeted_type_bank_generic_causal_v2_20261007" and a.asname == "builder"
        for a in n.names
    )
]
if len(_IMPORTS) != 1 or len(_IMPORTS[0].names) != 1:
    raise ValueError("Exactly_one_frozen_runtime_builder_binding_required")
_IMPORTS[0].names[0].name = "prepare_opus_precedence_off_causal_20261007"
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _BOUND)
run = _BOUND["run"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
