"""New normal8 source boundary; frozen native L63 transfer arithmetic/audits unchanged."""

from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_numeral45_fixed_bank_causal as science  # noqa: E402
from scripts import build_targeted_numeral45_control_20261007 as creator  # noqa: E402
from scripts import prepare_targeted_warranty_fixed_bank_causal_20261007 as original  # noqa: E402
from scripts import (  # noqa: E402
    prepare_targeted_warranty_fixed_bank_causal_v2_20261007 as transport,
)

JOB_PATH = "experiments/jobs/targeted_numeral45_fixed_bank_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_numeral45_fixed_bank_causal_20261007.py"
ASSET_PATH = creator.ASSET_PATH
ASSET_SHA = "faeb39c5edbb067c5aa90c1043559e0ff73443b502f7cf7fec170a3c7b9fcc63"
SOURCE_JOB_ID = "targeted_20261007_numeral45control8_27b_c01"
BANK_RUN = original.BANK_RUN
KIND = "native_V1_FULL_frozen_normal8_posthoc_numeral45_recipient"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (JOB_PATH, SCRIPT_PATH, creator.SCRIPT_PATH, ASSET_PATH, *transport.SOURCE_CLOSURE)
    )
)
PINS = {
    **transport.PINS,
    transport.JOB_PATH: "ef60ada56334fec7fdfd5dff862affb8e8f5cecdde4adf4dd596ec911a159e72",
    transport.SCRIPT_PATH: "558d32fe2e0258ed935d20add065595fd518aaafd90bd082948daa4d4f33d0cf",
    creator.SCRIPT_PATH: "1a2b5e20965fd67ef528f4942e5921c89db7b9e8471a37959e53bfd274c5593e",
}


def creator_for_root(*, root=ROOT, _literal_builder=creator.build_asset):
    """The literal normal8 math/original prompts are independent of filesystem state."""
    return _literal_builder()


class Normal8Boundary(ast.NodeTransformer):
    """Only recipient counts/labels/CLI names change; no numeric/causal code touched."""

    def __init__(self, function):
        self.function = function
        self.row_count_rewrites = 0
        self.chunk_rewrites = 0

    def visit_Name(self, node):
        if node.id == "warranty_run":
            node.id = "control_run"
        return node

    def visit_arg(self, node):
        if node.arg == "warranty_run":
            node.arg = "control_run"
        return node

    def visit_keyword(self, node):
        if node.arg == "warranty_run":
            node.arg = "control_run"
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if node.attr == "warranty_run":
            node.attr = "control_run"
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if type(node.value) is int and self.function == "read_recipient" and node.value == 24:
            self.row_count_rewrites += 1
            return ast.copy_location(ast.Constant(16), node)
        if type(node.value) is int and self.function == "build_inputs" and node.value == 72:
            return ast.copy_location(ast.Constant(48), node)
        if isinstance(node.value, str):
            text = (
                node.value.replace("all12", "all8")
                .replace("All12", "All8")
                .replace("Whole12", "Whole8")
            )
            text = text.replace("warranty12", "numeral45control8").replace(
                "warranty_recipient", "numeral45_recipient"
            )
            if text == "--warranty-run":
                text = "--control-run"
            return ast.copy_location(ast.Constant(text), node)
        return node

    def visit_Compare(self, node):
        if (
            self.function == "validate_asset_anchors"
            and isinstance(node.left, ast.Subscript)
            and isinstance(node.left.slice, ast.Constant)
            and node.left.slice.value == "case_chunk_index"
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.NotIn)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Tuple)
            and [item.value for item in node.comparators[0].elts] == [0, 1]
        ):
            self.chunk_rewrites += 1
            node.comparators[0] = ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load())
        return self.generic_visit(node)


def namespace():
    proxy = SimpleNamespace(
        **{key: value for key, value in vars(creator).items() if not key.startswith("__")}
    )
    proxy.build_asset = creator_for_root
    ns = {
        **vars(original),
        "__name__": __name__,
        "ROOT": ROOT,
        "science": science,
        "creator": proxy,
        "JOB_PATH": JOB_PATH,
        "SCRIPT_PATH": SCRIPT_PATH,
        "ASSET_PATH": ASSET_PATH,
        "ASSET_SHA": ASSET_SHA,
        "SOURCE_JOB_ID": SOURCE_JOB_ID,
        "BANK_RUN": BANK_RUN,
        "KIND": KIND,
        "SOURCE_CLOSURE": SOURCE_CLOSURE,
        "PINS": PINS,
    }
    for node in ast.parse(Path(original.__file__).read_text(encoding="utf8")).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        transform = Normal8Boundary(node.name)
        tree = ast.fix_missing_locations(
            transform.visit(ast.Module(body=[copy.deepcopy(node)], type_ignores=[]))
        )
        if node.name == "read_recipient" and transform.row_count_rewrites != 1:
            raise ValueError("One_original_whole24_source_row_count_boundary_required")
        if node.name == "validate_asset_anchors" and transform.chunk_rewrites != 1:
            raise ValueError("One_original_two_chunk_boundary_required")
        exec(compile(tree, original.__file__, "exec"), ns)
    inherited = ns["private_namespace"]()
    ns.update(
        _BOUND=inherited,
        _VERIFY=inherited["verify_frozen_support"],
        _VALIDATE=inherited["validate_asset_anchors"],
    )
    original_validate = ns["validate_asset_anchors"]

    def validate(asset, anchors, *, root=ROOT):
        if (
            type(asset.get("case_chunk_index")) is not int
            or asset["case_chunk_index"] != 0
            or len(asset.get("cases", [])) != 8
            or asset["bank_authority"].get("source_run_directories") != [BANK_RUN]
            or asset.get("normal_control_not_reasoning_lure") is not True
            or asset.get("all8_before_outcome_selection") is not True
            or asset.get("logical_condition_plan") != 48
            or asset.get("physical_alias_protocol")
            != "original_same_input_exact_BF16_post_actual_head_tokens"
        ):
            raise ValueError("All8_original_fixed_bank_normal_safety_scope_required")
        return original_validate(asset, anchors, root=root)

    ns["validate_asset_anchors"] = validate
    inherited.update(
        verify_frozen_support=ns["verify_frozen_support"],
        validate_asset_anchors=validate,
        recipients=ns["recipients"],
        recheck_recipient_source=ns["recheck_recipient_source"],
    )
    ns.update(
        {
            key: inherited[key]
            for key in ("load_inputs", "config_for", "verify_model_continuity", "audit_run")
        }
    )
    return ns


_NAMESPACE = namespace()
for _key, _value in _NAMESPACE.items():
    if not _key.startswith("__"):
        globals()[_key] = _value


_BUILD = _NAMESPACE["build_inputs"]


def build_inputs(*, control_run=None, root=ROOT, checkpoint=None, plan=None, state=None):
    """No actual full source means zero bank work, proposal, input writes or GPU calls."""
    # Add only prospective safety-scope fields at the single immutable asset boundary.
    original_validate = _NAMESPACE["validate_asset_anchors"]
    namespace_view = {**_NAMESPACE}
    from types import FunctionType

    def sealed_validate(asset, anchors, *, root=ROOT):
        asset.update(
            normal_control_not_reasoning_lure=True,
            all8_before_outcome_selection=True,
            logical_condition_plan=48,
            physical_alias_protocol="original_same_input_exact_BF16_post_actual_head_tokens",
        )
        return original_validate(asset, anchors, root=root)

    namespace_view["validate_asset_anchors"] = sealed_validate
    build = FunctionType(
        _BUILD.__code__, namespace_view, _BUILD.__name__, _BUILD.__defaults__, _BUILD.__closure__
    )
    build.__kwdefaults__ = dict(_BUILD.__kwdefaults__ or {})
    files, jobs, status = build(
        control_run=control_run, root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    for job in jobs:
        job["min_remaining_seconds"] = 1200
        job["expected_actual_generations"] = None
        job["physical_exact_aliases_preserved"] = True
        job["feature_fit_allowed"] = False
        for analysis in job["analysis"]:
            analysis["argv"][1:1] = [
                "-X",
                "pycache_prefix=/home/jdj98/mindscopex_supervision/targeted_validation_20261007/cpu_pycache",
            ]
            analysis["timeout_seconds"] = 3600
    status.update(
        normal_control_not_reasoning_lure=True,
        source_family_count=1,
        feature_fit_allowed=False,
        logical_conditions_if_ready=48,
        actual_generations_not_claimed_before_runtime=True,
        aliases_are_independent_samples=False,
    )
    return files, jobs, status


_NAMESPACE["build_inputs"] = build_inputs


if __name__ == "__main__":
    _NAMESPACE["main"]()
