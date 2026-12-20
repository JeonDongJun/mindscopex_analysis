"""Explicit L63-only binding of byte-frozen L55 transfer functions.

Only layer literals, layer labels and the runtime's helper import are adapted.
The frozen files, selection rule, numerical recipe and FULL gates are untouched.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path

JOB_PATH = "experiments/jobs/targeted_fixed_bank_transfer.py"
HELPER_PATH = "scripts/prepare_targeted_fixed_bank_transfer_20261007.py"
NEW_HELPER_MODULE = "prepare_targeted_fixed_bank_transfer_l63_v2_20261007"
FROZEN = {
    JOB_PATH: "a6b8d1cffdd0dfc941015cac253d11c651d8fc305df882933c809329a0f23d9e",
    HELPER_PATH: "735a04afa84f3bb1a0b548af500eb6421ff7e72a895f29ea4dcd3a25b8dff915",
}


def verify_frozen(root):
    for path, expected in FROZEN.items():
        if hashlib.sha256((Path(root) / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Byte_frozen_transfer_support_changed")


class Layer63(ast.NodeTransformer):
    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 55:
            return ast.copy_location(ast.Constant(63), node)
        if isinstance(node.value, str):
            value = node.value
            value = (
                "63" if value == "55"
                else value.replace("L55", "L63").replace("layer55", "layer63")
            )
            return ast.copy_location(ast.Constant(value), node)
        return node

    def visit_ImportFrom(self, node):
        if node.module == "scripts":
            for alias in node.names:
                if alias.name == "prepare_targeted_fixed_bank_transfer_20261007":
                    alias.name = NEW_HELPER_MODULE
        return node


def bind_functions(module, namespace):
    """Rebind only functions owned by the pinned module; imports are not patched."""
    source = ast.parse(Path(module.__file__).read_text(encoding="utf8"))
    for node in source.body:
        if isinstance(node, ast.FunctionDef):
            tree = ast.Module(body=[copy.deepcopy(node)], type_ignores=[])
            tree = ast.fix_missing_locations(Layer63().visit(tree))
            exec(compile(tree, module.__file__, "exec"), namespace)
    return namespace
