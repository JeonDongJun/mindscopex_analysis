"""V2 presentation pin only; saved signedTop50/positive/BF16 record checks unchanged."""

from __future__ import annotations

import sys
from pathlib import Path
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import export_targeted_numeral45_feature_activations_20261007 as original  # noqa: E402
from scripts import export_targeted_numeral45_fixed_bank_causal_v2_20261007 as view  # noqa: E402

ORIGINAL_SHA = "eb094acc4e8191ce012d1c29a6b70a407e9bc4446e78cf78c3fbddc09f452d9c"
PRESENTATION_SHA = "3f5f5d2f6c1a17461b28a4559f8dd12d35fa6ecbec8fd201e1c9dd21c3c4d875"
SCRIPT_PATH = "scripts/export_targeted_numeral45_feature_activations_v2_20261007.py"


def namespace():
    if original.file_sha(original.__file__) != ORIGINAL_SHA:
        raise ValueError("Frozen_original_saved_feature_table_reader_changed")
    proxy = SimpleNamespace(**{**vars(original.presentation), **vars(view)})
    ns = {
        **vars(original),
        "ROOT": ROOT,
        "__file__": __file__,
        "presentation": proxy,
        "PRESENTATION_SHA": PRESENTATION_SHA,
    }
    old_path = "scripts/export_targeted_numeral45_fixed_bank_causal_20261007.py"
    new_path = view.SCRIPT_PATH
    for key, function in vars(original).items():
        if not isinstance(function, FunctionType) or function.__module__ != original.__name__:
            continue
        code = function.__code__
        if key == "read_saved":
            if code.co_consts.count(old_path) != 1:
                raise ValueError("One_original_presentation_source_path_boundary_required")
            code = code.replace(
                co_consts=tuple(
                    new_path if value == old_path else value for value in code.co_consts
                )
            )
        clone = FunctionType(
            code, ns, function.__name__, function.__defaults__, function.__closure__
        )
        clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
        ns[key] = clone
    return ns


_BOUND = namespace()
read_saved, outputs, main = (_BOUND[name] for name in ("read_saved", "outputs", "main"))


if __name__ == "__main__":
    main()
