"""Transport-safe v2 binding; the frozen LOFO scientific body is unchanged."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_cat_v4_leave_one_out as frozen  # noqa: E402

JOB = "targeted_cat_v4_leave_one_out_v2"
PREFIX = "research_20261007_cat_v4_lofo_v2_"
FROZEN_DRIVER_SHA = "7617468bbe3f962df509007657c2ec292624b5c565e4267f09cd5a9c376c206f"
ROLE = frozen.ROLE
LIMIT = frozen.LIMIT


def bound_run(*, root=ROOT, loader=None):
    """Private globals only; exactly one builder-import module is changed."""
    if hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest() != FROZEN_DRIVER_SHA:
        raise ValueError("Exact_frozen_LOFO_scientific_body_required")
    tree = ast.parse(inspect.getsource(frozen.run))
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    expected = [
        node
        for node in imports
        if node.module == "scripts"
        and [(item.name, item.asname) for item in node.names]
        == [("prepare_targeted_cat_v4_leave_one_out_20261007", "builder")]
    ]
    if len(expected) != 1:
        raise ValueError("Exactly_one_frozen_builder_import_boundary_required")
    expected[0].names[0].name = "prepare_targeted_cat_v4_leave_one_out_v2_20261007"
    namespace = {**vars(frozen), "ROOT": Path(root), "JOB": JOB, "PREFIX": PREFIX}
    if loader is not None:
        namespace["load_generation_model"] = loader
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace["run"]


def run(config_path, output_root):
    return bound_run()(config_path, output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
