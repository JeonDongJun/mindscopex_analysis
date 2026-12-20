"""Run allowlisted local CPU audits in the existing Windows environment.

This is not an installer or an experiment dispatcher. Only a single audit or
analysis of an existing repository run directory is accepted; queue preparation,
--apply, model execution, arbitrary scripts, and outside paths are never routed.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

WSL_ROOT = "/mnt/d/dev/colab"
WINDOWS_ROOT = PureWindowsPath("D:/dev/colab")
WINDOWS_PYTHON = WSL_ROOT + "/.venv/Scripts/python.exe"
NATIVE_CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
NATIVE_CPU_SCRIPTS = frozenset({
    "append_greedy_clean_clarification_20261006.py",
    "append_greedy_fixed_direction_type_transfer_20261006.py",
    "append_greedy_cached_type_causal_20261006.py",
})
TIMEOUT_SECONDS = 90
AUDIT_FLAGS = frozenset({"--audit-run", "--analyze-run"})
ALLOWED_SCRIPTS = frozenset(
    {
        "append_greedy_clean_clarification_20261006.py",
        "append_greedy_width_transfer_20261006.py",
        "append_greedy_output_sensitivity_20261006.py",
        "append_greedy_cat_question_cross_20261006.py",
        "append_greedy_hagendorff_transfer_20261006.py",
        "append_greedy_cat_composition_20261006.py",
        "append_greedy_race_question_cross_20261006.py",
        "append_greedy_cat_main_norm_20261006.py",
        "append_greedy_precision_bridge_20261006.py",
        "append_greedy_sae_domain_preflight_20261006.py",
        "append_greedy_prompt_budget_cross_20261006.py",
        "append_greedy_loader_diagnostic_20261006.py",
        "append_greedy_strength_precision_curve_20261006.py",
        "append_greedy_counterfactual_behavior_20261006.py",
        "append_greedy_cached_type_preflight_20261006.py",
        "append_greedy_cached_type_causal_20261006.py",
        "append_greedy_fixed_direction_type_transfer_20261006.py",
    }
)


class AuditBridgeRefused(ValueError):
    pass


def _relative_repo_path(value):
    raw = str(value)
    if (
        not raw
        or "\\" in raw
        or any(ord(char) < 32 for char in raw)
        or ".." in PurePosixPath(raw).parts
        or "//" in raw
    ):
        raise AuditBridgeRefused("Unsafe repository audit path")
    path = PurePosixPath(raw)
    if path.is_absolute():
        try:
            path = path.relative_to(PurePosixPath(WSL_ROOT))
        except ValueError as error:
            raise AuditBridgeRefused("Audit path is outside the repository") from error
    return path


def bridge_command(script_path, argv, *, root=WSL_ROOT, native=False):
    """Pure command construction: map only exact repository script/run paths."""
    if str(root).rstrip("/") != WSL_ROOT:
        raise AuditBridgeRefused("CPU bridge requires the exact mounted repository")
    if len(argv) != 2 or argv[0] not in AUDIT_FLAGS:
        raise AuditBridgeRefused("CPU bridge accepts only one audit/analysis run")
    script = _relative_repo_path(script_path)
    if script.parent != PurePosixPath("scripts") or script.name not in ALLOWED_SCRIPTS:
        raise AuditBridgeRefused("Script is not an allowlisted CPU auditor")
    if type(native) is not bool or native and script.name not in NATIVE_CPU_SCRIPTS:
        raise AuditBridgeRefused("Native CPU routing requires an exact supported auditor")
    run = _relative_repo_path(argv[1])
    if run.parent != PurePosixPath("results/runs") or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}", run.name
    ):
        raise AuditBridgeRefused("Audit target must be one existing results/runs directory")
    if native:
        return [NATIVE_CPU_PYTHON, str(PurePosixPath(WSL_ROOT) / script),
                argv[0], str(PurePosixPath(WSL_ROOT) / run)]
    return [
        WINDOWS_PYTHON,
        str(WINDOWS_ROOT.joinpath(*script.parts)),
        argv[0],
        str(WINDOWS_ROOT.joinpath(*run.parts)),
    ]


def _forward(stream, content):
    if not content:
        return
    if isinstance(content, str):
        stream.write(content)
    elif hasattr(stream, "buffer"):
        stream.buffer.write(content)
        stream.buffer.flush()
    else:
        stream.write(content.decode("utf-8", errors="replace"))


def maybe_bridge_audit(
    script_path, argv, *, root=WSL_ROOT, runner=None, platform=None, torch_available=None
):
    """Return child exit code when routed; None means normal local execution.

    Call BEFORE imports requiring torch, and only under ``__name__ == '__main__'``.
    No build/prepare/apply invocation can be routed, even if torch is unavailable.
    """
    platform = sys.platform if platform is None else platform
    if platform != "linux" or not any(flag in AUDIT_FLAGS for flag in argv):
        return None
    if torch_available is None:
        torch_available = importlib.util.find_spec("torch") is not None
    if torch_available:
        return None
    try:
        native = (Path(str(script_path)).name in NATIVE_CPU_SCRIPTS
                  and Path(NATIVE_CPU_PYTHON).is_file())
        command = bridge_command(script_path, argv, root=root, native=native)
        run_path = Path(WSL_ROOT) / _relative_repo_path(argv[1])
        script_file = Path(WSL_ROOT) / _relative_repo_path(script_path)
        repo = Path(WSL_ROOT).resolve()
        if (
            not Path(command[0]).is_file()
            or not script_file.is_file()
            or not run_path.is_dir()
            or not run_path.resolve().is_relative_to(repo)
            or not script_file.resolve().is_relative_to(repo)
        ):
            raise AuditBridgeRefused("Existing local CPU environment or audit target unavailable")
        environment = dict(os.environ)
        environment.update(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        result = (runner or subprocess.run)(
            command,
            cwd=WSL_ROOT,
            env=environment,
            shell=False,
            capture_output=True,
            check=False,
            timeout=TIMEOUT_SECONDS,
        )
        _forward(sys.stdout, result.stdout)
        _forward(sys.stderr, result.stderr)
        return result.returncode
    except subprocess.TimeoutExpired as error:
        _forward(sys.stdout, error.stdout)
        _forward(sys.stderr, error.stderr)
        print("CPU audit bridge timed out", file=sys.stderr)
        return 124
    except (AuditBridgeRefused, OSError):
        print("CPU audit bridge refused or local interpreter unavailable", file=sys.stderr)
        return 78
