"""Local filesystem helpers for Colab experiment artifacts."""

from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from pathlib import Path

EXCLUDED_SOURCE_DIRS = {
    ".git",
    ".venv",
    ".ruff_cache",
    ".pytest_cache",
    ".vscode",
    "__pycache__",
    "_workspace",
    "outputs",
    "results",
    "multirun",
    "wandb",
    "dist",
    "build",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".npy"}
EXCLUDED_SOURCE_FILES = {".env"}
FACTORIAL_SAE_MANIFESTS = {
    "Qwen/Qwen3.5-27B": (
        "experiments/assets/targeted_27b_sae_layer_manifest_20261007.json",
        "d15d92dbfde6abf40e0ea182ed7067ed1fa318bb45ff5fff4ab459fba3faea71",
    ),
    "default": (
        "experiments/assets/multisize_sae_manifest_20261008.json",
        "618632214887186331c1b9596d46144bb30daae8dfe4255dc828bd686db5d3fb",
    ),
}


def factorial_required_assets(config: dict, repo_root: Path) -> list[str]:
    """Include explicit inputs AND the frozen SAE helper's implicit manifest."""
    if config.get("run", {}).get("job") != "lure_mechanism_factorial_v3_20261031":
        raise ValueError("Factorial_asset_inventory_is_job_specific")
    model = config.get("model", {}).get("id")
    if model not in {
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-27B",
        "Qwen/Qwen3.5-35B-A3B",
    }:
        raise ValueError("Known_factorial_model_for_implicit_SAE_manifest_required")
    probe = config.get("probe", {})
    keys = ("dataset_path", "bank_path", "bank_manifest_path", "model_manifest_path")
    if any(not isinstance(probe.get(key), str) or not probe[key] for key in keys):
        raise ValueError("Factorial_v3_requires_all_frozen_asset_paths_before_packaging")
    required = [probe[key] for key in keys]
    if "fixed_policy_path" in probe:
        required.append(probe["fixed_policy_path"])
    relative, expected = FACTORIAL_SAE_MANIFESTS.get(model, FACTORIAL_SAE_MANIFESTS["default"])
    path = repo_root / relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Frozen_implicit_SAE_manifest_required_before_factorial_packaging")
    return required + [relative]


def make_source_archive(
    repo_root: Path,
    destination: Path,
    *,
    scoped_asset_directory: str | None = None,
    required_scoped_assets: list[str] | None = None,
    asset_scope_job: str | None = None,
) -> Path:
    """Optionally carry only the current run's assets from one explicit subtree.

    All callers without a scope retain the original archive behavior. The scope
    prevents recovered large parent ledgers from accumulating in every new job.
    """
    root = repo_root.resolve()
    scope = None
    required = set(required_scoped_assets or [])
    if scoped_asset_directory is not None:
        scope = Path(scoped_asset_directory)
        allowed = "experiments/assets/jlens_followup_20261010"
        if asset_scope_job is not None:
            if (
                asset_scope_job
                not in {
                    "lure_mechanism_factorial_v3_20261031",
                    "trap_readability_behavior_20261031",
                }
                or not required
            ):
                raise ValueError("Only_factorial_v3_may_request_exact_full_asset_allowlist")
            allowed = "experiments/assets"
        if scope.is_absolute() or ".." in scope.parts or scope.as_posix() != allowed:
            raise ValueError("Only_explicit_followup_asset_subtree_may_be_scoped")
        for item in required:
            target = Path(item)
            if (
                target.is_absolute()
                or ".." in target.parts
                or not target.is_relative_to(scope)
                or not (root / target).is_file()
                or (root / target).is_symlink()
                or not (root / target).resolve().is_relative_to(root / scope)
            ):
                raise ValueError("Required_scoped_asset_must_exist_inside_exact_subtree")
    elif required or asset_scope_job is not None:
        raise ValueError("Required_scoped_assets_need_explicit_scope")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()

    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for current, dirs, files in os.walk(root):
            current_path = Path(current)
            dirs[:] = [name for name in dirs if name not in EXCLUDED_SOURCE_DIRS]
            for filename in files:
                if filename in EXCLUDED_SOURCE_FILES:
                    continue
                path = current_path / filename
                rel = path.relative_to(root)
                if any(part in EXCLUDED_SOURCE_DIRS for part in rel.parts):
                    continue
                if path.suffix in EXCLUDED_SUFFIXES:
                    continue
                if (
                    scope is not None
                    and rel.is_relative_to(scope)
                    and rel.as_posix() not in required
                ):
                    continue
                archive.write(path, rel.as_posix())
    return destination


def unpack_archive(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(archive_path), str(destination))
    return destination
