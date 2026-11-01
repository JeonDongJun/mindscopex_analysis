"""Small TOML config helpers shared by experiment jobs and launchers."""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path
from typing import Any


def load_toml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        data = tomllib.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Config root must be a table: {path}")
    return data


def table(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"[{name}] must be a table")
    return value


def validate_provenance_assets(
    config: dict[str, Any], root: str | Path
) -> dict[str, dict[str, Any]]:
    """Verify declared frozen assets before any model execution.

    Legacy configs without provenance retain their behavior. Declared paths and
    SHA256 values must come in pairs and name the asset the job really consumes.
    Relative paths use the repository root, just like the experiment jobs;
    absolute paths and existing paths outside that root remain valid.
    """
    provenance = table(config, "provenance")
    validated: dict[str, dict[str, Any]] = {}
    asset_specs = (
        ("cohort", "probe", "cohort_path"),
        ("feature_bank", "sae", "feature_bank_path"),
        ("additional_cases", "probe", "additional_cases_path"),
        ("case_selection", "probe", "case_selection_path"),
    )
    root_path = Path(root).resolve()

    def resolve_asset(value: Any, label: str) -> Path:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{label} must be a non-empty path")
        path = Path(value)
        return (path if path.is_absolute() else root_path / path).resolve()

    for name, section, path_key in asset_specs:
        sha_key = name + "_sha256"
        has_path, has_sha = path_key in provenance, sha_key in provenance
        if not has_path and not has_sha:
            continue
        if has_path != has_sha:
            raise ValueError(f"[provenance].{path_key} and {sha_key} must be provided together")
        expected = provenance[sha_key]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError(f"[provenance].{sha_key} must be a 64-hex SHA256 digest")
        advertised = resolve_asset(provenance[path_key], f"[provenance].{path_key}")
        consumed = resolve_asset(table(config, section).get(path_key), f"[{section}].{path_key}")
        if advertised != consumed:
            raise ValueError(f"[provenance].{path_key} differs from [{section}].{path_key}")
        if not advertised.is_file():
            raise FileNotFoundError(f"Frozen {name} asset is not a file: {advertised}")
        digest = hashlib.sha256()
        with advertised.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected.lower():
            raise ValueError(f"Frozen {name} asset SHA256 mismatch: {advertised}")
        validated[name] = {
            "path": str(advertised),
            "sha256": actual,
            "size_bytes": advertised.stat().st_size,
        }
    return validated


def bool_or_none_list(value: Any, *, default: tuple[bool | None, ...]) -> tuple[bool | None, ...]:
    if value is None:
        return default
    if not isinstance(value, list):
        raise TypeError(f"Expected list[bool | null], got {value!r}")
    if not all(item is None or isinstance(item, bool) for item in value):
        raise TypeError(f"Expected list[bool | null], got {value!r}")
    return tuple(value)


def int_list(value: Any, *, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        raise TypeError(f"Expected list[int], got {value!r}")
    if not value:
        raise ValueError("Seed list must not be empty")
    return tuple(value)


def run_name(config: dict[str, Any]) -> str:
    name = table(config, "run").get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("[run].name must be a non-empty string")
    return name.strip()


def job_name(config: dict[str, Any]) -> str:
    job = table(config, "run").get("job")
    if not isinstance(job, str) or not job.strip():
        raise ValueError("[run].job must be a non-empty string")
    return job.strip()
