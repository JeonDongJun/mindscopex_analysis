"""No network: exclude irrelevant accumulated parent ledgers, not current data."""

from __future__ import annotations

import zipfile

import pytest

from experiments.runners.collect_artifacts import make_source_archive


def fixture_source(tmp_path):
    scope = "experiments/assets/jlens_followup_20261010"
    for name in ("dataset.json", "controls.json", "r00/parent.json", "r01/unrelated.json"):
        file = tmp_path / scope / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}", encoding="utf-8")
    (tmp_path / "worker.py").write_text("# fixture", encoding="utf-8")
    (tmp_path / ".env").write_text("do not upload", encoding="utf-8")
    return scope


def test_scope_keeps_exact_current_assets_excludes_other_parents(tmp_path):
    scope = fixture_source(tmp_path)
    output = tmp_path / "results/source.zip"
    required = [scope + "/dataset.json", scope + "/controls.json", scope + "/r00/parent.json"]
    make_source_archive(
        tmp_path, output, scoped_asset_directory=scope, required_scoped_assets=required
    )
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == set(required) | {"worker.py"}
        assert archive.testzip() is None


def test_legacy_archive_behavior_unchanged(tmp_path):
    scope = fixture_source(tmp_path)
    output = tmp_path / "results/source.zip"
    make_source_archive(tmp_path, output)
    with zipfile.ZipFile(output) as archive:
        assert scope + "/r01/unrelated.json" in archive.namelist()
        assert ".env" not in archive.namelist()


@pytest.mark.parametrize("scope", ["/", "..", "experiments/assets", "results"])
def test_broad_or_external_scope_is_rejected(tmp_path, scope):
    with pytest.raises(ValueError, match="explicit"):
        make_source_archive(tmp_path, tmp_path / "results/source.zip", scoped_asset_directory=scope)


def test_missing_required_asset_is_rejected(tmp_path):
    scope = fixture_source(tmp_path)
    with pytest.raises(ValueError, match="must_exist"):
        make_source_archive(
            tmp_path,
            tmp_path / "results/source.zip",
            scoped_asset_directory=scope,
            required_scoped_assets=[scope + "/missing.json"],
        )
