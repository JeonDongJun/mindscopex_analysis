from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from experiments.runners.config import load_toml, validate_provenance_assets


def frozen_config(tmp_path: Path, *, both: bool = True):
    cohort = tmp_path / "cohort.json"
    bank = tmp_path / "bank.json"
    cohort.write_bytes(b'{"pairs":[]}\n')
    bank.write_bytes(b'{"features":[]}\n')
    config = {
        "probe": {"cohort_path": "cohort.json"},
        "provenance": {
            "cohort_path": "cohort.json",
            "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        },
    }
    if both:
        config["sae"] = {"feature_bank_path": "bank.json"}
        config["provenance"].update(
            {
                "feature_bank_path": "bank.json",
                "feature_bank_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
            }
        )
    return config


def test_legacy_config_without_declared_assets_is_unchanged(tmp_path):
    assert validate_provenance_assets({}, tmp_path) == {}
    assert validate_provenance_assets({"probe": {"cohort_path": "missing.json"}}, tmp_path) == {}
    assert (
        validate_provenance_assets({"provenance": {"evaluation_role": "transfer"}}, tmp_path) == {}
    )


def test_exact_asset_hashes_return_read_only_receipts(tmp_path):
    config = frozen_config(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    receipts = validate_provenance_assets(config, tmp_path)
    assert set(receipts) == {"cohort", "feature_bank"}
    assert receipts["cohort"]["sha256"] == config["provenance"]["cohort_sha256"]
    assert receipts["feature_bank"]["size_bytes"] == (tmp_path / "bank.json").stat().st_size
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    "field", ["cohort_path", "cohort_sha256", "feature_bank_path", "feature_bank_sha256"]
)
def test_path_and_hash_fields_are_required_in_pairs(tmp_path, field):
    config = frozen_config(tmp_path)
    del config["provenance"][field]
    with pytest.raises(ValueError, match="provided together"):
        validate_provenance_assets(config, tmp_path)


@pytest.mark.parametrize("digest", [None, "", "a" * 63, "a" * 65, "g" * 64, 42])
def test_invalid_digest_formats_are_rejected(tmp_path, digest):
    config = frozen_config(tmp_path, both=False)
    config["provenance"]["cohort_sha256"] = digest
    with pytest.raises(ValueError, match="64-hex"):
        validate_provenance_assets(config, tmp_path)


@pytest.mark.parametrize("asset", ["cohort", "feature_bank"])
def test_modified_frozen_asset_is_rejected_before_model_execution(tmp_path, asset):
    config = frozen_config(tmp_path)
    path = config["provenance"][asset + "_path"]
    (tmp_path / path).write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_provenance_assets(config, tmp_path)


@pytest.mark.parametrize("section,field", [("probe", "cohort_path"), ("sae", "feature_bank_path")])
def test_advertised_path_must_be_the_actual_consumed_path(tmp_path, section, field):
    config = frozen_config(tmp_path)
    alternate = tmp_path / "same_bytes_different_asset.json"
    alternate.write_bytes((tmp_path / config[section][field]).read_bytes())
    config[section][field] = str(alternate)
    with pytest.raises(ValueError, match="differs from"):
        validate_provenance_assets(config, tmp_path)


def test_advertised_unconsumed_asset_is_rejected(tmp_path):
    config = frozen_config(tmp_path, both=False)
    del config["probe"]["cohort_path"]
    with pytest.raises(ValueError, match="cohort_path must be a non-empty path"):
        validate_provenance_assets(config, tmp_path)


def test_absolute_paths_and_equivalent_relative_paths_are_accepted(tmp_path):
    config = frozen_config(tmp_path)
    config["probe"]["cohort_path"] = str((tmp_path / "cohort.json").resolve())
    config["sae"]["feature_bank_path"] = "./bank.json"
    config["provenance"]["feature_bank_path"] = str((tmp_path / "bank.json").resolve())
    config["provenance"]["cohort_sha256"] = config["provenance"]["cohort_sha256"].upper()
    assert len(validate_provenance_assets(config, tmp_path)) == 2


def test_existing_asset_outside_repository_root_remains_legal(tmp_path):
    config = frozen_config(tmp_path, both=False)
    root = tmp_path / "repo"
    root.mkdir()
    config["provenance"]["cohort_path"] = "../cohort.json"
    config["probe"]["cohort_path"] = str((tmp_path / "cohort.json").resolve())
    assert validate_provenance_assets(config, root)["cohort"]["path"] == str(
        (tmp_path / "cohort.json").resolve()
    )


def test_missing_frozen_asset_is_rejected(tmp_path):
    config = frozen_config(tmp_path, both=False)
    (tmp_path / "cohort.json").unlink()
    with pytest.raises(FileNotFoundError, match="not a file"):
        validate_provenance_assets(config, tmp_path)


def test_actual_fresh_configs_have_verified_asset_hashes():
    root = Path(__file__).resolve().parents[1]
    configs = list((root / "experiments/configs").glob("research_20261006_greedy_fresh_*.toml"))
    assert len(configs) >= 4
    for path in configs:
        assert "cohort" in validate_provenance_assets(load_toml(path), root)


def additional_config(tmp_path: Path):
    config = frozen_config(tmp_path)
    cases = tmp_path / "additional_cases.json"
    cases.write_bytes(b'[{"case_id":"control"}]\n')
    config["probe"]["additional_cases_path"] = str(cases.resolve())
    config["provenance"].update(
        {
            "additional_cases_path": "additional_cases.json",
            "additional_cases_sha256": hashlib.sha256(cases.read_bytes()).hexdigest(),
        }
    )
    return config


def test_additional_cases_are_verified_alongside_cohort_and_bank(tmp_path):
    config = additional_config(tmp_path)
    receipts = validate_provenance_assets(config, tmp_path)
    assert set(receipts) == {"cohort", "feature_bank", "additional_cases"}
    assert receipts["additional_cases"]["sha256"] == config["provenance"]["additional_cases_sha256"]
    assert receipts["additional_cases"]["path"] == config["probe"]["additional_cases_path"]


@pytest.mark.parametrize("field", ["additional_cases_path", "additional_cases_sha256"])
def test_additional_case_path_and_hash_are_required_as_a_pair(tmp_path, field):
    config = additional_config(tmp_path)
    del config["provenance"][field]
    with pytest.raises(ValueError, match="provided together"):
        validate_provenance_assets(config, tmp_path)


def test_changed_additional_cases_are_rejected(tmp_path):
    config = additional_config(tmp_path)
    (tmp_path / "additional_cases.json").write_bytes(b'[{"case_id":"changed"}]')
    with pytest.raises(ValueError, match="additional_cases asset SHA256 mismatch"):
        validate_provenance_assets(config, tmp_path)


def test_additional_case_advertised_path_must_be_consumed(tmp_path):
    config = additional_config(tmp_path)
    config["probe"]["additional_cases_path"] = "different_cases.json"
    with pytest.raises(ValueError, match="differs from"):
        validate_provenance_assets(config, tmp_path)


def test_additional_case_invalid_hash_is_rejected(tmp_path):
    config = additional_config(tmp_path)
    config["provenance"]["additional_cases_sha256"] = "x" * 64
    with pytest.raises(ValueError, match="64-hex"):
        validate_provenance_assets(config, tmp_path)
