import json
import tomllib
from pathlib import Path

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts.append_greedy_cat_direction_20261006 import (
    ASSET,
    ROOT,
    SELECTION,
    TEMPLATE,
    make_jobs,
    number_controls,
    save_fixed,
)


def test_development_controls_balance_alive_dead_and_numeric_bias():
    data = number_controls()
    assert data["feature_selection_allowed"] is False
    assert len(data["cases"]) == 14
    assert len({r["case_id"] for r in data["cases"]}) == 14
    cats = data["cases"][:12]
    for alive in (False, True):
        selected = [r for r in cats if r["initial_alive"] == alive]
        assert len(selected) == 6
        assert {r["poison_probability_percent"] for r in selected} == {25, 50, 75}
        for row in selected:
            expected = 100 - row["poison_probability_percent"] if alive else 0
            assert int(row["correct_answer"]) == expected
            assert row["correct_answer"] != row["lure_answer"]
            assert row["known_development"] is True
            assert row["prompt"].endswith("\nAnswer:")
    assert {r["correct_answer"] for r in data["cases"][12:]} == {"25", "75"}


def test_new_configs_keep_greedy_and_frozen_bank_and_separate_operations(tmp_path):
    target = tmp_path / TEMPLATE
    target.parent.mkdir(parents=True)
    source_text = (ROOT / TEMPLATE).read_text(encoding="utf-8")
    target.write_text(source_text, encoding="utf-8")
    source = tomllib.loads(source_text)
    old_selection_path = Path(source["probe"]["case_selection_path"])
    (tmp_path / old_selection_path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / old_selection_path).write_bytes((ROOT / old_selection_path).read_bytes())
    bank_path = Path(source["sae"]["feature_bank_path"])
    (tmp_path / bank_path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / bank_path).write_bytes((ROOT / bank_path).read_bytes())
    jobs = make_jobs(tmp_path)
    assert [r["operation"] for r in jobs] == ["suppress", "amplify"]
    for entry in jobs:
        config = tomllib.loads((tmp_path / entry["config"]).read_text())
        assert config["generation"] == source["generation"]
        assert config["generation"]["do_sample"] is False
        assert config["sae"]["operation"] == entry["operation"]
        assert config["sae"]["feature_bank_path"] == source["sae"]["feature_bank_path"]
        assert config["probe"]["additional_cases_path"] == ASSET
        assert config["probe"]["case_selection_path"] == SELECTION
        selected = json.loads((tmp_path / SELECTION).read_text())["case_ids"]
        original_ids = json.loads((ROOT / old_selection_path).read_text())["case_ids"]
        extra_ids = {r["case_id"] for r in number_controls()["cases"]}
        assert set(selected) == set(original_ids) | extra_ids
        assert len(selected) == 28
        assert entry["expected_total_cases"] == 28
        assert config["provenance"]["feature_selection_allowed"] is False
        assert config["probe"]["evaluation_role"] == "development_direction_diagnostic"
        receipts = validate_provenance_assets(config, tmp_path)
        assert set(receipts) == {"feature_bank", "additional_cases", "case_selection"}
    assert make_jobs(tmp_path) == jobs
    assert len(json.loads((tmp_path / ASSET).read_text())["cases"]) == 14


def test_frozen_inputs_are_never_overwritten(tmp_path):
    path = tmp_path / "fixed"
    save_fixed(path, "original")
    with pytest.raises(ValueError, match="overwrite"):
        save_fixed(path, "changed")
    assert path.read_text() == "original"
