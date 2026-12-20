"""Dataset v2 is not runner v2: verify each frozen proposal's exact audit route."""

import json
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "filename,job_name,script_name,count",
    [
        (
            "multimodel_typepilot96v2_proposal.json",
            "targeted_multimodel_behavior",
            "scripts/append_targeted_multimodel_behavior_20261007.py",
            12,
        ),
        (
            "multimodel_cat18v2_proposal.json",
            "targeted_multimodel_behavior_v2",
            "scripts/append_targeted_multimodel_behavior_v2_20261007.py",
            4,
        ),
    ],
)
def test_frozen_proposal_config_job_matches_audit_script(filename, job_name, script_name, count):
    proposal = json.loads((ROOT / "_workspace/next_experiments_20261007" / filename).read_bytes())
    assert len(proposal["new_jobs"]) == count
    for entry in proposal["new_jobs"]:
        config = tomllib.loads((ROOT / entry["config"]).read_text(encoding="utf8"))
        assert config["run"]["job"] == job_name
        assert config["provenance"]["builder_source_path"] == script_name
        assert [step["argv"][1] for step in entry["analysis"]] == [script_name, script_name]
        assert [step["argv"][2] for step in entry["analysis"]] == ["--audit-run", "--analyze-run"]
