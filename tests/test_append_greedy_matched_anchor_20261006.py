import json
import tomllib

from experiments.jobs.sae_causal_screen import transfer_probes
from experiments.jobs.sae_type_intervention import cohort_cases, select_case_inputs
from experiments.runners.config import validate_provenance_assets
from scripts.append_greedy_matched_anchor_20261006 import ROOT, prepare
from scripts.build_greedy_research_queue_20261006 import COHORT, SYSTEM


def test_matched_anchor_preserves_ids_and_exact_system_and_latest_cohort(tmp_path):
    template = "experiments/configs/research_20261006_greedy_l55_anchor.toml"
    original = tomllib.loads((ROOT / template).read_text(encoding="utf-8"))
    files = [template, COHORT, original["sae"]["feature_bank_path"],
             original["probe"]["case_selection_path"]]
    for name in files:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    entry = prepare(tmp_path)
    config = tomllib.loads((tmp_path / entry["config"]).read_text())
    assert config["generation"]["system_prompt"] == SYSTEM
    assert config["probe"]["cohort_path"] == COHORT
    assert config["sae"]["feature_bank_path"] == original["sae"]["feature_bank_path"]
    assert config["generation"]["do_sample"] is False
    assert config["sae"]["operation"] == "suppress"
    assert config["provenance"]["feature_selection_allowed"] is False
    assert set(validate_provenance_assets(config, tmp_path)) == {
        "cohort", "feature_bank", "case_selection",
    }
    assert prepare(tmp_path) == entry
    cohort = json.loads((tmp_path / COHORT).read_text())
    cases, metadata = cohort_cases(cohort)
    from experiments.jobs.free_generation_sae_falsification import numeric_controls

    for case in numeric_controls() + transfer_probes()[0]:
        cases.append(case)
        metadata[case.case_id] = {"split": "control"}
    selection = json.loads((tmp_path / config["probe"]["case_selection_path"]).read_text())
    _, retained, _ = select_case_inputs(cohort, cases, metadata, selection)
    assert len(retained) == 14
    assert sum(case.condition == "trap" for case in retained) == 1
