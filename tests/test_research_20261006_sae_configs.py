"""Offline validation of frozen developmental chunks, without loading models."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.jobs import sae_type_intervention as job
from experiments.jobs.free_generation_sae_falsification import numeric_controls
from experiments.jobs.sae_causal_screen import transfer_probes
from experiments.runners.config import load_toml

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "experiments/assets"


def read(name):
    return json.loads(
        (ASSETS / ("research_20261006_" + name + ".json")).read_text(encoding="utf-8")
    )


def test_job_specs_are_not_a_live_queue_and_all_configs_are_development():
    payload = read("sae_job_specs")
    assert payload["kind"] == "job_specifications_only_not_live_queue"
    assert "sessions" not in payload
    assert payload["collection_preflight_required"] is True
    assert len(payload["jobs"]) == 12
    assert len({row["id"] for row in payload["jobs"]}) == 12
    ids = {row["id"] for row in payload["jobs"]}
    for spec in payload["jobs"]:
        config = load_toml(ROOT / spec["config"])
        assert config["run"]["name"] == spec["id"]
        assert config["run"]["job"] == "sae_type_intervention"
        assert config["probe"]["evaluation_role"] == "development"
        assert config["generation"]["max_new_tokens"] == 64
        assert config["colab"]["gpu"] == "G4"
        assert len(config["sae"]["random_seeds"]) == 3
        assert 0 < min(config["sae"]["fractions"]) <= max(config["sae"]["fractions"]) <= 1
        seeds = config["generation"]["seeds"]
        assert len(seeds) == len(set(seeds))
        if spec.get("when"):
            assert spec["when"]["job"] in ids
            assert spec["when"]["json_key"] == "signals.development_lure_rescue_case_arms"
            source = next(row for row in payload["jobs"] if row["id"] == spec["when"]["job"])
            source_seeds = load_toml(ROOT / source["config"])["generation"]["seeds"]
            assert not set(seeds) & set(source_seeds)
        assert spec["analysis"][0]["argv"][-1] == "{run_dir}"


def test_frozen_banks_have_exact_identity_and_prespecified_group_members():
    model = "Qwen/Qwen3.5-27B"
    sae = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
    for path in ASSETS.glob("research_20261006_*_bank.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["evaluation_role"] == "development"
        selections = job.validated_feature_bank(
            payload, model_id=model, layer=payload["layer"], sae_repo_id=sae, width=81920
        )
        assert selections
    familiar = read("l47_familiar_refinement_bank")["selections"]
    original = {row["feature_id"] for row in familiar["familiar"]["members"]}
    assert len(original) == 9
    assert len(familiar) == 19
    for feature in original:
        single = familiar[f"familiar__single_{feature}"]["members"]
        omitted = familiar[f"familiar__leave_out_{feature}"]["members"]
        assert {row["feature_id"] for row in single} == {feature}
        assert {row["feature_id"] for row in omitted} == original - {feature}
    common = read("l47_common_refinement_bank")["selections"]
    assert len(common) == 3  # LOO equals the other singleton: do not duplicate it.
    assert {row["feature_id"] for row in common["common"]["members"]} == {77301, 78298}
    cat = read("l55_group_bank")["selections"]
    assert len(cat["cat43"]["members"]) == 43
    assert len(cat["cat24"]["members"]) == 24
    assert len(cat["cat8"]["members"]) == 8
    assert (
        {row["feature_id"] for row in cat["cat8"]["members"]}
        <= {row["feature_id"] for row in cat["cat24"]["members"]}
        <= {row["feature_id"] for row in cat["cat43"]["members"]}
    )
    assert all(row["ignored_fixed_source_coefficients"] for row in cat.values())


def test_prespecified_legacy_chunks_have_full_pairs_and_safety_cases():
    cohort = job.load_cohort(include_role_extension=True)
    cases, metadata = job.cohort_cases(cohort)
    controls = numeric_controls() + transfer_probes()[0]
    for case in controls:
        cases.append(case)
        metadata[case.case_id] = {"split": "control"}
    for name, expected in (("matrix", 44), ("race", 13), ("cat", 11), ("cat_confirm", 14)):
        selection = read(name + "_cases")
        selected_cohort, selected, _ = job.select_case_inputs(cohort, cases, metadata, selection)
        assert len(selected) == expected
        assert set(case.case_id for case in numeric_controls()) <= set(selection["case_ids"])
        if name.startswith("cat") or name == "matrix":
            assert "probe_cat_alive" in selection["case_ids"]
            assert "probe_cat_poison_75" in selection["case_ids"]
        if name == "matrix":
            assert len(selected_cohort["pairs"]) == 16
            assert {pair["primary_type"] for pair in selected_cohort["pairs"]} == {
                "relation",
                "premise",
                "role",
                "familiar",
            }
            assert all(
                sum(pair["primary_type"] == category for pair in selected_cohort["pairs"]) == 4
                for category in ("relation", "premise", "role", "familiar")
            )


def test_common_validation_chunk_keeps_distinct_families_and_development_provenance():
    cohort = read("common_dev_cohort")
    cases, metadata = job.cohort_cases(cohort)
    for case in numeric_controls():
        cases.append(case)
        metadata[case.case_id] = {"split": "control"}
    selected, cases, metadata = job.select_case_inputs(
        cohort, cases, metadata, read("common_validation_cases")
    )
    assert len(cases) == 22
    assert len(selected["pairs"]) == 8
    for category in ("relation", "premise", "role", "familiar"):
        pairs = [pair for pair in selected["pairs"] if pair["primary_type"] == category]
        assert len(pairs) == 2
        assert len({pair["semantic_group"] for pair in pairs}) == 2
        assert all(pair["split"] == "heldout" for pair in pairs)
        assert all(pair["evaluation_role"] == "development" for pair in pairs)
    for case in cases:
        if case.family == "familiar":
            assert metadata[case.case_id]["source_split"] == "discovery"
            assert metadata[case.case_id]["development_split"] == "validation"
