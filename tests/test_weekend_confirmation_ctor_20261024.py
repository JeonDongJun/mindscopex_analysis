"""Real confirmation constructor regressions with copied, pinned CPU assets.

No model/SAE checkpoint is downloaded or loaded. The historical small vector
banks, source files, dataset, generated config and generated policy are real
inputs to the unchanged constructor. All generated files stay below tmp_path.
"""

import json
import shutil
import tomllib
from pathlib import Path

import pytest

from experiments.jobs import lure_mechanism_search_v2_20261024 as worker
from scripts import run_weekend_mechanism_20261024 as campaign

REPOSITORY = Path(__file__).resolve().parents[1]
MANIFEST = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
PREPARATION = "experiments/assets/jlens_followup_20261010/features_20261018/preparation.json"
BUILDER = "scripts/prepare_weekend_mechanism_dataset_20261024.py"
WORKER = "experiments/jobs/lure_mechanism_search_v2_20261024.py"


@pytest.fixture
def actual_inputs(tmp_path, monkeypatch):
    """Only paths are isolated; validators and the full constructor are not mocked."""
    sandbox = tmp_path / "project"
    preparation = campaign.read(REPOSITORY / PREPARATION)
    paths = {
        MANIFEST,
        PREPARATION,
        BUILDER,
        WORKER,
        *campaign.base.CONTRACT_SOURCES,
        *campaign.EXTRA_FROZEN_SOURCES,
    }
    for bank in preparation["banks"].values():
        paths.update((bank["bank_path"], bank["bank_manifest_path"]))
    for relative in paths:
        destination = sandbox / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY / relative, destination)
    monkeypatch.setattr(campaign, "ROOT", sandbox)
    monkeypatch.setattr(campaign, "ASSETS", sandbox / "experiments/assets/constructor_test")
    monkeypatch.setattr(campaign, "OUTPUT", sandbox / "results/constructor_test")
    monkeypatch.setattr(campaign, "NATIVE", tmp_path / "native")
    monkeypatch.setattr(campaign, "JOB_PATH", sandbox / WORKER)
    monkeypatch.setattr(worker, "ROOT", sandbox)
    plan = {
        "frozen_worker_sha256": campaign.sha(sandbox / WORKER),
        "frozen_builder_sha256": campaign.sha(sandbox / BUILDER),
        "cycles": [],
        "jobs": [],
    }
    campaign.worker_guard(plan)
    return sandbox, plan, tmp_path / "native"


def constructor_policy(sandbox, size):
    model = "Qwen/Qwen3.5-" + size
    record = campaign.read(sandbox / MANIFEST)["models"][model]
    training = "inverse_relation_composition"
    return {
        "policy_id": "cpu_ctor_" + size.lower().replace("-", ""),
        "model_id": model,
        "model_revision": record["revision"],
        "training_rule": training,
        "source_provenance": {"fixture_scope": "CPU_constructor_only_not_experiment_evidence"},
        "candidates": [
            {
                "candidate_id": "constructor_fixture_only",
                "kind": "sae_group",
                "feature_ids": [42],
                "signed_suppression": True,
                "alpha": 0.5,
                "layer": campaign.PUBLIC_SAE_LAYERS[size][1],
                "region": "last_prefill",
                "score": 1.0,
                "families": [training],
                "selected": True,
                "training_rule": training,
                "control_algorithm": worker.CONTROL_ALGORITHM,
            }
        ],
    }


@pytest.mark.parametrize("size", ["2B", "9B", "27B", "35B-A3B"])
def test_real_confirmation_constructor_keeps_three_SAE_sites_and_frozen_policy(actual_inputs, size):
    sandbox, plan, native = actual_inputs
    policy = constructor_policy(sandbox, size)
    # Index 1 would rotate to a different training family without the policy lock.
    cycle, jobs = campaign.new_cycle(plan, 1, [policy])
    job = next(item for item in jobs if item["model_id"] == policy["model_id"])
    config_path = sandbox / job["config"]
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert config["probe"]["phase"] == "mechanism_confirmation"
    assert config["probe"]["sae_layers"] == campaign.PUBLIC_SAE_LAYERS[size]
    assert len(config["probe"]["sae_layers"]) == 3
    assert cycle["training_rule"] == policy["training_rule"]
    instance = worker.MechanismSearch(config_path, native / "successful_constructor")
    assert instance.phase == "mechanism_confirmation"
    assert instance.fixed_policy == policy
    assert instance.training_rule == policy["training_rule"]
    assert instance.sae_layers == campaign.PUBLIC_SAE_LAYERS[size]
    assert policy["candidates"][0]["layer"] in instance.layers
    assert len(instance.cases) == 216
    assert len(instance.inventory["DISC_screen_case_ids"]) == 54
    assert len(instance.inventory["confirmation_case_ids"]) == 81
    assert instance.model is instance.processor is None
    assert instance.proof == {} and instance.calls() == 0
    assert instance.sae_cache == {}
    assert instance.destination.is_relative_to(native)
    assert instance.destination.joinpath("config_snapshot.json").is_file()
    assert campaign.read(sandbox / config["probe"]["fixed_policy_path"]) == policy


def test_real_constructor_reproduces_the_old_one_site_confirmation_bug(actual_inputs):
    sandbox, plan, native = actual_inputs
    policy = constructor_policy(sandbox, "2B")
    _, jobs = campaign.new_cycle(plan, 1, [policy])
    job = next(item for item in jobs if item["model_id"] == policy["model_id"])
    original = (sandbox / job["config"]).read_text(encoding="utf-8")
    original_layers = "sae_layers = " + json.dumps(campaign.PUBLIC_SAE_LAYERS["2B"])
    assert original.count(original_layers) == 1
    narrowed = original.replace(original_layers, "sae_layers = [20]")
    regression_config = sandbox / "regression_confirmation.toml"
    regression_config.write_text(narrowed, encoding="utf-8")
    with pytest.raises(ValueError, match="Three_prespecified_public_SAE_sites_required"):
        worker.MechanismSearch(regression_config, native / "expected_rejection")
