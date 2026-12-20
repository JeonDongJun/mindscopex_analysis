"""Pure CPU tests for frozen preparation and DISC-only layer selection."""

from __future__ import annotations

import copy

import pytest

from scripts import prepare_lure_transfer_20261017 as prepare


def fixture_parent(model):
    trap = {
        "case_id": "trap",
        "split": "DISC",
        "condition": "trap",
        "primary_type": "relation",
        "semantic_lineage": "rate",
    }
    clean = {**trap, "case_id": "clean", "condition": "clean"}
    return {
        "model_id": model,
        "phase": "clean_screen",
        "status": "completed_followup",
        "complete": True,
        "FINAL_TEST_opened": False,
        "dataset_sha256": "same_old_dataset",
        "behavior": [trap, clean],
        "eligible_pairs": [
            {
                "pair_id": "scenario",
                "primary_type": "relation",
                "trap": "trap",
                "clean": "clean",
                "completed_ON_solvability_verified": True,
            }
        ],
    }


@pytest.fixture
def workspace(tmp_path):
    jobs = {}
    for model in prepare.MODELS:
        slug = model.removeprefix("Qwen/Qwen3.5-").lower().replace("-", "")
        name = f"research_20261010_jfollow_r02_clean_screen_{slug}"
        run = tmp_path / "results/runs" / name
        prepare.immutable_json(run / "artifacts/followup.json", fixture_parent(model))
        prepare.immutable_json(run / "artifacts.zip", {"fixture_not_real_zip": True})
        jobs[name] = {"status": "succeeded", "run_dir": str(run)}
    prepare.immutable_json(tmp_path / prepare.SOURCE_STATE, {"jobs": jobs})
    prepare.immutable_json(tmp_path / prepare.CONTROLS_PATH, {"cases": []})
    return tmp_path


def test_prepare_same_172_inputs_for_four_models_no_audit_claim(workspace):
    result = prepare.prepare_assets(workspace)
    assert result["n_cases"] == 172
    assert result["split_counts"] == {"DISC": 100, "VALID": 72}
    assert result["ordinary_control_cases"] == 24
    assert set(result["source_parents"]) == set(prepare.MODELS)
    assert result["all_four_models_same_cohort"] is True
    assert result["cpu_audited"] is False
    assert result["Colab_operations_performed"] is False
    assert result["requires_fresh_FULL_native_audit_before_parent_use"] is True
    assert result["cohort_scope"].startswith("new_surface_instances")
    for row in result["source_parents"].values():
        assert row["cpu_audited"] is False
        assert row["eligible_count"] == 1
        assert row["eligible_by_type"]["relation"]["mechanism_family_count"] == 1
    cohort = prepare.read(workspace / result["dataset_path"])
    assert cohort == prepare.builder.build_round(3)


def test_prepare_immutable_reentry_preserves_bytes_and_source_files(workspace):
    before = {
        path: path.read_bytes()
        for path in workspace.rglob("*")
        if path.is_file()
    }
    result = prepare.prepare_assets(workspace)
    dataset = workspace / result["dataset_path"]
    first = dataset.read_bytes()
    assert prepare.prepare_assets(workspace) == result
    assert dataset.read_bytes() == first
    for path, content in before.items():
        assert path.read_bytes() == content
    with pytest.raises(ValueError, match="frozen"):
        prepare.immutable_json(dataset, {"different": True})
    assert dataset.read_bytes() == first


def test_validate_rejects_FINAL_fitting_and_mechanism_leakage():
    original = prepare.builder.build_round(3)
    for mutation, message in (
        (lambda d: d["cases"][0].update(split="FINAL_TEST"), "FINAL_TEST"),
        (
            lambda d: next(c for c in d["cases"] if c["condition"] == "ordinary").update(
                feature_selection_allowed=True
            ),
            "Ordinary_controls",
        ),
        (
            lambda d: next(c for c in d["cases"] if c["split"] == "VALID").update(
                hyperparameter_selection_allowed=True
            ),
            "VALID_fit",
        ),
        (
            lambda d: next(
                c
                for c in d["cases"]
                if c["split"] == "VALID" and c["primary_type"] == "relation"
            ).update(semantic_lineage="parallel_production_rate"),
            "disjoint",
        ),
    ):
        changed = copy.deepcopy(original)
        mutation(changed)
        with pytest.raises(ValueError, match=message):
            prepare.validate_cohort(changed)


def test_archived_parent_mismatch_or_unfinished_state_rejected(workspace):
    state = prepare.read(workspace / prepare.SOURCE_STATE)
    key = next(iter(state["jobs"]))
    state["jobs"][key]["status"] = "failed"
    prepare.atomic_json(workspace / prepare.SOURCE_STATE, state)
    with pytest.raises(ValueError, match="success_state"):
        prepare.source_parents(workspace)
    state["jobs"][key]["status"] = "succeeded"
    prepare.atomic_json(workspace / prepare.SOURCE_STATE, state)
    run = prepare.source_path(state["jobs"][key]["run_dir"], workspace)
    value = prepare.read(run / "artifacts/followup.json")
    value["model_id"] = "wrong_model"
    prepare.atomic_json(run / "artifacts/followup.json", value)
    with pytest.raises(ValueError, match="identity_or_completion"):
        prepare.source_parents(workspace)


def test_source_paths_map_only_exact_workspace_and_reject_escape(workspace):
    expected = workspace / "results/runs/known"
    for raw in (
        "/mnt/d/dev/colab/results/runs/known",
        "D:/dev/colab/results/runs/known",
        "results/runs/known",
    ):
        assert prepare.source_path(raw, workspace) == expected
    for raw in ("../outside", "results/runs/../../../outside", "/unrelated/elsewhere"):
        with pytest.raises(ValueError, match="inside_workspace"):
            prepare.source_path(raw, workspace)


def test_eligible_counts_deduplicate_scenarios_and_reject_VALID():
    parent = fixture_parent(prepare.MODELS[0])
    parent["eligible_pairs"].append(copy.deepcopy(parent["eligible_pairs"][0]))
    assert prepare.summarize_eligible(parent)["relation"]["scenario_count"] == 1
    parent["behavior"][0]["split"] = "VALID"
    with pytest.raises(ValueError, match="DISC"):
        prepare.summarize_eligible(parent)


def intervention(layer, context, **kwargs):
    return {
        "arm": "clean_to_trap_donor",
        "region": "last_prefill",
        "repair": True,
        "split": "DISC",
        "layer": layer,
        "context": context,
        **kwargs,
    }


def test_layer_rank_unique_DISC_scenarios_not_duplicate_conditions():
    parent = {
        "phase": "causal_screen",
        "interventions": [
            intervention(23, "one"),
            intervention(23, "one"),
            intervention(15, "one"),
            intervention(15, "two"),
            intervention(0, "ignored", region="question_target", split="VALID"),
            intervention(1, "ignored", arm="trap_to_clean_donor", split="VALID"),
        ],
    }
    result = prepare.select_direction_layers([parent, parent])
    assert result["layers"] == [15, 23]
    assert result["ranking"] == [
        {"layer": 15, "unique_repaired_scenarios": 2},
        {"layer": 23, "unique_repaired_scenarios": 1},
    ]
    assert result["used_VALID"] is False
    assert result["is_JLens_importance_ranking"] is False


def test_layer_selection_rejects_VALID_unknown_split_and_out_of_range():
    for changes in ({"split": "VALID"}, {"split": None}, {"layer": 32}, {"context": None}):
        row = {**intervention(3, "p"), **changes}
        parent = {"phase": "causal_screen", "interventions": [row]}
        with pytest.raises(ValueError):
            prepare.select_direction_layers([parent])
    fallback = prepare.select_direction_layers([])
    assert fallback["layers"] == [15, 23]
    assert "fallback_not_causal_importance" in fallback["selection_rule"]
    assert prepare.select_direction_layers([], num_layers=64)["layers"] == [31, 47]


def test_layer_selection_fallback_uses_behavior_DISC_and_stable_ties():
    first = intervention(23, "one", case_id="x")
    first.pop("split")
    second = intervention(15, "two", case_id="x")
    second.pop("split")
    result = prepare.select_direction_layers(
        [{"phase": "causal_screen", "behavior": [{"case_id": "x", "split": "DISC"}],
          "interventions": [first, second]}]
    )
    assert result["layers"] == [15, 23]
