"""Read-only scientific wiring checks for the daytime recovery experiment plan."""

import copy
import json
from collections import Counter

from experiments.runners.config import load_toml
from experiments.runners.overnight_research import condition_matches, dependency_status
from mindscopex_analysis.feature_type_cohort import build_cohort
from mindscopex_analysis.role_type_extension import DATASET_ID, augment_cohort
from scripts.analyze_overnight_run import analyze
from scripts.build_daytime_queue import ROOT, build_plan


def original_plan():
    return json.loads((ROOT / "experiments/queues/overnight_20261004.json").read_text("utf-8"))


def jobs_by_id(plan):
    return {job["id"]: job for job in plan["jobs"]}


def config_for(job):
    return load_toml(ROOT / job["config"])


def test_recovery_leaves_original_definitions_and_source_plan_untouched():
    original = original_plan()
    before = copy.deepcopy(original)
    recovered = build_plan(original)
    assert original == before
    assert recovered["deadline"] == "2026-10-05T20:00:00+09:00"
    assert recovered["sessions"] == ["research-1005-a", "research-1005-b", "research-1005-c"]
    assert recovered["adopt_sessions"] == []
    assert len(recovered["jobs"]) == len(original["jobs"]) + 11
    recovered_jobs = jobs_by_id(recovered)
    assert len(recovered_jobs) == len(recovered["jobs"])
    for source_job in original["jobs"]:
        assert recovered_jobs[source_job["id"]] == source_job
    assert build_plan(original) == recovered


def test_three_initial_slots_have_independent_high_value_work():
    plan = build_plan(original_plan())
    states = {job["id"]: {"status": "pending"} for job in plan["jobs"]}
    ready = [job for job in plan["jobs"] if dependency_status(job, states) == "ready"]
    assert [job["id"] for job in ready[:3]] == [
        "overnight_group_refinement_L55_20261004",
        "daytime_roleext_L55_k16_s2_20261005",
        "daytime_behavior_9b_balanced_budget4096_20261005",
    ]
    assert len({job["config"] for job in ready[:3]}) == 3


def test_new_type_runs_keep_split_and_controls_while_shortening_only_evaluation():
    jobs = jobs_by_id(build_plan(original_plan()))
    for layer, support in ((55, 2), (47, 2), (63, 2), (55, 1)):
        config = config_for(jobs[f"daytime_roleext_L{layer}_k16_s{support}_20261005"])
        assert config["model"]["id"] == "Qwen/Qwen3.5-27B"
        assert config["model"]["layer"] == layer
        assert config["sae"]["repo_id"] == "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
        assert config["sae"]["min_group_support"] == support
        assert config["sae"]["fractions"] == [0.5, 1.0]
        assert len(config["sae"]["random_seeds"]) >= 1
        assert config["probe"]["split_seed"] == 20261004
        assert config["probe"]["discovery_requires_behavior"] is True
        assert config["probe"]["evaluate_discovery"] is False
        assert config["probe"]["include_role_extension"] is True
        assert config["generation"]["seeds"] == list(range(240, 248))
        assert config["generation"]["max_new_tokens"] == 64
        if layer == 55:
            asset = json.loads((ROOT / config["sae"]["frozen_feature_path"]).read_text("utf-8"))
            assert asset["layer"] == layer
            assert asset["model_id"] == config["model"]["id"]
            assert asset["sae_repo_id"] == config["sae"]["repo_id"]
            assert len(asset["members"]) == 43
        else:
            assert "frozen_feature_path" not in config["sae"]


def test_confirmation_freezes_the_correct_model_layer_bank_and_uses_new_seeds():
    jobs = jobs_by_id(build_plan(original_plan()))
    for layer in (55, 47, 63):
        source_id = f"daytime_roleext_L{layer}_k16_s2_20261005"
        confirmation = jobs[f"daytime_frozen_confirm_L{layer}_20261005"]
        source, confirm = config_for(jobs[source_id]), config_for(confirmation)
        assert confirmation["when"]["job"] == source_id
        assert confirmation["when"]["json_key"] == "signals.heldout_trap_lure_rescue_case_arms"
        assert confirmation["when"]["op"] == ">"
        assert confirmation["when"]["value"] == 0
        assert confirm["model"] == source["model"]
        assert confirm["sae"]["repo_id"] == source["sae"]["repo_id"]
        assert confirm["sae"]["feature_bank_path"] == (
            f"experiments/assets/overnight_generated/{source_id}_feature_bank.json"
        )
        assert set(source["generation"]["seeds"]).isdisjoint(confirm["generation"]["seeds"])
        assert len(confirm["generation"]["seeds"]) == 16
        for key in ("fractions", "random_seeds", "random_match_attempts"):
            assert confirm["sae"][key] == source["sae"][key]
        for key in ("split_seed", "evaluate_discovery", "include_role_extension", "token_site"):
            assert confirm["probe"][key] == source["probe"][key]


def test_confirmation_condition_rejects_other_answer_gains(tmp_path):
    jobs = jobs_by_id(build_plan(original_plan()))
    condition = jobs["daytime_frozen_confirm_L55_20261005"]["when"]
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"signals": {
        "heldout_trap_improved_case_arms": 3,
        "heldout_trap_lure_rescue_case_arms": 0,
    }}), encoding="utf-8")
    assert not condition_matches(condition, {"run_dir": str(tmp_path)})
    analysis.write_text(json.dumps({"signals": {
        "heldout_trap_improved_case_arms": 3,
        "heldout_trap_lure_rescue_case_arms": 1,
    }}), encoding="utf-8")
    assert condition_matches(condition, {"run_dir": str(tmp_path)})


def test_one_rescue_cancelled_by_one_new_error_does_not_trigger_confirmation(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    baselines = [{
        "case_id": "heldout_case", "seed": seed, "raw_text": raw,
        "answer_label": label, "elapsed_seconds": 0.1, "hit_max_tokens": False,
    } for seed, raw, label in ((1, "2", "lure"), (2, "1", "correct"))]
    rows = [{
        **baseline,
        "raw_text": "1" if baseline["seed"] == 1 else "2",
        "answer_label": "correct" if baseline["seed"] == 1 else "lure",
        "baseline_raw_text": baseline["raw_text"],
        "baseline_label": baseline["answer_label"],
        "prefill_patch_count": 1, "source_type": "role",
        "split": "heldout", "condition": "trap", "arm": "suppress", "fraction": 1.0,
    } for baseline in baselines]
    payloads = {
        "summary.json": {}, "baselines.json": baselines, "responses.json": rows,
        "config_snapshot.json": {"run": {"name": "fixture", "job": "fixture"}},
    }
    for name, payload in payloads.items():
        (artifacts / name).write_text(json.dumps(payload), encoding="utf-8")
    result = analyze(tmp_path)
    assert result["groups"][0]["paired_lure_to_correct"] == 1
    assert result["groups"][0]["paired_correct_to_wrong"] == 1
    assert result["groups"][0]["correct_gain"] == 0
    assert result["signals"]["heldout_trap_lure_rescue_case_arms"] == 0


def test_static_behavior_allowlist_is_group_balanced_without_outcome_selection():
    asset_path = ROOT / "experiments/assets/daytime_behavior_balanced_cohort_20261005.json"
    asset = json.loads(asset_path.read_text("utf-8"))
    cohort = build_cohort()
    expected_original = {}
    for pair in sorted(cohort["pairs"], key=lambda p: p["pair_id"]):
        expected_original.setdefault(pair["semantic_group"], pair)
    expanded = augment_cohort(cohort)
    extension = [pair for pair in expanded["pairs"] if pair["dataset"] == DATASET_ID]
    expected_pairs = list(expected_original.values()) + extension
    expected_ids = [pair[condition]["case_id"] for pair in expected_pairs
                    for condition in ("trap", "clean")]
    assert asset["behavior_results_used_for_selection"] is False
    assert asset["case_ids"] == expected_ids
    assert len(asset["case_ids"]) == len(set(asset["case_ids"])) == 60
    assert len(expected_pairs) == 30
    assert len({p["semantic_group"] for p in expected_pairs}) == 25
    assert Counter(p["dataset"] == DATASET_ID for p in expected_pairs)[True] == 10
    assert all("numeric_control" not in case for case in asset["case_ids"])


def test_model_comparison_has_true_boolean_modes_and_identical_case_budget_policy():
    jobs = jobs_by_id(build_plan(original_plan()))
    configs = [config_for(jobs[f"daytime_behavior_{size}b_balanced_budget4096_20261005"])
               for size in (9, 27)]
    assert configs[0]["probe"] == configs[1]["probe"]
    assert configs[0]["generation"] == configs[1]["generation"]
    for size, config in zip((9, 27), configs, strict=True):
        assert config["model"]["id"] == f"Qwen/Qwen3.5-{size}B"
        assert config["generation"]["enable_thinking"] == [False, True]
        assert all(type(mode) is bool for mode in config["generation"]["enable_thinking"])
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert config["generation"]["thinking_max_new_tokens"] == 4096
        assert config["generation"]["seeds"] == [288, 289]
        assert config["probe"]["include_role_extension"] is True
        assert config["probe"]["include_numeric_controls"] is False
        assert (ROOT / config["probe"]["case_selection_path"]).is_file()


def test_budget_retry_requires_length_failure_and_keeps_case_and_model_provenance():
    jobs = jobs_by_id(build_plan(original_plan()))
    for size in (9, 27):
        source_id = f"daytime_behavior_{size}b_balanced_budget4096_20261005"
        retry = jobs[f"daytime_behavior_{size}b_balanced_budget8192_retry_20261005"]
        source, config = config_for(jobs[source_id]), config_for(retry)
        assert retry["when"] == {
            "job": source_id, "relative_path": "analysis.json",
            "json_key": "signals.reasoning_truncated_cases", "op": ">", "value": 0,
        }
        assert config["model"] == source["model"]
        assert config["generation"]["enable_thinking"] is True
        assert config["generation"]["thinking_max_new_tokens"] == 8192
        assert config["generation"]["seeds"] == source["generation"]["seeds"]
        assert config["probe"]["case_selection_path"] == (
            f"experiments/assets/overnight_generated/{source_id}_truncated_cases.json"
        )
