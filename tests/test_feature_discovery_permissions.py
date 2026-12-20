"""Permission-only regressions; synthetic CPU evidence, no real run rewrites."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from experiments.jobs import sae_type_intervention as job
from mindscopex_analysis.generation import QwenTextResponse
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import analyze_overnight_run as analyzer

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("feature_selection_allowed", "automatic_sae_discovery_gate_allowed")
SCOPES = ("diagnostic", "probe", "cohort")


def case_pair():
    pair = {"pair_id": "fixture_pair", "primary_type": "premise",
            "semantic_group": "fixture_group", "split": "heldout", "dataset": "fixture",
            "known_development": True}
    for condition in ("trap", "clean"):
        pair[condition] = {"case_id": condition, "prompt": condition,
                           "correct_answer": "3", "lure_answer": "2"}
    return pair


def set_flag(config, cohort, scope, flag, value):
    target = cohort if scope == "cohort" else config.setdefault(scope, {})
    target[flag] = value


@pytest.fixture
def behavior_run(tmp_path, monkeypatch):
    # The analyzer derives its generated-asset root from __file__. Redirect it
    # to this temporary root so no repository source/analysis file is touched.
    monkeypatch.setattr(analyzer, "__file__", str(tmp_path / "scripts/analyzer.py"))
    run = tmp_path / "results/runs/permission_fixture"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    config = {"run": {"name": "permission_fixture", "job": "cohort_reasoning_behavior"},
              "model": {"id": "fake"},
              "generation": {"do_sample": False, "num_beams": 1, "seeds": [42]}}
    cohort = {"cohort_id": "fixture", "pairs": [case_pair()]}
    policy = {"do_sample": False, "num_beams": 1, "decoding": "greedy"}
    baselines = []
    for condition, mode, truncated in (
        ("trap", False, False), ("clean", False, False), ("trap", True, True),
        ("clean", True, False),
    ):
        answer = "2" if condition == "trap" else "3"
        baselines.append({"case_id": condition, "seed": 42, "enable_thinking": mode,
                          "raw_text": answer, "numeric_scoring_text": answer,
                          "answer_label": "truncated" if truncated else (
                              "lure" if condition == "trap" else "correct"),
                          "hit_max_tokens": truncated, "elapsed_seconds": 0.1,
                          "thinking_protocol_ok": not truncated,
                          "scoring_status": "truncated" if truncated else "completed"})
    payloads = {"config_snapshot.json": config, "cohort.json": cohort,
                "summary.json": {"effective_generation_policy": policy},
                "baselines.json": baselines, "responses.json": []}

    def save():
        for name, value in payloads.items():
            (artifacts / name).write_text(json.dumps(value), encoding="utf-8")

    save()
    return run, config, cohort, payloads, save, tmp_path / "experiments/assets/overnight_generated"


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("flag", FLAGS)
def test_analyzer_forbids_candidates_but_preserves_descriptive_gate_and_exact_greedy_retry(
    behavior_run, scope, flag,
):
    run, config, cohort, _, save, generated = behavior_run
    set_flag(config, cohort, scope, flag, False)
    save()
    before = {path.name: path.read_bytes() for path in (run / "artifacts").iterdir()}
    result = analyzer.analyze(run)
    assert result["discovery_gate_disabled"] is True
    expected = f"{'cohort' if scope == 'cohort' else 'config.' + scope}.{flag}=false"
    assert result["discovery_gate_disable_reasons"] == [expected]
    assert result["feature_discovery_gate"]["explicit_boolean_false_only"] is True
    signals = result["signals"]
    assert signals["behavior_lure_candidate_pairs"] == 0
    assert signals["behavior_lure_candidate_groups"] == 0
    assert signals["behavior_descriptive_eligible_pairs"] == 1
    assert signals["behavior_descriptive_eligible_groups"] == 1
    inventory = result["behavior_sampling_inventory"][0]
    assert inventory["descriptive_behavior_eligible"] is True
    assert inventory["sampling_candidate"] is False
    assert not (generated / "permission_fixture_lure_pair_cases.json").exists()
    retry = json.loads((generated / "permission_fixture_truncated_cases.json").read_bytes())
    assert signals["reasoning_truncated_cases"] == 1
    assert retry["case_ids"] == ["trap"]
    assert retry["attempt_keys"] == [{"case_id": "trap", "enable_thinking": True, "seed": 42}]
    assert retry["effective_generation_policy"]["do_sample"] is False
    assert {p.name: p.read_bytes() for p in (run / "artifacts").iterdir()} == before


def test_analyzer_preserves_an_old_candidate_file_instead_of_deleting_or_overwriting(behavior_run):
    run, _, cohort, _, save, generated = behavior_run
    cohort["feature_selection_allowed"] = False
    save()
    generated.mkdir(parents=True)
    old = generated / "permission_fixture_lure_pair_cases.json"
    original = b'{"legacy_candidate": "do not overwrite or erase"}\n'
    old.write_bytes(original)
    result = analyzer.analyze(run)
    assert old.read_bytes() == original
    assert result["signals"]["behavior_lure_candidate_pairs"] == 0
    assert (generated / "permission_fixture_truncated_cases.json").is_file()


@pytest.mark.parametrize("value", [None, 0, 0.0, "false", "", [], True])
@pytest.mark.parametrize("scope", SCOPES)
def test_non_boolean_false_values_do_not_change_legacy_discovery_defaults(
    behavior_run, value, scope,
):
    run, config, cohort, _, save, generated = behavior_run
    for flag in FLAGS:
        set_flag(config, cohort, scope, flag, value)
    save()
    result = analyzer.analyze(run)
    assert result["discovery_gate_disabled"] is False
    assert result["signals"]["behavior_lure_candidate_pairs"] == 1
    assert result["signals"]["behavior_lure_candidate_groups"] == 1
    assert (generated / "permission_fixture_lure_pair_cases.json").is_file()
    assert job.require_feature_discovery_allowed(config, cohort)["selection_mode"] == "discovery"
    assert (job.discovery_gate_status(config, cohort)
            == analyzer.discovery_gate_status(config, cohort))


def test_legacy_unspecified_flags_still_emit_candidate_asset(behavior_run):
    run, config, cohort, _, _, generated = behavior_run
    result = analyzer.analyze(run)
    assert result["signals"]["behavior_lure_candidate_pairs"] == 1
    assert result["discovery_gate_disable_reasons"] == []
    assert (generated / "permission_fixture_lure_pair_cases.json").is_file()
    assert not job.require_feature_discovery_allowed(config, cohort)["discovery_gate_disabled"]


def sae_config():
    return {"run": {"name": "permission_fixture"},
            "model": {"id": "fake", "layer": 0, "dtype": "float32",
                      "block_path_template": "layers.{layer}"},
            "generation": {"system_prompt": "numeric", "seeds": [42], "max_new_tokens": 8,
                           "do_sample": False, "num_beams": 1},
            "probe": {"include_numeric_controls": False},
            "sae": {"repo_id": "fake", "fractions": [1.0], "random_seeds": [17]}}


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("flag", FLAGS)
def test_sae_forbidden_discovery_fails_before_any_model_or_sae_loading(tmp_path, scope, flag):
    config, cohort = sae_config(), {"pairs": [case_pair()]}
    set_flag(config, cohort, scope, flag, False)
    expected = f"{'cohort' if scope == 'cohort' else 'config.' + scope}.{flag}=false"
    with (mock.patch.object(job, "load_toml", return_value=config),
          mock.patch.object(job, "load_cohort", return_value=cohort),
          mock.patch.object(job, "load_qwen_text_generation_model") as model_loader,
          mock.patch.object(job, "load_qwen_scope_sae") as sae_loader,
          pytest.raises(ValueError, match=expected)):
        job.run(Path("unused.toml"), tmp_path / "output")
    model_loader.assert_not_called()
    sae_loader.assert_not_called()
    assert not (tmp_path / "output").exists()


def test_real_common_source_is_still_discovery_enabled_and_fresh_source_requires_frozen_bank():
    common = json.loads((ROOT / "experiments/assets/research_20261006_common_dev_cohort.json")
                        .read_bytes())
    fresh = json.loads((ROOT / "experiments/assets/greedy_20261006_fresh_transfer_cohort.json")
                       .read_bytes())
    config = sae_config()
    assert job.require_feature_discovery_allowed(config, common)["selection_mode"] == "discovery"
    with pytest.raises(ValueError, match="cohort.feature_selection_allowed=false"):
        job.require_feature_discovery_allowed(config, fresh)
    config["sae"]["feature_bank_path"] = "frozen_bank.json"
    gate = job.require_feature_discovery_allowed(config, fresh)
    assert gate["selection_mode"] == "frozen_confirmation"
    assert gate["discovery_gate_disabled"] is True
    assert gate["new_feature_discovery_requested"] is False


def test_actual_hint_clarification_cohort_forbids_new_sae_selection_but_not_fixed_bank_evaluation():
    from scripts import append_greedy_hagendorff_clean_gate_20261006 as clean_builder

    cohort = clean_builder.make_cohort(ROOT)
    assert cohort["n_pairs"] == 11 and cohort["n_cases"] == 22
    assert cohort["evaluation_role"] == "development_clarification_behavior_diagnostic"
    assert all(pair["clean_review"]["contains_solution_hint"] for pair in cohort["pairs"])
    config = sae_config()
    status = analyzer.discovery_gate_status(config, cohort)
    assert status["discovery_gate_disabled"] is True
    assert status["disable_reasons"] == [f"cohort.{flag}=false" for flag in FLAGS]
    with pytest.raises(ValueError, match="feature discovery is forbidden"):
        job.require_feature_discovery_allowed(config, cohort)
    config["sae"]["feature_bank_path"] = "validated_frozen_bank.json"
    assert job.require_feature_discovery_allowed(config, cohort)["selection_mode"] == (
        "frozen_confirmation"
    )


def test_behavior_only_does_not_request_new_features_even_when_discovery_is_forbidden():
    config, cohort = sae_config(), {"feature_selection_allowed": False}
    config["probe"]["baseline_only"] = True
    gate = job.require_feature_discovery_allowed(config, cohort)
    assert gate["selection_mode"] == "baseline_only"
    assert gate["new_feature_discovery_requested"] is False
    # A merely falsy/int/string flag does not turn a discovery run into behavior-only.
    for value in (1, "true", False):
        config["probe"]["baseline_only"] = value
        with pytest.raises(ValueError, match="feature discovery is forbidden"):
            job.require_feature_discovery_allowed(config, cohort)


@pytest.mark.parametrize("flags", [FLAGS[:1], FLAGS[1:], FLAGS])
def test_frozen_bank_pipeline_on_forbidden_cohort_records_reasons_and_never_reranks(
    tmp_path, flags,
):
    config, cohort = sae_config(), {"pairs": [case_pair()]}
    for flag in flags:
        cohort[flag] = False
    bank = tmp_path / "frozen_bank.json"
    bank.write_text(json.dumps({"model_id": "fake", "layer": 0, "sae_repo_id": "fake",
                               "selections": {"frozen_premise": {
                                   "source_type": "frozen_premise",
                                   "members": [{"feature_id": 0}],
                               }}}), encoding="utf-8")
    config["sae"]["feature_bank_path"] = str(bank)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    model.config = SimpleNamespace(_commit_hash="fixture")
    model.generation_config = SimpleNamespace(min_p=0.04)
    sae = QwenScopeSAE("fake", 0, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 2)

    def generate(_model, _tokenizer, case, **kwargs):
        state = torch.tensor([2.0, 3.0, 0.0] if case.condition == "trap" else [0.0, 3.0, 0.0])
        output = model.layers[0](state.repeat(1, 3, 1))
        answer = "2" if float(output[0, -1, 0]) > 1 else "3"
        return QwenTextResponse(
            model_id="fake", case_id=case.case_id, family=case.family, enable_thinking=False,
            prompt=case.prompt, correct_answer="3", lure_answer="2", raw_text=answer,
            thinking="", answer=answer, answer_label="lure" if answer == "2" else "correct",
            input_tokens=3, output_tokens=1, elapsed_seconds=0.1, seed=kwargs["seed"],
            hit_max_tokens=False, reasoning_tokens=0,
        )

    before = copy.deepcopy(config)
    with (mock.patch.object(job, "load_toml", return_value=config),
          mock.patch.object(job, "load_cohort", return_value=cohort),
          mock.patch.object(job, "load_qwen_text_generation_model", return_value=(model, None)),
          mock.patch.object(job, "load_qwen_scope_sae", return_value=sae),
          mock.patch.object(job, "prepare_qwen_inputs",
                            return_value={"input_ids": torch.tensor([[1, 2, 3]])}),
          mock.patch.object(job, "generate_qwen_text_response", side_effect=generate),
          mock.patch.object(job, "discover_type_features",
                            side_effect=AssertionError("Frozen evaluation must not select")),
          mock.patch.object(job, "clear_device_cache")):
        destination = job.run(Path("unused.toml"), tmp_path / "output")
    assert config == before
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["selection_mode"] == "frozen_confirmation"
    assert summary["identity_mismatches"] == 0
    gate = json.loads((destination / "feature_discovery_gate.json").read_bytes())
    assert gate["discovery_gate_disabled"] is True
    assert gate["disable_reasons"] == [f"cohort.{flag}=false" for flag in FLAGS if flag in flags]
    assert gate["new_feature_discovery_requested"] is False
    assert summary["feature_discovery_gate"] == gate
    assert json.loads((destination / "runtime.json").read_bytes())["feature_discovery_gate"] == gate
    # Authoritative config snapshots keep their old contract; downstream source
    # validators strip only the existing policy/operation derived fields.
    snapshot = json.loads((destination / "config_snapshot.json").read_bytes())
    assert "feature_discovery_gate" not in snapshot
    snapshot.pop("effective_generation_policy")
    snapshot.pop("sae_operation")
    assert snapshot == before
