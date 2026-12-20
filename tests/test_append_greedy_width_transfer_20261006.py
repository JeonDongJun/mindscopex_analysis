"""Local-only invariants for all-bank reused transfer preparation and auditing."""

from __future__ import annotations

import copy
import json
import tomllib
from unittest import mock

import pytest

from experiments.jobs.sae_type_intervention import generation_execution_policy
from mindscopex_analysis.cases import LureCase
from scripts import append_greedy_width_transfer_20261006 as builder


def fake_bank(layer):
    selections = {}
    for kind, width in (("premise", 12), ("premise", 24), ("premise", 42),
                        ("role", 12), ("role", 22)):
        name = f"{kind}__positive_prefix_{width}" if width in (12, 24) else (
            f"{kind}__all_positive_{width}"
        )
        selections[name] = {
            "source_type": name, "parent_type": kind, "candidate_width": width,
            "members": [{"feature_id": fid} for fid in range(width)],
        }
    return {"model_id": builder.source.MODEL, "layer": layer,
            "sae_repo_id": builder.source.SAE_REPO, "selections": selections}


def fake_source(root, layer, plan, state):
    if state["jobs"][builder.SOURCE_IDS[layer]]["status"] != "succeeded":
        raise builder.width.legacy.SourceUnavailable("prespecified_width_source_not_succeeded")
    system = builder.width.LEGACY_SYSTEM if layer in (47, 55) else builder.SYSTEM
    return fake_bank(layer), {
        "source_job_id": builder.SOURCE_IDS[layer], "source_bank_sha256": "a" * 64,
        "source_archive_sha256": "b" * 64, "original_positive_rank_replayed": True,
        "all_source_selections_retained": True, "source_system_prompt": system,
        "source_target_system_prompt_identical": system == builder.SYSTEM,
    }


@pytest.fixture
def workspace(tmp_path):
    cohort = tmp_path / builder.COHORT_PATH
    cohort.parent.mkdir(parents=True)
    cohort.write_bytes((builder.ROOT / builder.COHORT_PATH).read_bytes())
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "width-transfer-test",
            "sessions": ["width-transfer-test-a"], "jobs": []}
    state = {"deadline": plan["deadline"], "jobs": {}}
    for layer in builder.LAYERS:
        name = builder.SOURCE_IDS[layer]
        path = "experiments/configs/" + name + ".toml"
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f'[run]\nname = "{name}"\n', encoding="utf-8")
        entry = {"id": name, "config": path}
        plan["jobs"].append(entry)
        state["jobs"][name] = {
            "status": "succeeded", "fingerprint": builder.fingerprint(entry), "config": path,
            "run_dir": f"results/runs/layer{layer}", "finished_at": "2026-10-06T02:00:00Z",
        }
    queue, state_path = tmp_path / "queue.json", tmp_path / "state.json"
    queue.write_text(json.dumps(plan), encoding="utf-8")
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return tmp_path, queue, state_path, plan, state


def test_pure_proposals_retain_all_five_layers_banks_and_full42_denominator(workspace):
    root, queue, state_path, plan, state = workspace
    before = {path: path.read_bytes() for path in (queue, state_path, root / builder.COHORT_PATH)}
    with mock.patch.object(builder, "verified_width_source", side_effect=fake_source) as verifier:
        files, jobs, skipped = builder.build_inputs(root, plan, state)
    assert [call.args[1] for call in verifier.call_args_list] == list(builder.LAYERS)
    assert len(jobs) == 5 and len(files) == 10 and skipped == []
    for entry, layer in zip(jobs, builder.LAYERS, strict=True):
        config = tomllib.loads(files[entry["config"]].decode())
        bank = json.loads(files[config["sae"]["feature_bank_path"]])
        assert bank["selections"] == fake_bank(layer)["selections"]
        assert config["generation"] == {
            "do_sample": False, "num_beams": 1, "seeds": [42],
            "system_prompt": builder.SYSTEM, "max_new_tokens": 64,
        }
        assert config["sae"]["fractions"] == [0.5, 1.0]
        assert config["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert config["probe"]["cohort_path"] == builder.COHORT_PATH
        assert config["probe"]["additional_cases_path"] == builder.COHORT_PATH
        assert config["probe"]["include_numeric_controls"] is True
        assert config["probe"]["include_transfer_probes"] is False
        assert "case_selection_path" not in config["probe"]
        assert entry["expected_main_case_arms"] == 420
        assert entry["expected_total_cases"] == 42
        assert entry["expected_pair_cases"] == 24
        assert entry["expected_counterfactual_cases"] == 12
        assert entry["expected_arithmetic_cases"] == 6
        assert entry["depends_on"] == [builder.SOURCE_IDS[layer]]
        provenance = config["provenance"]
        assert provenance["prespecified_layers"] == list(builder.LAYERS)
        assert provenance["target_already_observed"] is True
        assert provenance["source_target_system_prompt_identical"] is (layer not in (47, 55))
        for key in ("independent_generalization", "independent_final_test",
                    "fresh_outcomes_read_for_selection", "feature_selection_allowed",
                    "outcome_based_bank_selection_allowed", "outcome_based_layer_selection_allowed",
                    "outcome_based_dose_selection_allowed", "posthoc_case_selection_allowed"):
            assert provenance[key] is False
    assert {path: path.read_bytes() for path in before} == before
    assert not any((root / relative).exists() for relative in files)


def test_pending_sources_are_explicitly_skipped_not_read_as_partial_results(workspace):
    root, _, _, plan, state = workspace
    for layer in (55, 31, 39, 63):
        state["jobs"][builder.SOURCE_IDS[layer]]["status"] = "running"
    with mock.patch.object(builder, "verified_width_source", side_effect=fake_source):
        files, jobs, skipped = builder.build_inputs(root, plan, state)
    assert len(files) == 2 and len(jobs) == 1 and jobs[0]["id"].endswith("l47")
    assert [row["layer"] for row in skipped] == [55, 31, 39, 63]
    assert all(row["reason"] == "prespecified_width_source_not_succeeded" for row in skipped)


def test_real_source_gate_rejects_pending_before_loading_original_rank(workspace):
    root, _, _, plan, state = workspace
    state["jobs"][builder.SOURCE_IDS[47]]["status"] = "running"
    with mock.patch.object(builder.width, "verified_source") as ranking:
        with pytest.raises(builder.width.legacy.SourceUnavailable):
            builder.verified_width_source(root, 47, plan, state)
        ranking.assert_not_called()


def test_source_definition_fingerprint_mismatch_fails_closed(workspace):
    root, _, _, plan, state = workspace
    state["jobs"][builder.SOURCE_IDS[47]]["fingerprint"] = "changed"
    with pytest.raises(ValueError, match="fingerprint"):
        builder.verified_width_source(root, 47, plan, state)


def test_changed_frozen_target_text_is_rejected_even_if_schema_still_valid(workspace):
    root, _, _, plan, state = workspace
    path = root / builder.COHORT_PATH
    cohort = json.loads(path.read_bytes())
    cohort["pairs"][0]["trap"]["prompt"] += " Changed text."
    path.write_text(json.dumps(cohort), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        builder.build_inputs(root, plan, state)


def test_prepare_dry_run_then_apply_append_only_idempotent_in_tmp(workspace):
    root, queue, state_path, plan, _ = workspace
    before = queue.read_bytes()
    with mock.patch.object(builder, "verified_width_source", side_effect=fake_source):
        dry = builder.prepare(queue, root=root, state_path=state_path)
        assert dry["applied"] is False and queue.read_bytes() == before
        first = builder.prepare(queue, root=root, state_path=state_path, apply=True)
        appended = json.loads(queue.read_bytes())
        assert first["applied"] and len(appended["jobs"]) == len(plan["jobs"]) + 5
        assert appended["jobs"][:len(plan["jobs"])] == plan["jobs"]
        builder.prepare(queue, root=root, state_path=state_path, apply=True)
        assert json.loads(queue.read_bytes()) == appended


def test_changed_same_name_target_bank_cannot_be_replaced(workspace):
    root, queue, state_path, _, _ = workspace
    with mock.patch.object(builder, "verified_width_source", side_effect=fake_source):
        result = builder.prepare(queue, root=root, state_path=state_path)
        path = root / result["new_jobs"][0]["provenance"]["feature_bank_path"]
        path.write_text("{}", encoding="utf-8")
        before = queue.read_bytes()
        with pytest.raises(ValueError, match="Changed frozen"):
            builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert queue.read_bytes() == before and path.read_text(encoding="utf-8") == "{}"


def test_source_identity_change_during_prepare_is_rejected_but_heartbeat_allowed(workspace):
    root, queue, state_path, _, _ = workspace
    original = builder.validate_plan

    def heartbeat(plan, root):
        state = json.loads(state_path.read_bytes())
        state["last_heartbeat"] = "unrelated update"
        state_path.write_text(json.dumps(state), encoding="utf-8")
        return original(plan, root)

    with mock.patch.object(builder, "verified_width_source", side_effect=fake_source):
        with mock.patch.object(builder, "validate_plan", side_effect=heartbeat):
            assert not builder.prepare(queue, root=root, state_path=state_path)["applied"]

        def changed_source(plan, root):
            state = json.loads(state_path.read_bytes())
            state["jobs"][builder.SOURCE_IDS[47]]["run_dir"] = "results/runs/changed"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            return original(plan, root)

        before = queue.read_bytes()
        with mock.patch.object(builder, "validate_plan", side_effect=changed_source):
            with pytest.raises(ValueError, match="source identity changed"):
                builder.prepare(queue, root=root, state_path=state_path, apply=True)
        assert queue.read_bytes() == before


@pytest.fixture
def matrix():
    config = {
        "run": {"name": "toy_width", "job": "sae_type_intervention"},
        "model": {"id": builder.source.MODEL, "layer": 47},
        "sae": {"repo_id": builder.source.SAE_REPO, "operation": "suppress",
                "feature_bank_path": "toy_bank.json", "fractions": [0.5, 1.0],
                "random_seeds": [19101, 19102, 19103]},
        "generation": {"do_sample": False, "num_beams": 1, "seeds": [42],
                       "system_prompt": builder.SYSTEM, "max_new_tokens": 64},
        "probe": {"evaluation_role": builder.ROLE},
    }
    policy = generation_execution_policy(config["generation"])
    policy.update(model_training=False, min_p=None)
    bank = {"selections": {"role_test": {"members": [{"feature_id": 1}]}}}
    cases, metadata, baselines, rows, audits = {}, {}, [], [], []
    for condition in ("trap", "clean"):
        cid = "case_" + condition
        case = LureCase(case_id=cid, family="role", prompt="One number.\nAnswer:",
                        correct_answer="1", lure_answer="2", condition=condition)
        cases[cid] = case
        metadata[cid] = {"target_type": "role", "semantic_group": "one_family",
                         "split": "heldout", "condition": condition, "dataset": "toy"}
        raw = ("2" if condition == "trap" else "1") + "<|im_end|>"
        base = {
            **metadata[cid], "case_id": cid, "model_id": builder.source.MODEL,
            "seed": 42, "enable_thinking": False, "sae_operation": "suppress",
            "prompt": case.prompt, "correct_answer": "1", "lure_answer": "2", "family": "role",
            "raw_text": raw, "answer_label": "lure" if condition == "trap" else "correct",
            "mode": "non_thinking", "effective_generation_policy": policy,
            "hit_max_tokens": False, "thinking_protocol_ok": True, "valid_complete_answer": True,
            "output_tokens": 2, "input_tokens": 2, "generation_attempts": 1,
            "evaluation_role": builder.ROLE,
        }
        baselines.append(base)
        identity = {**copy.deepcopy(base), "layer": 47, "source_type": "identity", "arm": "self",
                    "fraction": 0.0, "edit_l2": 0.0, "active_features": [],
                    "active_feature_count": 0, "baseline_raw_text": raw,
                    "baseline_label": base["answer_label"], "generation_reused_noop": False,
                    "prefill_patch_count": 1, "control_metadata": {}}
        rows.append(identity)
        for fraction in (0.5, 1.0):
            active = [{"feature_id": 1, "activation": 2.0, "removed": 2.0 * fraction}]
            common = {**copy.deepcopy(identity), "source_type": "role_test", "fraction": fraction,
                      "edit_l2": 2.0 * fraction}
            rows.append({**copy.deepcopy(common), "arm": "suppress", "active_features": active,
                         "active_feature_count": 1})
            for seed in (19101, 19102, 19103):
                rows.append({**copy.deepcopy(common), "arm": f"random_direction_{seed}"})
                random_active = [{"feature_id": 2, "activation": 2.0, "removed": 2.0 * fraction}]
                control = {"matched": True, "edit_l2": 2.0 * fraction,
                           "active_features": random_active}
                rows.append({**copy.deepcopy(common), "arm": f"random_active_{seed}",
                             "active_features": random_active, "active_feature_count": 1,
                             "control_metadata": control})
                audits.append({"case_id": cid, "source_type": "role_test", "fraction": fraction,
                               "seed": seed, **copy.deepcopy(control)})
    summary = {
        "layer": 47, "sae_operation": "suppress", "effective_generation_policy": policy,
        "n_cases": 2, "n_baselines": 2, "n_interventions": len(rows),
        "n_generated_interventions": len(rows), "n_noop_reused": 0,
        "identity_mismatches": 0, "selection_mode": "frozen_confirmation",
        "selections": bank["selections"],
    }
    values = {
        "config_snapshot.json": {**copy.deepcopy(config), "sae_operation": "suppress",
                                 "effective_generation_policy": policy},
        "runtime.json": {"model_id": builder.source.MODEL, "layer_zero_based": 47,
                         "token_site": "last", "generation_seeds": [42],
                         "sae_operation": "suppress", "effective_generation_policy": policy},
        "summary.json": summary, "baselines.json": baselines, "responses.json": rows,
        "identity_audit.json": {"n": 2, "mismatches": 0, "all_cases_all_seeds": True},
        "artifact_manifest.json": {"run_name": "toy_width", "job": "sae_type_intervention",
                                   "job_returncode": 0},
        "progress.json": {"stage": "complete", "completed": 4, "total": 4,
                          "n_baselines": 2, "n_responses": len(rows)},
        "selected_features.json": bank["selections"],
        "feature_bank_source.json": {"path": "toy_bank.json", "bank": bank},
        "sparse_activations.json": {cid: {"1": 2.0, "2": 2.0} for cid in cases},
        "prompt_token_ids.json": {cid: [1, 2] for cid in cases},
        "random_active_audit.json": audits,
        "_receipt": {"baseline_rows": 2, "intervention_rows": len(rows)},
    }
    return values, config, bank, cases, metadata


def check_matrix(matrix):
    values, config, bank, cases, metadata = matrix
    return builder.validate_matrix(values, config, bank, cases=cases, metadata=metadata)


def test_complete_two_case_matrix_checks_identity_all_arms_and_controls(matrix):
    assert check_matrix(matrix) == {
        "cases": 2, "main_case_arms": 4, "random_active_attempts": 12,
        "random_active_matched": 12, "random_active_unavailable": 0,
        "n_noop_reused": 0, "n_generated_interventions": 30,
    }


@pytest.mark.parametrize("field,value", [
    ("prompt", "changed prompt"), ("correct_answer", "3"), ("answer_label", "correct"),
    ("hit_max_tokens", 0), ("generation_attempts", True), ("input_tokens", 3),
])
def test_response_protocol_label_and_exact_prompt_regressions(matrix, field, value):
    matrix[0]["baselines.json"][0][field] = value
    with pytest.raises(ValueError):
        check_matrix(matrix)


@pytest.mark.parametrize("change", ["removed", "foreign", "bool_count", "duplicate", "rd_norm"])
def test_actual_feature_coordinate_and_direction_norm_guards(matrix, change):
    rows = matrix[0]["responses.json"]
    row = next(row for row in rows if row["arm"] == "suppress")
    if change == "removed":
        row["active_features"][0]["removed"] = 0.1
    elif change == "foreign":
        row["active_features"][0]["feature_id"] = 2
    elif change == "bool_count":
        row["active_feature_count"] = True
    elif change == "duplicate":
        rows[-1] = copy.deepcopy(rows[-2])
    else:
        next(row for row in rows if row["arm"].startswith("random_direction"))["edit_l2"] = 99.0
    with pytest.raises(ValueError):
        check_matrix(matrix)


def test_missing_random_active_comparison_remains_unavailable_not_counted_as_negative(matrix):
    values = matrix[0]
    target = next(row for row in values["responses.json"] if row["arm"] == "random_active_19101")
    values["responses.json"].remove(target)
    values["random_active_audit.json"][0] = {
        **{key: value for key, value in values["random_active_audit.json"][0].items()
           if key in ("case_id", "source_type", "fraction", "seed")},
        "matched": False, "reason": "insufficient_other_active_features_for_count_match",
    }
    for name, key in (("summary.json", "n_interventions"),
                      ("summary.json", "n_generated_interventions"),
                      ("progress.json", "n_responses"), ("_receipt", "intervention_rows")):
        values[name][key] -= 1
    audit = check_matrix(matrix)
    assert audit["random_active_matched"] == 11 and audit["random_active_unavailable"] == 1


def test_false_matched_receipt_missing_attempt_and_norm_mismatch_fail(matrix):
    values = matrix[0]
    values["random_active_audit.json"][0]["matched"] = False
    with pytest.raises(ValueError, match="availability"):
        check_matrix(matrix)
    values["random_active_audit.json"][0]["matched"] = True
    audit = values["random_active_audit.json"].pop()
    with pytest.raises(ValueError, match="Missing matched"):
        check_matrix(matrix)
    values["random_active_audit.json"].append(audit)
    target = next(row for row in values["responses.json"] if row["arm"] == "random_active_19101")
    target["edit_l2"] = 9.0
    with pytest.raises(ValueError, match="count/norm matched"):
        check_matrix(matrix)


def test_source_seed_and_complete_identity_are_required(matrix):
    matrix[0]["baselines.json"][0]["seed"] = 43
    with pytest.raises(ValueError):
        check_matrix(matrix)
    matrix[0]["baselines.json"][0]["seed"] = 42
    matrix[0]["identity_audit.json"]["mismatches"] = 1
    with pytest.raises(ValueError):
        check_matrix(matrix)
