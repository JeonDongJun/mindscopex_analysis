import json

import pytest

from scripts.analyze_overnight_run import analyze, atomic_json, refresh_index, valid_numeric


def test_numeric_audit_rejects_prose_think_tags_and_multiple_numbers():
    assert valid_numeric({"raw_text": "50<|im_end|>"})
    assert not valid_numeric({"raw_text": "<think></think>50"})
    assert not valid_numeric({"raw_text": "0, because it died"})
    assert not valid_numeric({"raw_text": "50 then 0"})


@pytest.mark.parametrize(
    "suffix",
    [
        "<|im_end|>\n<|endoftext|>",
        "<|endoftext|>\n<|im_end|>",
        "\n<|im_end|>\n<|endoftext|>\n<|im_end|>\n",
    ],
)
def test_numeric_audit_repeated_suffixes_preserve_raw_and_reject_interior_markers(suffix):
    for field in ("raw_text", "numeric_scoring_text"):
        row = {"raw_text": "unparsed reasoning", field: "0.20" + suffix}
        before = row.copy()
        assert valid_numeric(row)
        assert row == before
        assert not valid_numeric({"raw_text": "0.20<|im_end|>extra" + suffix})
        assert not valid_numeric({"raw_text": "<think>Compute</think>0.20" + suffix})


def test_atomic_checkpoint_retries_sharing_violation_without_truncation(tmp_path, monkeypatch):
    from pathlib import Path

    from scripts import analyze_overnight_run as module

    destination = tmp_path / "state.json"
    destination.write_text('{"old": true}', encoding="utf-8")
    original_replace = Path.replace
    attempts = []

    def transient_denial(source, target):
        attempts.append(1)
        if len(attempts) < 3:
            assert json.loads(destination.read_text()) == {"old": True}
            raise PermissionError("reader still has target open")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", transient_denial)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    atomic_json(destination, {"new": True}, replace_attempts=4)
    assert len(attempts) == 3
    assert json.loads(destination.read_text()) == {"new": True}
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_checkpoint_persistent_denial_preserves_old_json(tmp_path, monkeypatch):
    from pathlib import Path

    from scripts import analyze_overnight_run as module

    destination = tmp_path / "state.json"
    destination.write_text('{"old": true}', encoding="utf-8")

    def deny(_source, _target):
        raise PermissionError("destination remains locked")

    monkeypatch.setattr(Path, "replace", deny)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        atomic_json(destination, {"new": True}, replace_attempts=2)
    assert json.loads(destination.read_text()) == {"old": True}
    assert list(tmp_path.iterdir()) == [destination]


def write_fixture(path, baselines, responses):
    artifacts = path / "artifacts"
    artifacts.mkdir()
    payloads = {
        "summary.json": {"n_interventions": len(responses)},
        "config_snapshot.json": {"run": {"name": "fixture", "job": "fixture"}},
        "baselines.json": baselines,
        "responses.json": responses,
    }
    for name, payload in payloads.items():
        (artifacts / name).write_text(json.dumps(payload), encoding="utf-8")


def test_cached_zero_change_rows_are_valid_but_doses_are_not_merged(tmp_path):
    base = {
        "case_id": "one",
        "seed": 1,
        "raw_text": "3",
        "answer_label": "correct",
        "elapsed_seconds": 0.1,
        "hit_max_tokens": False,
    }
    rows = [
        {
            **base,
            "baseline_label": "correct",
            "baseline_raw_text": "3",
            "generation_reused_noop": True,
            "prefill_patch_count": 0,
            "edit_l2": 0,
            "source_type": "role",
            "split": "heldout",
            "condition": "trap",
            "arm": "suppress",
            "fraction": fraction,
        }
        for fraction in (0.5, 1.0)
    ]
    write_fixture(tmp_path, [base], rows)
    result = analyze(tmp_path)
    assert len(result["groups"]) == 2
    assert result["timing"]["mean_response_seconds"] == 0
    rows[0]["edit_l2"] = 1
    (tmp_path / "artifacts/responses.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="zero-change"):
        analyze(tmp_path)


def test_same_case_and_seed_can_have_off_and_on_baselines(tmp_path):
    base = {
        "case_id": "one",
        "seed": 1,
        "answer_label": "correct",
        "elapsed_seconds": 0.1,
        "hit_max_tokens": False,
    }
    rows = [
        {**base, "enable_thinking": False, "raw_text": "3"},
        {
            **base,
            "enable_thinking": True,
            "raw_text": "<think>Compute</think>3",
            "numeric_scoring_text": "3",
        },
    ]
    write_fixture(tmp_path, rows, [])
    result = analyze(tmp_path)
    assert result["baseline_audit"]["thinking_mode_responses"] == 1
    assert result["baseline_audit"]["invalid_numeric"] == 0


def test_behavior_sampling_gate_uses_complete_off_pair_not_on_or_truncated(tmp_path, monkeypatch):
    from scripts import analyze_overnight_run as module

    def baseline(case_id, label, *, thinking=False, truncated=False, raw="2", seed=400):
        return {
            "case_id": case_id,
            "seed": seed,
            "enable_thinking": thinking,
            "raw_text": raw,
            "numeric_scoring_text": raw,
            "answer_label": label,
            "elapsed_seconds": 0.1,
            "hit_max_tokens": truncated,
            "scoring_status": "truncated" if truncated else "completed",
            "thinking_protocol_ok": True,
        }

    baselines = [
        baseline("a_trap", "lure"),
        baseline("a_clean", "correct", raw="3"),
        baseline("b_trap", "lure", truncated=True),
        baseline("b_clean", "correct", raw="3"),
        baseline("c_trap", "lure", raw="2 because"),
        baseline("c_clean", "correct", raw="3"),
        baseline("d_trap", "lure", thinking=True),
        baseline("d_clean", "correct", thinking=True, raw="3"),
        baseline("e_trap", "lure"),
        baseline("e_clean", "correct", thinking=True, raw="3"),
        baseline("f_trap", "correct", raw="3"),
        baseline("f_clean", "correct", raw="3"),
        baseline("a_trap", "truncated", thinking=True, truncated=True, seed=401),
    ]
    write_fixture(tmp_path, baselines, [])
    artifacts = tmp_path / "artifacts"
    (artifacts / "config_snapshot.json").write_text(
        json.dumps(
            {
                "run": {"name": "research_fixture", "job": "cohort_reasoning_behavior"},
                "model": {"id": "fake"},
            }
        ),
        encoding="utf-8",
    )
    cohort = {
        "cohort_id": "dev",
        "pairs": [
            {
                "pair_id": name,
                "primary_type": "role",
                "semantic_group": name,
                "trap": {"case_id": name + "_trap"},
                "clean": {"case_id": name + "_clean"},
            }
            for name in ("a", "b", "c", "d", "e", "f", "untested")
        ],
    }
    (artifacts / "cohort.json").write_text(json.dumps(cohort), encoding="utf-8")
    generated = {}
    original_atomic = module.atomic_json

    def capture(path, payload, **kwargs):
        if path.parent.name == "overnight_generated":
            generated[path.name] = payload
        else:
            original_atomic(path, payload, **kwargs)

    monkeypatch.setattr(module, "atomic_json", capture)
    result = analyze(tmp_path)
    assert result["signals"]["behavior_lure_candidate_pairs"] == 1
    assert result["signals"]["behavior_lure_candidate_groups"] == 1
    assert result["timing"]["mean_response_seconds"] == pytest.approx(0.1)
    assert result["counts"]["audit_source"] == "baselines"
    assert result["counts"]["truncated"] == 2
    assert result["counts"]["truncated"] == result["baseline_audit"]["truncated"]
    selected = generated["research_fixture_lure_pair_cases.json"]
    assert selected["pair_ids"] == ["a"]
    assert selected["case_ids"] == ["a_trap", "a_clean"]
    assert selected["evaluation_role"] == "development"
    retry = generated["research_fixture_truncated_cases.json"]
    assert retry["case_ids"] == ["a_trap"]  # OFF truncation is not a reasoning retry.
    assert retry["attempt_keys"] == [{"case_id": "a_trap", "enable_thinking": True, "seed": 401}]
    untested = next(
        row for row in result["behavior_sampling_inventory"] if row["pair_id"] == "untested"
    )
    assert not untested["both_conditions_tested_off"]
    assert not untested["sampling_candidate"]


def test_refinement_banks_are_not_counted_as_new_taxonomy_types(tmp_path):
    write_fixture(tmp_path, [], [])
    (tmp_path / "artifacts/selected_features.json").write_text(
        json.dumps(
            {
                "role": {"members": [{"feature_id": 1}]},
                "role__single_1": {"parent_type": "role", "members": [{"feature_id": 1}]},
            }
        ),
        encoding="utf-8",
    )
    signals = analyze(tmp_path)["signals"]
    assert signals["feature_sets_nonempty"] == 2
    assert signals["feature_types_nonempty"] == 1


def test_other_to_correct_gain_does_not_trigger_lure_rescue(tmp_path):
    base = {
        "case_id": "one",
        "seed": 1,
        "raw_text": "12",
        "answer_label": "other",
        "elapsed_seconds": 0.1,
        "hit_max_tokens": False,
    }
    row = {
        **base,
        "raw_text": "1",
        "answer_label": "correct",
        "baseline_raw_text": "12",
        "baseline_label": "other",
        "prefill_patch_count": 1,
        "source_type": "familiar",
        "split": "heldout",
        "condition": "trap",
        "arm": "suppress",
        "fraction": 1.0,
    }
    write_fixture(tmp_path, [base], [row])
    result = analyze(tmp_path)
    assert result["signals"]["heldout_trap_improved_case_arms"] == 1
    assert result["signals"]["heldout_trap_lure_rescue_case_arms"] == 0
    assert result["groups"][0]["paired_other_to_correct"] == 1
    assert result["groups"][0]["paired_lure_to_correct"] == 0


def test_lure_rescues_deduplicate_same_seed_across_doses_and_ignore_truncation(tmp_path):
    baselines = [
        {
            "case_id": "one",
            "seed": seed,
            "raw_text": "2",
            "answer_label": "lure",
            "elapsed_seconds": 0.1,
            "hit_max_tokens": False,
        }
        for seed in (1, 2)
    ]
    rows = [
        {
            **base,
            "raw_text": "1",
            "answer_label": "correct",
            "baseline_raw_text": "2",
            "baseline_label": "lure",
            "prefill_patch_count": 1,
            "source_type": "familiar",
            "split": "heldout",
            "condition": "trap",
            "arm": "suppress",
            "fraction": dose,
            "hit_max_tokens": base["seed"] == 2,
        }
        for dose in (0.5, 1.0)
        for base in baselines
    ]
    write_fixture(tmp_path, baselines, rows)
    result = analyze(tmp_path)
    assert result["signals"]["heldout_trap_lure_rescue_case_arms"] == 2
    assert result["signals"]["heldout_trap_lure_rescues"] == 1
    assert all(g["baseline_lure"] == 2 for g in result["groups"])
    assert all(g["paired_lure_to_correct"] == 1 for g in result["groups"])


def test_refresh_index_includes_daytime_and_deduplicates_matching_paths(tmp_path):
    for name in ("first_overnight", "second_daytime", "both_overnight_daytime"):
        run = tmp_path / "results/runs" / name
        run.mkdir(parents=True)
        (run / "analysis.json").write_text(json.dumps({"run_name": name}), encoding="utf-8")
    incomplete = tmp_path / "results/runs/unfinished_daytime"
    incomplete.mkdir()
    (incomplete / "summary.json").write_text("{}", encoding="utf-8")
    destination = refresh_index(tmp_path)
    entries = json.loads((destination / "index.json").read_text())["runs"]
    assert {entry["run_name"] for entry in entries} == {
        "first_overnight",
        "second_daytime",
        "both_overnight_daytime",
    }
    assert len(entries) == 3


def test_cli_does_not_render_legacy_state_without_explicit_state(tmp_path, monkeypatch):
    from scripts import analyze_overnight_run as module

    monkeypatch.setattr(module.sys, "argv", ["analyze_overnight_run.py", str(tmp_path)])
    monkeypatch.setattr(module, "analyze", lambda _: {"run_name": "daytime", "signals": {}})
    monkeypatch.setattr(module, "refresh_index", lambda _: tmp_path)

    def unexpected_render(*_args, **_kwargs):
        raise AssertionError("Must not render an implicit stale supervisor state")

    monkeypatch.setattr(module.subprocess, "run", unexpected_render)
    module.main()


def test_amplification_induction_deduplicates_banks_doses_and_excludes_random_and_incomplete(
    tmp_path,
):
    baselines = [
        {
            "case_id": "one",
            "seed": seed,
            "raw_text": "3",
            "answer_label": "correct",
            "elapsed_seconds": 0.1,
            "hit_max_tokens": False,
        }
        for seed in (1, 2)
    ]
    rows = [
        {
            **base,
            "raw_text": "2",
            "answer_label": "lure",
            "baseline_label": "correct",
            "baseline_raw_text": "3",
            "source_type": bank,
            "fraction": dose,
            "sae_operation": "amplify",
            "arm": "amplify",
            "split": "control",
            "condition": "clean",
            "hit_max_tokens": base["seed"] == 2,
        }
        for bank in ("cat24", "cat43")
        for dose in (0.5, 1.0)
        for base in baselines
    ]
    rows.extend(
        [
            {**rows[0], "arm": "random_direction_19101"},
            {**rows[0], "arm": "random_active_19101"},
            {**rows[0], "arm": "suppress", "sae_operation": "suppress"},
            {**rows[0], "source_type": "invalid_output", "raw_text": "2 because it looks right"},
            {**rows[0], "source_type": "other_answer", "raw_text": "4", "answer_label": "other"},
            {**rows[0], "source_type": "unchanged", "raw_text": "3", "answer_label": "correct"},
        ]
    )
    write_fixture(tmp_path, baselines, rows)
    result = analyze(tmp_path)
    signals = result["signals"]
    assert signals["amplification_correct_to_lure_case_arms"] == 4
    assert signals["direction_diagnostic_lure_induction_cases"] == 1
    assert signals["improved_case_arms"] == 0
    assert signals["harmed_case_arms"] == 7
    assert result["counts"]["invalid_numeric"] == 1
    assert result["counts"]["truncated"] == 4
    assert "not task-performance improvements" in result["diagnostic_interpretation"]
    amp = [
        g
        for g in result["groups"]
        if g["arm"] == "amplify" and g["source_type"] in {"cat24", "cat43"}
    ]
    assert all(g["paired_correct_to_lure"] == 1 and g["lure_induced_seeds"] == [1] for g in amp)
    other = next(g for g in result["groups"] if g["source_type"] == "other_answer")
    assert other["paired_correct_to_other"] == 1
    assert other["paired_correct_to_wrong"] == 1
    unchanged = next(g for g in result["groups"] if g["source_type"] == "unchanged")
    assert unchanged["paired_correct_to_correct"] == 1
    invalid = next(g for g in result["groups"] if g["source_type"] == "invalid_output")
    assert invalid["paired_correct_to_lure"] == 0


def test_amplification_needs_complete_correct_baseline_not_other_or_truncation(tmp_path):
    baselines = [
        {
            "case_id": case,
            "seed": 1,
            "raw_text": raw,
            "answer_label": label,
            "elapsed_seconds": 0.1,
            "hit_max_tokens": truncated,
        }
        for case, raw, label, truncated in (
            ("other_baseline", "4", "other", False),
            ("truncated_baseline", "3", "correct", True),
            ("invalid_baseline", "3 because", "correct", False),
        )
    ]
    rows = [
        {
            **base,
            "baseline_label": base["answer_label"],
            "baseline_raw_text": base["raw_text"],
            "raw_text": "2",
            "answer_label": "lure",
            "sae_operation": "amplify",
            "arm": "amplify",
            "source_type": "cat24",
            "split": "control",
            "hit_max_tokens": False,
        }
        for base in baselines
    ]
    write_fixture(tmp_path, baselines, rows)
    result = analyze(tmp_path)
    assert result["signals"]["direction_diagnostic_lure_induction_cases"] == 0
    assert result["signals"]["amplification_correct_to_lure_case_arms"] == 0
    assert all(g["paired_correct_to_lure"] == 0 for g in result["groups"])


def test_sae_operations_do_not_merge_and_old_suppression_metrics_are_preserved(tmp_path):
    base = {
        "case_id": "one",
        "seed": 1,
        "raw_text": "3",
        "answer_label": "correct",
        "elapsed_seconds": 0.1,
        "hit_max_tokens": False,
    }
    rows = [
        {
            **base,
            "raw_text": "2",
            "answer_label": "lure",
            "baseline_label": "correct",
            "baseline_raw_text": "3",
            "source_type": "cat24",
            "arm": "amplify",
            "fraction": 1.0,
            "split": "control",
            "sae_operation": operation,
        }
        for operation in ("amplify", "suppress")
    ]
    write_fixture(tmp_path, [base], rows)
    result = analyze(tmp_path)
    assert len(result["groups"]) == 2
    assert result["signals"]["harmed_case_arms"] == 2
    assert result["signals"]["amplification_correct_to_lure_case_arms"] == 1
    assert result["signals"]["direction_diagnostic_lure_induction_cases"] == 1
    assert all(g["paired_correct_to_wrong"] == 1 for g in result["groups"])


def test_legacy_operation_defaults_to_suppress_and_config_amplify_is_respected(tmp_path):
    base = {
        "case_id": "one",
        "seed": 1,
        "raw_text": "3",
        "answer_label": "correct",
        "elapsed_seconds": 0.1,
        "hit_max_tokens": False,
    }
    row = {
        **base,
        "raw_text": "2",
        "answer_label": "lure",
        "baseline_label": "correct",
        "baseline_raw_text": "3",
        "source_type": "cat24",
        "arm": "amplify",
        "split": "control",
    }
    write_fixture(tmp_path, [base], [row])
    original = analyze(tmp_path)
    assert original["groups"][0]["sae_operation"] == "suppress"
    assert original["signals"]["direction_diagnostic_lure_induction_cases"] == 0
    config_path = tmp_path / "artifacts/config_snapshot.json"
    config = json.loads(config_path.read_text())
    config["sae"] = {"operation": "amplify"}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    updated = analyze(tmp_path)
    assert updated["groups"][0]["sae_operation"] == "amplify"
    assert updated["signals"]["direction_diagnostic_lure_induction_cases"] == 1


def test_direction_induction_counts_only_main_amplify_arm(tmp_path):
    baselines = [
        {
            "case_id": case,
            "seed": 1,
            "raw_text": "3",
            "answer_label": "correct",
            "elapsed_seconds": 0.1,
            "hit_max_tokens": False,
        }
        for case in ("main", "alternative")
    ]
    rows = [
        {
            **base,
            "raw_text": "2",
            "answer_label": "lure",
            "baseline_label": "correct",
            "baseline_raw_text": "3",
            "source_type": "cat24",
            "sae_operation": "amplify",
            "arm": "amplify" if base["case_id"] == "main" else "alternative_edit",
            "split": "control",
        }
        for base in baselines
    ]
    write_fixture(tmp_path, baselines, rows)
    signals = analyze(tmp_path)["signals"]
    assert signals["amplification_correct_to_lure_case_arms"] == 2
    assert signals["direction_diagnostic_lure_induction_cases"] == 1
