"""Fail-closed local report tests; never import torch or start a GPU job."""

import hashlib
import json
import zipfile
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from scripts import report_jlens_followup_20261010 as report


def json_write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def full_bundle(tmp_path):
    run = tmp_path / "owned"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    name = "research_20261010_jfollow_r00_clean_screen_2b"
    remote = "/content/mindscopex_artifacts/" + name
    (run / "config.toml").write_text(
        f'[run]\nname="{name}"\njob="{report.JOB}"\n'
        '[model]\nid="Qwen/Qwen3.5-2B"\n[probe]\nphase="clean_screen"\n',
        encoding="utf-8",
    )
    payload = {n: b"{}" if n.endswith(".json") else b"not scientific" for n in report.REQUIRED}
    payload["artifact_manifest.json"] = json.dumps(
        {
            "run_name": name,
            "job": report.JOB,
            "job_returncode": 0,
            "remote_run_dir": remote,
            "files": [
                {"name": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                for n, b in payload.items()
            ],
        }
    ).encode()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for n, b in payload.items():
            archive.writestr(n, b)
            (artifacts / n).write_bytes(b)
    digest = report.previous.sha_file(run / "artifacts.zip")
    json_write(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": digest,
            "archive_bytes": (run / "artifacts.zip").stat().st_size,
            "not_collected_from_full_manifest": [],
            "json_files": {
                n: {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                for n, b in payload.items()
                if n.endswith(".json")
            },
        },
    )
    json_write(
        run / "collection_status.json",
        {
            "status": "collected",
            "compute_status": "validated_complete",
            "remote_run_dir": remote,
        },
    )
    json_write(
        run / "exec_status.json",
        {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": True,
            "archive_sha256": digest,
        },
    )
    return run


def test_full_transport_not_scientific_success(full_bundle):
    _, phase, number, _, hashes, _ = report.verify_full(full_bundle)
    assert phase == "clean_screen" and number == 0
    assert report.REQUIRED <= set(hashes)
    checked = report.audit_run(full_bundle, root=full_bundle.parent)
    assert checked["verified"] is False


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("exec_status.json", "done_marker_seen", False),
        ("exec_status.json", "done_marker_seen", None),
        ("exec_status.json", "returncode", False),
        ("exec_status.json", "returncode", 1),
        ("exec_status.json", "failure_codes", ["runtime_error"]),
        ("exec_status.json", "archive_sha256", "0" * 64),
        ("collection_status.json", "compute_status", "running"),
        ("collection_receipt.json", "scope", "partial"),
        ("collection_receipt.json", "archive_bytes", 0),
        ("artifacts/artifact_manifest.json", "job_returncode", 1),
    ],
)
def test_full_guards(full_bundle, file, key, value):
    path = full_bundle / file
    data = json.loads(path.read_text())
    data[key] = value
    json_write(path, data)
    with pytest.raises(ValueError):
        report.verify_full(full_bundle)


def test_changed_local_bytes_fail(full_bundle):
    (full_bundle / "artifacts/job.log").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Collected_local_bytes"):
        report.verify_full(full_bundle)


def behavior_row(cid, condition, *, label, style="original", split="DISC", gold="5"):
    return {
        "case_id": cid,
        "pair_id": "p",
        "condition": condition,
        "correct_answer": gold,
        "clean_style": style,
        "answer_label": label,
        "split": split,
        "semantic_lineage": "rule",
        "valid_complete_answer": True,
    }


def test_counterfactual_and_ordinary_are_not_clean_donors():
    rows = [
        behavior_row("trap", "trap", label="lure"),
        behavior_row("clean", "clean", label="correct", style="explicit_referent"),
        behavior_row("cf", "counterfactual", label="correct", gold="2"),
        dict(behavior_row("ordinary", "ordinary", label="correct"), pair_id="plain"),
    ]
    eligible, unknown = report.eligible_pairs(rows, {"trap"})
    assert len(eligible) == 1 and unknown == []
    assert eligible[0]["clean_case_ids"] == ["clean"]
    assert report.paired_counts(rows)[0]["rescues"] == 1


def test_truncated_on_and_valid_cannot_qualify():
    rows = [
        behavior_row("trap", "trap", label="lure"),
        behavior_row("clean", "clean", label="correct", style="separated_facts"),
    ]
    eligible, unknown = report.eligible_pairs(rows, set())
    assert eligible == [] and len(unknown) == 1
    for row in rows:
        row["split"] = "VALID"
    assert report.eligible_pairs(rows, {"trap"}) == ([], [])


def test_empty_interventions_not_fake_zero_effect():
    base = behavior_row("trap", "trap", label="lure")
    counts = report.intervention_counts(
        [
            {
                "case_id": "trap",
                "arm": "random_direction",
                "status": "unavailable",
                "reason": "BF16 edit rounded away",
                "generation_calls": 0,
                "random_direction_seed": 19101,
            }
        ],
        [base],
    )
    assert counts[0]["repairs"] is None and counts[0]["harms"] is None
    assert counts[0]["seed"] == 19101


def test_pending_never_accuracy_zero(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    json_write(state, {"jobs": {"j": {"status": "pending"}}})
    monkeypatch.setenv("MINDSCOPEX_FOLLOWUP_FINAL", "1")
    result = report.report(state)
    assert result["deadline_cutoff_report"] is True
    assert result["completed_count"] == 0
    assert result["runs"][0]["FULL_verified"] is False
    assert len(result["five_line_summary"]) == 5
    assert result["prior_context_only"]["pooled_with_followup"] is False


def native_row(cid="trap", label="lure"):
    case = dict(
        behavior_row(cid, "trap", label=label),
        question="How many?",
        lure_answer="10",
        primary_type="premise",
        semantic_regions={},
    )
    raw = ("5" if label == "correct" else "10") + "<|im_end|>"
    policy = dict(
        mode="greedy",
        do_sample=False,
        num_beams=1,
        seed=42,
        max_new_tokens=64,
        enable_thinking=False,
        use_cache=True,
        max_retries=0,
        sampling_parameters_applied=False,
        head_dtype="torch.bfloat16",
    )
    row = dict(
        case,
        model_id="Qwen/Qwen3.5-2B",
        enable_thinking=False,
        seed=42,
        reasoning_tokens=0,
        generation_calls=1,
        generation_reused_noop=False,
        use_cache=True,
        max_retries=0,
        prompt=case["question"] + " Give one number only.\nAnswer:",
        effective_generation_policy=policy,
        generated_token_ids=[5, 1],
        prompt_token_ids=[10, 11],
        eos_token_ids=[1],
        output_tokens=2,
        input_tokens=2,
        raw_text=raw,
        decoded_generated_text=raw,
        ended_with_eos=True,
        hit_max_tokens=False,
        thinking_protocol_ok=True,
        strict_numeric_output=True,
        evaluation_label=label,
        scoring_status="completed",
        valid_complete_answer=True,
        strict_final_label=label,
        scored_text=raw,
        numeric_scoring_text=raw,
        elapsed_seconds=0.1,
        first_head_input_sha256="a" * 64,
        first_head_input_capture_count=1,
        first_head_logits={
            "capture_count": 1,
            "head_logits_dtype": "torch.bfloat16",
            "correct_first_logit": 1.0,
            "lure_first_logit": 2.0,
            "global_max_logit": 3.0,
            "lure_minus_correct_first_logit": 1.0,
        },
    )
    return case, row


def test_exact_native_alias_is_logical_not_extra_call():
    case, row = native_row()
    alias_case = dict(case, case_id="alias")
    alias = dict(
        row,
        case_id="alias",
        generation_calls=0,
        generation_reused_from_case_id="trap",
        baseline_observations_not_independent=True,
        alias_source_generation_calls=1,
    )
    lookup = {"trap": case, "alias": alias_case}
    assert report.audit_baselines([row, alias], lookup, row["model_id"]) == 1
    alias["first_head_input_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="alias_provenance"):
        report.audit_baselines([row, alias], lookup, row["model_id"])


def test_completed_on_numeric_answer_and_truncation_are_distinct():
    case, row = native_row()
    on = deepcopy(row)
    on.update(
        enable_thinking=True, raw_text="<think>work</think>5<|im_end|>", answer_label="correct"
    )
    on["effective_generation_policy"].update(enable_thinking=True, max_new_tokens=1024)
    inventory = {"ON_trap_case_ids": ["trap"], "ON_budgets": {"trap": [1024]}}
    assert report.verify_reasoning([on], [case], row["model_id"], inventory) == {"trap"}
    on.update(
        generated_token_ids=[5] * 1024,
        output_tokens=1024,
        valid_complete_answer=False,
        hit_max_tokens=True,
        answer_label="truncated",
    )
    assert report.verify_reasoning([on], [case], row["model_id"], inventory) == set()
    case["split"] = "VALID"
    with pytest.raises(ValueError, match="DISC_trap"):
        report.verify_reasoning([on], [case], row["model_id"], inventory)


def test_zero_edit_cannot_fake_changed_answer():
    case, row = native_row()
    edited = deepcopy(row)
    edited.update(
        physical_prefill_hook_calls=1,
        actual_post_observer_calls=1,
        actual_BF16_replacement_verified=True,
        hooks_restored=True,
        actual_pre_sha256="a" * 64,
        requested_post_sha256="a" * 64,
        observed_post_sha256="a" * 64,
        actual_BF16_edit_l2=0.0,
        edit_noop=True,
    )
    report.verify_edit(edited, {"trap": case}, row["model_id"], {"trap": row})
    correct_case, correct = native_row(label="correct")
    edited.update(
        {
            k: correct[k]
            for k in (
                "raw_text",
                "decoded_generated_text",
                "answer_label",
                "evaluation_label",
                "strict_final_label",
                "scored_text",
                "numeric_scoring_text",
            )
        }
    )
    with pytest.raises(ValueError, match="Zero_BF16_edit"):
        report.verify_edit(edited, {"trap": correct_case}, row["model_id"], {"trap": row})


def test_five_lines_do_not_pool_reused_phases_or_older_rounds():
    baseline = {
        "FULL_verified": True,
        "phase": "clean_screen",
        "round": 0,
        "model_id": "Qwen/Qwen3.5-2B",
        "counts": [{"condition": "trap", "correct": 1, "cases": 26}],
        "paired_counts": [{"rescues": 6, "hurts": 0}],
        "eligible_pairs": [{}, {}, {}],
        "qualified_mechanism_families": ["A", "B"],
        "interventions": [],
    }
    lines = report.five_lines([baseline, dict(baseline, phase="causal_screen")])
    assert lines[1].count("2B 1/26") == 1
    assert "교정 6·손상 0" in lines[2]
    assert "교정 12" not in lines[2]
    next_round = dict(baseline, round=1, counts=[{"condition": "trap", "correct": 3, "cases": 29}])
    lines = report.five_lines([baseline, next_round])
    assert "2B 3/29" in lines[1] and "1/26" not in lines[1]


def test_headline_prefers_latest_complete_same_cohort_four_model_round():
    original = {
        "FULL_verified": True,
        "phase": "clean_screen",
        "round": 0,
        "dataset_sha256": "a" * 64,
        "counts": [{"condition": "trap", "correct": 1, "cases": 26}],
        "paired_counts": [{"rescues": 6, "hurts": 0}],
        "eligible_pairs": [{}],
        "qualified_mechanism_families": ["A"],
        "interventions": [],
    }
    entries = [dict(original, model_id=mid) for mid in report.previous.MODELS]
    entries.extend(
        dict(
            original,
            model_id=mid,
            round=1,
            dataset_sha256="b" * 64,
            counts=[{"condition": "trap", "correct": 3, "cases": 29}],
            paired_counts=[{"rescues": 2, "hurts": 1}],
        )
        for mid in report.previous.MODELS[:2]
    )
    lines = report.five_lines(entries)
    assert "r1 2/4모델" in lines[0]
    assert "4모델 완료 라운드 0" in lines[1]
    assert "2B 1/26" in lines[1] and "3/29" not in lines[1]
    assert "2B 교정 6·손상 0" in lines[2]
    selected, metadata = report.main_screen_cohort(entries)
    assert len(selected) == 4
    assert metadata["dataset_sha256"] == "a" * 64
    assert metadata["all_four_models_complete_same_dataset"] is True
    assert metadata["newer_partial_cohorts"][0]["completed_model_count"] == 2
    entries.extend(
        dict(original, model_id=mid, round=1, dataset_sha256="b" * 64)
        for mid in report.previous.MODELS[2:]
    )
    assert "4모델 완료 라운드 1" in report.five_lines(entries)[1]


def test_different_sha_same_round_cannot_make_complete_four_model_comparison():
    entries = [
        {
            "FULL_verified": True,
            "phase": "clean_screen",
            "round": 1,
            "dataset_sha256": ("a" if index < 2 else "b") * 64,
            "model_id": mid,
        }
        for index, mid in enumerate(report.previous.MODELS)
    ]
    selected, metadata = report.main_screen_cohort(entries)
    assert len(selected) == 2
    assert metadata["completed_model_count"] == 2
    assert metadata["all_four_models_complete_same_dataset"] is False
    assert metadata["cohorts_pooled"] is False


def test_save_report_has_five_lines_and_separate_csvs(tmp_path):
    state = tmp_path / "state.json"
    json_write(state, {"jobs": {"j": {"status": "pending"}}})
    payload = report.report(state)
    output, presentation = tmp_path / "analysis", tmp_path / "presentation"
    report.save_report(payload, output, presentation_root=presentation)
    for directory in (output, presentation):
        assert (
            len((directory / "five_line_summary.txt").read_text(encoding="utf-8").splitlines()) == 5
        )
        assert (
            json.loads((directory / "summary.json").read_text(encoding="utf-8"))["completed_count"]
            == 0
        )
        assert "과학 검증" in (directory / "final.html").read_text(encoding="utf-8")
        assert (directory / "primary_counts.csv").is_file()
        assert (directory / "paired_rescue_hurt.csv").is_file()
        assert (directory / "physical_interventions.csv").is_file()
        assert (directory / "intervention_sampling.csv").is_file()
        assert not (directory / ".report-write.lock").exists()


@pytest.fixture
def memo_audit_fixture(full_bundle, monkeypatch):
    """Transport/science are stubs ONLY to count memo calls, not grant science."""
    for name in ("source_upload_receipt.json", "source.zip"):
        (full_bundle / name).write_bytes(b"memo fixture")
    case, row = native_row()
    counts = {"full": 0}
    config = {
        "model": {"id": row["model_id"]},
        "probe": {"dataset_sha256": "d" * 64, "phase": "clean_screen"},
        "provenance": {"job_source_sha256": report.FROZEN_WORKER_SHA256},
        "run": {"name": "research_20261010_jfollow_r00_clean_screen_2b"},
    }
    values = {
        "summary.json": {"actual_generation_calls": 1},
        "timings.json": {},
        "candidates.json": [],
    }

    def verify_stub(_):
        counts["full"] += 1
        return (
            config,
            "clean_screen",
            0,
            values,
            {"captured_states.pt": "a" * 64},
            {"archive_sha256": "b" * 64},
        )

    monkeypatch.setattr(report.previous, "canonical_run", lambda raw, root: full_bundle)
    monkeypatch.setattr(report, "verify_full", verify_stub)
    monkeypatch.setattr(report, "verify_source", lambda *args: ([case], {}, {}, None, []))
    monkeypatch.setattr(report, "verify_science", lambda *args: ([row], [], [], set()))
    return full_bundle, counts


def test_memo_is_only_within_invocation_and_returns_top_level_copy(memo_audit_fixture):
    run, counts = memo_audit_fixture
    memo = {}
    first = report.audit_run(run, root=run.parent, _memo=memo)
    assert first["verified"] is True
    first["verified"] = False
    assert report.audit_run(run, root=run.parent, _memo=memo)["verified"] is True
    assert counts["full"] == 1
    assert report.audit_run(run, root=run.parent)["verified"] is True
    assert counts["full"] == 2


def test_memo_does_not_mask_cycle(memo_audit_fixture):
    run, counts = memo_audit_fixture
    memo = {}
    assert report.audit_run(run, root=run.parent, _memo=memo)["verified"] is True
    result = report.audit_run(run, root=run.parent, _memo=memo, seen=(run,))
    assert result["verified"] is False and result["error_code"] == "Upstream_source_cycle_forbidden"
    assert counts["full"] == 1


def test_memo_refuses_changed_verified_input(memo_audit_fixture):
    run, counts = memo_audit_fixture
    memo = {}
    assert report.audit_run(run, root=run.parent, _memo=memo)["verified"] is True
    (run / "artifacts/captured_states.pt").write_bytes(b"changed input after fresh audit")
    result = report.audit_run(run, root=run.parent, _memo=memo)
    assert result["verified"] is False
    assert result["error_code"] == "Verified_input_changed_during_report"
    assert counts["full"] == 1


def test_failed_audit_is_not_memoized(memo_audit_fixture, monkeypatch):
    run, counts = memo_audit_fixture
    memo = {}
    original = report.verify_full
    monkeypatch.setattr(report, "verify_full", lambda _: report.fail("Incomplete_fixture"))
    assert report.audit_run(run, root=run.parent, _memo=memo)["verified"] is False
    assert memo == {}
    monkeypatch.setattr(report, "verify_full", original)
    assert report.audit_run(run, root=run.parent, _memo=memo)["verified"] is True
    assert counts["full"] == 1


def test_frozen_parent_allows_formatting_only_after_original_sha_check():
    original = b'{"complete":true,"rows":[{"correct":1,"text":"trap"}]}\n'
    uploaded = json.loads(b'{ "rows": [ {"text":"trap", "correct":1} ], "complete":true }')
    report.verify_frozen_parent_content(original, uploaded, report.sha_bytes(original))
    with pytest.raises(ValueError, match="exact_FULL_JSON_values_and_types"):
        report.verify_frozen_parent_content(original, uploaded, "0" * 64)


@pytest.mark.parametrize("replacement", [False, 1, 1.0, "true", None])
def test_frozen_parent_rejects_scalar_content_or_type_changes(replacement):
    original = b'{"complete":true,"rows":[{"answer":"10"}]}'
    uploaded = json.loads(original)
    uploaded["complete"] = replacement
    with pytest.raises(ValueError, match="exact_FULL_JSON_values_and_types"):
        report.verify_frozen_parent_content(original, uploaded, report.sha_bytes(original))


def test_frozen_parent_rejects_deep_content_mutation():
    original = b'{"complete":true,"rows":[{"answer":"10"}]}'
    uploaded = json.loads(original)
    uploaded["rows"][0]["answer"] = "5"
    with pytest.raises(ValueError, match="exact_FULL_JSON_values_and_types"):
        report.verify_frozen_parent_content(original, uploaded, report.sha_bytes(original))


def test_deadline_persists_cutoff_when_periodic_environment_is_zero(monkeypatch):
    monkeypatch.setenv("MINDSCOPEX_FOLLOWUP_FINAL", "0")
    now = datetime(2026, 10, 10, 13, 0, tzinfo=UTC)
    assert report.cutoff_reached("2026-10-10T22:00:00+09:00", now) is True
    assert report.cutoff_reached("2026-10-10T22:01:00+09:00", now) is False
    with pytest.raises(ValueError, match="explicit_timezone"):
        report.cutoff_reached("2026-10-10T22:00:00", now)
    monkeypatch.setenv("MINDSCOPEX_FOLLOWUP_FINAL", "1")
    assert report.cutoff_reached(None, now) is True


def test_preserve_existing_final_and_newer_state_snapshot():
    newer = {
        "deadline_cutoff_report": True,
        "state_observed_at_utc": "2026-10-10T13:00:02+00:00",
    }
    incoming = {
        "deadline_cutoff_report": False,
        "state_observed_at_utc": "2026-10-10T13:00:03+00:00",
    }
    assert report.preserve_existing_report(newer, incoming) is True
    incoming["deadline_cutoff_report"] = True
    assert report.preserve_existing_report(newer, incoming) is False
    incoming["state_observed_at_utc"] = "2026-10-10T13:00:01+00:00"
    assert report.preserve_existing_report(newer, incoming) is True


def test_atomic_replace_failure_preserves_old_output_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    path.write_bytes(b"existing complete output")

    def replace_failure(*args):
        raise OSError("fixture replace failure")

    monkeypatch.setattr(report.os, "replace", replace_failure)
    with pytest.raises(OSError, match="fixture replace failure"):
        report.atomic_generated_file(path, b"new derived output")
    assert path.read_bytes() == b"existing complete output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["summary.json"]


def test_report_lock_is_released_after_failure(tmp_path):
    with pytest.raises(RuntimeError, match="fixture writer failure"):
        with report.derived_report_lock(tmp_path):
            assert (tmp_path / ".report-write.lock").is_file()
            raise RuntimeError("fixture writer failure")
    assert not (tmp_path / ".report-write.lock").exists()


def test_save_does_not_downgrade_final_or_overwrite_newer_snapshot(tmp_path):
    payload = report.report(tmp_path / "missing_state.json")
    payload.update(
        deadline_cutoff_report=True,
        state_observed_at_utc="2026-10-10T13:00:02+00:00",
    )
    output, presentation = tmp_path / "analysis", tmp_path / "presentation"
    report.save_report(payload, output, presentation_root=presentation)
    expected = (output / "summary.json").read_bytes()
    downgraded = deepcopy(payload)
    downgraded.update(
        deadline_cutoff_report=False,
        state_observed_at_utc="2026-10-10T13:00:03+00:00",
    )
    report.save_report(downgraded, output, presentation_root=presentation)
    older_final = deepcopy(payload)
    older_final["state_observed_at_utc"] = "2026-10-10T13:00:01+00:00"
    report.save_report(older_final, output, presentation_root=presentation)
    for directory in (output, presentation):
        assert (directory / "summary.json").read_bytes() == expected
        assert not (directory / ".report-write.lock").exists()


def test_donor_conditions_are_not_independent_scenarios_and_missing_controls_unknown():
    rows = [
        {
            "case_id": f"trap{i % 3}",
            "pair_id": f"scenario{i % 3}",
            "arm": "clean_to_trap_donor",
            "condition": "trap",
            "actual_BF16_edit_l2": 1.0,
            "repair": True,
            "harm": False,
        }
        for i in range(10)
    ]
    sampled = report.intervention_sampling(rows)
    assert sampled["donor_repair_conditions"] == 10
    assert sampled["donor_repaired_unique_scenarios"] == 3
    assert sampled["donor_repaired_unique_recipient_inputs"] == 3
    assert sampled["ordinary_control_generation_conditions"] == 0
    assert sampled["ordinary_harm_conditions"] is None
    assert sampled["conditions_are_not_independent_scenarios"] is True


def test_nonzero_edits_noops_ordinary_and_unavailable_are_separate():
    baselines = [
        behavior_row("trap", "trap", label="lure"),
        dict(behavior_row("plain", "ordinary", label="correct"), pair_id="ordinary"),
    ]
    edits = [
        dict(
            baselines[0],
            arm="paired_direction",
            actual_BF16_edit_l2=1.0,
            answer_label="correct",
            repair=True,
            harm=False,
        ),
        dict(
            baselines[0], arm="paired_direction", actual_BF16_edit_l2=0.0, repair=False, harm=False
        ),
        dict(
            baselines[1],
            arm="paired_direction",
            actual_BF16_edit_l2=1.0,
            answer_label="other",
            repair=False,
            harm=True,
        ),
        dict(baselines[0], arm="random_direction", status="unavailable", generation_calls=0),
    ]
    results = report.intervention_counts(edits, baselines)
    trap = next(r for r in results if r["arm"] == "paired_direction" and r["condition"] == "trap")
    ordinary = next(r for r in results if r["condition"] == "ordinary")
    unavailable = next(r for r in results if r["arm"] == "random_direction")
    assert trap["available"] == 2 and trap["BF16_noop_generations"] == 1
    assert trap["valid_nonzero_edit_denominator"] == 1
    assert trap["nonzero_before_correct"] == 0 and trap["nonzero_after_correct"] == 1
    assert ordinary["harms"] == 1
    assert unavailable["after_correct"] is None and unavailable["repairs"] is None
    sampled = report.intervention_sampling(edits)
    assert sampled["valid_nonzero_edit_conditions"] == 2
    assert sampled["BF16_noop_generation_conditions"] == 1
    assert sampled["unavailable_no_generation_conditions"] == 1
    assert sampled["ordinary_harmed_unique_inputs"] == 1


@pytest.fixture
def candidate_grid_fixture():
    baseline = [
        behavior_row(f"c{index}", "trap", label=label, split="VALID")
        for index, label in enumerate(["lure", "correct", "other", "correct", "other"], 1)
    ]
    baseline += [
        dict(
            behavior_row(f"o{index}", "ordinary", label="correct", split="VALID"),
            pair_id=f"ordinary{index}",
        )
        for index in (1, 2)
    ]
    lookup = {r["case_id"]: r for r in baseline}

    def edited(cid, candidate, label, *, norm=1.0, arm="fixed_candidate", seed=None):
        return dict(
            lookup[cid],
            arm=arm,
            candidate_id=candidate,
            layer=20,
            region="last_prefill",
            alpha=0.5,
            actual_BF16_edit_l2=norm,
            answer_label=label,
            random_direction_seed=seed,
        )

    changes = [
        edited("c1", "A", "correct"),
        edited("c2", "A", "correct"),
        edited("c3", "A", "other", norm=0.0),
        edited("c4", "A", "other"),
        edited("c5", "A", "correct"),
        edited("o1", "A", "other"),
        edited("o2", "A", "correct", norm=0.0),
        edited("c1", "B", "correct"),
        edited("c2", "B", "other"),
        edited("c4", "B", "other"),
        edited("c5", "B", "other"),
        edited("c1", "A", "other", arm="random_direction", seed=19101),
        edited("c2", "A", "other", arm="random_direction", seed=19101),
        edited("c4", "A", "correct", arm="random_direction", seed=19101),
        dict(
            edited("c5", "A", "other", arm="random_direction", seed=19101),
            status="unavailable",
            generation_calls=0,
        ),
        edited("c1", "B", "correct", arm="random_direction", seed=19101),
        edited("c2", "B", "correct", arm="random_direction", seed=19101),
        edited("c4", "B", "correct", arm="random_direction", seed=19101),
        edited("c5", "B", "other", arm="random_direction", seed=19101),
    ]
    entry = {
        "FULL_verified": True,
        "phase": "direction_transfer",
        "round": 0,
        "dataset_sha256": "a" * 64,
        "model_id": "Qwen/Qwen3.5-2B",
        "phase_ledgers": {"behavior": baseline, "interventions": changes},
    }
    main = {"round": 0, "dataset_sha256": "a" * 64}
    return entry, main


def test_candidate_summary_retains_grid_not_best_policy_and_separates_ordinary(
    candidate_grid_fixture,
):
    entry, main = candidate_grid_fixture
    result = report.candidate_grid_summary([entry], main)
    assert result["candidate_policy_count"] == 2
    assert result["core_VALID_repair_range"] == [1, 2]
    assert result["core_VALID_harm_range"] == [1, 2]
    assert result["core_VALID_net_correct_gain_range"] == [-1, 1]
    assert result["ordinary_VALID_harm_range"] == [1, 1]
    assert result["ordinary_VALID_measured_policy_count"] == 1
    assert result["selected_winner"] is None
    assert result["FINAL_TEST_validated"] is False
    assert result["policies"][1]["ordinary_VALID"] is None
    assert result["policies"][0]["BF16_noop_fixed_inputs"] == 2
    assert result["policies"][0]["core_VALID"]["nonzero_edit_inputs"] == 4
    assert result["same_case_norm_matched_RD_net_gain_range"] == [-1, 1]
    assert result["same_case_fixed_candidate_net_gain_range"] == [-1, 0]
    rd = result["policies"][0]["norm_matched_random_controls"][0]
    assert rd["unavailable_no_generation"] == 1
    assert rd["core_VALID"]["nonzero_edit_inputs"] == 3
    assert rd["same_case_fixed_core_VALID"]["nonzero_edit_inputs"] == 3
    text = report.candidate_grid_sentence(result)
    assert "정답 순증 -1~+1" in text
    assert "무작위 대조 순증 -1~+1" in text
    assert "대응 후보 -1~0" in text
    assert "탐색 범위" in text and "최종 검증 전" in text


def test_candidate_summary_rd_and_ordinary_unmeasured_are_not_zero(candidate_grid_fixture):
    entry, main = candidate_grid_fixture
    entry = deepcopy(entry)
    entry["phase_ledgers"]["interventions"] = [
        r
        for r in entry["phase_ledgers"]["interventions"]
        if r["arm"] == "fixed_candidate" and r["condition"] != "ordinary"
    ]
    result = report.candidate_grid_summary([entry], main)
    assert result["ordinary_VALID_harm_range"] is None
    assert result["same_case_norm_matched_RD_net_gain_range"] is None
    assert "일반문제 평가 후보의 손상 미확인" in report.candidate_grid_sentence(result)
    assert "무작위 대조 순증 미확인" in report.candidate_grid_sentence(result)


def test_candidate_summary_never_pools_rounds_or_dataset_sha(candidate_grid_fixture):
    entry, main = candidate_grid_fixture
    result = report.candidate_grid_summary(
        [dict(entry, round=1), dict(entry, dataset_sha256="b" * 64)], main
    )
    assert result["candidate_policy_count"] == 0
    assert result["core_VALID_net_correct_gain_range"] is None


def test_candidate_metric_norm_mismatch_fail_closed(candidate_grid_fixture):
    entry, main = deepcopy(candidate_grid_fixture)
    next(r for r in entry["phase_ledgers"]["interventions"] if r["arm"] == "random_direction")[
        "actual_BF16_edit_l2"
    ] = 1.03
    with pytest.raises(ValueError, match="verified_nonzero_norm_match"):
        report.candidate_grid_summary([entry], main)


def test_fifth_line_reports_policy_effects_not_only_edit_count(candidate_grid_fixture):
    entry, _ = candidate_grid_fixture
    entry = deepcopy(entry)
    entry["interventions"] = report.intervention_counts(
        entry["phase_ledgers"]["interventions"], entry["phase_ledgers"]["behavior"]
    )
    baseline = dict(
        entry,
        phase="clean_screen",
        counts=[{"condition": "trap", "correct": 1, "cases": 26}],
        paired_counts=[],
        eligible_pairs=[],
        qualified_mechanism_families=[],
        interventions=[],
    )
    text = report.five_lines([baseline, entry])[4]
    assert "교정 1~2·손상 1~2·정답 순증 -1~+1" in text
    assert "일반문제 평가 후보의 손상 1" in text
    assert "무작위 대조 순증 -1~+1" in text
    assert "탐색 범위" in text and "최종 검증 전" in text
