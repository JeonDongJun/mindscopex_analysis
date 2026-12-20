import copy
import json
import sys
from types import SimpleNamespace

import pytest

from scripts.report_targeted_validation_20261007 import (
    assemble,
    cat_bank_counts,
    counts,
    label,
    pair_outcomes,
    recovered_behavior_authority,
    recovery_config,
    source_family_counts,
    transition_counts,
    validate_matrix,
)


def case(cid, condition, pair="p", split="discovery"):
    return dict(
        case_id=cid,
        condition=condition,
        pair_id=pair,
        split=split,
        primary_type="relation",
        semantic_group="test",
        prompt=cid,
        correct_answer="2",
        lure_answer="3",
    )


def row(c, mode, answer="correct", truncated=False):
    return {
        **c,
        "enable_thinking": mode,
        "answer_label": answer,
        "hit_max_tokens": truncated,
        "valid_complete_answer": not truncated,
        "elapsed_seconds": 1.0,
        "output_tokens": 3,
    }


def test_truncation_overrides_partial_number():
    r = row(case("t", "trap"), True, truncated=True)
    assert label(r) == "truncated"
    assert counts([r])["correct"] == 0
    assert counts([r])["questions"] == 1


def test_family_recovery_routing_requires_exact_asset_job_and_SHA():
    from scripts import report_targeted_validation_20261007 as report

    config = {
        "run": {"job": "targeted_multimodel_behavior"},
        "probe": {"cohort_path": report.RECOVERABLE_DATASET},
        "provenance": {"cohort_sha256": report.RECOVERABLE_DATASET_SHA},
    }
    assert recovery_config(config)
    fields = (("run", "job"), ("probe", "cohort_path"), ("provenance", "cohort_sha256"))
    for section, field in fields:
        changed = copy.deepcopy(config)
        changed[section][field] = "not_the_frozen_source"
        assert not recovery_config(changed)


def test_recovered_authority_fresh_audits_and_preserves_missing_old_analysis(tmp_path, monkeypatch):
    run = tmp_path / "results/runs/recovered"
    run.mkdir(parents=True)
    detail = {
        "status": "scientific_audit_passed_original_workflow_not_modified",
        "original_workflow_state_modified": False,
        "GPU_calls": 0,
        "FULL_all_member_sha256": {"binary.pt": "exact"},
    }
    audit = {
        "status": "verified_complete_multimodel_behavior",
        "archive_sha256": "FULL",
        "family_collision_recovery": detail,
    }
    calls = []

    def fresh(directory, *, root):
        calls.append((directory, root))
        return copy.deepcopy(audit)

    fake = SimpleNamespace(
        audit_run=fresh, OUTPUT="separate_recovery.json",
        native=SimpleNamespace(
            typed_equal=lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        ),
    )
    monkeypatch.setitem(
        sys.modules, "scripts.audit_targeted_typepilot_family_recovery_20261007", fake
    )
    import scripts

    monkeypatch.setattr(
        scripts, "audit_targeted_typepilot_family_recovery_20261007", fake, raising=False
    )
    result, proof = recovered_behavior_authority(run, root=tmp_path)
    assert result == audit and len(calls) == 1
    assert proof["recovery_receipt_sha256"] is None
    assert not (run / "analysis.json").exists()
    assert list(run.iterdir()) == []
    (run / fake.OUTPUT).write_text(json.dumps(audit), encoding="utf8")
    recovered_behavior_authority(run, root=tmp_path)
    assert len(calls) == 2
    (run / fake.OUTPUT).write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="Stored_recovery"):
        recovered_behavior_authority(run, root=tmp_path)
    assert len(calls) == 3  # A cached receipt never substitutes for the fresh audit.


def test_unknown_or_invalid_correct_is_not_a_success():
    r = row(case("t", "trap"), False)
    r["answer_label"] = "bad"
    with pytest.raises(ValueError, match="Unknown"):
        label(r)
    r["answer_label"], r["valid_complete_answer"] = "correct", False
    with pytest.raises(ValueError, match="Invalid"):
        label(r)


def test_actual_invalid_format_stays_in_denominator_without_becoming_a_foil():
    c = case("invalid", "trap")
    r = {**row(c, False), "answer_label": "invalid", "valid_complete_answer": False,
         "scoring_status": "invalid_format"}
    result = counts([r])
    assert result["questions"] == result["other"] == result["invalid_not_truncated"] == 1
    assert result["correct"] == result["hypothesized_foil"] == 0
    r["scoring_status"] = "completed"
    with pytest.raises(ValueError, match="Unknown"):
        label(r)


def test_whole_matrix_rejects_missing_and_duplicate_mode():
    c = case("t", "trap")
    with pytest.raises(ValueError, match="matrix"):
        validate_matrix([row(c, False)], [c])
    with pytest.raises(ValueError, match="matrix"):
        validate_matrix([row(c, False), row(c, False)], [c])
    validate_matrix([row(c, False), row(c, True)], [c])


def test_pair_requires_clean_correct_and_finished_thinking():
    trap, clean = case("t", "trap"), case("c", "clean")
    rows = [row(trap, False, "lure"), row(trap, True), row(clean, False)]
    p = pair_outcomes(rows, [trap, clean])[0]
    assert p["track"] == "A_designated_foil" and p["discovery_eligible"]
    rows[1]["hit_max_tokens"] = True
    rows[1]["valid_complete_answer"] = False
    assert not pair_outcomes(rows, [trap, clean])[0]["discovery_eligible"]


def test_other_track_and_heldout_never_promoted():
    trap, clean = case("t", "trap", split="internal_heldout_development"), case("c", "clean")
    rows = [row(trap, False, "other"), row(trap, True), row(clean, False)]
    p = pair_outcomes(rows, [trap, clean])[0]
    assert p["track"] == "B_OTHER" and not p["discovery_eligible"]


def test_cross_chunk_pair_join_and_partial_mark():
    t, c = case("t", "trap"), case("c", "clean")
    first = dict(
        model="27B",
        dataset_sha256="sha",
        dataset_path="data.json",
        all_cases=[t, c],
        cases=[t],
        rows=[row(t, False, "lure"), row(t, True)],
        run_name="a",
    )
    second = {**first, "cases": [c], "rows": [row(c, False), row(c, True)], "run_name": "b"}
    assert not assemble([first])[0]["dataset_complete"]
    bundle = assemble([first, second])[0]
    assert bundle["dataset_complete"] and bundle["pairs"][0]["discovery_eligible"]


def test_reuse_cannot_double_count_and_prompts_must_match():
    c = case("t", "trap")
    first = dict(
        model="9B",
        dataset_sha256="sha",
        dataset_path="data.json",
        all_cases=[c],
        cases=[c],
        rows=[row(c, False), row(c, True)],
        run_name="a",
    )
    with pytest.raises(ValueError, match="double_count"):
        assemble([first, first])
    other = copy.deepcopy(first)
    other["model"] = "27B"
    for r in other["rows"]:
        r["prompt"] = "changed"
    for c in other["cases"]:
        c["prompt"] = "changed"
    with pytest.raises(ValueError, match="same_prompt"):
        assemble([first, other])


def cat_input():
    c = {**case("new", "trap"), "report_scope": "new_family"}
    b = dict(
        case_id="new",
        phase="bf16_initial",
        arm="baseline",
        evaluation_label="lure",
        raw_text="3",
        generated_token_ids=[3],
        h0_sha256="state",
        observed_post_sha256="state",
    )
    r = {
        **b,
        "arm": "full24",
        "evaluation_label": "correct",
        "raw_text": "2",
        "generated_token_ids": [2],
        "observed_post_sha256": "changed",
    }
    attempts = [
        dict(case_id="new", phase="bf16_initial", arm=arm, status=status)
        for arm, status in (
            ("baseline", "completed"),
            ("full24", "completed"),
            ("RD_19101", "unavailable"),
        )
    ]
    return dict(cases=[c], rows=[b, r], attempts=attempts)


def test_cat_dedup_controls_and_unavailable_denominator():
    d = cat_input()
    result = cat_bank_counts([d, d])
    assert result["new_context_unique_inputs"] == 1
    full = next(r for r in result["conditions"] if r["arm"] == "full24")
    assert full["designated_foil_to_correct"] == full["planned_unique_inputs"] == 1
    assert full["nonzero_physical_intervention_inputs"] == 1
    assert full["physically_unchanged_inputs"] == 0
    rd = next(r for r in result["conditions"] if r["arm"] == "RD_19101")
    assert rd["planned_unique_inputs"] == rd["unavailable_unique_inputs"] == 1
    assert rd["unique_available_inputs"] == 0


def test_cat_repeated_physical_state_change_is_not_ignored():
    d, modified = cat_input(), cat_input()
    modified["rows"][1]["observed_post_sha256"] = "different"
    with pytest.raises(ValueError, match="physical_state"):
        cat_bank_counts([d, modified])


def test_off_on_transitions_keep_truncation_distinct_from_wrong():
    c = case("t", "trap")
    rows = [row(c, False), row(c, True, truncated=True)]
    assert transition_counts(rows) == [{"OFF": "correct", "ON": "truncated", "questions": 1}]
    with pytest.raises(ValueError, match="Both_OFF_ON"):
        transition_counts(rows[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        transition_counts(rows + rows)


def test_noop_is_not_counted_as_nonzero_preservation_evidence():
    d = cat_input()
    d["rows"][1].update(observed_post_sha256="state", raw_text="3", evaluation_label="lure")
    full = next(r for r in cat_bank_counts([d])["conditions"] if r["arm"] == "full24")
    assert full["nonzero_physical_intervention_inputs"] == 0
    assert full["physically_unchanged_inputs"] == 1
    assert full["raw_output_changed_inputs"] == 0


def test_original_source_families_are_not_collapsed_into_primary_type():
    a, b = case("a", "trap"), case("b", "trap")
    a["source_family"], b["source_family"] = "crt_difference", "crt_rate"
    rows = [row(a, False), row(a, True, truncated=True), row(b, False), row(b, True)]
    result = source_family_counts(rows, [a, b])
    assert len(result) == 4
    assert sum(item["questions"] for item in result) == 4
    assert sum(item["truncated"] for item in result) == 1
    assert {item["source_family"] for item in result} == {"crt_difference", "crt_rate"}


def test_no_source_family_does_not_relabel_synthetic_cases():
    a = case("a", "trap")
    assert source_family_counts([row(a, False), row(a, True)], [a]) == []
    a["source_family"] = "coin_denomination_ban"
    assert source_family_counts([row(a, False), row(a, True)], [a]) == []


def test_source_family_requires_exact_case_inventory():
    a = case("a", "trap")
    a["source_family"] = "crt_growth"
    with pytest.raises(ValueError, match="metadata_missing"):
        source_family_counts([row(case("unknown", "trap"), False)], [a])
