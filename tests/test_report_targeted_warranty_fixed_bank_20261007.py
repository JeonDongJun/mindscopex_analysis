"""No models/checkpoints: audit authority, denominator and typed missing-data tests."""

import copy
import json

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts import report_targeted_warranty_fixed_bank_20261007 as report


@pytest.fixture
def packet():
    cases = report.frozen.common.probe.cases_from_asset(report.frozen.creator.build_asset())
    asset = {
        "cases": cases,
        "case_chunk_index": 0,
        "fixed_bank": {"feature_ids": list(range(8))},
        "alpha": 1.25,
    }
    attempts = [{**a, "status": "completed"} for a in report.frozen.science.planned_attempts(cases)]
    rows = []
    for attempt in attempts:
        case = next(c for c in cases if c["case_id"] == attempt["case_id"])
        arm = attempt["arm"]
        answer = "7" if arm == "fixed_bank" else case["correct_answer"]
        correct = answer == case["correct_answer"]
        rows.append(
            {
                "case_id": case["case_id"],
                "arm": arm,
                "answer": answer,
                "answer_label": "correct" if correct else "other",
                "raw_text": answer + "<EOS>",
                "valid_complete_answer": True,
                "actual_edit_l2": 1.0 if arm not in ("baseline", "identity") else 0.0,
                "observed_post_sha256": report.sha((case["case_id"] + arm).encode()),
                "generation_calls": 1,
                "generated_token_ids": [7, 99],
                "prompt_token_ids": [1, 2],
                "first_head_logits": {"capture_count": 1},
                "control_geometry": {"available": True},
            }
        )
    proof = {
        "counts": {
            "planned_conditions": 72,
            "actual_generations": 72,
            "aliases": 0,
            "unavailable": 0,
            "cases": 12,
        }
    }
    return asset, rows, attempts, proof


def test_all12_different_targets_numbers_one_family_no_generic_semantics(packet):
    asset, rows, attempts, proof = packet
    result = report.summarize(asset, rows, attempts, proof, evidence={})
    assert result["counts"]["unique_inputs"] == 12
    assert result["counts"]["actual_generation_calls"] == 72
    assert sum(c["fixed_bank_wrong_answer7"] for c in result["cases"]) == 9
    cf = [c for c in result["cases"] if c["question_target_CF_non_discriminative_same_gold7"]]
    assert len(cf) == 1 and cf[0]["correct_answer"] == "7"
    assert all(
        c["fixed_bank_transition"] in ("harmed", "preserved_correct") for c in result["cases"]
    )
    groups = report.group_counts(result["cases"])
    target = [g for g in groups if g["dimension"] == "question_target"]
    assert sorted(g["actual_verified_inputs"] for g in target) == [4, 8]


def test_missing_and_truncated_never_answer_zero_or_correct(packet):
    asset, rows, attempts, proof = copy.deepcopy(packet)
    selected = next(a for a in attempts if a["arm"] == "fixed_bank")
    selected["status"] = "unavailable"
    rows = [r for r in rows if (r["case_id"], r["arm"]) != (selected["case_id"], "fixed_bank")]
    proof["counts"].update(actual_generations=71, unavailable=1)
    result = report.summarize(asset, rows, attempts, proof, evidence={})
    answer = result["cases"][0]["outputs"]["fixed_bank"]
    assert answer["actual_final_answer"] is None and answer["correct"] is None
    assert answer["actual_edit_l2"] is None and report.display(answer) == "미확보"
    row = {**rows[1], "answer": "7", "valid_complete_answer": False, "answer_label": "truncated"}
    current = report.answer(row, {"status": "completed"})
    assert current["actual_final_answer"] is None and current["correct"] is False
    assert current["parsed_but_incomplete_answer_not_scored"] == "7"


def test_alias_logical_count_is_not_extra_generation_or_random_replication(packet):
    asset, rows, attempts, proof = copy.deepcopy(packet)
    cid = asset["cases"][0]["case_id"]
    original = next(
        r
        for r in rows
        if r["case_id"] == cid and r["arm"] == "RD_" + str(report.frozen.science.SEEDS[0])
    )
    for seed in report.frozen.science.SEEDS[1:]:
        row = next(r for r in rows if r["case_id"] == cid and r["arm"] == "RD_" + str(seed))
        row.update(
            generation_calls=0,
            alias_of_condition_key=cid + ":" + original["arm"],
            observed_post_sha256=original["observed_post_sha256"],
        )
        next(a for a in attempts if a["case_id"] == cid and a["arm"] == row["arm"])["status"] = (
            "aliased"
        )
    proof["counts"].update(actual_generations=70, aliases=2)
    result = report.summarize(asset, rows, attempts, proof, evidence={})
    assert result["counts"]["logical_conditions"] == 72
    assert result["counts"]["actual_generation_calls"] == 70
    assert result["cases"][0]["RD3_available"] == 3
    assert result["cases"][0]["RD3_unique_physical_posts"] == 1


def test_invalid_baseline_not_rescue_and_correct_to_truncated_is_damage(packet):
    asset, rows, attempts, proof = copy.deepcopy(packet)
    cid = asset["cases"][0]["case_id"]
    baseline = next(r for r in rows if r["case_id"] == cid and r["arm"] == "baseline")
    baseline.update(valid_complete_answer=False, answer_label="truncated")
    result = report.summarize(asset, rows, attempts, proof, evidence={})
    assert result["cases"][0]["fixed_bank_transition"] == "invalid_to_correct"
    assert result["cases"][0]["active_rescue"] is False
    baseline.update(valid_complete_answer=True, answer_label="correct")
    after = next(r for r in rows if r["case_id"] == cid and r["arm"] == "fixed_bank")
    after.update(valid_complete_answer=False, answer_label="truncated")
    result = report.summarize(asset, rows, attempts, proof, evidence={})
    assert result["cases"][0]["fixed_bank_transition"] == "harmed"
    assert result["cases"][0]["active_damage"] is True


@pytest.mark.parametrize("mutation", ["duplicate", "omitted", "row_missing", "count"])
def test_no_best_attempt_or_filtered_conditions(packet, mutation):
    asset, rows, attempts, proof = copy.deepcopy(packet)
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "omitted":
        attempts.pop()
    elif mutation == "row_missing":
        rows.pop()
    else:
        proof["counts"]["cases"] = 13
    with pytest.raises(ValueError):
        report.summarize(asset, rows, attempts, proof, evidence={})


def test_empty_pending_failed_not_counted_as_scientific_negative(tmp_path):
    assert report.collect({"jobs": []}, {}, root=tmp_path)["actual_verified_inputs"] == 0
    name = report.frozen.science.PREFIX + "test"
    job = {"id": name, "config": "config.toml"}
    (tmp_path / "config.toml").write_text(
        f'[run]\nname="{name}"\njob="{report.frozen.science.JOB}"\n'
    )
    for status in ("pending", "running", "failed"):
        state = {"jobs": {name: {"status": status, "fingerprint": fingerprint(job)}}}
        result = report.collect(
            {"jobs": [job]},
            state,
            root=tmp_path,
            reader=lambda *a, **k: pytest.fail("not collected"),
        )
        assert result["counts"]["logical_conditions"] == 0
        assert result["actual_verified_inputs"] == 0
        assert result["planned_unique_inputs"] == 12 and not result["complete_all12"]


def test_queue_fingerprint_and_foreign_job_fail_closed(tmp_path):
    name = report.frozen.science.PREFIX + "test"
    job = {"id": name, "config": "config.toml"}
    (tmp_path / "config.toml").write_text(
        f'[run]\nname="{name}"\njob="{report.frozen.science.JOB}"\n'
    )
    with pytest.raises(ValueError, match="fingerprint"):
        report.collect({"jobs": [job]}, {"jobs": {name: {"status": "succeeded"}}}, root=tmp_path)
    (tmp_path / "config.toml").write_text(f'[run]\nname="{name}"\njob="foreign"\n')
    with pytest.raises(ValueError, match="Canonical"):
        report.collect({"jobs": [job]}, {}, root=tmp_path)


def test_outputs_escape_examples_and_have_digest_manifest(packet):
    asset, rows, attempts, proof = packet
    chunk = report.summarize(asset, rows, attempts, proof, evidence={})
    result = report.collect({"jobs": []}, {})
    result.update(
        cases=chunk["cases"],
        conditions=chunk["conditions"],
        counts=chunk["counts"],
        actual_verified_inputs=12,
        group_counts=report.group_counts(chunk["cases"]),
    )
    result["cases"][0]["prompt_verbatim"] += "<script>bad</script>"
    files = report.outputs(result)
    assert b"<script>bad" not in files["report.html"]
    assert b"&lt;script&gt;" in files["report.html"]
    manifest = json.loads(files["report_manifest.json"])
    assert all(report.sha(files[n]) == h for n, h in manifest["files"].items())
    assert manifest["model_generation_calls"] == manifest["queue_writes"] == 0
    assert "D7" in files["README.md"].decode()
