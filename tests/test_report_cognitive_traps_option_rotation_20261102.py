"""Fabricated responses only; authored identities do not make these real results."""

import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict

import pytest

from scripts import report_cognitive_traps_option_rotation_20261102 as report

E = report.evidence
ROTATED = (
    report.ROOT / "experiments/assets/cognitive_traps_2b_option_rotation_20261102/all_rot1.json"
)
PLAN = report.ROOT / "experiments/plans/cognitive_traps_2b_option_rotation_20261102.json"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def records_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def make_row(case, answer, number):
    text = "SYNTHETIC ONLY\n" + case["question"] + "\n\n"
    text += "\n".join(f"{label}. {case['options'][label]}" for label in "ABCD")
    text += "\n\nReply with exactly one letter: A, B, C, or D.\n<think>\n\n</think>\n\n"
    ids = [1000 + number, 2000]
    generated = [E.LABEL_IDS[answer], 248046]
    outcome = (
        "correct"
        if answer == case["correct_answer"]
        else "lure"
        if answer == case["lure_answer"]
        else "other"
    )
    return {
        **{
            key: case[key]
            for key in (
                "case_id",
                "scenario_id",
                "family",
                "condition",
                "correct_answer",
                "lure_answer",
            )
        },
        "fixture": "SYNTHETIC ONLY",
        "mode": "off",
        "status": "ok",
        "enable_thinking": False,
        "max_new_tokens": 64,
        "scoring_protocol": E.PROTOCOL,
        "run_key": hashlib.sha256(case["case_id"].encode()).hexdigest()[:20] + "_off",
        "generation_stop_ids": [248044, 248046],
        "prompt": {
            "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "input_ids": ids,
            "ids_sha256": E.digest(ids),
            "enable_thinking": False,
            "initial_thinking": False,
        },
        "generated_ids": generated,
        "generated_ids_sha256": E.digest(generated),
        "generated_tokens": 2,
        "score_text": answer,
        "answer": answer,
        "outcome": outcome,
        "eos_terminated": True,
        "finish_reason": "eos",
    }


def refresh(fixture):
    (fixture["run"] / "behavior.jsonl").write_bytes(records_bytes(fixture["rotated_rows"]))
    fixture["status"]["behavior_sha256"] = E.sha(fixture["run"] / "behavior.jsonl")
    fixture["status"]["outcomes"] = dict(Counter(row["outcome"] for row in fixture["rotated_rows"]))
    fixture["status"]["transport_errors"] = sum(
        row["status"] == "error" for row in fixture["rotated_rows"]
    )
    dump(fixture["run"] / "driver_status.json", fixture["status"])


@pytest.fixture
def synthetic(tmp_path):
    originals = E.read_json(E.DATASET)["cases"]
    rotated = E.read_json(ROTATED)["cases"]
    by_parent = {c["parent_english_case_id"]: c for c in rotated}
    pilot = {c["case_id"] for c in E.read_json(E.PILOT)["cases"]}
    scenarios = list(dict.fromkeys(case["scenario_id"] for case in originals))
    raw, new_rows, details = [], [], []
    for number, case in enumerate(originals):
        world = scenarios.index(case["scenario_id"])
        answer = (
            case["lure_answer"]
            if world in (0, 1) and case["condition"] == "trap"
            else case["correct_answer"]
        )
        row = make_row(case, answer, number)
        raw.append(row)
        rotated_case = by_parent[case["case_id"]]
        new_answer = report.ROTATION[answer] if world % 2 == 0 else answer
        if world == 1:
            new_answer = rotated_case["correct_answer"]
        if world == 2 and case["condition"] == "trap":
            new_answer = rotated_case["lure_answer"]
        if world == 3 and case["condition"] == "counterfactual":
            new_answer = rotated_case["lure_answer"]
        new_rows.append(make_row(rotated_case, new_answer, number + 192))
        details.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "case_id",
                        "scenario_id",
                        "family",
                        "condition",
                        "correct_answer",
                        "lure_answer",
                        "mode",
                        "answer",
                        "outcome",
                    )
                },
                "question": case["question"],
                "options": case["options"],
                "cohort": "pilot" if case["case_id"] in pilot else "additional",
            }
        )
    source = tmp_path / "SYNTHETIC_original.jsonl"
    # Preserve a complete synthetic 384-row source; only OFF is graded again.
    synthetic_on = [{**copy.deepcopy(row), "mode": "on"} for row in raw]
    source.write_bytes(records_bytes(raw + synthetic_on))
    groups = defaultdict(dict)
    for row in details:
        groups[row["scenario_id"]][row["condition"]] = row
    pairs = []
    for scenario_id, group in groups.items():
        trap, clean = group["trap"], group["clean"]
        code = report.classify(trap["outcome"], clean["outcome"])
        pairs.append(
            {
                "scenario_id": scenario_id,
                "mode": "off",
                "family": trap["family"],
                "cohort": trap["cohort"],
                "branch": code,
                "eligible": code == "eligible",
            }
        )
    primary = {
        "fixture": "SYNTHETIC ONLY",
        "coverage": {
            "cases": 192,
            "worlds": 48,
            "families": 12,
            "independent_grading_passed": True,
            "complete": True,
            "planned_sequences": 384,
            "observed_sequences": 384,
        },
        "inputs": {
            "dataset_sha256": E.DATASET_SHA,
            "pilot_dataset_sha256": E.PILOT_SHA,
            "behavior_files": [{"path": str(source), "sha256": E.sha(source)}],
        },
        "details": details + [{**copy.deepcopy(row), "mode": "on"} for row in details],
        "pairs": pairs,
    }
    summary_path = tmp_path / "SYNTHETIC_primary_summary.json"
    dump(summary_path, primary)
    run = tmp_path / "SYNTHETIC_rotation"
    run.mkdir()
    for name in ("source_config.json", "config_snapshot.json"):
        (run / name).write_bytes(PLAN.read_bytes())
    (run / "model_receipt.json").write_bytes(
        (
            E.ROOT / "results/cognitive_traps_2b_sae_pilot_20261102/run/model_receipt.json"
        ).read_bytes()
    )
    dump(
        run / "run_receipt.json",
        {
            "config_sha256": report.CONFIG_SHA,
            "source_sha256": E.BEHAVIOR_WORKER_SHA,
            "dataset_sha256": report.ROTATED_SHA,
            "selected_cases_sha256": E.digest(rotated),
            "model_id": E.MODEL_ID,
            "model_revision": E.REVISION,
            "seed": 42,
            "generation_policy": "greedy; tokenizer enable_thinking boolean; no forced close",
        },
    )
    dump(
        run / "input_validation_receipt.json",
        {
            "status": "passed",
            "cases": 192,
            "worlds": 48,
            "modes": [False],
            "original_dataset_sha256": E.DATASET_SHA,
            "dataset_sha256": report.ROTATED_SHA,
            "source_config_sha256": report.CONFIG_SHA,
            "source_config_alias_sha256": report.CONFIG_SHA,
            "scientific_worker_sha256": E.BEHAVIOR_WORKER_SHA,
            "rotation_map": report.ROTATION,
            "new_SAE_or_hidden_state_collection": False,
        },
    )
    dump(
        run / "model_equivalence_receipt.json",
        {
            "complete_receipt_data_equal": True,
            "complete_receipt_bytes_equal": True,
            "generation_started_before_gate": False,
            "original_model_receipt_sha256": E.MODEL_RECEIPT_SHA,
            "new_model_receipt_sha256": E.MODEL_RECEIPT_SHA,
        },
    )
    dump(
        run / "execution_order_receipt.json",
        {
            "scientific_worker_sha256": E.BEHAVIOR_WORKER_SHA,
            "source_config_sha256": report.CONFIG_SHA,
            "dataset_sha256": report.ROTATED_SHA,
            "native_mode": "OFF",
            "max_new_tokens": 64,
            "seed": 42,
        },
    )
    status = {
        "experiment_id": report.EXPERIMENT,
        "status": "complete",
        "exit_code": 0,
        "planned_sequences": 192,
        "actual_sequences": 192,
        "model_equivalence_passed": True,
        "source_config_sha256": report.CONFIG_SHA,
        "dataset_sha256": report.ROTATED_SHA,
        "scientific_worker_sha256": E.BEHAVIOR_WORKER_SHA,
    }
    fixture = {
        "run": run,
        "source": source,
        "summary_path": summary_path,
        "primary": primary,
        "raw": raw,
        "rotated_rows": new_rows,
        "status": status,
        "originals": originals,
        "rotated": rotated,
        "scenarios": scenarios,
    }
    refresh(fixture)
    return fixture


def summarize(fixture):
    return report.build_summary(fixture["run"], fixture["summary_path"], ROTATED)


def test_full_binding_semantic_vs_label_and_eligible_survival(synthetic):
    summary = summarize(synthetic)
    assert summary["audit"]["status"] == "PASS"
    assert len(summary["cases"]) == 192 and len(summary["worlds"]) == 48
    overall = summary["cohort_case_comparisons"][0]
    assert overall["planned_cases"] == overall["both_valid_choices"] == 192
    assert overall["semantic_answer_consistent"] > 0 and overall["printed_label_retained"] > 0
    assert (
        sum(
            overall[k]
            for k in (
                "semantic_answer_consistent",
                "printed_label_retained",
                "neither_consistent_nor_retained",
            )
        )
        == 192
    )
    assert all(
        not (r["semantic_answer_consistent"] and r["printed_label_retained"])
        for r in summary["cases"]
    )
    group = summary["world_comparisons"][0]
    assert (
        group["original_eligible"],
        group["rotated_eligible"],
        group["survived"],
        group["lost"],
        group["gained"],
    ) == (2, 2, 1, 1, 1)
    assert summary["eligible_world_ids"]["survived"] == [synthetic["scenarios"][0]]
    assert summary["eligible_world_ids"]["gained"] == [synthetic["scenarios"][2]]
    assert [
        r["planned_cases"] for r in summary["cohort_case_comparisons"] if r["condition"] == "all"
    ] == [192, 48, 144]
    assert len(summary["family_case_comparisons"]) == 36
    assert "단일 회전" in report.markdown_report(summary)


def test_counterfactual_lure_does_not_add_trap_eligible_worlds(synthetic):
    summary = summarize(synthetic)
    world = synthetic["scenarios"][3]
    cf = next(
        r
        for r in summary["cases"]
        if r["original_scenario_id"] == world and r["condition"] == "counterfactual"
    )
    assert cf["rotated_outcome"] == "lure"
    assert (
        next(r for r in summary["worlds"] if r["original_scenario_id"] == world)["rotated_eligible"]
        is False
    )
    rows = [r for r in summary["cohort_case_comparisons"] if r["cohort"] == "all"]
    assert {r["condition"] for r in rows} == {"all", *report.CONDITIONS}


def test_thought_tags_strict_final_and_exact_budget_eos():
    examples = [
        ("A", "A"),
        ("<think>D</think>\nAnswer: B", "B"),
        ("<think>A", None),
        ("</think>A", None),
        ("<think><think>A</think></think>B", None),
        ("B because A is wrong", None),
    ]
    for text, expected in examples:
        assert report.visible_letter(text) == expected
    case = {"correct_answer": "A", "lure_answer": "B"}
    row = {
        "status": "ok",
        "generated_ids": [100] * 63 + [248046],
        "generated_tokens": 64,
        "eos_terminated": True,
        "finish_reason": "eos",
        "score_text": "A",
    }
    row["generated_ids_sha256"] = E.digest(row["generated_ids"])
    assert report.independent_grade(row, case, [248044, 248046]) == ("correct", "A")
    row.update(generated_ids=[100] * 64, eos_terminated=False, finish_reason="length")
    row["generated_ids_sha256"] = E.digest(row["generated_ids"])
    assert report.independent_grade(row, case, [248044, 248046]) == ("truncated", "A")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "Duplicate/unexpected"),
        ("missing", "192 unique"),
        ("outcome", "Independent rotation grading"),
        ("native", "native OFF/EOS"),
        ("prompt", "Rotation prompt"),
        ("eos", "EOS termination"),
        ("generation_hash", "Generated ID SHA"),
    ],
)
def test_corrupt_rotation_fails_even_after_behavior_receipt_hash_is_repaired(
    synthetic, mutation, message
):
    row = synthetic["rotated_rows"][0]
    if mutation == "duplicate":
        synthetic["rotated_rows"][-1] = copy.deepcopy(row)
    elif mutation == "missing":
        synthetic["rotated_rows"].pop()
    elif mutation == "outcome":
        row["outcome"] = "other" if row["outcome"] != "other" else "correct"
    elif mutation == "native":
        row["enable_thinking"] = True
    elif mutation == "prompt":
        row["prompt"]["text"] += "SYNTHETIC changed instruction"
        row["prompt"]["text_sha256"] = hashlib.sha256(row["prompt"]["text"].encode()).hexdigest()
    elif mutation == "eos":
        row["eos_terminated"] = False
    elif mutation == "generation_hash":
        row["generated_ids_sha256"] = "0" * 64
    refresh(synthetic)
    with pytest.raises(ValueError, match=message):
        summarize(synthetic)


def test_nonanswers_keep_planned_denominator_and_are_not_label_or_semantic_votes(synthetic):
    row = synthetic["rotated_rows"][0]
    row.update(
        generated_ids=[100] * 64,
        generated_tokens=64,
        eos_terminated=False,
        finish_reason="length",
        score_text="A",
        answer="A",
        outcome="truncated",
    )
    row["generated_ids_sha256"] = E.digest(row["generated_ids"])
    refresh(synthetic)
    summary = summarize(synthetic)
    overall = summary["cohort_case_comparisons"][0]
    assert overall["planned_cases"] == 192 and overall["both_valid_choices"] == 191
    assert overall["rotated_truncated"] == overall["rotated_without_valid_choice"] == 1
    assert sum(overall[f"rotated_selected_{label}"] for label in "ABCD") == 191
    assert summary["cases"][0]["semantic_answer_consistent"] is None
    assert summary["world_comparisons"][0]["lost_with_nonanswer"] == 1


def test_raw_and_source_config_hashes_are_required(synthetic):
    path = synthetic["run"] / "behavior.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="driver/behavior SHA"):
        summarize(synthetic)
    refresh(synthetic)
    path = synthetic["run"] / "source_config.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source config SHA"):
        summarize(synthetic)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("model", "model receipt SHA"),
        ("gate", "Model equivalence gate"),
        ("incomplete", "Completed driver"),
        ("boolean_as_integer", "Typed source config/snapshot"),
    ],
)
def test_model_complete_gate_and_typed_snapshot_are_required(synthetic, mutation, message):
    if mutation == "model":
        path = synthetic["run"] / "model_receipt.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "gate":
        path = synthetic["run"] / "model_equivalence_receipt.json"
        receipt = E.read_json(path)
        receipt["complete_receipt_data_equal"] = False
        dump(path, receipt)
    elif mutation == "incomplete":
        synthetic["status"]["status"] = "running"
        refresh(synthetic)
    elif mutation == "boolean_as_integer":
        path = synthetic["run"] / "config_snapshot.json"
        snapshot = E.read_json(path)
        snapshot["modes"] = [0]
        dump(path, snapshot)
    with pytest.raises(ValueError, match=message):
        summarize(synthetic)


def test_original_raw_hash_and_primary_answers_are_protected(synthetic):
    synthetic["source"].write_bytes(synthetic["source"].read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Original raw behavior SHA"):
        summarize(synthetic)
    synthetic["primary"]["inputs"]["behavior_files"][0]["sha256"] = E.sha(synthetic["source"])
    synthetic["primary"]["details"][0]["answer"] = (
        "D" if synthetic["primary"]["details"][0]["answer"] != "D" else "A"
    )
    dump(synthetic["summary_path"], synthetic["primary"])
    with pytest.raises(ValueError, match="summary/raw response changed"):
        summarize(synthetic)


def test_schema_semantics_are_checked_beyond_dataset_hash(tmp_path, monkeypatch):
    payload = E.read_json(ROTATED)
    payload["cases"][0]["oracle"]["SYNTHETIC_changed"] = True
    path = tmp_path / "SYNTHETIC_corrupt_rotated.json"
    dump(path, payload)
    monkeypatch.setattr(report, "ROTATED_SHA", E.sha(path))
    with pytest.raises(ValueError, match="Semantic or rotation-map change"):
        report.rotation_cases(path)


def test_cli_outputs_csv_json_korean_report_without_overwriting(synthetic, tmp_path):
    output = tmp_path / "SYNTHETIC_report"
    argv = [
        "--run-dir",
        str(synthetic["run"]),
        "--behavior-summary",
        str(synthetic["summary_path"]),
        "--dataset",
        str(ROTATED),
        "--output",
        str(output),
    ]
    assert report.main(argv) == 0
    assert {p.name for p in output.iterdir()} == {
        "summary.json",
        "report.md",
        "case_comparisons.csv",
        "world_pairs.csv",
        "cohort_summary.csv",
        "family_summary.csv",
        "world_summary.csv",
    }
    with (output / "world_pairs.csv").open(encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 48
    with pytest.raises(ValueError, match="new or empty"):
        report.main(argv)
