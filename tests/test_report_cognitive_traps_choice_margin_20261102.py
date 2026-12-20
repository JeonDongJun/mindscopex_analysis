"""Synthetic logits and responses only: no model loads or new inference."""

import copy
import csv
import hashlib
import json
import math
from collections import Counter

import pytest

from scripts import report_cognitive_traps_choice_margin_20261102 as report


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def line(value):
    return (json.dumps(value, ensure_ascii=False) + "\n").encode()


def outcome(answer, case):
    return (
        "correct"
        if answer == case["correct_answer"]
        else "lure"
        if answer == case["lure_answer"]
        else "other"
    )


def metrics(case, pattern):
    """Known five-way synthetic softmax, including a non-A-D alternative."""
    gold, lure = case["correct_answer"], case["lure_answer"]
    others = [label for label in "ABCD" if label not in (gold, lure)]
    values = {gold: 2.0, lure: 0.0, others[0]: -2.0, others[1]: -3.0}
    if pattern == "correct_weak":
        values[gold] = 1.0
    elif pattern == "lure":
        values[gold], values[lure] = 0.0, 2.0
    elif pattern == "other":
        values[gold], values[lure], values[others[0]] = 1.0, 0.0, 4.0
    z = math.log(sum(math.exp(value) for value in (*values.values(), -7.0)))
    selected_z = sum(math.exp(value) for value in values.values())
    logprobs = {label: value - z for label, value in values.items()}
    probs = {label: math.exp(value) for label, value in logprobs.items()}
    conditional = {label: math.exp(value) / selected_z for label, value in values.items()}
    ranked = sorted("ABCD", key=lambda label: (-values[label], label))
    return {
        "label_token_ids": report.LABEL_IDS.copy(),
        "label_logits": values,
        "label_log_probs_full_vocabulary": logprobs,
        "label_probs_full_vocabulary": probs,
        "label_probs_conditional_on_ABCD": conditional,
        "ABCD_probability_mass": sum(probs.values()),
        "label_rank": ranked,
        "top_label": ranked[0],
        "raw_vocabulary_argmax_token_id": report.LABEL_IDS[ranked[0]],
        "gold_minus_lure_margin": values[gold] - values[lure],
        "third_or_fourth_option_top": ranked[0] not in (gold, lure),
    }


def refresh(fixture):
    """Repair outer hashes so corruption tests exercise the independent audit."""
    path = fixture["run"] / "choice_logits.jsonl"
    path.write_bytes(b"".join(line(row) for row in fixture["diagnostics"]))
    dump(fixture["run"] / "diagnostic_receipt.json", fixture["receipt"])
    complete = {
        "status": "complete",
        "cases": 192,
        "new_generations": 0,
        "choice_logits_sha256": report.sha(path),
        "diagnostic_receipt_sha256": report.sha(fixture["run"] / "diagnostic_receipt.json"),
        "raw_argmax_matches_original": sum(
            r["raw_argmax_matches_original_first_token"] for r in fixture["diagnostics"]
        ),
    }
    dump(fixture["run"] / "completion_receipt.json", complete)


@pytest.fixture
def synthetic(tmp_path):
    """Real authored case identities, entirely fabricated behavioral/logit values."""
    cases = report.read_json(report.DATASET)["cases"]
    pilot_ids = {c["case_id"] for c in report.read_json(report.PILOT)["cases"]}
    scenarios = list(dict.fromkeys(case["scenario_id"] for case in cases))
    plans = (
        {"trap": "lure", "clean": "correct"},
        {"trap": "correct", "clean": "correct_weak"},
        {"trap": "other", "clean": "other"},
        {"trap": "correct", "clean": "lure"},
        {"trap": "other", "clean": "correct"},
    )
    run = tmp_path / "SYNTHETIC_run"
    run.mkdir()
    reference = report.ROOT / "results/cognitive_traps_2b_sae_pilot_20261102/run/model_receipt.json"
    (run / "model_receipt.json").write_bytes(reference.read_bytes())
    raw, diagnostics, details = [], [], []
    for case in cases:
        world_number = scenarios.index(case["scenario_id"])
        pattern = plans[world_number % 5].get(case["condition"], "correct")
        values = metrics(case, pattern)
        answer = values["top_label"]
        prompt_text = (
            "SYNTHETIC ONLY\n"
            + case["question"]
            + "\n"
            + "\n".join(f"{label}. {value}" for label, value in case["options"].items())
            + "\n<think>\n\n</think>\n\n"
        )
        prompt_ids = [1000 + world_number, 2000 + report.CONDITIONS.index(case["condition"])]
        generated = [report.LABEL_IDS[answer], 248046]
        fields = {
            k: case[k]
            for k in (
                "case_id",
                "scenario_id",
                "family",
                "condition",
                "correct_answer",
                "lure_answer",
            )
        }
        record = {
            **fields,
            "fixture": "SYNTHETIC ONLY",
            "mode": "off",
            "enable_thinking": False,
            "status": "ok",
            "max_new_tokens": 64,
            "scoring_protocol": report.PROTOCOL,
            "run_key": hashlib.sha256(case["case_id"].encode()).hexdigest()[:20] + "_off",
            "prompt": {
                "text": prompt_text,
                "text_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
                "input_ids": prompt_ids,
                "ids_sha256": report.digest(prompt_ids),
                "initial_thinking": False,
            },
            "generated_ids": generated,
            "generated_ids_sha256": report.digest(generated),
            "generated_tokens": 2,
            "generation_stop_ids": [248044, 248046],
            "score_text": answer,
            "answer": answer,
            "outcome": outcome(answer, case),
            "eos_terminated": True,
            "finish_reason": "eos",
        }
        raw.append(record)
        diagnostics.append(
            {
                **fields,
                "mode": "off",
                "original_outcome": record["outcome"],
                "original_answer": answer,
                "original_first_generated_token_id": generated[0],
                "prompt_ids_sha256": report.digest(prompt_ids),
                "prompt_tokens": 2,
                "decision_position": 1,
                **values,
                "raw_argmax_matches_original_first_token": True,
            }
        )
        details.append(
            {
                **fields,
                "question": case["question"],
                "options": case["options"],
                "mode": "off",
                "cohort": "pilot" if case["case_id"] in pilot_ids else "additional",
                "answer": answer,
                "outcome": record["outcome"],
            }
        )
    source = tmp_path / "SYNTHETIC_behavior.jsonl"
    # Source order differs from the diagnostic input order on purpose.
    source.write_bytes(b"".join(line(row) for row in reversed(raw)))
    receipt = {
        "diagnostic": "native_OFF_prompt_last_position_raw_model_choice_logits_v1",
        "source_sha256": report.DIAGNOSTIC_SHA,
        "worker_sha256": report.BEHAVIOR_WORKER_SHA,
        "dataset_sha256": report.DATASET_SHA,
        "behavior_sha256": hashlib.sha256(b"".join(line(row) for row in raw)).hexdigest(),
        "reference_model_receipt_sha256": report.MODEL_RECEIPT_SHA,
        "model_config": {
            "model_id": report.MODEL_ID,
            "model_revision": report.REVISION,
            "model_dtype": "float16",
            "attn_implementation": "sdpa",
        },
        "expected_cases": 192,
        "new_generations": 0,
    }
    pairs = []
    for scenario_id in scenarios:
        rows = {r["condition"]: r for r in details if r["scenario_id"] == scenario_id}
        trap, clean = rows["trap"], rows["clean"]
        code = report.branch(trap["outcome"], clean["outcome"])
        pairs.append(
            {
                "scenario_id": scenario_id,
                "mode": "off",
                "family": trap["family"],
                "cohort": trap["cohort"],
                "branch": code,
                "eligible": code == "eligible",
                "trap_answer": trap["answer"],
                "trap_outcome": trap["outcome"],
                "clean_answer": clean["answer"],
                "clean_outcome": clean["outcome"],
            }
        )
    behavior = []
    for condition in ("all", *report.CONDITIONS):
        selected = [r for r in details if condition == "all" or r["condition"] == condition]
        counter = Counter(row["outcome"] for row in selected)
        behavior.append(
            {
                "cohort": "all",
                "mode": "off",
                "condition": condition,
                "planned": len(selected),
                **counter,
            }
        )
    summary = {
        "fixture": "SYNTHETIC ONLY",
        "coverage": {
            "cases": 192,
            "worlds": 48,
            "families": 12,
            "independent_grading_passed": True,
            "complete": False,
        },
        "inputs": {
            "dataset_sha256": report.DATASET_SHA,
            "pilot_dataset_sha256": report.PILOT_SHA,
            "behavior_files": [{"path": str(source), "sha256": report.sha(source)}],
        },
        "details": details,
        "pairs": pairs,
        "behavior": behavior,
    }
    summary_path = tmp_path / "SYNTHETIC_primary_summary.json"
    dump(summary_path, summary)
    fixture = {
        "run": run,
        "receipt": receipt,
        "diagnostics": diagnostics,
        "primary": summary,
        "summary_path": summary_path,
        "source": source,
        "raw": raw,
    }
    refresh(fixture)
    return fixture


def summarize(fixture):
    return report.build_summary(fixture["run"], fixture["summary_path"])


def test_full_coverage_analytic_delta_and_counterfactual_separation(synthetic):
    summary = summarize(synthetic)
    assert summary["audit"]["status"] == "PASS"
    assert summary["audit"]["raw_argmax_matches_original"] == 192
    assert len(summary["worlds"]) == 48
    assert (
        len(summary["original_case_metrics"]) == len(summary["counterfactual_case_metrics"]) == 96
    )
    overall, pilot, additional = summary["cohort_summaries"]
    assert [r["worlds"] for r in (overall, pilot, additional)] == [48, 12, 36]
    assert overall["delta_mean"] == -3 / 48
    assert overall["delta_median"] == 0
    assert (overall["delta_min"], overall["delta_max"]) == (-4, 4)
    assert [
        overall[k]
        for k in ("delta_negative", "delta_positive", "delta_exact_zero", "delta_abs_le_1e_4")
    ] == [19, 19, 10, 10]
    assert all(
        r["condition"].startswith("counterfactual") for r in summary["counterfactual_case_metrics"]
    )
    assert all(r["margin"] == 2 for r in summary["counterfactual_case_metrics"])
    assert len(summary["family_summaries"]) == 36
    assert {r["worlds"] for r in summary["family_summaries"] if r["cohort"] == "all"} == {4}
    assert "확률 교정" in report.markdown_report(summary)


def test_positive_gold_lure_margin_does_not_hide_third_alternative(synthetic):
    summary = summarize(synthetic)
    thirds = [r for r in summary["original_case_metrics"] if r["third_alternative_top_recomputed"]]
    assert thirds and all(r["margin"] > 0 for r in thirds)
    assert summary["audit"]["third_alternative_top_cases"] == 29
    sample = thirds[0]
    assert sum(sample["label_probs_conditional_on_ABCD"].values()) == pytest.approx(1)
    assert sample["ABCD_probability_mass"] < 1
    assert sample["label_probs_full_vocabulary"] != sample["label_probs_conditional_on_ABCD"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "192 unique"),
        ("missing", "192 unique"),
        ("answer", "answer/outcome changed"),
        ("position", "decision-position"),
        ("binding", "Case binding"),
        ("conditional", "A-D normalization"),
        ("mass", "probability mass"),
        ("margin", "gold-minus-lure"),
        ("rank", "rank mismatch"),
        ("lognormalizer", "full-vocabulary probability"),
        ("nan", "Non-finite"),
        ("argmax_flag", "agreement flag"),
    ],
)
def test_corruption_fails_after_outer_hashes_are_repaired(synthetic, mutation, message):
    rows = synthetic["diagnostics"]
    row = rows[0]
    if mutation == "duplicate":
        rows[-1] = copy.deepcopy(row)
    elif mutation == "missing":
        rows.pop()
    elif mutation == "answer":
        row["original_answer"] = "D" if row["original_answer"] != "D" else "A"
    elif mutation == "position":
        row["decision_position"] += 1
    elif mutation == "binding":
        row["family"] = "SYNTHETIC_wrong_family"
    elif mutation == "conditional":
        row["label_probs_conditional_on_ABCD"]["A"] += 0.1
    elif mutation == "mass":
        row["ABCD_probability_mass"] -= 0.1
    elif mutation == "margin":
        row["gold_minus_lure_margin"] += 0.1
    elif mutation == "rank":
        row["label_rank"] = list(reversed(row["label_rank"]))
    elif mutation == "lognormalizer":
        row["label_log_probs_full_vocabulary"]["A"] -= 0.1
    elif mutation == "nan":
        row["label_logits"]["A"] = float("nan")
    elif mutation == "argmax_flag":
        row["raw_argmax_matches_original_first_token"] = False
    refresh(synthetic)
    with pytest.raises(ValueError, match=message):
        summarize(synthetic)


def test_changed_raw_argmax_is_review_without_regrading_original(synthetic):
    row = synthetic["diagnostics"][0]
    row["raw_vocabulary_argmax_token_id"] = 999
    row["raw_argmax_matches_original_first_token"] = False
    refresh(synthetic)
    summary = summarize(synthetic)
    assert summary["audit"]["status"] == "PASS"
    assert summary["audit"]["replay_consistency_status"] == "REVIEW"
    assert summary["audit"]["raw_argmax_matches_original"] == 191
    assert summary["original_case_metrics"][0]["original_outcome"] == "lure"
    assert summary["worlds"][0]["primary_OFF_branch"] == "eligible"
    assert len(summary["audit"]["raw_argmax_mismatches"]) == 1


def test_source_hash_and_reconstructed_behavior_hash_are_both_required(synthetic):
    synthetic["source"].write_bytes(synthetic["source"].read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Original behavior SHA"):
        summarize(synthetic)
    synthetic["primary"]["inputs"]["behavior_files"][0]["sha256"] = report.sha(synthetic["source"])
    dump(synthetic["summary_path"], synthetic["primary"])
    assert summarize(synthetic)["audit"]["status"] == "PASS"  # blank line is not a response
    synthetic["receipt"]["behavior_sha256"] = "0" * 64
    refresh(synthetic)
    with pytest.raises(ValueError, match="byte-stream SHA"):
        summarize(synthetic)


def test_receipt_and_original_model_hashes_are_required(synthetic):
    synthetic["receipt"]["source_sha256"] = "0" * 64
    refresh(synthetic)
    with pytest.raises(ValueError, match="diagnostic source SHA"):
        summarize(synthetic)
    synthetic["receipt"]["source_sha256"] = report.DIAGNOSTIC_SHA
    refresh(synthetic)
    path = synthetic["run"] / "model_receipt.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="model receipt SHA"):
        summarize(synthetic)


def test_primary_branch_cannot_be_changed(synthetic):
    synthetic["primary"]["pairs"][0]["branch"] = "both_correct"
    dump(synthetic["summary_path"], synthetic["primary"])
    with pytest.raises(ValueError, match="OFF branch changed"):
        summarize(synthetic)


def test_relocation_falls_back_to_workspace_results_and_checks_sha(
    synthetic, tmp_path, monkeypatch
):
    destination = tmp_path / "results/relocated/behavior.jsonl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(synthetic["source"].read_bytes())
    synthetic["primary"]["inputs"]["behavior_files"][0]["path"] = (
        r"Z:\old_checkout\results\relocated\behavior.jsonl"
    )
    dump(synthetic["summary_path"], synthetic["primary"])
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert summarize(synthetic)["audit"]["status"] == "PASS"
    destination.write_bytes(destination.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Original behavior SHA"):
        summarize(synthetic)


def test_near_zero_flag_overlaps_exact_sign_and_is_not_a_test():
    row = {
        "M_trap": 1.00005,
        "M_clean": 1.0,
        "delta": 0.00005,
        "ABCD_mass_trap": 0.9,
        "ABCD_mass_clean": 0.8,
        "third_alternative_top_trap": False,
        "third_alternative_top_clean": False,
    }
    stats = report.statistics_row([row])
    assert stats["delta_positive"] == stats["delta_abs_le_1e_4"] == 1
    assert stats["delta_exact_zero"] == 0
    empty = report.statistics_row([])
    assert empty["worlds"] == 0 and empty["delta_mean"] is None


def test_duplicate_json_fields_are_rejected():
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        report.parse_json('{"label_logits":{"A":1,"A":2}}')


def test_cli_writes_only_requested_artifacts_and_does_not_overwrite(synthetic, tmp_path):
    output = tmp_path / "SYNTHETIC_report"
    argv = [
        "--run-dir",
        str(synthetic["run"]),
        "--behavior-summary",
        str(synthetic["summary_path"]),
        "--output",
        str(output),
    ]
    assert report.main(argv) == 0
    assert {p.name for p in output.iterdir()} == {
        "summary.json",
        "world_margins.csv",
        "family_margins.csv",
        "report.md",
        "margin_scatter.png",
    }
    assert (output / "margin_scatter.png").read_bytes().startswith(b"\x89PNG")
    with (output / "world_margins.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 48 and float(rows[0]["delta"]) == -4
    assert "counterfactual" not in rows[0]
    with pytest.raises(ValueError, match="new or empty"):
        report.main(argv)
