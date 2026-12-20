from __future__ import annotations

import copy
import hashlib
import json
from decimal import Decimal

import pytest

from scripts.analyze_greedy_crt_run import (
    FORMAT_DIAGNOSTIC_ROLE,
    analyze,
    currency_value,
    numeric_value,
    scored_row,
    summarize_diagnostic,
)


def response(case="first", *, thinking=False, text="5", label="other", truncated=False):
    return {
        "model_id": "fake",
        "case_id": case,
        "family": "crt_difference",
        "enable_thinking": thinking,
        "seed": 640,
        "mode": "thinking" if thinking else "non_thinking",
        "raw_text": "<think>Guess 10.</think>" + text if thinking else text,
        "answer": text,
        "correct_answer": "$5.0",
        "lure_answer": "$10.0",
        "answer_label": label,
        "hit_max_tokens": truncated,
        "thinking_protocol_ok": not truncated,
        "elapsed_seconds": 0.5,
    }


def fixture(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    rows = [response(), response(thinking=True, text="", truncated=True)]
    manifest = {
        "job": "crt_text_responses",
        "run_name": "fixture",
        "output_mode": "free",
        "effective_generation_policy": {"do_sample": False, "num_beams": 1},
        "selected_case_ids": ["first"],
        "model_ids": ["fake"],
        "n_cases": 1,
        "seeds": [640],
        "thinking_modes": [False, True],
        "finished_at": "finished",
        "n_responses": 2,
        "dataset": "fake_fixture",
        "max_new_tokens": 2048,
        "max_retries": 0,
    }
    (artifacts / "responses.json").write_text(json.dumps(rows), encoding="utf-8")
    (artifacts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts / "summary.json").write_text("[]", encoding="utf-8")
    (artifacts / "config.toml").write_text(
        '[run]\nname="fixture"\n[model]\nids=["fake"]\n[generation]\n'
        "do_sample=false\nnum_beams=1\nseeds=[640]\nthinking_modes=[false,true]\n"
        "max_new_tokens=2048\n",
        encoding="utf-8",
    )
    return artifacts, rows, manifest


def test_whole_numeric_answer_preserves_legacy_scoring_and_excludes_thinking_numbers():
    row = scored_row(response(thinking=True, text="5"))
    assert row["answer_label"] == "correct" and row["legacy_answer_label"] == "other"
    assert scored_row(response(text="$5", label="correct"))["scoring_status"] == "invalid_format"
    assert scored_row(response(thinking=True, text="10"))["answer_label"] == "lure"
    assert scored_row(response(text="5 because ..."))["answer_label"] == "invalid"
    assert scored_row(response(text="5", truncated=True))["answer_label"] == "truncated"
    assert numeric_value("29 days", label=True) == 29
    assert numeric_value("5th day", label=True) == 5
    assert numeric_value("3rd day", label=True) == 3
    assert numeric_value("0.20<|im_end|>") == numeric_value("$0.20", label=True)


@pytest.mark.parametrize("suffix", [
    "<|im_end|>\n<|endoftext|>",
    "<|endoftext|>\n<|im_end|>",
    "\n<|im_end|>\n<|endoftext|>\n",
])
def test_native_multiple_terminators_are_not_format_errors(suffix):
    assert numeric_value("5" + suffix) == 5
    assert scored_row(response(text="5" + suffix))["answer_label"] == "correct"
    assert numeric_value("5 because it is correct" + suffix) is None
    assert numeric_value("5<|im_end|>extra" + suffix) is None


def test_all_original_hagendorff_150_numeric_labels_are_supported():
    from scripts.analyze_greedy_crt_run import ROOT

    dataset = json.loads((ROOT / "src/mindscopex_analysis/data/hagendorff_crt.json").read_text())
    assert len(dataset["cases"]) == 150
    for case in dataset["cases"]:
        correct = numeric_value(case["correct_answer"], label=True)
        lure = numeric_value(case["lure_answer"], label=True)
        assert correct is not None and lure is not None and correct != lure


def test_adapter_audits_all_keys_and_writes_only_derived_files(tmp_path):
    artifacts, _, _ = fixture(tmp_path)
    before = {
        name: (artifacts / name).read_bytes()
        for name in ("responses.json", "manifest.json", "summary.json", "config.toml")
    }
    result = analyze(tmp_path, generated_root=tmp_path / "generated")
    assert result["counts"]["truncated"] == 1
    assert result["signals"]["reasoning_truncated_cases"] == 1
    assert result["behavior_summary"][0]["correct"] == 1
    retry = json.loads((tmp_path / "generated/fixture_truncated_cases.json").read_text())
    assert retry["case_ids"] == ["first"]
    assert retry["attempt_keys"] == [{"case_id": "first", "enable_thinking": True, "seed": 640}]
    assert retry["source_model_id"] == "fake"
    for name, payload in before.items():
        assert (artifacts / name).read_bytes() == payload


def test_critical_json_recovery_uses_exact_local_submitted_config(tmp_path):
    artifacts, _, _ = fixture(tmp_path)
    (artifacts / "config.toml").replace(tmp_path / "config.toml")
    result = analyze(tmp_path, generated_root=tmp_path / "generated")
    assert result["counts"]["baselines"] == 2
    assert result["signals"]["reasoning_truncated_cases"] == 1


@pytest.mark.parametrize("kind", ["duplicate", "missing", "bad_seed", "model", "sampling"])
def test_adapter_rejects_invalid_or_partial_source_before_writes(tmp_path, kind):
    artifacts, rows, manifest = fixture(tmp_path)
    rows, manifest = copy.deepcopy(rows), copy.deepcopy(manifest)
    if kind == "duplicate":
        rows[1] = rows[0]
    elif kind == "missing":
        rows.pop()
    elif kind == "bad_seed":
        rows[0]["seed"] = True
    elif kind == "model":
        manifest["model_ids"] = ["another"]
    else:
        manifest["effective_generation_policy"]["do_sample"] = True
    (artifacts / "responses.json").write_text(json.dumps(rows), encoding="utf-8")
    (artifacts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        analyze(tmp_path, generated_root=tmp_path / "generated")
    assert not (tmp_path / "analysis.json").exists()
    assert not (artifacts / "scored_behavior.json").exists()


def opt_in(case="first"):
    return {
        "case_groups": {case: "previous_loop_failure"},
        "system_variant": "relaxed_instruction", "case_selection_sha256": "a" * 64,
        "source_run_name": "old_source",
    }


@pytest.mark.parametrize("text", ["$5", "$ 5.00", "5 USD", "5 dollars", "5 dollar"])
def test_auxiliary_currency_is_opt_in_and_never_replaces_strict_scoring(text):
    original = response(text=text)
    legacy = scored_row(original)
    diagnostic = scored_row(original, diagnostic=opt_in())
    assert legacy["answer_label"] == diagnostic["answer_label"] == "invalid"
    assert legacy["scoring_status"] == diagnostic["scoring_status"] == "invalid_format"
    assert "currency_auxiliary_label" not in legacy
    assert diagnostic["currency_auxiliary_label"] == "correct"
    assert diagnostic["currency_auxiliary_valid_complete"] is True
    assert diagnostic["pool_with_main"] is False
    assert diagnostic["evaluation_role"] == FORMAT_DIAGNOSTIC_ROLE
    assert original["answer_label"] == "other"


@pytest.mark.parametrize("text", [
    "500 cents", "5 cents", "5¢", "USD 5", "5 EUR", "€5", "5 days",
    "The answer is $5", "$5 because it is correct", "$5 or $10", "5 dollars.",
    "5 USD\n10 USD", "5\nUSD", "$5<|im_end|>extra<|endoftext|>",
])
def test_currency_secondary_parser_never_extracts_prose_or_converts_units(text):
    assert currency_value(text) is None
    scored = scored_row(response(text=text), diagnostic=opt_in())
    assert scored["currency_auxiliary_status"] == "invalid_format"
    assert scored["currency_auxiliary_label"] == "invalid"


def test_currency_parser_decimal_equality_multiple_suffixes_and_lure_other():
    assert currency_value(".5 dollar") == Decimal("0.50")
    assert currency_value("$5<|im_end|>\n<|endoftext|>\n") == 5
    assert currency_value("5.00 USD<|endoftext|>\n<|im_end|>") == 5
    lure = scored_row(response(text="$10"), diagnostic=opt_in())
    other = scored_row(response(text="$7"), diagnostic=opt_in())
    assert lure["currency_auxiliary_label"] == "lure"
    assert other["currency_auxiliary_label"] == "other"


def test_auxiliary_requires_finished_protocol_and_only_reads_final_answer():
    for truncated, protocol in ((True, True), (False, False)):
        row = response(thinking=True, text="$5", truncated=truncated)
        row["thinking_protocol_ok"] = protocol
        scored = scored_row(row, diagnostic=opt_in())
        assert scored["currency_auxiliary_label"] != "correct"
        assert scored["currency_auxiliary_valid_complete"] is False
        assert scored["completed_final_answer"] is False
    row = response(thinking=True, text="10")
    row["raw_text"] = "<think>The solution is $5.</think>10"
    scored = scored_row(row, diagnostic=opt_in())
    assert scored["currency_auxiliary_label"] == "lure"
    assert scored["answer_label"] == "lure"
    row["answer"] = ""
    row["thinking_protocol_ok"] = False
    assert scored_row(row, diagnostic=opt_in())["currency_auxiliary_label"] == "invalid"


def test_currency_score_does_not_apply_to_nondollar_source_labels_or_families():
    for family, correct, lure in (
        ("crt_growth", "5 days", "10 days"),
        ("crt_difference", "5 cents", "10 cents"),
        ("crt_rate", "$5.0", "$10.0"),
    ):
        row = response(text="$5")
        row.update(family=family, correct_answer=correct, lure_answer=lure)
        scored = scored_row(row, diagnostic=opt_in())
        assert scored["currency_auxiliary_status"] == "not_applicable"


def test_auxiliary_group_summary_preserves_full_failure_denominator():
    rows = []
    for text, truncated, protocol in (
        ("$5", False, True), ("$10", False, True), ("$7", False, True),
        ("5 cents", False, True), ("$5", True, True), ("$5", False, False),
    ):
        row = response(text=text, truncated=truncated)
        row["thinking_protocol_ok"] = protocol
        rows.append(scored_row(row, diagnostic=opt_in()))
    summary = summarize_diagnostic(rows)[0]
    assert summary["n_responses"] == 6
    assert summary["correct"] == 0
    fields = ("correct", "lure", "other", "invalid_format", "invalid_protocol", "truncated")
    assert sum(summary["currency_auxiliary_" + field] for field in fields) == 6
    assert all(summary["currency_auxiliary_" + field] == 1 for field in fields)
    assert summary["diagnostic_group"] == "previous_loop_failure"
    assert summary["pool_with_main"] is False


def diagnostic_fixture(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    cases = [f"case_{index:02}" for index in range(12)]
    asset = tmp_path / "selection.json"
    asset.write_text(json.dumps({
        "evaluation_role": FORMAT_DIAGNOSTIC_ROLE, "case_ids": cases,
        "case_groups": {case: "previous_loop_failure" if index < 6 else "previous_completed_control"
                        for index, case in enumerate(cases)},
    }), encoding="utf-8")
    diagnostic = {
        "currency_auxiliary_scoring": True, "pool_with_main": False,
        "independent_generalization": False, "system_variant": "relaxed_instruction",
        "source_run_name": "source",
    }
    rows = [response(case, thinking=True, text="$5") for case in cases]
    for row in rows:
        row["seed"] = 42
    manifest = {
        "job": "crt_text_responses", "run_name": "diagnostic", "output_mode": "free",
        "effective_generation_policy": {"do_sample": False, "num_beams": 1},
        "selected_case_ids": cases, "n_cases": 12, "model_ids": ["fake"],
        "seeds": [42], "thinking_modes": [True], "finished_at": "finished",
        "n_responses": 12, "dataset": "fake_fixture", "max_new_tokens": 4096,
        "max_retries": 0, "evaluation_role": FORMAT_DIAGNOSTIC_ROLE,
        "diagnostic_metadata": diagnostic, "system_prompt": "generic",
    }
    (artifacts / "responses.json").write_text(json.dumps(rows), encoding="utf-8")
    (artifacts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sha = hashlib.sha256(asset.read_bytes()).hexdigest()
    (artifacts / "config.toml").write_text(
        '[run]\nname="diagnostic"\n[model]\nids=["fake"]\n[generation]\n'
        'do_sample=false\nnum_beams=1\nseeds=[42]\nthinking_modes=[true]\n'
        'max_new_tokens=4096\nsystem_prompt="generic"\n[probe]\n'
        f'evaluation_role={json.dumps(FORMAT_DIAGNOSTIC_ROLE)}\n'
        f'case_selection_path={json.dumps(str(asset))}\n[provenance]\n'
        f'case_selection_path={json.dumps(str(asset))}\ncase_selection_sha256="{sha}"\n'
        '[diagnostic]\n' + ''.join(key + '=' + json.dumps(value) + '\n'
                                   for key, value in diagnostic.items()),
        encoding="utf-8",
    )
    return artifacts, rows, manifest, asset


def test_diagnostic_integration_is_nonpooled_and_preserves_every_original_byte(tmp_path):
    artifacts, _, _, _ = diagnostic_fixture(tmp_path)
    before = {path.name: path.read_bytes() for path in artifacts.iterdir()}
    analysis = analyze(tmp_path, generated_root=tmp_path / "generated")
    assert analysis["evaluation_role"] == FORMAT_DIAGNOSTIC_ROLE
    assert analysis["pool_with_main"] is False
    assert analysis["summary"]["independent_generalization"] is False
    assert analysis["summary"]["system_variant"] == "relaxed_instruction"
    groups = analysis["diagnostic_group_summary"]
    assert len(groups) == 2 and all(group["n_cases"] == 6 for group in groups)
    assert all(group["correct"] == 0 and group["currency_auxiliary_correct"] == 6
               for group in groups)
    scored = json.loads((artifacts / "scored_behavior.json").read_text())
    assert len(scored) == 12 and all(row["pool_with_main"] is False for row in scored)
    for name, content in before.items():
        assert (artifacts / name).read_bytes() == content


@pytest.mark.parametrize("failure", ["hash", "groups", "manifest_role", "main_pooling"])
def test_diagnostic_cannot_drop_inventory_or_role_protection(tmp_path, failure):
    artifacts, _, manifest, asset = diagnostic_fixture(tmp_path)
    if failure in {"hash", "groups"}:
        selection = json.loads(asset.read_text())
        if failure == "hash":
            selection["case_ids"].pop()
        else:
            selection["case_groups"]["case_00"] = "previous_completed_control"
        old_sha = hashlib.sha256(asset.read_bytes()).hexdigest()
        asset.write_text(json.dumps(selection), encoding="utf-8")
        if failure == "groups":
            config = artifacts / "config.toml"
            config.write_text(config.read_text().replace(
                old_sha, hashlib.sha256(asset.read_bytes()).hexdigest()
            ), encoding="utf-8")
    elif failure == "manifest_role":
        manifest.pop("evaluation_role")
        (artifacts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    else:
        config = artifacts / "config.toml"
        config.write_text(config.read_text().replace("pool_with_main=false", "pool_with_main=true"),
                          encoding="utf-8")
    with pytest.raises(ValueError):
        analyze(tmp_path, generated_root=tmp_path / "generated")
    assert not (tmp_path / "analysis.json").exists()
