"""Offline checks only: no API credentials, downloads, models, or Colab calls."""

# Literal English prompt fixtures are deliberately kept verbatim.
# ruff: noqa: E501

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/generate_opus_type_expansion_20261007_v1.py"
SPEC = importlib.util.spec_from_file_location("opus_expansion", PATH)
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)


def fact(name, value):
    return {
        "name": name,
        "value_json": json.dumps(value),
        "meaning": f"The explicitly stated {name}.",
    }


def candidate():
    return {
        "family_id": "two_stage_scaled_length",
        "primary_type": "relation",
        "semantic_family": "compound_scale_product",
        "facts": [fact("original", 12), fact("factor", 3)],
        "cf_facts": [fact("original", 12), fact("factor", 4)],
        "gold_expression": "original * factor",
        "foil_expression": "original + factor",
        "cf_expression": "original * factor",
        "correct_answer": "36",
        "lure_answer": "15",
        "counterfactual_answer": "48",
        "trap_question": "A diagram has original length 12. Its specified length scale factor is 3; addition is not the scaling rule. What is the new length?",
        "clean_question": "The specified length scale factor 3 multiplies the diagram's original length of 12 rather than adding to it. What is the new length?",
        "counterfactual_question": "A different explicit length scaling policy replaces the scale factor with 4 for the original diagram of length 12. What is the new length?",
        "question_target": "What is the new length?",
        "decisive_condition": "The factor multiplies.",
        "lure_cue": "Add the two numbers.",
        "reasoning_operation": "Apply a declared scale.",
        "novelty_note": "Offline fixture only, not actual independent novelty evidence.",
        "familiar_default_rule": "",
        "clean_entailment_restatement": "The factor is bound to the original length.",
        "cf_changed_condition": "The scaling factor changes from 3 to 4.",
    }


def verdict(row=None):
    row = row or candidate()
    return {
        "family_id": row["family_id"],
        "trap_answer": row["correct_answer"],
        "clean_answer": row["correct_answer"],
        "counterfactual_answer": row["counterfactual_answer"],
        "issue": "",
        "grounding_reason": "Offline fixture only.",
        **{key: True for key in generator.REVIEW_CHECKS},
    }


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('whoami')",
        "original.__class__",
        "original[0]",
        "original ** 3",
        "[x for x in original]",
        "original if factor else 0",
        "original == factor",
        "original % factor",
        "original + 1.5",
        "eval('original')",
        "max(original=original)",
        "original + True",
        "2",
        "len('original')",
        "original << 2",
        "original / 0",
    ],
)
def test_ast_attacks_and_unsupported_syntax_rejected(expression):
    with pytest.raises((ValueError, ZeroDivisionError, SyntaxError)):
        generator.evaluate(expression, {"original": 12, "factor": 3})


def test_exact_oracle_no_rounding():
    assert generator.evaluate("original / factor", {"original": 3, "factor": 8})[0] == "0.375"
    with pytest.raises(ValueError, match="nonterminating"):
        generator.evaluate("original / factor", {"original": 1, "factor": 3})


def test_set_oracle_and_shape_numerical_variant():
    values = {"group_a": [1, 2, 3], "group_b": [2, 3, 4]}
    assert generator.evaluate("len(union(group_a, group_b))", values)[0] == "4"
    assert generator.evaluate("len(difference(group_a, group_b))", values)[0] == "1"
    assert generator.evaluate("count_eq(labels, 'yes')", {"labels": ["yes", "no", "yes"]})[0] == "2"
    assert (
        generator.evaluate("original * factor", {"original": 12, "factor": 3})[1]
        == generator.evaluate("different * scale", {"different": 21, "scale": 4})[1]
    )


def test_oracle_marks_language_grounding_not_machine_verified():
    result = generator.validate_candidate(candidate(), "relation")
    assert result["exact_declared_expression_valid"] is True
    assert result["natural_language_grounding_machine_verified"] is False
    assert result["cf_matches_hypothesized_lure"] is False
    assert result["cf_changed_facts"] == [{"name": "factor", "old": 3, "new": 4}]


@pytest.mark.parametrize(
    "kind",
    ["wrong_gold", "same_gold_cf", "same_facts_cf", "answer_leak", "identical_text", "bad_type"],
)
def test_structural_fail_closed(kind):
    row = candidate()
    if kind == "wrong_gold":
        row["correct_answer"] = "35"
    elif kind == "same_gold_cf":
        row["cf_expression"] = "original * 3"
        row["counterfactual_answer"] = "36"
    elif kind == "same_facts_cf":
        row["cf_facts"] = copy.deepcopy(row["facts"])
    elif kind == "answer_leak":
        row["clean_question"] += " The answer is 36."
    elif kind == "identical_text":
        row["clean_question"] = row["trap_question"]
    else:
        row["primary_type"] = "role"
    with pytest.raises(ValueError):
        generator.validate_candidate(row, "relation")


def test_blind_review_hides_gold_and_oracle():
    prompt = generator.review_prompt([candidate()], {"existing_lineage_references": []})
    assert '"correct_answer"' not in prompt
    assert '"lure_answer"' not in prompt
    assert '"gold_expression"' not in prompt
    assert '"facts"' not in prompt
    assert '"36"' not in prompt


def test_review_disagreement_and_unknown_not_accepted():
    row, review = candidate(), verdict()
    assert generator.review_decision(row, review) == ("REVIEW_ACCEPT", [])
    review["same_facts_trap_clean"] = None
    assert generator.review_decision(row, review)[0] == "REVIEW_PENDING"
    review["trap_answer"] = "15"
    assert generator.review_decision(row, review)[0] == "REVIEW_REJECT"
    review = verdict()
    review["clean_no_answer_leak"] = False
    assert generator.review_decision(row, review)[0] == "REVIEW_REJECT"


def test_numeric_clone_rejected():
    row = candidate()
    accepted = [{"candidate": row, "oracle": generator.validate_candidate(row, "relation")}]
    clone = copy.deepcopy(row)
    clone["family_id"] = "renamed_length"
    clone["semantic_family"] = "renamed_semantic"
    clone["trap_question"] = clone["trap_question"].replace("12", "20").replace("3", "4")
    assert (
        generator.duplicate_reason(
            clone, accepted[0]["oracle"], accepted, {"existing_lineage_references": []}
        )
        == "Probable_number_or_wording_clone"
    )


def test_export_flat_runner_fields_and_family_split():
    accepted = []
    for index in range(5):
        row = candidate()
        row["family_id"] += f"_{index}"
        row["semantic_family"] += f"_{index}"
        accepted.append(
            {
                "candidate": row,
                "oracle": generator.validate_candidate(row, "relation"),
                "review": verdict(row),
            }
        )
    data = generator.build_dataset(
        accepted, "anthropic/claude-opus-5.5", "anthropic/claude-opus-5.5", {"frozen": True}
    )
    assert data["n_cases"] == 15
    assert data["cases"][-3]["split"] == "internal_heldout_development"
    assert data["cases"][-1]["split"] == "safety_only"
    for case in data["cases"]:
        for key in (
            "case_id",
            "pair_id",
            "template_id",
            "semantic_group",
            "primary_type",
            "condition",
            "split",
            "question",
            "correct_answer",
            "lure_answer",
        ):
            assert isinstance(case[key], str) and case[key]
        assert case["question"] == case["prompt"]
        assert "Answer:" not in case["question"]
        assert "Answer with" not in case["question"]
        assert case["model_behavior_validated"] is False


def test_dry_run_reads_no_key_no_writes(tmp_path, monkeypatch):
    reference = tmp_path / "source.json"
    reference.write_text(json.dumps({"cases": []}), encoding="utf-8")
    args = generator.parse_args(
        [
            "--model",
            "verified/model",
            "--prompt-usd-per-million",
            "4",
            "--completion-usd-per-million",
            "20",
            "--dry-run",
            "--source",
            str(reference),
            "--audit-dir",
            str(tmp_path / "must_not_exist"),
        ]
    )
    monkeypatch.setattr(generator, "load_dotenv", lambda _: pytest.fail("Dry run read a key"))
    result = generator.run(args)
    assert result["network_calls"] == result["writes"] == 0
    assert result["api_key_read"] is False
    assert not (tmp_path / "must_not_exist").exists()


def call_state():
    return {"request_count": 0, "budget_charged_usd": 0.0, "reported_cost_usd": 0.0, "requests": []}


def call_plan():
    return {
        "max_tokens": 1000,
        "prompt_usd_per_million": 4,
        "completion_usd_per_million": 20,
        "max_requests": 2,
        "max_cost_usd": 5,
        "timeout_seconds": 1,
    }


def test_raw_artifacts_no_header_key_and_resume_no_extra_call(tmp_path, monkeypatch):
    state, plan = call_state(), call_plan()

    def fake_request(*args, **kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer SECRET_TEST_ONLY"
        return {
            "id": "offline",
            "model": "verified/model",
            "usage": {"cost": 0.01, "prompt_tokens": 5},
            "choices": [{"message": {"content": '{"candidates": []}'}}],
        }

    monkeypatch.setattr(generator, "http_json", fake_request)
    checkpoint = tmp_path / "checkpoint.json"
    first = generator.parsed_call_or_reuse(
        "SECRET_TEST_ONLY",
        "verified/model",
        "some prompt",
        {},
        "trial",
        tmp_path,
        state,
        plan,
        checkpoint,
    )
    assert first == {"candidates": []}
    assert state["request_count"] == 1
    assert state["budget_charged_usd"] == pytest.approx(0.01)
    for path in tmp_path.glob("*.json"):
        assert "SECRET_TEST_ONLY" not in path.read_text()
        assert "Authorization" not in path.read_text()
    monkeypatch.setattr(
        generator, "http_json", lambda *a, **k: pytest.fail("Resume called network")
    )
    assert (
        generator.parsed_call_or_reuse(
            "OTHER_KEY",
            "verified/model",
            "some prompt",
            {},
            "trial",
            tmp_path,
            state,
            plan,
            checkpoint,
        )
        == first
    )
    assert state["request_count"] == 1
    response = next(tmp_path.glob("*_response.json"))
    response.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash_mismatch"):
        generator.parsed_call_or_reuse(
            "OTHER_KEY",
            "verified/model",
            "some prompt",
            {},
            "trial",
            tmp_path,
            state,
            plan,
            checkpoint,
        )


def test_budget_prevents_call_and_network_error_keeps_reserve(tmp_path, monkeypatch):
    plan, state = call_plan(), call_state()
    plan["max_cost_usd"] = 0.0001
    monkeypatch.setattr(generator, "http_json", lambda *a, **k: pytest.fail("Over budget request"))
    with pytest.raises(RuntimeError, match="before_request"):
        generator.call_recorded(
            "NEVER_SAVED",
            "model",
            "prompt",
            {},
            "trial",
            tmp_path,
            state,
            plan,
            tmp_path / "state.json",
        )
    assert state["request_count"] == 0
    plan = call_plan()

    def failed_request(*a, **k):
        raise TimeoutError("Potential sensitive response MUST NOT be stored")

    monkeypatch.setattr(generator, "http_json", failed_request)
    with pytest.raises(RuntimeError, match="safe_metadata_saved"):
        generator.call_recorded(
            "NEVER_SAVED",
            "model",
            "prompt",
            {},
            "trial",
            tmp_path,
            state,
            plan,
            tmp_path / "state.json",
        )
    assert state["request_count"] == 1 and state["budget_charged_usd"] > 0
    assert "Potential sensitive" not in next(tmp_path.glob("*_response.json")).read_text()
    assert state["requests"][-1]["status"] == "network_failed_unknown_cost"


@pytest.mark.parametrize(
    "name,value",
    [
        ("x", 1),
        ("original", 1.5),
        ("original", True),
        ("original", {}),
        ("original", [[1]]),
        ("sum", 1),
    ],
)
def test_unsafe_fact_values(name, value):
    with pytest.raises(ValueError):
        generator.facts_map([fact(name, value)])


def test_unknown_blind_answer_remains_pending():
    review = verdict()
    review["trap_answer"] = "unknown"
    review["unambiguous"] = None
    assert generator.review_decision(candidate(), review)[0] == "REVIEW_PENDING"


def test_complete_smoke_resume_exports_without_repeating_calls(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    source.write_text('{"cases": []}', encoding="utf-8")
    audit, asset = tmp_path / "audit", tmp_path / "asset.json"
    argv = [
        "--model",
        "verified/model",
        "--prompt-usd-per-million",
        "4",
        "--completion-usd-per-million",
        "20",
        "--groups-per-type",
        "1",
        "--source",
        str(source),
        "--audit-dir",
        str(audit),
        "--output",
        str(asset),
    ]
    requests = []
    latest = {}

    def offline_request(*args, **kwargs):
        payload = kwargs["payload"]
        requests.append(payload)
        requested = payload["response_format"]["json_schema"]["name"]
        if requested.endswith("candidates"):
            import re

            kind = re.search(r"for type '([^']+)'", payload["messages"][1]["content"])[1]
            row = candidate()
            row.update(
                {
                    "primary_type": kind,
                    "family_id": f"{kind}_fixture",
                    "semantic_family": f"{kind}_semantic",
                }
            )
            latest[kind] = row
            result = {"candidates": [row]}
        else:
            visible = json.loads(payload["messages"][1]["content"].split("\n", 1)[1])
            row = latest[visible["triplets"][0]["primary_type"]]
            result = {"verdicts": [verdict(row)]}
        return {
            "id": f"offline_{len(requests)}",
            "model": "verified/model",
            "usage": {"cost": 0.01},
            "choices": [{"message": {"content": json.dumps(result)}}],
        }

    monkeypatch.setattr(generator, "http_json", offline_request)
    monkeypatch.setattr(generator, "load_dotenv", lambda _: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "OFFLINE_DUMMY_NOT_REAL")
    # Fixture questions intentionally share text; duplicate screening has separate tests above.
    monkeypatch.setattr(generator, "duplicate_reason", lambda *args: None)
    smoke = generator.run(generator.parse_args(argv + ["--smoke"]))
    assert smoke["accepted_triplets"] == 4 and len(requests) == 8
    assert not asset.exists()
    result = generator.run(generator.parse_args(argv + ["--resume"]))
    assert result["output"]["cases"] == 12 and len(requests) == 8
    assert result["reported_cost_usd"] == pytest.approx(0.08)
    assert generator.read_json(asset)["n_cases"] == 12
    assert generator.read_json(audit / "checkpoint.json")["request_count"] == 8
    assert "OFFLINE_DUMMY_NOT_REAL" not in (audit / "checkpoint.json").read_text()
