"""Independent temporary-free schema/denominator regressions for pure HTML."""

import copy
import sys
from collections import Counter, defaultdict

import pytest

from scripts import report_structural_numeric_screen_20261006 as report


def analysis(chunk=1, *, strict_family=None, other_family=None, truncate_cf=False):
    templates = report.TEMPLATES[(chunk - 1) * 4 : chunk * 4]
    planned, families = report.expected_groups(templates)
    labels, pairs = defaultdict(Counter), []
    for template in templates:
        kind, split, scope = report.family_metadata(template)
        for index in (1, 2):
            own = ["correct"] * 4
            if template == strict_family:
                own[0] = "hypothesized_foil"
            elif template == other_family:
                own[0] = "other"
            strict = own[:3] == ["hypothesized_foil", "correct", "correct"]
            relaxed = own[:3] == ["other", "correct", "correct"]
            pairs.append(
                {
                    "pair_id": f"structural_{template}_{index:02}",
                    "semantic_group": template,
                    "primary_type": kind,
                    "split": split,
                    "source_scope": scope,
                    "labels": own,
                    "strict_behavior_gate_matches": strict,
                    "OTHER_behavior_gate_matches": relaxed,
                    "qualified_development_pair": strict and split == "discovery",
                    "loose_OTHER_development_pair": relaxed and split == "discovery",
                }
            )
            labels[scope, kind, split, False].update(own[:2])
            labels[scope, kind, split, True].update(own[2:])
            for mode in (False, True):
                labels[scope, kind, "safety_only", mode].update(["correct", "correct"])
    if truncate_cf:
        key = next(k for k in labels if k[2] == "safety_only" and k[3] is True)
        labels[key]["correct"] -= 1
        labels[key]["truncated"] += 1
    groups = [
        {
            "source_scope": key[0],
            "primary_type": key[1],
            "split": key[2],
            "enable_thinking": key[3],
            "planned_responses": n,
            "n_responses": n,
            "n_semantic_groups": len(families[key]),
            "labels": dict(labels[key]),
        }
        for key, n in sorted(planned.items())
    ]
    strict = sum(p["qualified_development_pair"] for p in pairs)
    relaxed = sum(p["loose_OTHER_development_pair"] for p in pairs)
    summary = {
        "job": report.JOB,
        "evaluation_role": report.ROLE,
        "status": "completed_development_structural_screen",
        "n_cases": 32,
        "n_baselines": 64,
        "n_responses": 0,
        "planned_generations": 64,
        "total_generated_responses": 64,
        "all_conditions_complete": True,
        "groups": groups,
        "paired_behavior": pairs,
        "qualified_development_pairs": strict,
        "loose_OTHER_development_pairs": relaxed,
        "truncated": int(truncate_cf),
        "invalid_numeric": int(truncate_cf),
        "candidate_selection_split": "discovery",
        "split_recipe": copy.deepcopy(report.SPLIT_RECIPE),
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
    }
    return {
        "job": report.JOB,
        "evaluation_role": report.ROLE,
        "status": report.STATUS,
        "run_name": report.PREFIX + f"{chunk:02}",
        "chunk": chunk,
        "archive_sha256": "a" * 64,
        "source_zip_sha256": "b" * 64,
        "off_states_sha256": "c" * 64,
        "file_sha256": {key: "d" * 64 for key in report.REQUIRED_HASHES},
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "source_foils_validated_at_freeze": False,
        "feature_selection_performed": False,
        "model_proof": {
            "weights_revision_established": True,
            "source_package_verified": True,
            "head_dtype": "torch.bfloat16",
            "model_training": False,
            "all_parameters_frozen": True,
        },
        "summary": summary,
        "behavior_summary": copy.deepcopy(summary),
        "groups": copy.deepcopy(groups),
        "counts": {
            "cases": 32,
            "semantic_groups": 4,
            "templates": 4,
            "baselines": 64,
            "generated_responses": 64,
            "interventions": 0,
            "truncated": int(truncate_cf),
            "invalid_numeric": int(truncate_cf),
        },
        "signals": {
            "behavior_discovery_qualified_pairs": strict,
            "behavior_discovery_loose_OTHER_pairs": relaxed,
            "reasoning_truncated_cases": int(truncate_cf),
            "feature_candidates": 0,
            "causal_rescues": 0,
        },
    }


def resync(run):
    run["behavior_summary"] = copy.deepcopy(run["summary"])
    run["groups"] = copy.deepcopy(run["summary"]["groups"])


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_all_three_chunk_full_denominators_validate(chunk):
    data = report.validate_analysis(analysis(chunk))
    assert len(data["templates"]) == 4 and len(data["pairs"]) == 8
    assert sum(g["n_responses"] for g in data["groups"]) == 64
    assert sum(g["n_responses"] for g in data["groups"] if g["enable_thinking"]) == 32


def test_strict_and_other_distinct_two_variants_one_family():
    run = analysis(
        strict_family="unequal_volume_concentration", other_family="unordered_representatives"
    )
    data = report.validate_analysis(run)
    assert data["strict"] == data["OTHER"] == 2
    html = report.structural_numeric_section(run)
    assert "지정 오답 발견 쌍" in html and "OTHER 발견 쌍" in html
    assert "지지 문항군" in html and "2/4" in html
    assert "개입 효과의 증거는 아닙니다" in html
    assert "독립 사고 메커니즘" in html


def test_heldout_positive_labels_never_promoted_to_discovery():
    run = analysis(strict_family="equal_distance_speed")
    data = report.validate_analysis(run)
    assert data["strict"] == 0
    assert sum(p["strict_behavior_gate_matches"] for p in data["pairs"]) == 2
    assert "문항군 전체 보류" in report.structural_numeric_section(run)


def test_truncation_retained_total_and_invalid_denominator():
    data = report.validate_analysis(analysis(truncate_cf=True))
    assert data["truncated"] == data["invalid_numeric"] == 1
    assert sum(g["n_responses"] for g in data["groups"]) == 64
    assert "잘림과 형식 오류도 분모에서 빼지" in report.rendered_data(data)


def test_overview_completed_chunks_once_global_counts_and_no_independent_claim():
    html = report.structural_numeric_overview([analysis(i) for i in (1, 2, 3)])
    assert "입력 96/96" in html and "실제 응답 192/192" in html
    assert "16쌍 · 8문항군" in html and "8쌍 · 4문항군" in html
    assert "조건 변경" in html and "48" in html
    with pytest.raises(ValueError):
        report.structural_numeric_overview([analysis(1), analysis(1)])


def test_partial_overview_does_not_pretend_all96_completed():
    html = report.structural_numeric_overview([analysis(2)])
    assert "입력 32/96" in html and "실제 응답 64/192" in html
    assert "전역 사전 구성" in html


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "partial"),
        ("job", "greedy_structural_numeric_screen"),
        ("evaluation_role", "independent"),
        ("chunk", True),
        ("chunk", 1.0),
        ("run_name", "foreign"),
        ("archive_sha256", "x" * 64),
        ("source_zip_sha256", None),
        ("off_states_sha256", ""),
        ("feature_selection_allowed", True),
        ("causal_interpretation_allowed", 0),
        ("independent_final_test", True),
        ("source_foils_validated_at_freeze", True),
        ("feature_selection_performed", True),
    ],
)
def test_top_identity_typed_proof_flags_rejected(field, value):
    run = analysis()
    run[field] = value
    with pytest.raises(ValueError):
        report.validate_analysis(run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("n_cases", 32.0),
        ("n_baselines", True),
        ("n_responses", False),
        ("total_generated_responses", 63),
        ("all_conditions_complete", False),
        ("qualified_development_pairs", 1),
        ("loose_OTHER_development_pairs", 1),
        ("truncated", 1),
        ("invalid_numeric", 1),
        ("candidate_selection_split", "safety_only"),
    ],
)
def test_summary_typed_or_recount_mutations_rejected(field, value):
    run = analysis()
    run["summary"][field] = value
    resync(run)
    with pytest.raises(ValueError):
        report.validate_analysis(run)


@pytest.mark.parametrize(
    "mutation",
    [
        "bool_mode",
        "float_count",
        "count_sum",
        "family_count",
        "split",
        "scope",
        "duplicate",
        "missing",
        "unknown_label",
        "negative",
        "pair_disagreement",
    ],
)
def test_group_matrix_all_conditions_strict(mutation):
    run = analysis()
    groups = run["summary"]["groups"]
    group = groups[0]
    if mutation == "bool_mode":
        group["enable_thinking"] = 0
    elif mutation == "float_count":
        group["n_responses"] = float(group["n_responses"])
    elif mutation == "count_sum":
        group["labels"]["correct"] += 1
    elif mutation == "family_count":
        group["n_semantic_groups"] += 1
    elif mutation == "split":
        group["split"] = "arbitrary"
    elif mutation == "scope":
        group["source_scope"] = "external_validated"
    elif mutation == "duplicate":
        groups[-1] = copy.deepcopy(group)
    elif mutation == "missing":
        groups.pop()
    elif mutation == "unknown_label":
        group["labels"] = {"new_lure": group["n_responses"]}
    elif mutation == "negative":
        group["labels"] = {"correct": group["n_responses"] + 1, "invalid": -1}
    else:
        group = next(g for g in groups if g["split"] != "safety_only")
        group["labels"] = {"other": group["n_responses"]}
    resync(run)
    with pytest.raises(ValueError):
        report.validate_analysis(run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pair_id", "arbitrary"),
        ("semantic_group", "role_versions"),
        ("primary_type", "role"),
        ("split", "discovery"),
        ("source_scope", "external"),
        ("labels", ["correct"]),
        ("strict_behavior_gate_matches", 1),
        ("OTHER_behavior_gate_matches", True),
        ("qualified_development_pair", True),
        ("loose_OTHER_development_pair", True),
    ],
)
def test_pair_identity_split_and_gate_recount(field, value):
    run = analysis()
    run["summary"]["paired_behavior"][0][field] = value
    resync(run)
    with pytest.raises(ValueError):
        report.validate_analysis(run)


def test_duplicate_or_missing_pair_blocks_rendering():
    run = analysis()
    run["summary"]["paired_behavior"][-1] = copy.deepcopy(run["summary"]["paired_behavior"][0])
    resync(run)
    html = report.structural_numeric_section(run)
    assert "검증 증거가 부족" in html and "OFF 정답" not in html


@pytest.mark.parametrize("path", ["hash", "model", "counts", "signals", "groups_disagree"])
def test_critical_metadata_and_contradictions_failclosed(path):
    run = analysis()
    if path == "hash":
        del run["file_sha256"]["startup_validation.json"]
    elif path == "model":
        run["model_proof"]["weights_revision_established"] = 1
    elif path == "counts":
        run["counts"]["interventions"] = False
    elif path == "signals":
        run["signals"]["causal_rescues"] = 1
    else:
        run["groups"] = []
    with pytest.raises(ValueError):
        report.validate_analysis(run)


def test_pure_renderer_never_imports_torch_and_escapes_strings(monkeypatch):
    import builtins

    imported, original = [], builtins.__import__

    def guarded(name, *args, **kwargs):
        imported.append(name)
        if name.startswith(("torch", "experiments.jobs", "transformers")):
            raise AssertionError("Renderer must stay stdlib-only")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    report.structural_numeric_section(analysis())
    assert not any(name.startswith("torch") for name in imported)
    assert report.escape('<img src=x onerror="x">') == "&lt;img src=x onerror=&quot;x&quot;&gt;"
    assert "torch" not in report.__dict__
    assert sys.modules[report.__name__] is report


def test_unrelated_job_empty_and_malformed_safely_unvalidated():
    assert report.structural_numeric_section({"job": "sae_cached_type_causal"}) == ""
    assert report.structural_numeric_section(None) == ""
    for value in (None, [], {"n_cases": 32}):
        run = analysis()
        run["summary"] = value
        assert "검증 증거가 부족" in report.structural_numeric_section(run)
