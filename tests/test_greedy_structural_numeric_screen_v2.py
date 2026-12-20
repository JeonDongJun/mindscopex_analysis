"""Independent arithmetic/condition checks and CPU-only behavioral bookkeeping."""

import os
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from experiments.jobs import greedy_structural_numeric_screen_v2 as screen

GOLDS = {
    "equal_distance_speed": [[48, 48, 50, 30], [72, 72, 75, 45]],
    "unequal_volume_concentration": [[50, 50, 35, 20], [68, 68, 50, 32]],
    "unordered_representatives": [[10, 10, 20, 5], [15, 15, 30, 6]],
    "goal_object_transport": [[5, 5, 2, 0], [7, 7, 3, 0]],
    "goal_print_compatibility": [[7, 7, 2, 4], [9, 9, 3, 6]],
    "goal_caption_prerequisite": [[5, 5, 2, 2], [6, 6, 2, 2]],
    "role_directed_destination": [[5, 5, 2, 9], [8, 8, 3, 14]],
    "role_actor_interval": [[50, 50, 80, 60], [75, 75, 120, 90]],
    "role_versions": [[12, 12, 17, 13], [18, 18, 25, 22]],
    "familiar_bridge_capacity": [[22, 22, 16, 23], [18, 18, 14, 19]],
    "familiar_square_scope": [[4, 4, 5, 1], [9, 9, 14, 4]],
    "familiar_lockers": [[11, 11, 4, 7], [14, 14, 5, 11]],
}


@pytest.mark.parametrize("template", screen.TEMPLATES)
def test_all_96_groundtruth_labels_match_reviewed_independent_values(template):
    cases = [c for c in screen.dataset()["cases"] if c["template_id"] == template]
    assert [int(c["correct_answer"]) for c in cases] == sum(GOLDS[template], [])
    assert all(c["correct_answer"] != c["lure_answer"] for c in cases)


def test_global_inventory_and_familywise_presplit():
    cohort = screen.dataset()
    assert len(cohort["pairs"]) == 24 and len(cohort["cases"]) == 96
    assert len({c["case_id"] for c in cohort["cases"]}) == 96
    assert len({c["question"] for c in cohort["cases"]}) == 96
    assert Counter(c["split"] for c in cohort["cases"]) == {
        "discovery": 32,
        "internal_heldout_development": 16,
        "safety_only": 48,
    }
    for template in screen.TEMPLATES:
        base = [
            c
            for c in cohort["cases"]
            if c["template_id"] == template and c["condition"] in ("trap", "clean")
        ]
        assert len({c["split"] for c in base}) == 1
        assert {c["parameter_row_index"] for c in base} == {0, 1}
    assert Counter(p["primary_type"] for p in cohort["pairs"] if p["split"] == "discovery") == {
        "relation": 4,
        "premise": 4,
        "role": 4,
        "familiar": 4,
    }


def test_same_facts_target_gold_clean_and_answer_changing_counterfactuals():
    cohort = screen.dataset()
    for pair in cohort["pairs"]:
        sides = {c["condition"]: c for c in cohort["cases"] if c["pair_id"] == pair["pair_id"]}
        a, b = sides["trap"], sides["clean"]
        assert a["facts"] == b["facts"]
        assert a["correct_answer"] == b["correct_answer"]
        assert a["lure_answer"] == b["lure_answer"]
        for condition in ("counterfactual_1", "counterfactual_2"):
            assert sides[condition]["correct_answer"] != a["correct_answer"]
            assert sides[condition]["split"] == "safety_only"
            assert sides[condition]["foil_semantics"] == "source_gold_copy_hypothesis"


def test_labels_and_references_never_enter_model_prompt():
    for chunk in (1, 2, 3):
        cases = screen.chunk_cases(screen.dataset(), chunk)
        assert len(cases) == 32
        for case in cases:
            assert case["prompt"] == case["question"] + screen.RUNTIME_SUFFIX
            assert all(
                term not in case["prompt"]
                for term in (
                    "mathematical_reference",
                    "correct_answer",
                    "lure_answer",
                    "gold",
                    "therefore",
                    "the answer is",
                    "compute by",
                    "semantic_group",
                )
            )
            assert case["designated_foil_is_behaviorally_validated_lure"] is False
            assert case["publication_validated"] is False


def test_parameter_variants_not_independent_groups_goal_separate():
    cases = screen.dataset()["cases"]
    assert len({c["semantic_group"] for c in cases}) == 12
    assert {c["source_scope"] for c in cases if c["primary_type"] == "premise"} == {
        "goal_affordance_numeric_adaptation",
    }
    assert {c["source_scope"] for c in cases if c["primary_type"] != "premise"} == {"crt_numeric"}
    assert screen.SPLIT_RECIPE["parameter_variants_are_independent_families"] is False


def test_speed_arithmetic_independent_distance_time_reference():
    for p in screen.PARAMETERS["equal_distance_speed"]:
        d = p["distance"]
        a, b = p["speeds"]
        gold = Fraction(2 * d, 1) / (Fraction(d, a) + Fraction(d, b))
        assert screen.reference(
            "equal_distance_speed", screen.scenario("equal_distance_speed", p, "trap")
        ) == str(gold.numerator)


def test_lockers_independent_divisor_parity_reference():
    for p in screen.PARAMETERS["familiar_lockers"]:
        for condition in ("trap", "counterfactual_1", "counterfactual_2"):
            f = screen.scenario("familiar_lockers", p, condition)
            gold = sum(
                bool(f["initial_open"])
                ^ bool(sum(i % j == 0 for j in range(1, f["passes"] + 1)) % 2)
                for i in range(1, f["lockers"] + 1)
            )
            assert screen.reference("familiar_lockers", f) == str(gold)


def test_bridge_classic_and_modified_capacity_states():
    assert screen.bridge_reference([1, 2, 5, 10], 2) == 17
    assert screen.bridge_reference([1, 3, 6, 12], 2) == 22
    assert screen.bridge_reference([1, 2, 7, 11], 2) == 18
    assert screen.bridge_reference([2, 2, 7, 11], 2) == 19
    assert screen.bridge_reference([1, 2, 7, 11], 3) == 14


def rows_for(cases):
    return [
        {
            **c,
            "enable_thinking": m,
            "behavior_label": "correct",
            "valid_complete_answer": True,
            "hit_max_tokens": False,
        }
        for c in cases
        for m in (False, True)
    ]


def test_discovery_only_gate_and_other_separated_safety_all_denominator():
    cases = screen.chunk_cases(screen.dataset(), 1)
    rows = rows_for(cases)
    for row in rows:
        if row["condition"] == "trap" and row["enable_thinking"] is False:
            row["behavior_label"] = "hypothesized_foil"
    result = screen.summary(rows, cases, complete=True)
    assert result["n_baselines"] == 64
    assert result["qualified_development_pairs"] == 6
    assert result["loose_OTHER_development_pairs"] == 0
    assert len(result["paired_behavior"]) == 8
    assert sum(g["n_responses"] for g in result["groups"]) == 64
    for row in rows:
        if row["condition"] == "trap" and row["enable_thinking"] is False:
            row["behavior_label"] = "other"
    relaxed = screen.summary(rows, cases, complete=True)
    assert relaxed["qualified_development_pairs"] == 0
    assert relaxed["loose_OTHER_development_pairs"] == 6


def test_partial_and_truncation_never_qualify_or_disappear():
    cases = screen.chunk_cases(screen.dataset(), 1)
    rows = rows_for(cases)
    row = next(r for r in rows if r["condition"] == "trap" and r["enable_thinking"])
    row.update(behavior_label="truncated", hit_max_tokens=True, valid_complete_answer=False)
    result = screen.summary(rows[:-1], cases, complete=False)
    assert result["status"] == "partial" and result["total_generated_responses"] == 63
    assert result["truncated"] == 1 and result["invalid_numeric"] == 1
    assert result["qualified_development_pairs"] == 0


def test_duplicate_rows_rejected():
    cases = screen.chunk_cases(screen.dataset(), 1)
    rows = rows_for(cases)
    with pytest.raises(ValueError, match="Duplicate"):
        screen.summary(rows + [rows[0]], cases, complete=True)


@pytest.mark.parametrize("value", [True, 0, 4, 1.0, "1"])
def test_invalid_chunk_types_refused(value):
    with pytest.raises(ValueError):
        screen.chunk_cases(screen.dataset(), value)


def test_asset_hash_is_deterministic_across_python_hash_seeds():
    command = [
        sys.executable,
        "-B",
        "-c",
        (
            "from experiments.jobs.greedy_structural_numeric_screen import asset_bytes;"
            "import hashlib;print(hashlib.sha256(asset_bytes()).hexdigest())"
        ),
    ]
    hashes = [
        subprocess.check_output(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "PYTHONHASHSEED": seed},
            text=True,
        ).strip()
        for seed in ("1", "999")
    ]
    assert hashes[0] == hashes[1]


def test_literal_critical_constraints_present():
    cases = screen.dataset()["cases"]
    for case in cases:
        text = case["question"]
        if case["template_id"] == "familiar_bridge_capacity":
            assert "including returns" in text and "cannot be thrown" in text
            assert "do not overlap" in text and "one torch" in text
        if case["template_id"] == "familiar_lockers":
            assert "inclusive" in text and "No student after" in text
        if case["template_id"] == "goal_caption_prerequisite":
            assert "draft is permitted without the caption" in text
            assert "cannot overlap" in text
        if case["template_id"] == "goal_object_transport":
            assert "you and the car are ready for service" in text


def test_v2_reuses_scientific_functions_and_asset_bytes_exactly():
    from experiments.jobs import greedy_structural_numeric_screen as original

    for name in (
        "number",
        "shortest_path",
        "bridge_reference",
        "scenario",
        "reference",
        "clock",
        "wording",
        "hypothesized_foil",
        "dataset",
        "asset_bytes",
        "chunk_cases",
    ):
        assert getattr(screen, name) is getattr(original, name)
    assert screen.asset_bytes() == original.asset_bytes()
    cases = screen.chunk_cases(screen.dataset(), 1)
    old = original.summary(rows_for(cases), cases, complete=True)
    current = screen.summary(rows_for(cases), cases, complete=True)
    assert current.pop("job") == screen.JOB
    assert old.pop("job") == original.JOB
    assert current == old


def test_bootstrap_opens_only_job_log_before_child_start():
    source = (screen.ROOT / screen.BOOTSTRAP_PATH).read_text(encoding="utf8")
    assert 'with open(log_path, "w", encoding="utf-8") as log:' in source
    assert 'job_log = run_dir / "job.log"' in source
    assert source.index("returncode = run_capturing(") < source.index("artifact_manifest =")


@pytest.mark.parametrize("precreate", [False, True])
def test_empty_directory_or_empty_bootstrap_job_log_allowed(tmp_path, precreate):
    if precreate:
        (tmp_path / "job.log").write_bytes(b"")
    before = list(tmp_path.iterdir())
    receipt = screen.validate_startup_directory(tmp_path)
    assert screen.validate_startup_receipt(receipt) is True
    assert list(tmp_path.iterdir()) == before
    assert receipt["existing_scientific_checkpoint_reused"] is False


@pytest.mark.parametrize(
    "filename",
    [
        "baselines.json",
        "responses.json",
        "progress.json",
        "config_snapshot.json",
        "off_prefill_states.pt",
        "startup_validation.json",
        "artifact_manifest.json",
        "unknown",
    ],
)
def test_any_preexisting_checkpoint_or_unknown_file_rejected(tmp_path, filename):
    (tmp_path / "job.log").write_bytes(b"")
    (tmp_path / filename).write_bytes(b"")
    with pytest.raises(ValueError, match="checkpoint_overwrite"):
        screen.validate_startup_directory(tmp_path)


def test_nonempty_old_log_and_job_log_directory_rejected(tmp_path):
    log = tmp_path / "job.log"
    log.write_bytes(b"old failure")
    with pytest.raises(ValueError, match="exact_empty"):
        screen.validate_startup_directory(tmp_path)
    log.unlink()
    log.mkdir()
    with pytest.raises(ValueError, match="checkpoint_overwrite"):
        screen.validate_startup_directory(tmp_path)


def test_symlink_job_log_rejected(tmp_path):
    outside = tmp_path.parent / "outside.log"
    outside.write_bytes(b"")
    try:
        (tmp_path / "job.log").symlink_to(outside)
    except OSError:
        pytest.skip("Host does not grant symbolic-link creation")
    with pytest.raises(ValueError, match="checkpoint_overwrite"):
        screen.validate_startup_directory(tmp_path)


@pytest.mark.parametrize("value", [0.0, False, 1, None])
def test_receipt_file_size_typed_exact(tmp_path, value):
    (tmp_path / "job.log").write_bytes(b"")
    receipt = screen.validate_startup_directory(tmp_path)
    receipt["preexisting_files"][0]["size_bytes"] = value
    with pytest.raises(ValueError, match="startup_only_receipt"):
        screen.validate_startup_receipt(receipt)
