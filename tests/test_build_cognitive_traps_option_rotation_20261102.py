"""Verify the single prespecified permutation without running a model."""

import copy
import json

import pytest

from scripts import build_cognitive_traps_option_rotation_20261102 as builder


def source_rows():
    return builder.load_frozen(builder.SOURCE, builder.SOURCE_SHA256)


def test_all_rotated_rows_preserve_stimuli_and_semantic_answers():
    originals = source_rows()
    before = copy.deepcopy(originals)
    rotated = builder.rotate_cases(originals)
    assert originals == before
    assert len(rotated) == len({r["case_id"] for r in rotated}) == 192
    for old, new in zip(originals, rotated, strict=True):
        assert list(new["options"].values()) == list(old["options"].values())[1:] + [
            old["options"]["A"]
        ]
        assert new["parent_english_case_id"] == old["case_id"]
        assert new["source_case_id"] == old["source_case_id"]
        assert new["source_scenario_id"] == old["source_scenario_id"]
        assert new["question"] == old["question"]
        assert new["oracle"] == old["oracle"]
        for field in ("correct_answer", "lure_answer", "shortcut_answer"):
            assert new["options"][new[field]] == old["options"][old[field]]
    assert {r["correct_answer"] for r in rotated} == set("ABCD")
    assert len({r["scenario_id"] for r in rotated}) == 48


def test_corrupt_rotation_or_stimulus_cannot_be_validated():
    originals = source_rows()
    for mutation, message in (
        ("question", "stimulus"),
        ("label", "semantic value"),
        ("options", "left rotation"),
        ("parent", "parent coverage"),
    ):
        rotated = builder.rotate_cases(originals)
        if mutation == "question":
            rotated[0]["question"] += " changed"
        elif mutation == "label":
            rotated[0]["correct_answer"] = "A"
        elif mutation == "options":
            rotated[0]["options"]["A"] = "different"
        else:
            rotated[0]["parent_english_case_id"] = rotated[1]["parent_english_case_id"]
        with pytest.raises(ValueError, match=message):
            builder.validate_cases(originals, rotated)
    with pytest.raises(ValueError, match="four-condition"):
        builder.rotate_cases(originals[:-1])


def test_pilot_selects_the_same_prespecified_worlds_and_hashes_payloads():
    artifacts = builder.build_artifacts()
    full = json.loads(artifacts["all_rot1.json"])
    pilot = json.loads(artifacts["pilot_rot1.json"])
    expected = builder.load_frozen(builder.SOURCE_PILOT, builder.PILOT_SHA256)
    assert [r["parent_english_case_id"] for r in pilot["cases"]] == [r["case_id"] for r in expected]
    full_by_id = {r["case_id"]: r for r in full["cases"]}
    assert all(full_by_id[r["case_id"]] == r for r in pilot["cases"])
    manifest = json.loads(artifacts["manifest.json"])
    assert manifest["gold_label_counts"] == dict.fromkeys("ABCD", 48)
    assert manifest["condition_counts"] == dict.fromkeys(builder.CONDITIONS, 48)
    for name, record in manifest["files"].items():
        assert builder.sha(artifacts[name]) == record["sha256"]
        assert len(artifacts[name]) == record["bytes"]


def test_registered_source_gate_and_check_mode_are_read_only(tmp_path):
    altered = tmp_path / "altered.json"
    altered.write_bytes(builder.SOURCE.read_bytes() + b" ")
    with pytest.raises(ValueError, match="source dataset bytes"):
        builder.load_frozen(altered, builder.SOURCE_SHA256)
    output = tmp_path / "output"
    builder.write_or_check(output)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    builder.write_or_check(output, check=True)
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    (output / "all_rot1.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact differs"):
        builder.write_or_check(output, check=True)
    assert (output / "all_rot1.json").read_bytes() == b"tampered"
