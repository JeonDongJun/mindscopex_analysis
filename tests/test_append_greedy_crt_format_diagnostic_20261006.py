from __future__ import annotations

import copy
import hashlib
import json
import re
import tomllib
from unittest import mock

import pytest

from experiments.jobs import crt_text_responses as crt_job
from scripts import append_greedy_crt_format_diagnostic_20261006 as builder


def old_response(case, *, thinking, failed=False, budget=4096):
    return {
        "model_id": builder.MODEL, "case_id": case, "family": "crt_difference",
        "enable_thinking": thinking, "seed": 42,
        "mode": "thinking" if thinking else "non_thinking",
        "correct_answer": "$5.0", "lure_answer": "$10.0", "answer_label": "other",
        "answer": "" if failed else "5", "raw_text": "loop" if failed else "5",
        "hit_max_tokens": failed, "output_tokens": budget if failed else 8,
        "thinking_protocol_ok": not failed, "elapsed_seconds": 0.1,
    }


@pytest.fixture
def old_sources(tmp_path):
    original = [
        old_response(case, thinking=mode, failed=mode and case in builder.FAILED)
        for case in builder.FAILED + builder.CONTROLS for mode in (False, True)
    ]
    retries = [old_response(case, thinking=True, failed=True, budget=8192)
               for case in builder.FAILED]
    for path, rows in ((builder.SOURCE, original), (builder.RETRY, retries)):
        target = tmp_path / path / "artifacts/responses.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path


def make_queue(root):
    existing = root / "experiments/configs/existing.toml"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('[run]\nname="existing"\n', encoding="utf-8")
    path = root / "queue.json"
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "test-format",
        "sessions": ["test-format-a"],
        "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml"}],
    }
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path, plan


def test_fixed_inputs_have_no_gold_examples_and_four_separate_mode_budgets(old_sources):
    files, jobs = builder.build_inputs(old_sources)
    asset = json.loads(files[builder.ASSET])
    assert asset["case_ids"] == list(builder.FAILED + builder.CONTROLS)
    assert set(asset["case_groups"].values()) == {
        "previous_loop_failure", "previous_completed_control"
    }
    assert len(jobs) == 4
    assert asset["pool_with_main"] is False
    assert asset["independent_generalization"] is False
    expected_sha = hashlib.sha256(files[builder.ASSET].encode("utf-8")).hexdigest()
    variants, budgets = set(), set()
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]])
        generation = config["generation"]
        mode = generation["thinking_modes"][0]
        assert generation["do_sample"] is False
        assert generation["seeds"] == [42] and generation["num_beams"] == 1
        assert generation["max_new_tokens"] == (4096 if mode else 64)
        assert generation["max_retries"] == 0
        assert not re.search(r"\d", generation["system_prompt"])
        assert config["provenance"]["case_selection_sha256"] == expected_sha
        assert config["probe"]["evaluation_role"] == builder.FORMAT_DIAGNOSTIC_ROLE
        assert entry["analysis"][0]["argv"][1] == "scripts/analyze_greedy_crt_run.py"
        assert entry["expected_response_count"] == 12
        assert entry["pool_with_main"] is False
        variants.add(config["diagnostic"]["system_variant"])
        budgets.add((mode, generation["max_new_tokens"]))
    assert variants == set(builder.SYSTEMS)
    assert budgets == {(False, 64), (True, 4096)}
    # Pure proposal does not publish files or inspect/modify any live queue.
    assert not (old_sources / builder.ASSET).exists()


def test_prepare_is_nonapplying_and_apply_only_appends_idempotently(old_sources):
    queue, plan = make_queue(old_sources)
    before = queue.read_bytes()
    proposed = builder.prepare(queue, root=old_sources)
    assert queue.read_bytes() == before
    assert proposed["applied"] is False and proposed["resulting_jobs"] == 5
    hashes = {path: hashlib.sha256((old_sources / path).read_bytes()).hexdigest()
              for path in builder.build_inputs(old_sources)[0]}
    applied = builder.prepare(queue, root=old_sources, apply=True)
    updated = json.loads(queue.read_text())
    assert applied["applied"] is True
    assert updated["jobs"][:1] == plan["jobs"]
    assert len(updated["jobs"]) == 5
    assert {key: updated[key] for key in plan if key != "jobs"} == {
        key: plan[key] for key in plan if key != "jobs"
    }
    builder.prepare(queue, root=old_sources, apply=True)
    assert len(json.loads(queue.read_text())["jobs"]) == 5
    for path, digest in hashes.items():
        assert hashlib.sha256((old_sources / path).read_bytes()).hexdigest() == digest


def test_changed_frozen_asset_or_existing_job_cannot_be_overwritten(old_sources):
    queue, _ = make_queue(old_sources)
    builder.prepare(queue, root=old_sources)
    before = queue.read_bytes()
    asset = old_sources / builder.ASSET
    asset.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed frozen"):
        builder.prepare(queue, root=old_sources, apply=True)
    assert asset.read_text() == "changed" and queue.read_bytes() == before
    files, jobs = builder.build_inputs(old_sources)
    asset.write_bytes(files[builder.ASSET].encode("utf-8"))
    plan = json.loads(before)
    mutated = copy.deepcopy(jobs[0])
    mutated["timeout_seconds"] = 7
    plan["jobs"].append(mutated)
    queue.write_text(json.dumps(plan), encoding="utf-8")
    before = queue.read_bytes()
    with pytest.raises(ValueError, match="Existing job definition differs"):
        builder.prepare(queue, root=old_sources, apply=True)
    assert queue.read_bytes() == before


def test_source_failure_selection_cannot_silently_change(old_sources):
    path = old_sources / builder.RETRY / "artifacts/responses.json"
    rows = json.loads(path.read_text())
    rows[0]["hit_max_tokens"] = False
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="six ON8192"):
        builder.build_inputs(old_sources)


def test_job_validates_hash_before_loading_model_and_writes_explicit_metadata(tmp_path):
    asset = tmp_path / "cases.json"
    asset.write_text('{"case_ids": ["a"]}', encoding="utf-8")
    config = {
        "run": {"name": "fixture"}, "model": {"ids": ["fake"], "dtype": "float32"},
        "generation": {"do_sample": False, "seeds": [42], "thinking_modes": [True],
                       "system_prompt": "generic", "max_new_tokens": 4096},
        "probe": {
            "case_selection_path": str(asset), "evaluation_role": builder.FORMAT_DIAGNOSTIC_ROLE
        },
        "diagnostic": {"pool_with_main": False},
        "provenance": {"case_selection_path": str(asset), "case_selection_sha256": "0" * 64},
    }
    config_path = tmp_path / "config.toml"
    config_path.write_text(builder.render_toml(config), encoding="utf-8")
    with mock.patch.object(crt_job, "load_qwen_text_generation_model") as loader:
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            crt_job.run(config_path, tmp_path / "output")
        loader.assert_not_called()
    assert not (tmp_path / "output").exists()
    config["provenance"]["case_selection_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    config_path.write_text(builder.render_toml(config), encoding="utf-8")
    case = mock.Mock(case_id="a")
    with (
        mock.patch.object(
            crt_job, "_load_cases", return_value=([case], "fixture", "fixture", "source")
        ),
        mock.patch.object(
            crt_job, "load_qwen_text_generation_model", return_value=(object(), object())
        ),
        mock.patch.object(crt_job, "generate_crt_response_suite") as generate,
        mock.patch.object(crt_job, "save_qwen_text_responses"),
        mock.patch.object(crt_job, "save_crt_markdown_report"),
        mock.patch.object(crt_job, "_save_figures", return_value=[]),
        mock.patch.object(crt_job, "_git_value", return_value="fixture"),
    ):
        output = crt_job.run(config_path, tmp_path / "output")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["evaluation_role"] == builder.FORMAT_DIAGNOSTIC_ROLE
    assert manifest["diagnostic_metadata"] == config["diagnostic"]
    assert manifest["system_prompt"] == "generic"
    assert manifest["effective_generation_policy"]["do_sample"] is False
    assert (output / "provenance_validation.json").is_file()
    assert generate.call_args.kwargs["max_new_tokens"] == 4096
    assert generate.call_args.kwargs["generation_kwargs"] == {"num_beams": 1}
