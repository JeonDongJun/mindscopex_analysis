from __future__ import annotations

import copy
import hashlib
import json
import tomllib
import zipfile
from collections import Counter

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_hagendorff27b_20261006 as builder


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


@pytest.fixture
def workspace(tmp_path):
    cases = [
        {"case_id": f"original_{150-index:03d}", "family": builder.FAMILIES[index % 3],
         "question": f"Original fixture question {index}?", "correct_answer": "3",
         "lure_answer": "4", "source": "unit_test_fixture_not_real_research_data"}
        for index in range(150)
    ]
    source = {"dataset_id": "hagendorff_crt", "cases": cases}
    write_json(tmp_path / builder.DATASET_PATH, source)
    existing_config = tmp_path / "experiments/configs/existing.toml"
    existing_config.parent.mkdir(parents=True, exist_ok=True)
    existing_config.write_text('[run]\nname="existing"\njob="fixture"\n', encoding="utf-8")
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "fixture",
        "sessions": ["fixture-a", "fixture-b", "fixture-c"],
        "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml",
                  "timeout_seconds": 100, "max_attempts": 1, "analysis": []}],
    }
    queue = tmp_path / "experiments/queues/fixture.json"
    write_json(queue, plan)
    return tmp_path, queue, source, plan


def test_build_is_read_only_and_preserves_all_150_original_items_once_per_mode(workspace):
    root, queue, source, _ = workspace
    before = {str(path.relative_to(root)): path.read_bytes()
              for path in root.rglob("*") if path.is_file()}
    files, jobs = builder.build_inputs(root)
    assert len(files) == 24 and len(jobs) == 18
    assert {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()} == before
    assets = [json.loads(text) for path, text in files.items() if path.endswith(".json")]
    assert [identifier for asset in assets for identifier in asset["case_ids"]] == [
        case["case_id"] for case in source["cases"]
    ]
    assert Counter(case["family"] for case in source["cases"]) == dict.fromkeys(
        builder.FAMILIES, 50
    )
    assert all(len(asset["case_ids"]) == 25 for asset in assets)
    assert all(asset["original_total_cases"] == 150 for asset in assets)
    assert all(asset["original_semantic_families"] == 3 for asset in assets)
    assert all(asset["independent_generalization"] is False for asset in assets)
    assert all(asset["original_dataset_sha256"] == hashlib.sha256(
        (root / builder.DATASET_PATH).read_bytes()).hexdigest() for asset in assets)
    assert json.loads(queue.read_bytes())["jobs"][0]["id"] == "existing"


def test_every_config_has_exact_mode_budget_prompt_decode_and_conditional_retry(workspace):
    root, _, source, _ = workspace
    files, jobs = builder.build_inputs(root)
    for shard in range(1, 7):
        expected_ids = [case["case_id"] for case in source["cases"][(shard - 1) * 25:shard * 25]]
        on_name = f"{builder.PREFIX}_c{shard:02}_on4096"
        for suffix, mode, budget in (("off64", False, 64), ("on4096", True, 4096),
                                     ("on8192_retry", True, 8192)):
            identifier = f"{builder.PREFIX}_c{shard:02}_{suffix}"
            entry = next(item for item in jobs if item["id"] == identifier)
            config = tomllib.loads(files[entry["config"]])
            assert config["model"]["ids"] == [builder.MODEL]
            assert config["dataset"]["preset"] == "hagendorff_full"
            assert config["dataset"]["case_ids"] == expected_ids
            generation = config["generation"]
            assert generation["seeds"] == [42]
            assert generation["do_sample"] is False and generation["num_beams"] == 1
            assert generation["thinking_modes"] == [mode]
            assert generation["max_new_tokens"] == budget and generation["max_retries"] == 0
            assert generation["system_prompt"] == builder.SYSTEM
            assert generation["retry_protocol_issues"] is False
            assert config["diagnostic"]["preserve_original_denominator"] is True
            assert config["diagnostic"]["pool_retry_as_new_cases"] is False
            assert entry["analysis"][0]["argv"][1].endswith(
                "append_greedy_hagendorff27b_20261006.py"
            )
            if suffix.endswith("retry"):
                assert entry["depends_on"] == [on_name]
                assert entry["when"] == {
                    "job": on_name, "relative_path": "analysis.json",
                    "json_key": "signals.reasoning_truncated_cases", "op": ">", "value": 0,
                }
                assert config["probe"]["case_selection_path"] == (
                    "experiments/assets/overnight_generated/" + on_name + "_truncated_cases.json"
                )
                assert config["diagnostic"]["retry_source_run_name"] == on_name
                assert entry["expected_response_count"] is None
            else:
                assert entry["expected_response_count"] == 25
                assert not entry.get("depends_on") and not entry.get("when")


def test_prepare_default_only_creates_new_configs_assets_and_preserves_source_queue(workspace):
    root, queue, _, plan = workspace
    original_source, original_queue = (root / builder.DATASET_PATH).read_bytes(), queue.read_bytes()
    result = builder.prepare(queue, root=root)
    assert result["applied"] is False
    assert result["primary_jobs"] == 12 and result["conditional_retry_jobs"] == 6
    assert result["primary_responses"] == 300 and result["original_total_cases"] == 150
    assert result["resulting_jobs"] == 19 and result["previous_jobs"] == 1
    assert queue.read_bytes() == original_queue
    assert json.loads(queue.read_bytes()) == plan
    assert (root / builder.DATASET_PATH).read_bytes() == original_source
    for entry in result["new_jobs"]:
        config = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        guards = validate_provenance_assets(config, root)
        assert "cohort" in guards
        assert "additional_cases" in guards if entry["conditional_budget_followup"] else (
            "case_selection" in guards
        )


def test_explicit_apply_is_append_only_idempotent_and_never_changes_original_corpus(workspace):
    root, queue, _, original = workspace
    source_before = (root / builder.DATASET_PATH).read_bytes()
    builder.prepare(queue, root=root, apply=True)
    appended = json.loads(queue.read_bytes())
    assert appended["jobs"][:1] == original["jobs"] and len(appended["jobs"]) == 19
    assert {key: value for key, value in appended.items() if key != "jobs"} == {
        key: value for key, value in original.items() if key != "jobs"
    }
    builder.prepare(queue, root=root, apply=True)
    assert json.loads(queue.read_bytes()) == appended
    assert (root / builder.DATASET_PATH).read_bytes() == source_before


@pytest.mark.parametrize("kind", ["missing_case", "duplicate", "wrong_family", "blank_question",
                                 "same_label", "invalid_label", "wrong_dataset"])
def test_invalid_original_corpus_is_refused_before_any_new_write(workspace, kind):
    root, queue, source, _ = workspace
    if kind == "missing_case":
        source["cases"].pop()
    elif kind == "duplicate":
        source["cases"][1]["case_id"] = source["cases"][0]["case_id"]
    elif kind == "wrong_family":
        source["cases"][0]["family"] = "not_crt"
    elif kind == "blank_question":
        source["cases"][0]["question"] = " "
    elif kind == "same_label":
        source["cases"][0]["lure_answer"] = source["cases"][0]["correct_answer"]
    elif kind == "invalid_label":
        source["cases"][0]["correct_answer"] = "not numeric"
    else:
        source["dataset_id"] = "not_hagendorff"
    write_json(root / builder.DATASET_PATH, source)
    before = {str(path.relative_to(root)): path.read_bytes()
              for path in root.rglob("*") if path.is_file()}
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root, apply=True)
    assert {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("kind", ["config", "asset", "job", "corpus"])
def test_existing_immutable_job_or_inputs_cannot_change_under_same_identifier(workspace, kind):
    root, queue, source, _ = workspace
    result = builder.prepare(queue, root=root, apply=True)
    entry = result["new_jobs"][0]
    if kind == "config":
        with (root / entry["config"]).open("a", encoding="utf-8") as stream:
            stream.write("# changed input\n")
    elif kind == "asset":
        config = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        write_json(root / config["probe"]["case_selection_path"], {"case_ids": ["changed"]})
    elif kind == "job":
        plan = json.loads(queue.read_bytes())
        plan["jobs"][1]["timeout_seconds"] += 1
        write_json(queue, plan)
    else:
        source["cases"][0]["question"] += " changed facts"
        write_json(root / builder.DATASET_PATH, source)
    before = queue.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == before


def make_run(root, name):
    files, _ = builder.build_inputs(root)
    relative = "experiments/configs/" + name + ".toml"
    config = tomllib.loads(files[relative])
    run = root / "results/runs" / name
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (run / "config.toml").write_text(files[relative], encoding="utf-8")
    (artifacts / "config.toml").write_text(files[relative], encoding="utf-8")
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.write(root / builder.DATASET_PATH, builder.DATASET_PATH)
    mode, budget = config["generation"]["thinking_modes"][0], config["generation"]["max_new_tokens"]
    ids = config["dataset"]["case_ids"]
    source = json.loads((root / builder.DATASET_PATH).read_bytes())
    indexed = {case["case_id"]: case for case in source["cases"]}
    rows = [{
        "case_id": identifier, "model_id": builder.MODEL, "seed": 42,
        "enable_thinking": mode, "mode": "thinking" if mode else "non_thinking",
        "family": indexed[identifier]["family"],
        "prompt": indexed[identifier]["question"] + "\nAnswer:",
        "correct_answer": indexed[identifier]["correct_answer"],
        "lure_answer": indexed[identifier]["lure_answer"], "generation_attempts": 1,
        "output_tokens": 10, "hit_max_tokens": False,
    } for identifier in ids]
    manifest = {
        "run_name": name, "job": "crt_text_responses", "dataset": "hagendorff_crt",
        "model_ids": [builder.MODEL], "seeds": [42], "thinking_modes": [mode],
        "system_prompt": builder.SYSTEM, "max_new_tokens": budget, "max_retries": 0,
        "effective_generation_policy": {"do_sample": False, "num_beams": 1,
                                        "decoding": "greedy", "temperature": None,
                                        "sampling_parameters": None},
        "selected_case_ids": ids, "n_cases": len(ids), "n_responses": len(ids),
        "finished_at": "fixture_finished",
    }
    write_json(artifacts / "responses.json", rows)
    write_json(artifacts / "manifest.json", manifest)
    return run, config, rows, manifest


def test_primary_audit_verifies_original_raw_prompts_labels_and_runtime(workspace):
    root, queue, _, _ = workspace
    builder.prepare(queue, root=root)
    run, _, _, _ = make_run(root, builder.PREFIX + "_c01_off64")
    result = builder.audit_run(run, root=root)
    assert result["verified"] is True and result["n_responses"] == 25
    assert result["original_dataset_total_cases"] == 150
    assert result["original_semantic_families"] == 3
    assert result["max_new_tokens"] == 64
    assert result["independent_generalization"] is False


@pytest.mark.parametrize("kind", ["question", "label", "seed", "mode", "budget", "duplicate",
                                 "policy", "source_archive"])
def test_primary_audit_rejects_runtime_or_original_source_drift(workspace, kind):
    root, queue, _, _ = workspace
    builder.prepare(queue, root=root)
    run, _, rows, manifest = make_run(root, builder.PREFIX + "_c01_off64")
    if kind == "question":
        rows[0]["prompt"] += " changed"
    elif kind == "label":
        rows[0]["correct_answer"] = "999"
    elif kind == "seed":
        rows[0]["seed"] = 43
    elif kind == "mode":
        rows[0]["enable_thinking"] = True
    elif kind == "budget":
        rows[0]["output_tokens"] = 65
    elif kind == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif kind == "policy":
        manifest["effective_generation_policy"]["do_sample"] = True
    else:
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(builder.DATASET_PATH, "changed")
    write_json(run / "artifacts/responses.json", rows)
    write_json(run / "artifacts/manifest.json", manifest)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def make_retry(root):
    source_name = builder.PREFIX + "_c01_on4096"
    source_run, _, original_rows, _ = make_run(root, source_name)
    ids = [row["case_id"] for row in original_rows[:2]]
    for row in original_rows[:2]:
        row["hit_max_tokens"], row["output_tokens"] = True, 4096
    write_json(source_run / "artifacts/responses.json", original_rows)
    run, config, rows, manifest = make_run(root, builder.PREFIX + "_c01_on8192_retry")
    rows = rows[:2]
    manifest.update(selected_case_ids=ids, n_cases=2, n_responses=2,
                    retry_source_run_name=source_name)
    selection = {
        "case_ids": ids, "source_run_name": source_name, "source_model_id": builder.MODEL,
        "source_run": str(source_run),
        "attempt_keys": [{"case_id": identifier, "enable_thinking": True, "seed": 42}
                         for identifier in ids],
    }
    selection_path = root / config["probe"]["case_selection_path"]
    write_json(selection_path, selection)
    write_json(run / "artifacts/responses.json", rows)
    write_json(run / "artifacts/manifest.json", manifest)
    return run, source_run, selection_path, selection, original_rows


def test_retry_audit_accepts_only_exact_original_on_truncated_attempts(workspace):
    root, queue, _, _ = workspace
    builder.prepare(queue, root=root)
    run, _, _, _, _ = make_retry(root)
    result = builder.audit_run(run, root=root)
    assert result["verified"] is True and result["n_responses"] == 2
    assert result["conditional_budget_followup"] is True and result["max_new_tokens"] == 8192


@pytest.mark.parametrize("kind", ["wrong_seed", "extra_nontruncated", "source_prompt",
                                 "source_policy", "same_run"])
def test_retry_rejects_selected_attempt_or_source_evidence_drift(workspace, kind):
    root, queue, _, _ = workspace
    builder.prepare(queue, root=root)
    run, source_run, selection_path, selection, source_rows = make_retry(root)
    if kind == "wrong_seed":
        selection["attempt_keys"][0]["seed"] = 43
        write_json(selection_path, selection)
    elif kind == "extra_nontruncated":
        source_rows[1]["hit_max_tokens"] = False
        write_json(source_run / "artifacts/responses.json", source_rows)
    elif kind == "source_prompt":
        source_rows[0]["prompt"] += " different question"
        write_json(source_run / "artifacts/responses.json", source_rows)
    elif kind == "source_policy":
        path = source_run / "artifacts/manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["effective_generation_policy"]["do_sample"] = True
        write_json(path, manifest)
    else:
        selection["source_run"] = str(run)
        write_json(selection_path, selection)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)
