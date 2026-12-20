from __future__ import annotations

import copy
import json
import tomllib
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_hagendorff_clean_gate_20261006 as builder

REPO = Path(__file__).resolve().parents[1]
POLICY = {"do_sample": False, "num_beams": 1, "decoding": "greedy",
          "temperature": None, "sampling_parameters": None}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(builder.json_text(value), encoding="utf-8")


def all_files(root):
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def workspace(tmp_path):
    for relative in (builder.RAW_PATH, builder.COMMON_PATH):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((REPO / relative).read_bytes())
    existing = tmp_path / "experiments/configs/existing.toml"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('[run]\nname="existing"\njob="fixture"\n', encoding="utf-8")
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "fixture",
            "sessions": ["fixture-a", "fixture-b", "fixture-c"],
            "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml",
                      "timeout_seconds": 100, "max_attempts": 1, "analysis": []}]}
    queue = tmp_path / "experiments/queues/fixture.json"
    write_json(queue, plan)
    return tmp_path, queue, plan


def test_build_is_pure_and_keeps_all_eleven_pairs_not_only_nine_nonoverlaps(workspace):
    root, _, _ = workspace
    before = all_files(root)
    files, jobs = builder.build_inputs(root)
    assert all_files(root) == before
    assert len(files) == 5 and len(jobs) == 4
    cohort = json.loads(files[builder.COHORT_PATH])
    assert [p["source_case_id"] for p in cohort["pairs"]] == builder.EXPECTED_SOURCE_IDS
    assert cohort["n_pairs"] == 11 and cohort["n_cases"] == 22
    assert cohort["n_semantic_groups"] == 3
    assert cohort["semantic_group_pair_counts"] == {
        "two_item_cost_difference": 9, "doubling_halfway_step": 1, "parallel_worker_rate": 1}
    assert cohort["independence_unit"] == "semantic_group"
    assert cohort["source_raw_sha256"] == builder.RAW_SHA256
    assert cohort["feature_selection_allowed"] is False
    assert cohort["automatic_sae_discovery_gate_allowed"] is False
    assert cohort["clean_feature_contrast_pure_trap_claim"] is False
    assert cohort["evaluation_role"] == builder.ROLE
    assert cohort["clean_warning_counts"] == {
        "explicit_algebraic_relation": 5, "verbal_relation_restatement": 4,
        "explicit_intermediate_solution_step": 1, "explicit_rate_calculation": 1}


def test_all_questions_are_verbatim_labels_keep_native_dollars_and_time_numbers(workspace):
    root, _, _ = workspace
    cohort = builder.make_cohort(root)
    source = json.loads((root / builder.RAW_PATH).read_bytes())
    originals = {row["case_id"]: row for row in source["cases"]}
    for pair in cohort["pairs"]:
        assert pair["known_development"] is True and pair["split"] == "discovery"
        assert pair["source_split"] == "development"
        assert pair["clean_review"]["contains_solution_hint"] is True
        assert pair["clean_review"]["warning_excerpt"] in pair["clean"]["question"]
        assert pair["clean_review"]["source_question_modified"] is False
        assert pair["clean_review"]["numeric_final_answer_announced"] is False
        for condition in ("trap", "clean"):
            row = pair[condition]
            original = originals[row["source_case_id"]]
            assert row["question"] == row["source_question"] == original["question"]
            assert row["prompt"] == row["source_prompt"] == original["question"] + "\nAnswer:"
            assert row["condition"] == condition
            assert row["known_development"] is True and row["evaluation_role"] == builder.ROLE
            assert row["source_correct_answer"] == original["correct_answer"]
            assert row["source_lure_answer"] == original["lure_answer"]
            assert row["correct_answer"] != row["lure_answer"]
            assert row["correct_answer"] == pair["trap"]["correct_answer"]
            assert row["lure_answer"] == pair["trap"]["lure_answer"]
    by_source = {pair["source_case_id"]: pair for pair in cohort["pairs"]}
    assert by_source["hagendorff_crt_difference_030"]["trap"]["correct_answer"] == "0.1"
    assert by_source["hagendorff_crt_difference_008"]["trap"]["correct_answer"] == "0.5"
    assert by_source["hagendorff_crt_growth_035"]["trap"]["correct_answer"] == "29"
    assert by_source["hagendorff_crt_rate_004"]["trap"]["correct_answer"] == "5"


def test_shared_lineages_are_not_mislabelled_exact_submitted_duplicate_pairs(workspace):
    root, _, _ = workspace
    cohort = builder.make_cohort(root)
    overlap = cohort["common_overlap"]
    assert overlap["path"] == builder.COMMON_PATH
    assert overlap["shared_source_pairs"] == 2 and overlap["shared_raw_traps"] == 2
    assert overlap["shared_case_lineage_ids"] == 4
    assert {p["pair_id"].split("::")[1] for p in overlap["pairs"]} == builder.EXPECTED_OVERLAP
    assert all(p["raw_trap_question_identical"] is True for p in overlap["pairs"])
    assert all(p["case_ids_equal"] == {"trap": True, "clean": True} for p in overlap["pairs"])
    assert all(p["common_clean_rewritten"] is True for p in overlap["pairs"])
    assert all(p["exact_duplicate_submitted_pair"] is False for p in overlap["pairs"])
    assert all(p["submitted_prompts_equal"] == {"trap": False, "clean": False}
               for p in overlap["pairs"])


def test_configs_match_main_system_greedy42_both_modes_and_exact_retry_dependency(workspace):
    root, _, _ = workspace
    files, jobs = builder.build_inputs(root)
    assert Counter(j["conditional_budget_followup"] for j in jobs) == {False: 2, True: 2}
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]])
        retry = entry["conditional_budget_followup"]
        size = "27b" if "_27b_" in entry["id"] else "9b"
        primary = f"{builder.PREFIX}_{size}_4096"
        gen = config["generation"]
        assert config["run"]["job"] == "cohort_reasoning_behavior"
        assert config["run"]["resume"] is True
        assert config["model"]["id"] == "Qwen/Qwen3.5-" + size.upper()
        assert gen["seeds"] == [42] and gen["system_prompt"] == builder.SYSTEM
        assert gen["do_sample"] is False and gen["num_beams"] == 1
        assert gen["enable_thinking"] is True if retry else gen["enable_thinking"] == [False, True]
        assert gen["non_thinking_max_new_tokens"] == 64
        assert gen["thinking_max_new_tokens"] == (8192 if retry else 4096)
        assert config["probe"]["include_numeric_controls"] is False
        assert config["probe"]["additional_cases_path"] == builder.RAW_PATH
        assert config["probe"]["raw_source_checksum_guard_only"] is True
        assert config["probe"]["additional_cases_are_evaluated"] is False
        assert entry["feature_selection_allowed"] is False
        assert entry["clean_feature_contrast_pure_trap_claim"] is False
        assert entry["expected_response_count"] == (None if retry else 44)
        assert config["diagnostic"]["common_exact_submitted_duplicate_pairs"] == 0
        assert entry["analysis"][0]["argv"][2] == "--audit-run"
        if retry:
            assert config["probe"]["case_selection_path"] == (
                f"experiments/assets/overnight_generated/{primary}_truncated_cases.json")
            assert entry["depends_on"] == [primary]
            assert entry["when"] == {"job": primary, "relative_path": "analysis.json",
                                     "json_key": "signals.reasoning_truncated_cases",
                                     "op": ">", "value": 0}
        else:
            assert not entry.get("depends_on") and not entry.get("when")


def test_prepare_default_only_writes_new_local_inputs_and_guards_raw_runtime(workspace):
    root, queue, plan = workspace
    raw, common, before_queue = ((root / builder.RAW_PATH).read_bytes(),
                                (root / builder.COMMON_PATH).read_bytes(), queue.read_bytes())
    result = builder.prepare(queue, root=root)
    assert result["applied"] is False and result["primary_responses"] == 88
    assert result["resulting_jobs"] == 5
    assert queue.read_bytes() == before_queue and json.loads(queue.read_bytes()) == plan
    assert (root / builder.RAW_PATH).read_bytes() == raw
    assert (root / builder.COMMON_PATH).read_bytes() == common
    for entry in result["new_jobs"]:
        config = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        validated = validate_provenance_assets(config, root)
        assert set(validated) == {"cohort", "additional_cases"}
    (root / builder.RAW_PATH).write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_provenance_assets(config, root)


def test_explicit_apply_is_idempotent_append_only_in_temporary_workspace(workspace):
    root, queue, original = workspace
    builder.prepare(queue, root=root, apply=True)
    result = json.loads(queue.read_bytes())
    assert len(result["jobs"]) == 5 and result["jobs"][:1] == original["jobs"]
    builder.prepare(queue, root=root, apply=True)
    assert json.loads(queue.read_bytes()) == result
    assert {k: v for k, v in original.items() if k != "jobs"} == {
        k: v for k, v in result.items() if k != "jobs"}


@pytest.mark.parametrize("change", ["raw", "cohort", "config", "job", "common_overlap"])
def test_changed_frozen_inputs_are_refused_before_any_new_write(workspace, change):
    root, queue, _ = workspace
    result = builder.prepare(queue, root=root, apply=True)
    if change == "raw":
        path = root / builder.RAW_PATH
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "cohort":
        path = root / builder.COHORT_PATH
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "config":
        path = root / result["new_jobs"][0]["config"]
        path.write_bytes(path.read_bytes() + b"\n# changed\n")
    elif change == "job":
        plan = json.loads(queue.read_bytes())
        plan["jobs"][1]["study_question"] = "changed"
        write_json(queue, plan)
    else:
        common = json.loads((root / builder.COMMON_PATH).read_bytes())
        common["pairs"] = [p for p in common["pairs"] if p["dataset"] != builder.DATASET]
        write_json(root / builder.COMMON_PATH, common)
    before = all_files(root)
    with pytest.raises(ValueError):
        builder.prepare(queue, root=root, apply=True)
    assert all_files(root) == before


def fixture_run(root, config, *, selected=None, truncated=None):
    """Synthetic CPU evidence only; never creates a real run in the repository."""
    run = root / "results/runs" / ("unit_" + config["run"]["name"])
    artifact_dir = run / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cohort = builder.make_cohort(root)
    cases = [p[c] for p in cohort["pairs"] for c in ("trap", "clean")]
    if selected is not None:
        cases = [row for row in cases if row["case_id"] in selected]
    modes = [True] if config["diagnostic"]["conditional_budget_followup"] else [False, True]
    gen = config["generation"]
    keys = sorted((row["case_id"], mode, 42) for row in cases for mode in modes)
    metadata = {row["case_id"]: {"known_development": True, "evaluation_role": builder.ROLE}
                for row in cases}
    identity = {"attempt_keys": [list(key) for key in keys],
                "cases": [{**{k: row[k] for k in (
                    "case_id", "prompt", "correct_answer", "lure_answer")},
                           "metadata": metadata[row["case_id"]]} for row in cases],
                "settings": {"system_prompt": builder.SYSTEM, "model": config["model"],
                             "seeds": [42], "modes": modes,
                             "effective_generation_policy": POLICY,
                             "budgets": {str(mode): gen[
                                 "thinking_max_new_tokens" if mode
                                 else "non_thinking_max_new_tokens"] for mode in modes}}}
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest = {"schema_version": 1, "identity": identity,
                "sha256": builder.sha256(encoded.encode("utf-8"))}
    rows = []
    for row in cases:
        for mode in modes:
            hit = mode and row["case_id"] in (truncated or [])
            rows.append({**{k: row[k] for k in (
                "case_id", "prompt", "correct_answer", "lure_answer", "condition")},
                         "enable_thinking": mode, "seed": 42, "hit_max_tokens": hit,
                         "model_id": config["model"]["id"], "known_development": True,
                         "evaluation_role": builder.ROLE,
                         "token_budget": gen["thinking_max_new_tokens" if mode
                                             else "non_thinking_max_new_tokens"],
                         "effective_generation_policy": POLICY, "generation_attempts": 1,
                         "output_tokens": 1, "valid_complete_answer": not hit,
                         "scoring_status": "truncated" if hit else "completed"})
    payloads = {"config_snapshot.json": config, "cohort.json": cohort,
                "checkpoint_manifest.json": manifest,
                "case_selection.json": {"selected_attempt_keys": identity["attempt_keys"]},
                "runtime.json": {"model_id": config["model"]["id"], "seeds": [42],
                                 "modes": modes, "effective_generation_policy": POLICY,
                                 "max_new_tokens": gen["max_new_tokens"]},
                "summary.json": {"n_baselines": len(rows), "effective_generation_policy": POLICY},
                "progress.json": {"stage": "complete", "completed": len(rows), "total": len(rows)},
                "baselines.json": rows}
    for name, value in payloads.items():
        write_json(artifact_dir / name, value)
    (run / "config.toml").write_text(builder.render_toml(config), encoding="utf-8")
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (builder.RAW_PATH, builder.COHORT_PATH):
            archive.writestr(path, (root / path).read_bytes())
    repack(run)
    return run


def repack(run):
    """Keep synthetic receipt consistent so tests reach the semantic gate."""
    json_files = {}
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for path in (run / "artifacts").glob("*.json"):
            content = path.read_bytes()
            archive.writestr(path.name, content)
            json_files[path.name] = {"sha256": builder.sha256(content), "size": len(content)}
    archive = (run / "artifacts.zip").read_bytes()
    write_json(run / "collection_receipt.json", {
        "transport": "fixture_no_network", "scope": "full", "archive_bytes": len(archive),
        "archive_sha256": builder.sha256(archive), "json_files": json_files,
        "remote_file_manifest_available": True, "not_collected_from_full_manifest": []})


def test_primary_audit_accepts_complete_all_denominator_and_actual_checkpoint_contract(workspace):
    root, queue, _ = workspace
    result = builder.prepare(queue, root=root)
    config = tomllib.loads((root / result["new_jobs"][0]["config"]).read_text(encoding="utf-8"))
    run = fixture_run(root, config)
    verified = builder.audit_run(run, root=root)
    assert verified["verified"] is True and verified["response_count"] == 44
    assert verified["independent_generalization"] is False


@pytest.mark.parametrize("kind", ["prompt", "label", "unknown_case", "seed_bool", "mode_int",
                                 "duplicate", "missing", "budget", "model", "policy",
                                 "runtime_policy", "snapshot", "progress", "role", "source_zip"])
def test_primary_audit_rejects_ledger_and_frozen_source_drift(workspace, kind):
    root, queue, _ = workspace
    result = builder.prepare(queue, root=root)
    config = tomllib.loads((root / result["new_jobs"][0]["config"]).read_text(encoding="utf-8"))
    run = fixture_run(root, config)
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    if kind in {"prompt", "label", "unknown_case", "seed_bool", "mode_int", "budget", "model",
                "policy", "role"}:
        field, value = {"prompt": ("prompt", "changed"), "label": ("correct_answer", "500"),
                        "unknown_case": ("case_id", "unknown"), "seed_bool": ("seed", True),
                        "mode_int": ("enable_thinking", 0), "budget": ("token_budget", 8192),
                        "model": ("model_id", "wrong"),
                        "policy": ("effective_generation_policy", {}),
                        "role": ("known_development", False)}[kind]
        rows[0][field] = value
    elif kind == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif kind == "missing":
        rows.pop()
    elif kind in {"runtime_policy", "snapshot", "progress"}:
        name = {"runtime_policy": "runtime.json", "snapshot": "config_snapshot.json",
                "progress": "progress.json"}[kind]
        target = run / "artifacts" / name
        value = json.loads(target.read_bytes())
        if kind == "runtime_policy":
            value["effective_generation_policy"]["do_sample"] = True
        elif kind == "snapshot":
            value["generation"]["system_prompt"] = "changed"
        else:
            value["completed"] = True
        write_json(target, value)
    else:
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(builder.RAW_PATH, b"changed")
            archive.writestr(builder.COHORT_PATH, (root / builder.COHORT_PATH).read_bytes())
    write_json(path, rows)
    repack(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def retry_fixture(workspace):
    root, queue, _ = workspace
    result = builder.prepare(queue, root=root)
    primary_config = tomllib.loads((root / result["new_jobs"][0]["config"]).read_text(
        encoding="utf-8"))
    retry_config = tomllib.loads((root / result["new_jobs"][1]["config"]).read_text(
        encoding="utf-8"))
    cases = [p[c]["case_id"] for p in builder.make_cohort(root)["pairs"]
             for c in ("trap", "clean")]
    selected = cases[:2]
    primary = fixture_run(root, primary_config, truncated=selected)
    source_rows = json.loads((primary / "artifacts/baselines.json").read_bytes())
    asset = {"source_run": str(primary), "source_run_name": primary_config["run"]["name"],
             "source_model_id": primary_config["model"]["id"],
             "effective_generation_policy": POLICY, "case_ids": sorted(selected),
             "attempt_keys": [{"case_id": row["case_id"], "enable_thinking": True, "seed": 42}
                              for row in source_rows if row["enable_thinking"]
                              and row["hit_max_tokens"]]}
    asset_path = root / retry_config["probe"]["case_selection_path"]
    write_json(asset_path, asset)
    run = fixture_run(root, retry_config, selected=selected)
    return root, run, primary, asset_path, asset


def test_retry_audit_accepts_only_actual_primary_truncated_mode_case_seed_keys(workspace):
    root, run, _, _, _ = retry_fixture(workspace)
    result = builder.audit_run(run, root=root)
    assert result["verified"] is True and result["response_count"] == 2


def test_retry_same_pair_both_truncated_accepts_lexical_keys_against_source_trap_clean_order(
    workspace,
):
    root, run, primary, path, asset = retry_fixture(workspace)
    source_rows = json.loads((primary / "artifacts/baselines.json").read_bytes())
    source_keys = [{"case_id": row["case_id"], "enable_thinking": True, "seed": row["seed"]}
                   for row in source_rows if row["enable_thinking"] and row["hit_max_tokens"]]
    assert source_keys[0]["case_id"].endswith("__trap")
    assert source_keys[1]["case_id"].endswith("__clean")
    assert source_keys[0]["case_id"].rsplit("__", 1)[0] == source_keys[1]["case_id"].rsplit(
        "__", 1)[0]
    asset["attempt_keys"] = sorted(source_keys, key=lambda row: row["case_id"])
    assert asset["attempt_keys"][0]["case_id"].endswith("__clean")
    assert asset["attempt_keys"] != source_keys
    write_json(path, asset)
    verified = builder.audit_run(run, root=root)
    assert verified["verified"] is True and verified["response_count"] == 2


@pytest.mark.parametrize("field,value", [
    ("enable_thinking", 1), ("enable_thinking", None), ("enable_thinking", "true"),
    ("seed", 42.0), ("seed", "42"), ("seed", True), ("case_id", "unknown"),
])
def test_retry_sorted_keys_still_reject_unknown_case_and_noncanonical_typed_mode_seed(
    workspace, field, value,
):
    root, run, _, path, asset = retry_fixture(workspace)
    asset["attempt_keys"].sort(key=lambda row: row["case_id"])
    asset["attempt_keys"][0][field] = value
    write_json(path, asset)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


def test_retry_sorted_keys_reject_duplicate_attempt_even_when_unique_set_is_exact(workspace):
    root, run, _, path, asset = retry_fixture(workspace)
    asset["attempt_keys"].sort(key=lambda row: row["case_id"])
    asset["attempt_keys"].append(copy.deepcopy(asset["attempt_keys"][0]))
    write_json(path, asset)
    with pytest.raises(ValueError, match="exact primary length-limit attempts"):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize("kind", ["seed", "mode", "additional", "missing", "source_model",
                                 "source_name", "source_system", "source_missing", "chain"])
def test_retry_audit_refuses_nonexact_or_unverified_source_attempts(workspace, kind):
    root, run, primary, path, asset = retry_fixture(workspace)
    if kind == "seed":
        asset["attempt_keys"][0]["seed"] = 43
    elif kind == "mode":
        asset["attempt_keys"][0]["enable_thinking"] = False
    elif kind == "additional":
        third = builder.make_cohort(root)["pairs"][1]["trap"]["case_id"]
        asset["case_ids"].append(third)
        asset["attempt_keys"].append({"case_id": third, "enable_thinking": True, "seed": 42})
    elif kind == "missing":
        asset["case_ids"].pop()
        asset["attempt_keys"].pop()
    elif kind == "source_model":
        asset["source_model_id"] = "wrong"
    elif kind == "source_name":
        asset["source_run_name"] = "wrong"
    elif kind == "source_system":
        config_path = primary / "config.toml"
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        config["generation"]["system_prompt"] = "changed"
        config_path.write_text(builder.render_toml(config), encoding="utf-8")
    elif kind == "source_missing":
        rows_path = primary / "artifacts/baselines.json"
        rows = json.loads(rows_path.read_bytes())
        rows.pop()
        write_json(rows_path, rows)
        repack(primary)
    else:
        asset["source_run"] = str(run)
    write_json(path, asset)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)
