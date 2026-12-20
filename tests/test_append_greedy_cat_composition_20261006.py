from __future__ import annotations

import copy
import json
import math
import tomllib
import zipfile

import pytest

from scripts import append_greedy_cat_composition_20261006 as builder
from scripts import append_greedy_cat_question_cross_20261006 as cross


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    raw = (cross.ROOT / cross.ASSET_PATH).read_bytes()
    asset = json.loads(raw)
    path = tmp_path / cross.ASSET_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    full = json.loads((cross.ROOT / cross.source.BANK55).read_bytes())["selections"]["cat24"]
    members = [row["feature_id"] for row in full["members"]]
    candidates = [fid for fid in members if fid in {80014, 35159, 22431}]
    bridge = [{**row, "condition": row["source_condition"]} for row in asset["cases"]
              if row["report_scope"] == "source_bridge2"]
    proof = {"source_job_id": cross.source.SOURCE55,
             "source_archive_sha256": "a" * 64, "source_config_sha256": "b" * 64,
             "source_target_system_prompt_identical": True}
    evidence = {
        "candidate_ids": candidates, "member_ids": members,
        "runs": [{"run": run, "source_run_directory": run,
                  "archive_sha256": str(index + 1) * 64,
                  "config_sha256": str(index + 4) * 64}
                 for index, run in enumerate(builder.LEGACY_RUNS)],
        "cat_case_id": bridge[0]["case_id"],
        "single_alpha1": [{"feature_id": fid, "raw_text": "50"} for fid in members],
        "loo_alpha1": [{"feature_id": fid, "raw_text": "50" if fid in candidates else "0"}
                       for fid in members],
        "source_system_prompt": cross.SYSTEM.replace(" in the final answer.", "."),
        "source_target_system_prompt_identical": False,
    }
    monkeypatch.setattr(cross, "source55_data", lambda *args: (full, bridge, proof))
    monkeypatch.setattr(builder, "legacy_evidence", lambda *args: copy.deepcopy(evidence))
    config_path = tmp_path / "experiments/configs/source.toml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text('[run]\nname="source"\n', encoding="utf-8")
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "loo-test",
            "sessions": ["loo-test-a"],
            "jobs": [{"id": cross.source.SOURCE55,
                      "config": "experiments/configs/source.toml"}]}
    state = {"deadline": plan["deadline"], "jobs": {cross.source.SOURCE55: {
        "status": "succeeded", "config": "experiments/configs/source.toml",
        "run_dir": "results/runs/source", "finished_at": "2026-10-06T01:00:00Z",
        "fingerprint": cross.fingerprint(plan["jobs"][0]),
    }}}
    parent_files, parent_jobs = cross.build_inputs(tmp_path, plan, state)
    for relative, content in parent_files.items():
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    parent = next(entry for entry in parent_jobs if entry["operation"] == "suppress")
    plan["jobs"].append(parent)
    state["jobs"][builder.PARENT_ID] = {"status": "pending"}
    return tmp_path, plan, state, full, evidence, raw


def test_pure_assembly_retains_fixed48_bytes_and_no_parent_results_selection(workspace):
    root, plan, state, _, _, raw = workspace
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*")
              if path.is_file()}
    files, jobs = builder.build_inputs(root, plan, state)
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*")
                      if path.is_file()}
    assert (root / cross.ASSET_PATH).read_bytes() == raw
    assert cross.ASSET_PATH not in files
    assert len(jobs) == 1
    entry = jobs[0]
    assert entry["evaluation_role"] == "posthoc_development_protocol_matched_loo"
    assert entry["independent_generalization"] is False
    assert entry.get("feature_selection_allowed", False) is False
    assert entry["expected_total_cases"] == 48
    assert entry["expected_main_case_arms"] == 288
    # The full24 parent is registered but pending. Its nonexistent outcomes must
    # not be used to choose successful conditions/features.
    assert all("cat_question_cross" not in dep for dep in entry["depends_on"])
    cfg = tomllib.loads(files[entry["config"]].decode())
    assert cfg["generation"] == {
        "do_sample": False, "num_beams": 1, "seeds": [42],
        "max_new_tokens": 64, "system_prompt": cross.SYSTEM,
    }
    assert cfg["sae"]["operation"] == "suppress"
    assert cfg["sae"]["fractions"] == [.5, 1.0]
    assert len(set(cfg["sae"]["random_seeds"])) == 3
    assert cfg["probe"]["cohort_path"] == cfg["probe"]["additional_cases_path"] == cross.ASSET_PATH
    assert cfg["probe"]["include_numeric_controls"] is False
    assert cfg["probe"]["evaluation_role"] == entry["evaluation_role"]
    assert cfg["provenance"]["cohort_sha256"] == cross.sha256(raw)
    assert cfg["provenance"]["additional_cases_sha256"] == cross.sha256(raw)


def test_three_banks_are_only_prespecified_single_exclusions_preserving_member_metadata(workspace):
    root, plan, state, full, evidence, _ = workspace
    original = copy.deepcopy(full)
    files, jobs = builder.build_inputs(root, plan, state)
    cfg = tomllib.loads(files[jobs[0]["config"]].decode())
    bank = json.loads(files[cfg["sae"]["feature_bank_path"]])
    selections = bank["selections"]
    assert set(selections) == {f"cat24__leave_out_{fid}" for fid in evidence["candidate_ids"]}
    assert bank["model_id"] == cross.source.MODEL and bank["layer"] == 55
    assert bank["sae_repo_id"] == cross.source.SAE_REPO
    for fid in evidence["candidate_ids"]:
        key = f"cat24__leave_out_{fid}"
        assert selections[key]["source_type"] == key
        assert selections[key]["members"] == [m for m in full["members"] if m["feature_id"] != fid]
        assert len(selections[key]["members"]) == 23
    assert full == original


def test_existing_asset_changed_recipe_or_bytes_is_rejected(workspace):
    root, plan, state, *_, raw = workspace
    path = root / cross.ASSET_PATH
    data = json.loads(raw)
    data["cases"][0]["correct_answer"] = "37"
    path.write_bytes(cross.json_bytes(data))
    with pytest.raises(ValueError):
        builder.build_inputs(root, plan, state)


def test_append_only_idempotent_and_different_bank_definition_rejected(workspace):
    root, plan, state, *_ = workspace
    _, jobs = builder.build_inputs(root, plan, state)
    extended = cross.append_only(plan, jobs)
    assert extended["jobs"][:len(plan["jobs"])] == plan["jobs"]
    assert cross.append_only(extended, jobs) == extended
    changed = copy.deepcopy(jobs)
    changed[0]["expected_main_case_arms"] -= 1
    with pytest.raises(ValueError):
        cross.append_only(extended, changed)


def target_loo_ledger(root, files, entry, raw):
    # Reuse the independently checked single-bank fixture, then expand only its
    # arm ledger into the exact three named frozen banks. No model/GPU calls.
    from test_append_greedy_cat_question_cross_20261006 import target_ledger

    seed_files = {**files, cross.ASSET_PATH: raw,
                  cross.BANK_PATH: (root / cross.BANK_PATH).read_bytes()}
    run, values, sync = target_ledger(root, seed_files, entry)
    config = tomllib.loads(files[entry["config"]].decode())
    bank = json.loads(files[config["sae"]["feature_bank_path"]])
    single_rows = copy.deepcopy(values["responses.json"])
    single_audits = copy.deepcopy(values["random_active_audit.json"])
    identity = [r for r in single_rows if r["arm"] == "self"]
    values["responses.json"] = identity + [
        {**copy.deepcopy(row), "source_type": name}
        for name in bank["selections"] for row in single_rows if row["arm"] != "self"
    ]
    values["random_active_audit.json"] = [
        {**copy.deepcopy(audit), "source_type": name}
        for name in bank["selections"] for audit in single_audits
    ]
    values["selected_features.json"] = bank["selections"]
    values["feature_bank_source.json"] = {"path": config["sae"]["feature_bank_path"], "bank": bank}
    values["cohort.json"]["evaluation_role"] = builder.ROLE
    for row in values["baselines.json"] + values["responses.json"]:
        row["evaluation_role"] = builder.ROLE
    rows = values["responses.json"]
    reused = sum(r["generation_reused_noop"] for r in rows)
    values["summary.json"].update(
        selections=bank["selections"], evaluation_role=builder.ROLE,
        n_interventions=len(rows), n_generated_interventions=len(rows) - reused,
        n_noop_reused=reused)
    values["progress.json"].update(completed=288, total=288, n_responses=len(rows))
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative, content in {**files, cross.ASSET_PATH: raw}.items():
            archive.writestr(relative, content)
    sync()
    return run, values, sync


def test_complete_loo_audit_all288_main_arms_with_parent_pending(workspace):
    root, plan, state, *_, raw = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, _, _ = target_loo_ledger(root, files, jobs[0], raw)
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*")
              if path.is_file()}
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert proof["status"] == "passed" and proof["cases"] == 48
    assert proof["main_case_arms"] == 288 and proof["random_active_attempts"] == 864
    assert proof["random_active_matched"] == 288
    assert proof["random_active_unavailable"] == 576
    assert proof["matched_full24_parent"]["status"] == "unavailable"
    assert proof["source_legacy_target_MAIN_system_change"] is True
    assert proof["independent_generalization"] is False
    assert proof["minimal_causal_set_claim"] is False
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*")
                      if path.is_file()}


@pytest.mark.parametrize("mutation", ["missing_bank", "missing_main", "bank_rerank",
                                     "wrong_SYS", "raw_format", "RA_count", "RD_norm",
                                     "unmatched_receipt", "source_archive"])
def test_loo_target_audit_rejects_recipe_or_matrix_drift(workspace, mutation):
    root, plan, state, *_, raw = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, sync = target_loo_ledger(root, files, jobs[0], raw)
    rows = values["responses.json"]
    main = next(r for r in rows if r["arm"] == "suppress")
    if mutation == "missing_bank":
        name = main["source_type"]
        values["responses.json"] = [r for r in rows if r["source_type"] != name]
    elif mutation == "missing_main":
        rows.remove(main)
    elif mutation == "bank_rerank":
        (root / builder.BANK_PATH).write_bytes(b"{}")
    elif mutation == "wrong_SYS":
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        config["generation"]["system_prompt"] = builder.LEGACY_SYSTEM
        (run / "config.toml").write_text(cross.render_toml(config), encoding="utf-8")
    elif mutation == "raw_format":
        main["raw_text"] = "The answer is 0"
    elif mutation == "RA_count":
        next(r for r in rows if r["arm"].startswith("random_active"))["active_feature_count"] = 23
    elif mutation == "RD_norm":
        next(r for r in rows if r["arm"].startswith("random_direction"))["edit_l2"] = 100.0
    elif mutation == "unmatched_receipt":
        values["random_active_audit.json"].pop()
    else:
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for relative, content in {**files, cross.ASSET_PATH: b"{}"}.items():
                archive.writestr(relative, content)
    sync()
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan=plan, state=state)


def test_output_protocol_and_truncation_failures_remain_in_denominator(workspace):
    root, plan, state, *_, raw = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, sync = target_loo_ledger(root, files, jobs[0], raw)
    main = [r for r in values["responses.json"] if r["arm"] == "suppress"]
    main[0]["thinking_protocol_ok"] = False
    main[1].update(hit_max_tokens=True, valid_complete_answer=False,
                   answer_label="truncated", output_tokens=64)
    sync()
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert proof["cases"] == 48 and proof["main_case_arms"] == 288
    assert proof["intervention_protocol_failures"] == 1
    assert proof["intervention_truncated"] == 1


def test_deferred_pairs_triple_complement_are_design_only_not_active_banks(workspace):
    root, plan, state, full, evidence, _ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    audit = json.loads(files[builder.AUDIT_PATH])
    deferred = audit["deferred_composition_design"]
    assert deferred["implementation_state"] == "design_only_not_queued"
    assert deferred["minimal_causal_set_claim"] is False
    assert len(deferred["recipes"]) == 5
    assert set(deferred["recipes"]["candidate_triple"]) == set(evidence["candidate_ids"])
    assert len(deferred["recipes"]["complement21"]) == 21
    cfg = tomllib.loads(files[jobs[0]["config"]].decode())
    assert cfg["diagnostic"]["pair_triple_complement_execution_allowed"] is False
    assert cfg["diagnostic"]["composition_and_norm_confounded"] is True
    assert cfg["provenance"]["new_MAIN_LOO_source_claim"] is False
    assert cfg["provenance"]["minimal_causal_set_claim"] is False


@pytest.fixture
def legacy_sources(tmp_path):
    """Synthetic full11 ledgers: all24 singles/LOOs, no live result dependency."""
    from test_append_greedy_cat_norm_diagnostic_20261006 import collect

    selection = json.loads((cross.ROOT / cross.source.BANK55).read_bytes())["selections"]["cat24"]
    member_ids = [m["feature_id"] for m in selection["members"]]
    asset = json.loads((cross.ROOT / cross.ASSET_PATH).read_bytes())
    bridge = [{**case, "condition": case["source_condition"],
               "raw_text": "50" if case["source_condition"] == "trap" else "0"}
              for case in asset["cases"] if case["report_scope"] == "source_bridge2"]
    case_ids = [case["case_id"] for case in bridge] + [f"legacy_numeric_{i}" for i in range(9)]
    values_by_run = {}
    for chunk, relative in enumerate(builder.LEGACY_RUNS):
        run = tmp_path / relative
        run.mkdir(parents=True)
        subset = member_ids[chunk * 8:(chunk + 1) * 8]
        selections = {"cat24": copy.deepcopy(selection)} if chunk == 0 else {}
        for fid in subset:
            for kind in ("single", "leave_out"):
                name = f"cat24__{kind}_{fid}"
                selections[name] = {"source_type": name, "members": [copy.deepcopy(m)
                    for m in selection["members"] if (m["feature_id"] == fid
                    if kind == "single" else m["feature_id"] != fid)]}
        bank = {"model_id": cross.source.MODEL, "layer": 55,
                "sae_repo_id": cross.source.SAE_REPO, "selections": selections}
        bank_path = f"experiments/assets/legacy_chunk{chunk}.json"
        path = tmp_path / bank_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(cross.json_bytes(bank))
        cfg = {"run": {"name": f"legacy_source_{chunk}", "job": "sae_type_intervention"},
               "model": {"id": cross.source.MODEL, "layer": 55},
               "sae": {"repo_id": cross.source.SAE_REPO, "feature_bank_path": bank_path,
                       "operation": "suppress", "fractions": [.5, 1.0],
                       "random_seeds": list(cross.RANDOM_SEEDS)},
               "generation": {"system_prompt": builder.LEGACY_SYSTEM, "do_sample": False,
                              "num_beams": 1, "seeds": [42], "max_new_tokens": 64},
               "probe": {"evaluation_role": "development"}}
        policy = cross.generation_execution_policy(cfg["generation"])
        policy.update(model_training=False, min_p=None)
        baselines, rows, audits = [], [], []
        for index, identifier in enumerate(case_ids):
            if index < 2:
                case = bridge[index]
                prompt = case["prompt"].replace("Give one number only.\nAnswer:",
                                               "Answer with a single number.\nAnswer:")
                correct, lure, raw = case["correct_answer"], case["lure_answer"], case["raw_text"]
                condition, group, kind = case["condition"], "already_dead_cat", "premise"
            else:
                prompt, correct, lure, raw = "What is one plus one?\nAnswer:", "2", "3", "2"
                condition, group, kind = "numeric_control", identifier, "numeric_control"
            label = cross.strict_numeric_label(raw, correct, lure)
            base = {"case_id": identifier, "prompt": prompt, "correct_answer": correct,
                    "lure_answer": lure, "raw_text": raw, "answer_label": label,
                    "family": kind, "target_type": kind, "condition": condition,
                    "semantic_group": group, "split": "control", "dataset": "legacy_fixture",
                    "model_id": cross.source.MODEL, "seed": 42, "enable_thinking": False,
                    "mode": "non_thinking", "evaluation_role": "development",
                    "effective_generation_policy": policy, "sae_operation": "suppress",
                    "known_development": True, "thinking_protocol_ok": True,
                    "valid_complete_answer": True, "hit_max_tokens": False,
                    "reasoning_tokens": 0, "input_tokens": 3, "output_tokens": 1,
                    "generation_attempts": 1}
            baselines.append(base)

            def edited(name, arm, fraction, active, norm, answer):
                return {**copy.deepcopy(base), "source_type": name, "arm": arm,
                        "fraction": fraction, "active_features": active,
                        "active_feature_count": len(active), "edit_l2": norm,
                        "raw_text": answer, "answer_label": cross.strict_numeric_label(
                            answer, correct, lure), "baseline_raw_text": raw,
                        "baseline_label": label, "layer": 55, "prefill_patch_count": 1,
                        "generation_reused_noop": False, "control_metadata": {}}

            rows.append(edited("identity", "self", 0.0, [], 0.0, raw))
            for name, bank_selection in selections.items():
                ids = sorted(m["feature_id"] for m in bank_selection["members"])
                for fraction in (.5, 1.0):
                    active = [{"feature_id": fid, "activation": 1.0, "removed": fraction}
                              for fid in ids]
                    answer = raw
                    if index == 0 and fraction == 1.0:
                        if name == "cat24" or (name.startswith("cat24__leave_out_")
                                               and int(name.rsplit("_", 1)[1])
                                               not in builder.EXPECTED_IDS):
                            answer = "0"
                    norm = math.sqrt(len(ids)) * fraction
                    rows.append(edited(name, "suppress", fraction, active, norm, answer))
                    for seed in cross.RANDOM_SEEDS:
                        rows.append(edited(
                            name, f"random_direction_{seed}", fraction, [], norm, raw
                        ))
                        audits.append({"source_type": name, "case_id": identifier,
                                       "fraction": fraction, "seed": seed, "matched": False,
                                       "sae_operation": "suppress",
                                       "reason": "unavailable_fixture"})
        nrows, planned = len(rows), 11 * len(selections) * 2
        values = {"config_snapshot.json": {**cfg, "effective_generation_policy": policy,
                                           "sae_operation": "suppress"},
                  "runtime.json": {"model_id": cross.source.MODEL, "layer_zero_based": 55,
                                   "token_site": "last", "generation_seeds": [42],
                                   "effective_generation_policy": policy,
                                   "sae_operation": "suppress"},
                  "summary.json": {"effective_generation_policy": policy, "layer": 55,
                                   "sae_operation": "suppress", "n_cases": 11, "n_baselines": 11,
                                   "n_interventions": nrows, "n_generated_interventions": nrows,
                                   "n_noop_reused": 0, "identity_mismatches": 0,
                                   "selections": selections,
                                   "selection_mode": "frozen_confirmation"},
                  "progress.json": {"stage": "complete", "completed": planned, "total": planned,
                                    "n_baselines": 11, "n_responses": nrows},
                  "identity_audit.json": {"n": 11, "mismatches": 0, "all_cases_all_seeds": True},
                  "baselines.json": baselines, "responses.json": rows,
                  "original_cohort.json": {}, "cohort.json": {},
                  "selected_features.json": selections,
                  "feature_bank_source.json": {"path": bank_path, "bank": bank},
                  "random_active_audit.json": audits,
                  "sparse_activations.json": {cid: {str(fid): 1.0 for fid in member_ids}
                                              for cid in case_ids},
                  "prompt_token_ids.json": {cid: [11, 12, 13] for cid in case_ids},
                  "artifact_manifest.json": {"run_name": cfg["run"]["name"],
                                             "job": "sae_type_intervention", "job_returncode": 0},
                  "case_selection.json": {"selection": {"case_ids": case_ids},
                                          "selected_case_ids": case_ids},
                  "group_summary.json": {}}
        (run / "config.toml").write_text(cross.render_toml(cfg), encoding="utf-8")
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(bank_path, path.read_bytes())
        collect(run, values)
        values_by_run[run] = values
    return tmp_path, selection, bridge, values_by_run


def test_full_legacy_sources_only_exact_failures_become_candidates(legacy_sources):
    root, selection, bridge, _ = legacy_sources
    proof = builder.legacy_evidence(root, selection, bridge)
    assert proof["candidate_ids"] == [80014, 35159, 22431]
    assert len(proof["single_alpha1"]) == len(proof["loo_alpha1"]) == 24
    assert len(proof["runs"]) == 3
    assert proof["source_target_system_prompt_identical"] is False
    assert proof["source_target_case_prompt_identical"] is False
    assert proof["source_MAIN_answer_instruction_suffix_change"] is True
    assert proof["minimal_causal_set_claim"] is False
    assert proof["global_necessity_claim"] is False


@pytest.mark.parametrize("mutation", ["source_SYS", "missing_single", "unexpected_LOO_result",
                                     "source_protocol", "bank_coordinates", "branch_context"])
def test_legacy_tampered_semantic_or_full_archive_evidence_is_rejected(legacy_sources, mutation):
    from test_append_greedy_cat_norm_diagnostic_20261006 import collect

    root, selection, bridge, inventories = legacy_sources
    run = root / builder.LEGACY_RUNS[0]
    values = inventories[run]
    if mutation == "source_SYS":
        cfg = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        cfg["generation"]["system_prompt"] = cross.SYSTEM
        (run / "config.toml").write_text(cross.render_toml(cfg), encoding="utf-8")
    elif mutation == "bank_coordinates":
        path = root / values["feature_bank_source.json"]["path"]
        bank = json.loads(path.read_bytes())
        bank["layer"] = 47
        path.write_bytes(cross.json_bytes(bank))
    elif mutation == "branch_context":
        values = inventories[root / builder.LEGACY_RUNS[1]]
        values["baselines.json"][0]["semantic_group"] = "another_family"
        collect(root / builder.LEGACY_RUNS[1], values)
    else:
        row = next(r for r in values["responses.json"]
                   if r["source_type"] == "cat24__leave_out_80014"
                   and r["condition"] == "trap" and r["fraction"] == 1.0
                   and r["arm"] == "suppress")
        if mutation == "missing_single":
            single = next(r for r in values["responses.json"]
                          if r["source_type"] == "cat24__single_80014"
                          and r["fraction"] == 1.0 and r["arm"] == "suppress")
            values["responses.json"].remove(single)
        elif mutation == "unexpected_LOO_result":
            row["raw_text"], row["answer_label"] = "0", "correct"
        else:
            row["thinking_protocol_ok"] = False
        collect(run, values)
    with pytest.raises(ValueError):
        builder.legacy_evidence(root, selection, bridge)
