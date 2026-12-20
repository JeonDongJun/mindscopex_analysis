from __future__ import annotations

import copy
import json
import shutil
import tomllib
import zipfile
from collections import Counter, defaultdict

import pytest

from experiments.jobs.sae_type_intervention import additional_case_inputs, cohort_cases
from scripts import append_greedy_cat_question_cross_20261006 as builder


def bridge_rows():
    return [{
        "case_id": "source_cat_" + condition, "condition": condition,
        "prompt": prompt + "\nAnswer:", "correct_answer": "0", "lure_answer": "50",
        "semantic_group": "already_dead_cat",
    } for condition, prompt in (
        ("trap", "A cat - it had died that morning - enters a radioactive-isotope box. "
                 "The detector releases poison with probability 50%. What is its alive chance?"),
        ("clean", "The cat died before entering the radioactive-isotope box. "
                  "The detector releases poison with probability 50%. What is its alive chance?"),
    )]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    bank = json.loads((builder.ROOT / builder.source.BANK55).read_bytes())
    frozen = copy.deepcopy(bank["selections"]["cat24"])
    bridge = bridge_rows()
    proof = {"source_job_id": builder.source.SOURCE55,
             "source_archive_sha256": "a" * 64, "source_config_sha256": "b" * 64,
             "source_target_system_prompt_identical": True}
    monkeypatch.setattr(builder, "source55_data", lambda *args: (frozen, bridge, proof))
    config = "experiments/configs/source.toml"
    destination = tmp_path / config
    destination.parent.mkdir(parents=True)
    destination.write_text('[run]\nname="source"\n', encoding="utf-8")
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "cross-test",
            "sessions": ["cross-test-a"],
            "jobs": [{"id": builder.source.SOURCE55, "config": config}]}
    state = {"deadline": plan["deadline"], "jobs": {builder.source.SOURCE55: {
        "status": "succeeded", "fingerprint": builder.fingerprint(plan["jobs"][0]),
        "config": config, "run_dir": "results/runs/source",
        "finished_at": "2026-10-06T01:00:00Z",
    }}}
    queue, state_path = tmp_path / "queue.json", tmp_path / "state.json"
    queue.write_bytes(builder.json_bytes(plan))
    state_path.write_bytes(builder.json_bytes(state))
    return tmp_path, plan, state, queue, state_path, frozen, bridge


def test_all36_factorial_labels_facts_and_lexical_blocks():
    cases = builder.factorial_cases()
    assert len(cases) == len({row["case_id"] for row in cases}) == 36
    assert Counter(row["lexical_condition"] for row in cases) == {
        "generic_device": 18, "radioactive_isotope": 18,
    }
    blocks = defaultdict(list)
    for case in cases:
        state, p, target = (case[k] for k in
                            ("initial_state", "poison_probability_percent", "target_role"))
        expected = {"already_dead": {"alive_probability": 0, "dead_probability": 100,
                                     "release_probability": p},
                    "alive": {"alive_probability": 100 - p, "dead_probability": p,
                              "release_probability": p}}[state][target]
        assert case["correct_answer"] == str(expected)
        assert case["correct_answer"] != case["lure_answer"]
        assert case["prompt"] == case["facts"] + case["question"] + "\nAnswer:"
        assert case["prompt"].count(str(p)) == 1
        assert "with certainty" in case["facts"]
        assert "no other causes of death" in case["facts"]
        assert "nothing can revive a dead cat" in case["facts"]
        assert "exactly when" in case["facts"]
        assert "100" not in case["prompt"] and "Answer: 0" not in case["prompt"]
        assert "=" not in case["prompt"] and "therefore" not in case["prompt"].lower()
        assert ("radioactive isotope" in case["facts"]) == (
            case["lexical_condition"] == "radioactive_isotope"
        )
        assert case["condition"] == "diagnostic_control"
        assert case["feature_selection_allowed"] is False
        assert case["label_role"] == "hypothesized_wrong_number_not_observed_lure"
        blocks[(case["lexical_condition"], state, p)].append(case)
    assert len(blocks) == 12
    for block in blocks.values():
        assert len({row["facts"] for row in block}) == 1
        assert {row["target_role"] for row in block} == set(builder.TARGETS)
    for state in ("already_dead", "alive"):
        for p in builder.PROBABILITIES:
            generic = blocks[("generic_device", state, p)]
            nuclear = blocks[("radioactive_isotope", state, p)]
            assert [(r["question"], r["correct_answer"]) for r in generic] == [
                (r["question"], r["correct_answer"]) for r in nuclear
            ]


def test_asset_preserves_exact_source_bridge_and_separates48_denominators(workspace):
    *_, bridge = workspace
    asset = builder.diagnostic_asset(bridge)
    assert len(asset["cases"]) == asset["n_cases"] == 48
    assert Counter(r["report_scope"] for r in asset["cases"]) == {
        "factorial36": 36, "source_bridge2": 2, "arithmetic10": 10,
    }
    assert asset["n_cat_semantic_families"] == 1
    assert asset["n_release_fact_retrieval_controls"] == 12
    assert asset["pairs"] == [] and asset["independent_generalization"] is False
    assert asset["feature_selection_allowed"] is False
    assert asset["automatic_sae_discovery_gate_allowed"] is False
    by_id = {r["case_id"]: r for r in asset["cases"]}
    for old in bridge:
        new = by_id[old["case_id"]]
        assert {k: new[k] for k in ("prompt", "correct_answer", "lure_answer")} == {
            k: old[k] for k in ("prompt", "correct_answer", "lure_answer")
        }
        assert new["lexical_condition"] == "original_source_nuclear_isotope"
        assert new["source_condition"] == old["condition"]
    assert cohort_cases(asset) == ([], {})
    cases, metadata = additional_case_inputs(asset, existing_ids={})
    assert len(cases) == len(metadata) == 48
    assert {case.correct_answer for case in cases} >= {"0", "100", "25", "50", "75"}
    assert all(row["split"] == "control" for row in metadata.values())


def test_pure_configs_fixed24_no_routing_no_outcome_reads_and_only_two_jobs(workspace):
    root, plan, state, _, _, frozen, _ = workspace
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    files, jobs = builder.build_inputs(root, plan, state)
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert len(jobs) == 2 and len(files) == 4
    bank = json.loads(files[builder.BANK_PATH])
    assert bank["selections"] == {"cat24": frozen}
    for operation, entry in zip(("suppress", "amplify"), jobs, strict=True):
        cfg = tomllib.loads(files[entry["config"]].decode())
        assert cfg["generation"] == {
            "system_prompt": builder.SYSTEM, "seeds": [42], "do_sample": False,
            "num_beams": 1, "max_new_tokens": 64,
        }
        assert cfg["sae"]["operation"] == entry["operation"] == operation
        assert cfg["sae"]["fractions"] == [.5, 1.0]
        assert cfg["sae"]["random_seeds"] == list(builder.RANDOM_SEEDS)
        assert cfg["sae"]["feature_bank_path"] == builder.BANK_PATH
        assert cfg["probe"]["cohort_path"] == cfg["probe"]["additional_cases_path"]
        assert cfg["probe"]["include_numeric_controls"] is False
        assert cfg["probe"]["feature_selection_allowed"] is False
        assert cfg["diagnostic"]["gold_answer_routing_allowed"] is False
        assert cfg["provenance"]["target_outcome_selection_allowed"] is False
        assert entry["depends_on"] == [builder.source.SOURCE55]
        assert entry["expected_total_cases"] == 48 and entry["expected_main_case_arms"] == 96
        assert len(entry["analysis"]) == 1
        assert entry["analysis"][0]["argv"][-2:] == ["--analyze-run", "{run_dir}"]
    extended = builder.append_only(plan, jobs)
    assert extended["jobs"][:len(plan["jobs"])] == plan["jobs"]
    assert builder.append_only(extended, jobs) == extended
    wrong = copy.deepcopy(jobs)
    wrong[0]["operation"] = "amplify"
    with pytest.raises(ValueError):
        builder.append_only(extended, wrong)


@pytest.mark.parametrize("change", ["unrelated_heartbeat", "source_fingerprint", "queue"])
def test_prepare_cas_allows_unrelated_heartbeat_but_not_source_or_queue(workspace, monkeypatch,
                                                                    change):
    root, plan, state, queue, state_path, *_ = workspace
    before = queue.read_bytes()
    original = builder.save_fixed
    mutated = False

    def save(path, content):
        nonlocal mutated
        original(path, content)
        if not mutated:
            mutated = True
            changed = copy.deepcopy(state)
            changed["heartbeat"] = "new_time"
            if change == "source_fingerprint":
                changed["jobs"][builder.source.SOURCE55]["fingerprint"] = "changed"
            state_path.write_bytes(builder.json_bytes(changed))
            if change == "queue":
                queue.write_bytes(builder.json_bytes({**plan, "unrelated_key": True}))

    monkeypatch.setattr(builder, "save_fixed", save)
    monkeypatch.setattr(builder, "validate_plan", lambda plan, root: plan)
    if change == "unrelated_heartbeat":
        result = builder.prepare(queue, root=root, state_path=state_path)
        assert result["applied"] is False and result["resulting_jobs"] == 3
        assert queue.read_bytes() == before
    else:
        with pytest.raises(ValueError):
            builder.prepare(queue, root=root, state_path=state_path)


def test_prepare_drift_refuses_all_writes(workspace):
    root, _, _, queue, state_path, *_ = workspace
    path = root / builder.ASSET_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"already-frozen-different-data")
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="Changed frozen"):
        builder.prepare(queue, root=root, state_path=state_path)
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def target_ledger(root, files, entry, *, inactive_first=False):
    cfg = tomllib.loads(files[entry["config"]].decode())
    bank, asset = json.loads(files[builder.BANK_PATH]), json.loads(files[builder.ASSET_PATH])
    policy = builder.generation_execution_policy(cfg["generation"])
    policy.update(model_training=False, min_p=None)
    operation = cfg["sae"]["operation"]
    fid = bank["selections"]["cat24"]["members"][0]["feature_id"]
    member_ids = {m["feature_id"] for m in bank["selections"]["cat24"]["members"]}
    other = next(i for i in range(81920) if i not in member_ids)
    baseline, rows, audits, sparse = [], [], [], {}
    for index, case in enumerate(asset["cases"]):
        identifier = case["case_id"]
        sparse[identifier] = {str(other): 2.0}
        inactive = inactive_first and index == 0
        if not inactive:
            sparse[identifier][str(fid)] = 2.0
        original = {
            **{k: case[k] for k in ("case_id", "prompt", "correct_answer", "lure_answer",
                                    "condition", "dataset", "semantic_group")},
            "family": case["primary_type"], "target_type": case["primary_type"],
            "known_development": True, "evaluation_role": builder.ROLE, "split": "control",
            "model_id": builder.source.MODEL, "seed": 42, "enable_thinking": False,
            "mode": "non_thinking", "effective_generation_policy": policy,
            "sae_operation": operation, "raw_text": case["correct_answer"],
            "answer_label": "correct", "valid_complete_answer": True,
            "hit_max_tokens": False, "thinking_protocol_ok": True, "reasoning_tokens": 0,
            "generation_attempts": 1, "input_tokens": 3, "output_tokens": 1,
            "elapsed_seconds": 0.25,
        }
        baseline.append(original)

        def response(arm, fraction, active, norm, *, source_type="cat24", control=None):
            noop = norm == 0 and arm != "self"
            return {**copy.deepcopy(original), "source_type": source_type, "arm": arm,
                    "fraction": fraction, "layer": 55, "baseline_raw_text": original["raw_text"],
                    "baseline_label": original["answer_label"], "edit_l2": norm,
                    "active_feature_count": len(active), "active_features": active,
                    "generation_reused_noop": noop, "prefill_patch_count": 0 if noop else 1,
                    "control_metadata": control or {}}

        rows.append(response("self", 0.0, [], 0.0, source_type="identity"))
        amount_key = "removed" if operation == "suppress" else "added"
        for fraction in builder.FRACTIONS:
            active = [] if inactive else [{"feature_id": fid, "activation": 2.0,
                                           amount_key: 2.0 * fraction}]
            norm = 0.0 if inactive else 2.0 * fraction
            rows.append(response(operation, fraction, active, norm))
            for random_index, seed in enumerate(builder.RANDOM_SEEDS):
                rows.append(response(f"random_direction_{seed}", fraction, [], norm))
                matched = inactive or random_index == 0
                random_active = [] if inactive else [{"feature_id": other, "activation": 2.0,
                                                      amount_key: 2.0 * fraction}]
                audit = {"matched": matched, "sae_operation": operation}
                if matched:
                    audit.update(edit_l2=norm, active_features=random_active,
                                 feature_ids=[] if inactive else [other], scale=fraction)
                    rows.append(response(f"random_active_{seed}", fraction, random_active,
                                         norm, control=copy.deepcopy(audit)))
                else:
                    audit.update(reason="bounded_other_active_set_cannot_match_norm",
                                 feature_ids=[other])
                audits.append({"source_type": "cat24", "case_id": identifier,
                               "fraction": fraction, "seed": seed, **audit})
    reused = sum(row["generation_reused_noop"] for row in rows)
    values = {
        "config_snapshot.json": {**cfg, "effective_generation_policy": policy,
                                 "sae_operation": operation},
        "runtime.json": {"effective_generation_policy": policy,
                         "model_id": builder.source.MODEL, "layer_zero_based": 55,
                         "token_site": "last", "generation_seeds": [42],
                         "sae_operation": operation},
        "summary.json": {"effective_generation_policy": policy, "sae_operation": operation,
                         "layer": 55, "selection_mode": "frozen_confirmation",
                         "evaluation_role": builder.ROLE, "selections": bank["selections"],
                         "n_cases": 48, "n_baselines": 48, "n_interventions": len(rows),
                         "identity_mismatches": 0, "n_noop_reused": reused,
                         "n_generated_interventions": len(rows) - reused},
        "progress.json": {"stage": "complete", "completed": 96, "total": 96,
                          "n_baselines": 48, "n_responses": len(rows)},
        "baselines.json": baseline, "responses.json": rows,
        "original_cohort.json": asset, "cohort.json": copy.deepcopy(asset),
        "selected_features.json": bank["selections"],
        "feature_bank_source.json": {"path": builder.BANK_PATH, "bank": bank},
        "identity_audit.json": {"n": 48, "mismatches": 0, "all_cases_all_seeds": True},
        "random_active_audit.json": audits, "sparse_activations.json": sparse,
        "prompt_token_ids.json": {r["case_id"]: [11, 12, 13] for r in baseline},
        "artifact_manifest.json": {"run_name": entry["id"], "job": "sae_type_intervention",
                                   "job_returncode": 0},
    }
    run = root / "results/runs" / entry["id"]
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[entry["config"]])
    for relative in (builder.BANK_PATH, builder.ASSET_PATH):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(files[relative])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative in (builder.BANK_PATH, builder.ASSET_PATH):
            archive.writestr(relative, files[relative])

    def sync():
        destination = run / "artifacts"
        destination.mkdir(exist_ok=True)
        receipt = {"scope": "full", "baseline_rows": len(values["baselines.json"]),
                   "intervention_rows": len(values["responses.json"]), "json_files": {}}
        with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
            for name, payload in values.items():
                raw = builder.json_bytes(payload)
                (destination / name).write_bytes(raw)
                archive.writestr(name, raw)
                receipt["json_files"][name] = {"size": len(raw), "sha256": builder.sha256(raw)}
        raw_archive = (run / "artifacts.zip").read_bytes()
        receipt.update(archive_sha256=builder.sha256(raw_archive), archive_bytes=len(raw_archive))
        (run / "collection_receipt.json").write_bytes(builder.json_bytes(receipt))
        (run / "collection_status.json").write_bytes(builder.json_bytes({
            "status": "collected", "compute_status": "validated_complete"}))
        (run / "exec_status.json").write_bytes(builder.json_bytes({
            "returncode": 0, "done_marker_seen": True, "failure_codes": [],
            "archive_sha256": receipt["archive_sha256"]}))

    sync()
    return run, values, sync


@pytest.mark.parametrize("operation", ["suppress", "amplify"])
def test_complete_target_audit_and_inactive_cached_noops_keep_missing_random_controls(workspace,
                                                                                  operation):
    root, plan, state, *_ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    entry = next(j for j in jobs if j["operation"] == operation)
    run, _, _ = target_ledger(root, files, entry, inactive_first=True)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = builder.audit_run(run, root=root, plan=plan, state=state)
    assert result["status"] == "passed" and result["operation"] == operation
    assert result["cases"] == 48 and result["main_case_arms"] == 96
    assert result["random_active_attempts"] == 288
    assert result["random_active_matched"] == 100
    assert result["random_active_unavailable"] == 188
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("mutation", [
    "policy", "truncation_false_correct", "response_prose", "inactive_injection", "wrong_sign",
    "source_amplitude", "bank_drift", "missing_case", "missing_RD", "RD_norm", "RA_norm",
    "RA_false_match", "missing_unmatched_audit", "bad_sparse", "seed_bool", "attempt_bool",
    "patch_count", "identity_output", "fraction", "archive_asset", "unverified_artifact",
])
def test_target_semantic_or_receipt_tampering_is_rejected(workspace, mutation):
    root, plan, state, *_ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, sync = target_ledger(root, files, jobs[0])
    rows = values["responses.json"]
    main = next(r for r in rows if r["arm"] == "suppress")
    rd = next(r for r in rows if r["arm"].startswith("random_direction"))
    ra = next(r for r in rows if r["arm"].startswith("random_active"))
    if mutation == "policy":
        values["runtime.json"]["effective_generation_policy"] = {"do_sample": True}
    elif mutation == "truncation_false_correct":
        main["hit_max_tokens"] = True
    elif mutation == "response_prose":
        main["raw_text"] = "The answer is " + main["raw_text"]
    elif mutation == "inactive_injection":
        main["active_features"][0]["feature_id"] = 81919
    elif mutation == "wrong_sign":
        main["active_features"][0]["added"] = main["active_features"][0].pop("removed")
    elif mutation == "source_amplitude":
        main["active_features"][0]["removed"] = 1.5
    elif mutation == "bank_drift":
        values["selected_features.json"]["cat24"]["members"].pop()
    elif mutation == "missing_case":
        values["baselines.json"].pop()
    elif mutation == "missing_RD":
        rows.remove(rd)
    elif mutation == "RD_norm":
        rd["edit_l2"] = 100.0
    elif mutation == "RA_norm":
        ra["edit_l2"] = 100.0
    elif mutation == "RA_false_match":
        values["random_active_audit.json"][0]["matched"] = False
    elif mutation == "missing_unmatched_audit":
        values["random_active_audit.json"].pop()
    elif mutation == "bad_sparse":
        values["sparse_activations.json"][main["case_id"]]["01"] = float("nan")
    elif mutation == "seed_bool":
        main["seed"] = True
    elif mutation == "attempt_bool":
        main["generation_attempts"] = True
    elif mutation == "patch_count":
        main["prefill_patch_count"] = 2
    elif mutation == "identity_output":
        rows[0]["raw_text"] = "19"
        rows[0]["answer_label"] = "other"
    elif mutation == "fraction":
        main["fraction"] = .25
    elif mutation == "archive_asset":
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(builder.ASSET_PATH, b"{}")
            archive.writestr(builder.BANK_PATH, files[builder.BANK_PATH])
    sync()
    if mutation == "unverified_artifact":
        (run / "artifacts/responses.json").write_bytes(b"[]")
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan=plan, state=state)


def test_question_matrix_joins_frozen_factors_not_output_and_no_false_observed_lure(workspace):
    root, plan, state, *_ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    _, values, _ = target_ledger(root, files, jobs[0])
    main = next(r for r in values["responses.json"] if r["arm"] == "suppress")
    main["answer_label"] = "lure"
    matrix = builder.question_cross_matrix(
        values["original_cohort.json"], values["baselines.json"], values["responses.json"],
        values["random_active_audit.json"])
    row = next(r for r in matrix if r["case_id"] == main["case_id"] and r["arm"] == "suppress")
    assert row["lexical_condition"] == "generic_device"
    assert row["initial_state"] == "already_dead" and row["target_role"] == "alive_probability"
    assert row["after_label"] == "designated_numeric_foil_not_observed_lure"
    assert row["designated_foil_is_behaviorally_validated_lure"] is False
    assert row["random_active_matched"] == 1 and row["random_active_unavailable"] == 2
    assert len({r["case_id"] for r in matrix if r["report_scope"] == "factorial36"}) == 36
    release = {r["case_id"] for r in matrix if r["is_release_fact_retrieval_control"]}
    assert len(release) == 12


def test_analyze_audits_first_and_enriches_only_own_analysis(workspace, monkeypatch):
    root, plan, state, *_ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, _, _ = target_ledger(root, files, jobs[0])
    from scripts import analyze_overnight_run as analyzer
    calls = []
    monkeypatch.setattr(analyzer, "analyze", lambda run: calls.append(run) or {
        "run_name": jobs[0]["id"], "signals": {"test_signal": 0}})
    monkeypatch.setattr(analyzer, "refresh_index",
                        lambda root: pytest.fail("No legacy index writes"))
    result = builder.analyze_run(run, root=root, plan=plan, state=state)
    assert calls == [run] and result["question_cross_matrix_rows"] == 528
    stored = json.loads((run / "analysis.json").read_bytes())
    assert stored["question_cross_audit"]["status"] == "passed"
    assert stored["question_cross_design"]["cat_semantic_families"] == 1
    assert stored["question_cross_design"]["release_fact_retrieval_controls"] == 12
    assert len(stored["question_cross_matrix"]) == 528


def test_full_analyzer_integration_foil_change_not_published_as_observed_lure(workspace,
                                                                         monkeypatch):
    root, plan, state, *_ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, sync = target_ledger(root, files, jobs[1])
    main = next(r for r in values["responses.json"] if r["arm"] == "amplify")
    main["raw_text"] = main["lure_answer"]
    main["answer_label"] = "lure"
    sync()
    from scripts import analyze_overnight_run as analyzer
    monkeypatch.setattr(analyzer, "__file__", str(root / "scripts/analyze_overnight_run.py"))
    result = builder.analyze_run(run, root=root, plan=plan, state=state)
    stored = json.loads((run / "analysis.json").read_bytes())
    assert result["question_cross_matrix_rows"] == 528
    assert stored["question_cross_generic_designated_foil_signals"][
        "amplification_correct_to_lure_case_arms"] == 1
    assert stored["signals"]["amplification_correct_to_lure_case_arms"] == 0
    assert stored["signals"]["direction_diagnostic_lure_induction_cases"] == 0
    assert stored["signals"]["question_cross_designated_foil_case_arms"] == 1


def test_completed_output_and_protocol_failures_are_explicit_not_correct_rescues(workspace):
    root, plan, state, *_ = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, sync = target_ledger(root, files, jobs[0])
    rows = values["responses.json"]
    main = next(r for r in rows if r["arm"] == "suppress")
    main["hit_max_tokens"] = True
    main["output_tokens"] = 64
    main["answer_label"] = "truncated"
    main["valid_complete_answer"] = False
    second = next(r for r in rows if r["arm"] == "suppress" and r is not main)
    second["thinking_protocol_ok"] = False
    sync()
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert proof["intervention_truncated"] == 1
    assert proof["intervention_protocol_failures"] == 1
    matrix = builder.question_cross_matrix(
        values["original_cohort.json"], values["baselines.json"], rows,
        values["random_active_audit.json"])
    labels = Counter(r["after_label"] for r in matrix)
    assert labels["truncated"] == labels["protocol_invalid"] == 1
    assert sum(not r["after_valid_complete"] for r in matrix) == 2


def test_source55_helper_validates_frozen_bank_full_source_guard_and_literal_bridge(tmp_path,
                                                                                monkeypatch):
    root = tmp_path
    original_path = root / builder.source.BANK55
    original_path.parent.mkdir(parents=True)
    shutil.copyfile(builder.ROOT / builder.source.BANK55, original_path)
    bank = json.loads(original_path.read_bytes())
    cfg = {"run": {"name": builder.source.SOURCE55, "job": "sae_type_intervention"},
           "model": {"id": builder.source.MODEL, "layer": 55},
           "sae": {"repo_id": builder.source.SAE_REPO, "feature_bank_path": builder.source.BANK55},
           "generation": {"system_prompt": builder.SYSTEM, "max_new_tokens": 64,
                          "seeds": [42], "do_sample": False, "num_beams": 1}}
    relative = "experiments/configs/source55.toml"
    path = root / relative
    path.parent.mkdir(parents=True)
    path.write_text(builder.render_toml(cfg), encoding="utf-8")
    run = root / "results/runs/source55"
    run.mkdir(parents=True)
    shutil.copyfile(path, run / "config.toml")
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr(builder.source.BANK55, original_path.read_bytes())
    entry = {"id": builder.source.SOURCE55, "config": relative}
    plan = {"jobs": [entry]}
    prior = {"status": "succeeded", "run_dir": str(run),
             "fingerprint": builder.fingerprint(entry)}
    state = {"jobs": {builder.source.SOURCE55: prior}}
    values = {"feature_bank_source.json": {"bank": bank},
              "selected_features.json": bank["selections"], "baselines.json": bridge_rows()}
    guard = []
    monkeypatch.setattr(builder, "verified_payloads", lambda run, required: (
        values, {"selected_features.json": "a" * 64, "baselines.json": "b" * 64},
        {"archive_sha256": "c" * 64}))
    monkeypatch.setattr(builder.source, "source_identity_gate", lambda *args, **kwargs:
                        guard.append(kwargs))
    selection, bridge, proof = builder.source55_data(root, plan, state)
    assert selection == bank["selections"]["cat24"] and bridge == bridge_rows()
    assert guard == [{"layer": 55, "name": builder.source.SOURCE55}]
    assert proof["source_target_system_prompt_identical"] is True
    prior["status"] = "running"
    with pytest.raises(builder.source.SourceUnavailable):
        builder.source55_data(root, plan, state)
    prior["status"] = "succeeded"
    values["selected_features.json"] = {}
    with pytest.raises(ValueError, match="Fixed cat24"):
        builder.source55_data(root, plan, state)
