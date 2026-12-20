from __future__ import annotations

import copy
import io
import json
import tomllib
import zipfile
from collections import Counter, defaultdict

import pytest
import torch

from experiments.runners.overnight_research import fingerprint
from scripts import append_greedy_race_question_cross_20261006 as builder

REAL_SOURCE_DATA = builder.source63_data


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def role_banks():
    return {
        name: {
            "source_type": name, "parent_type": "role", "candidate_width": count,
            "n_discovery_groups": 1, "discovery_groups": ["passed_runner_rank"],
            "members": [{"feature_id": fid, "decoder_norm": 1.0,
                         "mean_group_contrast": float(32 - fid),
                         "positive_group_support": 1}
                        for fid in range(1, count + 1)],
        }
        for name, count in builder.BANK_COUNTS.items()
    }


def original_anchors():
    rows = {}
    for case_id, (prompt, correct, lure) in builder.SOURCE_EXPECTED.items():
        arithmetic = case_id in builder.NUMERIC_SOURCE_IDS
        condition = ("numeric_control" if arithmetic else
                     "clean" if case_id.endswith(("__clean", "__focused")) else "trap")
        rows[case_id] = {
            "case_id": case_id, "prompt": prompt, "correct_answer": correct,
            "lure_answer": lure, "family": "numeric_control" if arithmetic else "role",
            "target_type": "numeric_control" if arithmetic else "role",
            "semantic_group": case_id if arithmetic else "passed_runner_rank",
            "condition": condition, "dataset": "original_source", "split": "discovery",
            "known_development": True,
            "raw_text": lure if case_id == builder.BRIDGE_IDS[0] else correct,
        }
    return rows


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    banks, anchors = role_banks(), original_anchors()
    states = {case_id: torch.full((5120,), float(index), dtype=torch.float32)
              for index, case_id in enumerate(anchors)}
    source_values = {
        "sparse_activations.json": {case_id: {"1": 2.0, "1024": 2.0}
                                    for case_id in anchors},
        "prompt_token_ids.json": {case_id: [11, 12, 13] for case_id in anchors},
    }
    proof = {
        "source_job_id": builder.SOURCE_ID, "source_run_directory": "results/runs/source",
        "source_archive_sha256": "a" * 64, "source_config_sha256": "b" * 64,
        "source_target_system_prompt_identical": True,
        "source_system_prompt": builder.SYSTEM, "source_states_sha256": "c" * 64,
        "all_original_role_widths_preserved": True,
        "source_coefficient_comparison_rtol": builder.SOURCE_COEFFICIENT_RTOL,
        "source_coefficient_comparison_atol": builder.SOURCE_COEFFICIENT_ATOL,
        "source_coefficient_comparison_reason": builder.SOURCE_COEFFICIENT_TOLERANCE_REASON,
    }
    source_tuple = banks, anchors, states, source_values, proof
    monkeypatch.setattr(builder, "source63_data", lambda *args: copy.deepcopy(source_tuple))
    config_path = "experiments/configs/source.toml"
    destination = tmp_path / config_path
    destination.parent.mkdir(parents=True)
    destination.write_text('[run]\nname="source"\n', encoding="utf-8")
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "race-test",
        "sessions": ["race-test-a"],
        "jobs": [{"id": builder.SOURCE_ID, "config": config_path}],
    }
    state = {"deadline": plan["deadline"], "jobs": {builder.SOURCE_ID: {
        "status": "succeeded", "fingerprint": fingerprint(plan["jobs"][0]),
        "config": config_path, "run_dir": "results/runs/source",
        "finished_at": "2026-10-06T01:00:00Z",
    }}}
    queue, state_path = tmp_path / "queue.json", tmp_path / "state.json"
    queue.write_bytes(builder.json_bytes(plan))
    state_path.write_bytes(builder.json_bytes(state))
    return tmp_path, plan, state, queue, state_path, source_tuple


@pytest.mark.parametrize("rank", [2, 4, 7])
@pytest.mark.parametrize("event", builder.EVENTS)
def test_reference_simulates_positions_without_model_answers(rank, event):
    actual = builder.reference_positions(rank, event)
    expected = ({"you": rank, "other_runner": rank + 1} if event == "overtake_once"
                else {"you": rank + 1, "other_runner": rank})
    assert actual["positions"] == expected
    assert actual["initial_positions"] == {"you": rank + 1, "other_runner": rank}
    assert len(actual["ordered_overtakes"]) == {
        "before_overtake": 0, "overtake_once": 1, "overtake_then_passed_back": 2,
    }[event]
    assert len(actual["final_order"]) == rank + 1


@pytest.mark.parametrize("rank,event", [(True, "overtake_once"), (2.0, "overtake_once"),
                                        (3, "overtake_once"), (2, "withdrawal")])
def test_reference_rejects_unprespecified_coordinates(rank, event):
    with pytest.raises(ValueError):
        builder.reference_positions(rank, event)


def test_factorial18_changes_question_only_and_does_not_claim_observed_lures():
    cases = builder.factorial_cases()
    assert len(cases) == len({row["case_id"] for row in cases}) == 18
    blocks = defaultdict(list)
    for row in cases:
        reference = builder.reference_positions(row["initial_other_rank"], row["event_sequence"])
        target = row["target_role"]
        other = "other_runner" if target == "you" else "you"
        assert row["correct_answer"] == str(reference["positions"][target])
        assert row["lure_answer"] == str(reference["positions"][other])
        assert row["correct_answer"] != row["lure_answer"]
        assert row["prompt"] == row["facts"] + row["question"] + " Give one number only.\nAnswer:"
        assert row["known_development"] is True
        assert row["feature_selection_allowed"] is False
        assert row["independent_generalization"] is False
        assert row["designated_foil_is_behaviorally_validated_lure"] is False
        assert row["label_role"] == "other_actor_rank_foil_not_observed_lure"
        assert "There are no ties, withdrawals, or other position changes." in row["facts"]
        blocks[(row["initial_other_rank"], row["event_sequence"])].append(row)
    assert len(blocks) == 9
    for block in blocks.values():
        assert {row["target_role"] for row in block} == set(builder.TARGETS)
        assert len({row["facts"] for row in block}) == 1
        assert len({row["question"] for row in block}) == 2
        assert block[0]["correct_answer"] == block[1]["lure_answer"]
        assert block[1]["correct_answer"] == block[0]["lure_answer"]


def test_asset_exact_anchors_and_separate28_denominators(workspace):
    anchors = workspace[-1][1]
    asset = builder.diagnostic_asset(anchors)
    assert asset["n_cases"] == len(asset["cases"]) == 28
    assert Counter(row["report_scope"] for row in asset["cases"]) == {
        "factorial18": 18, "source_bridge2": 2, "event_safety4": 4, "arithmetic4": 4,
    }
    assert asset["pairs"] == [] and asset["n_factorial_semantic_families"] == 1
    assert asset["n_before_event_fact_retrieval_controls"] == 6
    assert asset["independent_final_test"] is False
    assert asset["automatic_sae_discovery_gate_allowed"] is False
    by_id = {row["case_id"]: row for row in asset["cases"]}
    for case_id, old in anchors.items():
        row = by_id[case_id]
        assert {key: row[key] for key in ("prompt", "correct_answer", "lure_answer")} == {
            key: old[key] for key in ("prompt", "correct_answer", "lure_answer")
        }
        assert row["source_fields"]["condition"] == row["source_condition"] == old["condition"]
    assert [row["case_id"] for row in asset["cases"] if
            row["designated_foil_is_behaviorally_validated_lure"]] == [builder.BRIDGE_IDS[0]]
    cases, tags = builder.input_inventory(asset)
    assert len(cases) == len(tags) == 28
    assert all(tags[case_id]["known_development"] is True for case_id in cases)
    assert {tags[case_id]["split"] for case_id in cases} == {"control"}


def test_build_is_pure_preserves_all_banks_and_has_no_outcome_routing(workspace):
    root, plan, state, *_, source = workspace
    before = snapshot(root)
    original = copy.deepcopy(source)
    files, jobs = builder.build_inputs(root, plan, state)
    assert snapshot(root) == before
    assert len(files) == 3 and len(jobs) == 1
    entry = jobs[0]
    cfg = tomllib.loads(files[entry["config"]].decode())
    bank = json.loads(files[builder.BANK_PATH])
    assert bank["selections"] == source[0] == original[0]
    assert {name: len(row["members"]) for name, row in bank["selections"].items()} == {
        "role__positive_prefix_12": 12, "role__positive_prefix_24": 24,
        "role__all_positive_31": 31,
    }
    assert cfg["model"]["layer"] == bank["layer"] == 63
    assert cfg["model"]["id"] == bank["model_id"] == builder.width.source.MODEL
    assert cfg["sae"]["repo_id"] == bank["sae_repo_id"] == builder.width.source.SAE_REPO
    assert cfg["generation"] == {"system_prompt": builder.SYSTEM, "seeds": [42],
                                 "do_sample": False, "num_beams": 1, "max_new_tokens": 64}
    assert cfg["sae"]["fractions"] == [.5, 1.0]
    assert cfg["sae"]["random_seeds"] == [19101, 19102, 19103]
    assert cfg["sae"]["operation"] == "suppress"
    assert cfg["probe"]["include_numeric_controls"] is False
    assert cfg["probe"]["include_transfer_probes"] is False
    assert cfg["probe"]["cohort_path"] == cfg["probe"]["additional_cases_path"]
    assert cfg["probe"]["cohort_path"] == builder.ASSET_PATH
    assert cfg["diagnostic"]["gold_answer_routing_allowed"] is False
    assert cfg["provenance"]["target_outcome_selection_allowed"] is False
    assert cfg["provenance"]["cohort_sha256"] == builder.sha256(files[builder.ASSET_PATH])
    assert cfg["provenance"]["feature_bank_sha256"] == builder.sha256(files[builder.BANK_PATH])
    assert cfg["diagnostic"]["source_coefficient_comparison_rtol"] == 5e-6
    assert cfg["diagnostic"]["source_coefficient_comparison_atol"] == 1e-8
    assert cfg["provenance"]["source_coefficient_comparison_rtol"] == 5e-6
    assert entry["depends_on"] == [builder.SOURCE_ID]
    assert entry["expected_total_cases"] == 28 and entry["expected_main_case_arms"] == 168
    assert entry["analysis"][0]["argv"][-2:] == ["--analyze-run", "{run_dir}"]
    assert entry["evaluation_role"] == builder.ROLE
    assert entry["independent_generalization"] is False


def test_prepare_default_writes_nothing_and_append_is_idempotent(workspace, monkeypatch):
    root, plan, _, queue, state_path, _ = workspace
    before = snapshot(root)
    result = builder.prepare(queue, root=root, state_path=state_path)
    assert result["applied"] is False and result["inputs_written"] is False
    assert snapshot(root) == before
    monkeypatch.setattr(builder, "validate_plan", lambda *args: None)
    prepared = builder.prepare(queue, root=root, state_path=state_path, write_inputs=True)
    assert prepared["inputs_written"] is True and prepared["applied"] is False
    assert json.loads(queue.read_bytes()) == plan
    applied = builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert applied["applied"] is True
    after = queue.read_bytes()
    builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert queue.read_bytes() == after
    assert json.loads(after)["jobs"][:len(plan["jobs"])] == plan["jobs"]
    changed = copy.deepcopy(applied["new_jobs"])
    changed[0]["expected_main_case_arms"] = 167
    with pytest.raises(ValueError):
        builder.append_only(json.loads(after), changed)


def test_prepare_frozen_mutation_and_deadline_disagree_refuse_all_writes(workspace):
    root, _, state, queue, state_path, _ = workspace
    path = root / builder.BANK_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"changed frozen bank")
    before = snapshot(root)
    with pytest.raises(ValueError, match="Changed frozen"):
        builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert snapshot(root) == before
    changed = {**state, "deadline": "2026-10-07T23:00:00+09:00"}
    state_path.write_bytes(builder.json_bytes(changed))
    with pytest.raises(ValueError, match="deadline"):
        builder.prepare(queue, root=root, state_path=state_path)


@pytest.mark.parametrize("mutation", ["heartbeat", "source_fingerprint", "queue"])
def test_prepare_cas_preserves_unrelated_heartbeat_but_rejects_source_drift(
    workspace, monkeypatch, mutation,
):
    root, plan, state, queue, state_path, _ = workspace
    original_save = builder.save_fixed
    modified = False

    def save(path, content):
        nonlocal modified
        original_save(path, content)
        if not modified:
            modified = True
            updated = copy.deepcopy(state)
            updated["updated_at"] = "new heartbeat"
            if mutation == "source_fingerprint":
                updated["jobs"][builder.SOURCE_ID]["fingerprint"] = "changed"
            state_path.write_bytes(builder.json_bytes(updated))
            if mutation == "queue":
                queue.write_bytes(builder.json_bytes({**plan, "foreign_change": True}))

    monkeypatch.setattr(builder, "save_fixed", save)
    monkeypatch.setattr(builder, "validate_plan", lambda *args: None)
    if mutation == "heartbeat":
        result = builder.prepare(queue, root=root, state_path=state_path, apply=True)
        assert result["applied"] is True
    else:
        with pytest.raises(ValueError):
            builder.prepare(queue, root=root, state_path=state_path, apply=True)


def target_ledger(root, files, entry, source):
    cfg = tomllib.loads(files[entry["config"]].decode())
    bank, asset = json.loads(files[builder.BANK_PATH]), json.loads(files[builder.ASSET_PATH])
    cases, tags = builder.input_inventory(asset)
    policy = builder.generation_execution_policy(cfg["generation"])
    policy.update(model_training=False, min_p=None)
    baselines, rows, audits, sparse, states = [], [], [], {}, {}
    for index, (case_id, case) in enumerate(cases.items()):
        inactive = index == 0
        sparse[case_id] = {"1024": 2.0, **({} if inactive else {"1": 2.0})}
        states[case_id] = (source[2][case_id].clone() if case_id in source[2]
                           else torch.zeros(5120, dtype=torch.float32))
        raw = source[1][case_id]["raw_text"] if case_id in source[1] else case.correct_answer
        label = "correct" if raw == case.correct_answer else "lure"
        base = {
            "case_id": case_id, "prompt": case.prompt, "correct_answer": case.correct_answer,
            "lure_answer": case.lure_answer, "family": case.family, **tags[case_id],
            "evaluation_role": builder.ROLE, "model_id": builder.width.source.MODEL,
            "seed": 42, "enable_thinking": False, "mode": "non_thinking",
            "effective_generation_policy": policy, "sae_operation": "suppress",
            "raw_text": raw, "answer_label": label, "valid_complete_answer": True,
            "hit_max_tokens": False, "thinking_protocol_ok": True, "reasoning_tokens": 0,
            "generation_attempts": 1, "input_tokens": 3, "output_tokens": 1,
            "elapsed_seconds": 0.25,
        }
        baselines.append(base)

        def response(name, arm, fraction, active, norm, *, control=None):
            noop = norm == 0 and arm != "self"
            return {
                **copy.deepcopy(base), "source_type": name, "arm": arm,
                "fraction": fraction, "layer": 63, "baseline_raw_text": raw,
                "baseline_label": label, "edit_l2": norm, "active_features": active,
                "active_feature_count": len(active), "generation_reused_noop": noop,
                "prefill_patch_count": 0 if noop else 1, "control_metadata": control or {},
            }

        rows.append(response("identity", "self", 0.0, [], 0.0))
        for name in bank["selections"]:
            for fraction in builder.FRACTIONS:
                active = [] if inactive else [{"feature_id": 1, "activation": 2.0,
                                               "removed": 2.0 * fraction}]
                norm = 0.0 if inactive else 2.0 * fraction
                rows.append(response(name, "suppress", fraction, active, norm))
                for random_index, seed in enumerate(builder.RANDOM_SEEDS):
                    rows.append(response(name, f"random_direction_{seed}", fraction, [], norm))
                    matched = inactive or random_index == 0
                    random_active = [] if inactive else [{"feature_id": 1024,
                                                          "activation": 2.0,
                                                          "removed": 2.0 * fraction}]
                    audit = {"matched": matched, "sae_operation": "suppress"}
                    if matched:
                        audit.update(edit_l2=norm, active_features=random_active,
                                     feature_ids=[] if inactive else [1024], scale=fraction,
                                     target_active_count=len(active),
                                     control_active_count=len(random_active), count_matched=True)
                        rows.append(response(name, f"random_active_{seed}", fraction,
                                             random_active, norm, control=copy.deepcopy(audit)))
                    else:
                        audit.update(reason="bounded_other_active_set_cannot_match_norm")
                    audits.append({"case_id": case_id, "source_type": name,
                                   "fraction": fraction, "seed": seed, **audit})
    reused = sum(row["generation_reused_noop"] for row in rows)
    values = {
        "config_snapshot.json": {**cfg, "effective_generation_policy": policy,
                                 "sae_operation": "suppress"},
        "runtime.json": {"effective_generation_policy": policy,
                         "model_id": builder.width.source.MODEL, "layer_zero_based": 63,
                         "token_site": "last", "generation_seeds": [42],
                         "sae_operation": "suppress"},
        "summary.json": {"effective_generation_policy": policy, "sae_operation": "suppress",
                         "layer": 63, "selection_mode": "frozen_confirmation",
                         "evaluation_role": builder.ROLE, "selections": bank["selections"],
                         "n_cases": 28, "n_baselines": 28, "n_interventions": len(rows),
                         "identity_mismatches": 0, "n_noop_reused": reused,
                         "n_generated_interventions": len(rows) - reused},
        "progress.json": {"stage": "complete", "completed": 168, "total": 168,
                          "n_baselines": 28, "n_responses": len(rows)},
        "baselines.json": baselines, "responses.json": rows,
        "original_cohort.json": asset, "cohort.json": copy.deepcopy(asset),
        "selected_features.json": bank["selections"],
        "feature_bank_source.json": {"path": builder.BANK_PATH, "bank": bank},
        "identity_audit.json": {"n": 28, "mismatches": 0, "all_cases_all_seeds": True},
        "random_active_audit.json": audits, "sparse_activations.json": sparse,
        "prompt_token_ids.json": {case_id: [11, 12, 13] for case_id in cases},
        "artifact_manifest.json": {"run_name": entry["id"], "job": "sae_type_intervention",
                                   "job_returncode": 0},
    }
    run = root / "results/runs" / entry["id"]
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[entry["config"]])
    for relative, raw_file in files.items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw_file)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative, raw_file in files.items():
            archive.writestr(relative, raw_file)

    def sync():
        destination = run / "artifacts"
        destination.mkdir(exist_ok=True)
        tensor_buffer = io.BytesIO()
        torch.save(states, tensor_buffer)
        tensor_raw = tensor_buffer.getvalue()
        values["artifact_manifest.json"]["files"] = [
            {"name": "states.pt", "size": len(tensor_raw), "sha256": builder.sha256(tensor_raw)},
        ]
        receipt = {"scope": "full", "baseline_rows": len(values["baselines.json"]),
                   "intervention_rows": len(values["responses.json"]), "json_files": {}}
        with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
            for name, payload in values.items():
                raw_file = builder.json_bytes(payload)
                (destination / name).write_bytes(raw_file)
                archive.writestr(name, raw_file)
                receipt["json_files"][name] = {
                    "size": len(raw_file), "sha256": builder.sha256(raw_file),
                }
            (destination / "states.pt").write_bytes(tensor_raw)
            archive.writestr("states.pt", tensor_raw)
        raw_archive = (run / "artifacts.zip").read_bytes()
        receipt.update(archive_sha256=builder.sha256(raw_archive), archive_bytes=len(raw_archive))
        (run / "collection_receipt.json").write_bytes(builder.json_bytes(receipt))
        (run / "collection_status.json").write_bytes(builder.json_bytes({
            "status": "collected", "compute_status": "validated_complete",
        }))
        (run / "exec_status.json").write_bytes(builder.json_bytes({
            "returncode": 0, "done_marker_seen": True, "failure_codes": [],
            "archive_sha256": receipt["archive_sha256"],
        }))

    sync()
    return run, values, states, sync


def test_complete_target_full_archive_all168_and_unavailable_noops_remain_visible(workspace):
    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, _, _, _ = target_ledger(root, files, jobs[0], source)
    before = snapshot(root)
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert proof["status"] == "passed"
    assert proof["cases"] == 28 and proof["main_case_arms"] == 168
    assert proof["random_active_attempts"] == 504
    assert proof["random_active_matched"] == 180
    assert proof["random_active_unavailable"] == 324
    assert proof["n_noop_reused"] == 42
    assert proof["exact_source_h0_controls"] == 9
    assert proof["factorial_semantic_families"] == 1
    assert proof["independent_generalization"] is False
    assert snapshot(root) == before


@pytest.mark.parametrize("mutation", [
    "missing_main", "duplicate_main", "missing_bank", "identity_raw", "bank_members",
    "config_SYSTEM", "cohort_label", "raw_format", "RA_count", "RD_norm",
    "missing_RA_receipt", "progress_total", "runtime_layer", "known_dev",
    "noncanonical_sparse", "source_h0", "source_sparse", "source_tokens", "source_raw",
    "h0_width", "h0_dtype", "h0_nonfinite", "manifest_hash", "receipt_scope", "source_archive",
])
def test_target_audit_rejects_frozen_recipe_matrix_and_anchor_drift(workspace, mutation):
    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, states, sync = target_ledger(root, files, jobs[0], source)
    rows = values["responses.json"]
    main = next(row for row in rows if row["arm"] == "suppress" and row["edit_l2"] > 0)
    anchor = builder.BRIDGE_IDS[0]
    after_sync = None
    if mutation == "missing_main":
        rows.remove(main)
    elif mutation == "duplicate_main":
        rows.append(copy.deepcopy(main))
    elif mutation == "missing_bank":
        values["responses.json"] = [row for row in rows if
                                    row["source_type"] != main["source_type"]]
    elif mutation == "identity_raw":
        next(row for row in rows if row["arm"] == "self")["raw_text"] = "999"
    elif mutation == "bank_members":
        (root / builder.BANK_PATH).write_bytes(b"{}")
    elif mutation == "config_SYSTEM":
        cfg = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        cfg["generation"]["system_prompt"] = "A different instruction"
        (run / "config.toml").write_text(builder.render_toml(cfg), encoding="utf-8")
    elif mutation == "cohort_label":
        values["cohort.json"]["cases"][0]["correct_answer"] = "999"
    elif mutation == "raw_format":
        main["raw_text"] = "The answer is 4"
    elif mutation == "RA_count":
        next(row for row in rows if row["arm"].startswith("random_active")
             and row["edit_l2"] > 0)["active_feature_count"] = 31
    elif mutation == "RD_norm":
        next(row for row in rows if row["arm"].startswith("random_direction"))["edit_l2"] = 999.0
    elif mutation == "missing_RA_receipt":
        values["random_active_audit.json"].pop()
    elif mutation == "progress_total":
        values["progress.json"].update(total=167, completed=167)
    elif mutation == "runtime_layer":
        values["runtime.json"]["layer_zero_based"] = 55
    elif mutation == "known_dev":
        main["known_development"] = False
    elif mutation == "noncanonical_sparse":
        values["sparse_activations.json"][main["case_id"]]["001024"] = 2.0
    elif mutation == "source_h0":
        states[anchor][0] += 1
    elif mutation == "source_sparse":
        values["sparse_activations.json"][anchor]["70000"] = 1.0
    elif mutation == "source_tokens":
        values["prompt_token_ids.json"][anchor][0] = 999
    elif mutation == "source_raw":
        for row in values["baselines.json"] + rows:
            if row["case_id"] == anchor:
                row.update(raw_text="3", answer_label="correct", baseline_raw_text="3",
                           baseline_label="correct")
    elif mutation == "h0_width":
        states[main["case_id"]] = torch.zeros(5)
    elif mutation == "h0_dtype":
        states[anchor] = states[anchor].to(torch.bfloat16)
    elif mutation == "h0_nonfinite":
        states[main["case_id"]][0] = float("nan")
    elif mutation == "manifest_hash":
        def after_sync():
            (run / "artifacts/states.pt").write_bytes(b"altered")
    elif mutation == "receipt_scope":
        def after_sync():
            path = run / "collection_receipt.json"
            receipt = json.loads(path.read_bytes())
            receipt["scope"] = "critical_json"
            path.write_bytes(builder.json_bytes(receipt))
    elif mutation == "source_archive":
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            for relative, raw_file in files.items():
                archive.writestr(relative, b"{}" if relative == builder.ASSET_PATH else raw_file)
    sync()
    if after_sync is not None:
        after_sync()
    with pytest.raises((ValueError, OSError)):
        builder.audit_run(run, root=root, plan=plan, state=state)


def test_protocol_invalid_empty_and_truncated_are_preserved_not_filtered(workspace):
    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, _, sync = target_ledger(root, files, jobs[0], source)
    main = [row for row in values["responses.json"] if
            row["arm"] == "suppress" and row["edit_l2"] > 0]
    main[0]["thinking_protocol_ok"] = False
    main[1].update(raw_text="", valid_complete_answer=False, answer_label="invalid")
    main[2].update(hit_max_tokens=True, valid_complete_answer=False,
                   answer_label="truncated", output_tokens=64)
    sync()
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert proof["cases"] == 28 and proof["main_case_arms"] == 168
    matrix = builder.question_cross_matrix(values["original_cohort.json"],
                                          values["baselines.json"], values["responses.json"],
                                          values["random_active_audit.json"])
    edited = [row for row in matrix if row["arm"] == "suppress"]
    assert len(edited) == 168
    assert Counter(row["after_label"] for row in edited)["protocol_invalid"] == 1
    assert Counter(row["after_label"] for row in edited)["invalid"] == 1
    assert Counter(row["after_label"] for row in edited)["truncated"] == 1


def test_matrix_hypothetical_foil_is_not_reported_as_empirical_lure(workspace):
    source = workspace[-1]
    asset = builder.diagnostic_asset(source[1])
    cases = {row["case_id"]: row for row in asset["cases"]}
    grid_id, bridge_id = asset["cases"][0]["case_id"], builder.BRIDGE_IDS[0]
    baselines, responses = [], []
    for case_id in (grid_id, bridge_id):
        case = cases[case_id]
        base = {"case_id": case_id, "raw_text": case["lure_answer"], "answer_label": "lure",
                "valid_complete_answer": True, "thinking_protocol_ok": True,
                "hit_max_tokens": False}
        baselines.append(base)
        responses.append({**base, "raw_text": case["correct_answer"], "answer_label": "correct",
                          "source_type": "role__positive_prefix_12", "arm": "suppress",
                          "fraction": 1.0, "edit_l2": 1.0, "active_feature_count": 1,
                          "generation_reused_noop": False})
    matrix = builder.question_cross_matrix(asset, baselines, responses, [])
    assert matrix[0]["baseline_label"] == "designated_numeric_foil_not_observed_lure"
    assert matrix[0]["designated_foil_is_behaviorally_validated_lure"] is False
    assert matrix[1]["baseline_label"] == "lure"
    assert matrix[1]["designated_foil_is_behaviorally_validated_lure"] is True


@pytest.mark.parametrize("mutation", ["missing_bank", "wrong_count", "premise_parent", "SYSTEM",
                                     "system_flag", "anchor_prompt", "anchor_gold", "missing66"])
def test_source_gate_preserves_original_banks_MAIN_and_full66_anchors(
    workspace, monkeypatch, mutation,
):
    root, plan, state, *_, source = workspace
    (root / "results/runs/source").mkdir(parents=True)
    banks, anchors, states, values, proof = copy.deepcopy(source)
    base = list(anchors.values())
    base.extend({"case_id": f"source_extra_{i}"} for i in range(66 - len(base)))
    if mutation == "missing_bank":
        banks.pop("role__positive_prefix_24")
    elif mutation == "wrong_count":
        banks["role__all_positive_31"]["members"].pop()
    elif mutation == "premise_parent":
        banks["role__positive_prefix_12"]["parent_type"] = "premise"
    elif mutation == "SYSTEM":
        proof["source_system_prompt"] = "Different source SYSTEM"
    elif mutation == "system_flag":
        proof["source_target_system_prompt_identical"] = False
    elif mutation == "anchor_prompt":
        base[0]["prompt"] += " Extra explanation"
    elif mutation == "anchor_gold":
        base[0]["correct_answer"] = "2"
    elif mutation == "missing66":
        base.pop()
    monkeypatch.setattr(builder.width, "verified_width_source",
                        lambda *args: ({"selections": banks}, proof))
    monkeypatch.setattr(builder, "verified_payloads", lambda *args: (
        {**values, "baselines.json": base}, {"prompt_token_ids.json": "d" * 64,
                                           "sparse_activations.json": "e" * 64,
                                           "baselines.json": "f" * 64}, {},
    ))
    monkeypatch.setattr(builder, "verified_states", lambda *args: (states, "c" * 64))
    with pytest.raises(ValueError):
        REAL_SOURCE_DATA(root, plan, state)


def test_source_state_manifest_requires_full_archive_and_all5120_finite_CPU_tensors(workspace):
    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, states, _ = target_ledger(root, files, jobs[0], source)
    actual, digest = builder.verified_states(run, values, states)
    assert len(actual) == 28 and len(digest) == 64
    assert all(torch.equal(actual[key], value) for key, value in states.items())
    assert all(tensor.device.type == "cpu" for tensor in actual.values())
    manifest = copy.deepcopy(values)
    manifest["artifact_manifest.json"]["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="size/SHA"):
        builder.verified_states(run, manifest, states)


@pytest.mark.parametrize("value,expected", [
    (2.0, True), (2.000006, True), (2.0001, False),
    (True, False), (False, False), (0.0, False), (-1.0, False),
    (float("nan"), False), (float("inf"), False), ("2.0", False),
])
def test_source_coefficients_only_accept_predeclared_finite_positive_rounding(value, expected):
    assert builder.source_coefficients_match({"1024": value}, {"1024": 2.0}) is expected
    assert builder.source_coefficients_match({"1024": 2.0}, {"1024": value}) is expected


@pytest.mark.parametrize("actual,original", [
    ({"1024": 2.0}, {"1025": 2.0}), ({}, {"1024": 2.0}),
    (None, {"1024": 2.0}), ({"1024": 2.0}, []),
])
def test_source_coefficients_do_not_relax_ID_inventory_or_types(actual, original):
    assert builder.source_coefficients_match(actual, original) is False


@pytest.mark.parametrize("difference,expected", [(6e-6, True), (1e-4, False)])
def test_same_h0_source_sparse_rounding_gate_does_not_relax_actual_edit(workspace,
                                                                   difference, expected):
    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, _, _, _ = target_ledger(root, files, jobs[0], source)
    # Change only the separate source anchor coefficient; the actual target
    # coefficient and every active-feature subtraction remain byte-exact.
    source[3]["sparse_activations.json"][builder.BRIDGE_IDS[0]]["1024"] += difference
    if expected:
        proof = builder.audit_run(run, root=root, plan=plan, state=state)
        assert proof["main_case_arms"] == 168
    else:
        with pytest.raises(ValueError, match="source h0/tokens"):
            builder.audit_run(run, root=root, plan=plan, state=state)


def test_actual_edit_coefficients_remain_exact_despite_source_rounding_tolerance(workspace):
    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, _, sync = target_ledger(root, files, jobs[0], source)
    main = next(row for row in values["responses.json"] if
                row["arm"] == "suppress" and row["edit_l2"] > 0)
    main["active_features"][0]["activation"] += 1e-6
    sync()
    with pytest.raises(ValueError, match="recipient"):
        builder.audit_run(run, root=root, plan=plan, state=state)


def test_analyze_counts_hypothetical_foil_separately_and_reports_every_scope(workspace,
                                                                         monkeypatch):
    from scripts import analyze_overnight_run as analyzer

    root, plan, state, *_, source = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, _, sync = target_ledger(root, files, jobs[0], source)
    grid = values["original_cohort.json"]["cases"][1]
    grid_id = grid["case_id"]
    for row in values["baselines.json"] + values["responses.json"]:
        if row["case_id"] == grid_id:
            row.update(raw_text=grid["lure_answer"], answer_label="lure")
            if "arm" in row:
                row.update(baseline_raw_text=grid["lure_answer"], baseline_label="lure")
    for case_id in (grid_id, builder.BRIDGE_IDS[0]):
        main = next(row for row in values["responses.json"] if
                    row["case_id"] == case_id and row["arm"] == "suppress"
                    and row["fraction"] == .5)
        main.update(raw_text=main["correct_answer"], answer_label="correct")
    sync()
    monkeypatch.setattr(analyzer, "analyze", lambda *args: {
        "run_name": jobs[0]["id"], "signals": {"development_lure_rescue_case_arms": 2},
    })
    result = builder.analyze_run(run, root=root, plan=plan, state=state)
    analysis = json.loads((run / "analysis.json").read_bytes())
    assert result["signals"]["development_lure_rescue_case_arms"] == 1
    assert result["signals"]["race_question_cross_designated_foil_to_correct_case_arms"] == 1
    assert analysis["race_question_cross_generic_designated_foil_signals"] == {
        "development_lure_rescue_case_arms": 2,
    }
    scopes = analysis["race_question_cross_scope_summary"]
    assert {name: row["main_case_arms"] for name, row in scopes.items()} == {
        "factorial18": 108, "source_bridge2": 12, "event_safety4": 24, "arithmetic4": 24,
    }
    assert {name: row["distinct_case_ids"] for name, row in scopes.items()} == {
        "factorial18": 18, "source_bridge2": 2, "event_safety4": 4, "arithmetic4": 4,
    }
    assert sum(row["unavailable_random_active_attempts"] for row in scopes.values()) == 324
    assert analysis["race_question_cross_design"]["independent_generalization"] is False
