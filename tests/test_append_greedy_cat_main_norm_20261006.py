from __future__ import annotations

import copy
import io
import json
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs.sae_type_intervention import generation_execution_policy
from scripts import append_greedy_cat_main_norm_20261006 as builder

REAL_VERIFIED_SOURCES = builder.verified_sources


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def make_inputs(root, plan, *, coarse=False):
    raw = (builder.cross.ROOT / builder.cross.ASSET_PATH).read_bytes()
    path = root / builder.cross.ASSET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    asset = json.loads(raw)
    members = [*builder.EXCLUDED_IDS, *range(100, 121)]
    selection = {"source_type": "cat24", "members": [
        {"feature_id": fid, "decoder_norm": 1.0, "positive_group_support": 1,
         "mean_group_contrast": float(24 - index)} for index, fid in enumerate(members)
    ]}
    cat = next(row for row in asset["cases"] if row["report_scope"] == "source_bridge2"
               and row["source_condition"] == "trap")
    cat_id = cat["case_id"]
    listed, tags = builder.additional_case_inputs(asset, existing_ids={})
    directions = {fid: torch.nn.functional.one_hot(torch.tensor(index), 5120).float()
                  for index, fid in enumerate(members)}
    states, sparse, baselines = {}, {}, []
    active = members[:-1]
    coefficients = {fid: (16.0 if coarse else 2.0) for fid in active}
    coefficients.update(dict(zip(builder.EXCLUDED_IDS, (32.0, 24.0, 16.0) if coarse
                                 else (6.0, 4.0, 2.0), strict=True)))
    others = list(range(5000, 5023))
    policy = generation_execution_policy({"seeds": [42], "do_sample": False,
                                          "num_beams": 1, "max_new_tokens": 64,
                                          "system_prompt": builder.SYSTEM})
    policy.update(model_training=False, min_p=None)
    for index, case in enumerate(listed):
        states[case.case_id] = torch.full((5120,), 2048.0 if coarse else 0.0,
                                         dtype=torch.bfloat16)
        own_coeffs = {} if index == 0 else {str(fid): value for fid, value in coefficients.items()}
        own_coeffs.update({str(fid): value for fid, value in
                          zip(others, (coefficients[fid] for fid in sorted(active)), strict=True)})
        sparse[case.case_id] = own_coeffs
        raw_text = case.lure_answer if case.case_id == cat_id else case.correct_answer
        baselines.append({
            "case_id": case.case_id, "prompt": case.prompt,
            "correct_answer": case.correct_answer, "lure_answer": case.lure_answer,
            "family": case.family, **tags[case.case_id], "model_id": builder.source.MODEL,
            "seed": 42, "enable_thinking": False, "mode": "non_thinking",
            "evaluation_role": builder.ROLE, "effective_generation_policy": policy,
            "sae_operation": "suppress", "raw_text": raw_text,
            "answer_label": "lure" if case.case_id == cat_id else "correct",
            "input_tokens": 3, "output_tokens": 1, "hit_max_tokens": False,
            "valid_complete_answer": True, "thinking_protocol_ok": True, "reasoning_tokens": 0,
            "generation_attempts": 1, "elapsed_seconds": .25,
        })
    tensors = {"states.pt": states, "decoder_directions.pt": directions, "edit_deltas.pt": {}}
    values = {"baselines.json": baselines, "sparse_activations.json": sparse,
              "prompt_token_ids.json": {case.case_id: [11, 12, 13] for case in listed},
              "original_cohort.json": asset, "selected_features.json": {"cat24": selection},
              "responses.json": []}
    full_delta, full_active = builder.physical_delta(states[cat_id], sparse[cat_id],
                                                    directions, members, 1.0)
    full_norm = float(full_delta.norm())
    references = []
    for fid in builder.EXCLUDED_IDS:
        loo_delta, loo_active = builder.physical_delta(states[cat_id], sparse[cat_id], directions,
                                                      [m for m in members if m != fid], 1.0)
        reference_norm = float(loo_delta.norm())
        fraction = reference_norm / full_norm
        predicted, _ = builder.physical_delta(states[cat_id], sparse[cat_id], directions,
                                              members, fraction)
        references.append({
            "excluded_feature_id": fid, "reference_source_type": f"cat24__leave_out_{fid}",
            "fraction": fraction, "reference_fraction": 1.0, "reference_edit_l2": reference_norm,
            "source_full24_edit_l2": full_norm, "reference_bank_feature_count": 23,
            "target_bank_feature_count": 24, "reference_active_count": len(loo_active),
            "target_active_count": len(full_active), "reference_raw_text": cat["lure_answer"],
            "reference_archive_sha256": "a" * 64,
            "cpu_predicted_actual_edit_l2": float(predicted.norm()),
            "cpu_predicted_relative_norm_gap": abs(float(predicted.norm()) - reference_norm)
            / reference_norm,
        })
    audit = {"evaluation_role": builder.ROLE, "case_id": cat_id, "references": references,
             "sources": [{"source_job_id": item["id"],
                          "source_job_fingerprint": builder.fingerprint(item)}
                         for item in plan["jobs"] if item["id"] != builder.source.SOURCE55],
             "anchor_source": {"source_job_id": builder.source.SOURCE55},
             "same48_baseline_tokens": True, "same48_recipient_states_and_coefficients": True,
             "same_original_decoder": True, "state_dtype": "torch.bfloat16",
             "post_edit_relative_norm_tolerance": .01, "norm_matched_individual_cases": 1,
             "scaled_safety_cases": 47, "feature_selection_allowed": False,
             "feature_reranking_allowed": False, "posthoc_development": True,
             "minimal_causal_set_claim": False, "independent_generalization": False,
             "interpretation_limit": builder.LIMITATION}
    return {"selection": selection, "audit": audit, "full_values": values,
            "full_tensors": tensors, "asset_bytes": raw}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    identifiers = (builder.source.SOURCE55, builder.FULL_ID, builder.LOO_ID)
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "norm-test",
            "sessions": ["norm-test-a"], "jobs": [
                {"id": name, "config": f"experiments/configs/source_{index}.toml"}
                for index, name in enumerate(identifiers)
            ]}
    state = {"deadline": plan["deadline"], "jobs": {}}
    for item in plan["jobs"]:
        path = tmp_path / item["config"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'[run]\nname="{item["id"]}"\n', encoding="utf-8")
        state["jobs"][item["id"]] = {
            "status": "succeeded", "config": item["config"],
            "fingerprint": builder.fingerprint(item),
            "run_dir": f'results/runs/{item["id"]}', "finished_at": "2026-10-06T01:00:00Z",
        }
    inputs = make_inputs(tmp_path, plan)
    monkeypatch.setattr(builder, "verified_sources", lambda *args: copy.deepcopy(inputs))
    queue, state_path = tmp_path / "queue.json", tmp_path / "state.json"
    queue.write_bytes(builder.json_bytes(plan))
    state_path.write_bytes(builder.json_bytes(state))
    return tmp_path, plan, state, queue, state_path, inputs


def write_bundle(run, values, tensors):
    destination = run / "artifacts"
    destination.mkdir(parents=True, exist_ok=True)
    receipt = {"scope": "full", "baseline_rows": len(values["baselines.json"]),
               "intervention_rows": len(values["responses.json"]), "json_files": {}}
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, value in values.items():
            if name.startswith("_"):
                continue
            raw = builder.json_bytes(value)
            (destination / name).write_bytes(raw)
            archive.writestr(name, raw)
            receipt["json_files"][name] = {"size": len(raw), "sha256": builder.sha256(raw)}
        for name, tensor in tensors.items():
            buffer = io.BytesIO()
            torch.save(tensor, buffer)
            raw = buffer.getvalue()
            (destination / name).write_bytes(raw)
            archive.writestr(name, raw)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt.update(archive_sha256=builder.sha256(archive_raw), archive_bytes=len(archive_raw))
    (run / "collection_receipt.json").write_bytes(builder.json_bytes(receipt))
    (run / "collection_status.json").write_bytes(builder.json_bytes({
        "status": "collected", "compute_status": "validated_complete",
    }))
    (run / "exec_status.json").write_bytes(builder.json_bytes({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"],
    }))


def target_ledger(root, files, entry, inputs):
    cfg = tomllib.loads(files[entry["config"]].decode())
    bank, asset = json.loads(files[builder.BANK_PATH]), json.loads(inputs["asset_bytes"])
    values = copy.deepcopy(inputs["full_values"])
    tensors = copy.deepcopy(inputs["full_tensors"])
    rows, audits = [], []
    members = [row["feature_id"] for row in inputs["selection"]["members"]]
    fractions = cfg["sae"]["fractions"]
    for base in values["baselines.json"]:
        case_id = base["case_id"]

        def response(arm, fraction, active, norm, *, control=None):
            noop = norm == 0 and arm != "self"
            raw = base["raw_text"] if noop or arm != "suppress" else base["correct_answer"]
            return {**copy.deepcopy(base), "source_type": "identity" if arm == "self" else "cat24",
                    "arm": arm, "fraction": fraction, "layer": 55, "raw_text": raw,
                    "answer_label": base["answer_label"] if raw == base["raw_text"] else "correct",
                    "baseline_raw_text": base["raw_text"], "baseline_label": base["answer_label"],
                    "active_features": active, "active_feature_count": len(active),
                    "edit_l2": norm, "generation_reused_noop": noop,
                    "prefill_patch_count": 0 if noop else 1, "control_metadata": control or {}}

        rows.append(response("self", 0.0, [], 0.0))
        for fraction in fractions:
            delta, active = builder.physical_delta(tensors["states.pt"][case_id],
                                                   values["sparse_activations.json"][case_id],
                                                   tensors["decoder_directions.pt"], members,
                                                   fraction)
            norm = float(delta.norm())
            tensors["edit_deltas.pt"][f"cat24:{case_id}:{fraction}"] = delta
            rows.append(response("suppress", fraction, active, norm))
            for index, seed in enumerate(builder.cross.RANDOM_SEEDS):
                rows.append(response(f"random_direction_{seed}", fraction, [], norm))
                matched = index == 0 or not active
                random_active = [{"feature_id": 5000 + i, "activation": item["activation"],
                                  "removed": item["removed"]} for i, item in enumerate(active)]
                audit = {"matched": matched, "sae_operation": "suppress"}
                if matched:
                    audit.update(edit_l2=norm, active_features=random_active)
                    rows.append(response(f"random_active_{seed}", fraction, random_active,
                                         norm, control=copy.deepcopy(audit)))
                else:
                    audit["reason"] = "bounded_other_active_set_cannot_match_norm"
                audits.append({"case_id": case_id, "source_type": "cat24",
                               "fraction": fraction, "seed": seed, **audit})
    policy = values["baselines.json"][0]["effective_generation_policy"]
    reused = sum(row["generation_reused_noop"] for row in rows)
    values.update({
        "config_snapshot.json": {**cfg, "effective_generation_policy": policy,
                                 "sae_operation": "suppress"},
        "runtime.json": {"effective_generation_policy": policy, "model_id": builder.source.MODEL,
                         "layer_zero_based": 55, "token_site": "last", "generation_seeds": [42],
                         "sae_operation": "suppress"},
        "summary.json": {"effective_generation_policy": policy, "sae_operation": "suppress",
                         "layer": 55, "evaluation_role": builder.ROLE, "n_cases": 48,
                         "selection_mode": "frozen_confirmation", "selections": bank["selections"],
                         "n_baselines": 48, "n_interventions": len(rows), "identity_mismatches": 0,
                         "n_noop_reused": reused, "n_generated_interventions": len(rows) - reused},
        "progress.json": {"stage": "complete", "completed": 144, "total": 144,
                          "n_baselines": 48, "n_responses": len(rows)},
        "responses.json": rows,
        "cohort.json": {**copy.deepcopy(asset), "evaluation_role": builder.ROLE},
        "selected_features.json": bank["selections"],
        "feature_bank_source.json": {"path": builder.BANK_PATH, "bank": bank},
        "identity_audit.json": {"n": 48, "mismatches": 0, "all_cases_all_seeds": True},
        "random_active_audit.json": audits,
        "artifact_manifest.json": {"run_name": entry["id"], "job": "sae_type_intervention",
                                   "job_returncode": 0},
    })
    run = root / "results/runs" / entry["id"]
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[entry["config"]])
    for relative, raw in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative, raw in {**files, builder.cross.ASSET_PATH: inputs["asset_bytes"]}.items():
            archive.writestr(relative, raw)

    def sync():
        write_bundle(run, values, tensors)

    sync()
    return run, values, tensors, sync


def test_proposal_preserves48_bytes_bank_and_unrounded_physical_ratios(workspace):
    root, plan, state, *_, inputs = workspace
    before = snapshot(root)
    files, jobs = builder.build_inputs(root, plan, state)
    assert snapshot(root) == before
    assert len(files) == 3 and len(jobs) == 1
    assert builder.cross.ASSET_PATH not in files
    assert (root / builder.cross.ASSET_PATH).read_bytes() == inputs["asset_bytes"]
    bank = json.loads(files[builder.BANK_PATH])
    assert bank["selections"] == {"cat24": inputs["selection"]}
    assert len(bank["selections"]["cat24"]["members"]) == 24
    cfg = tomllib.loads(files[builder.CONFIG_PATH].decode())
    refs = inputs["audit"]["references"]
    assert cfg["sae"]["fractions"] == [r["reference_edit_l2"] / r["source_full24_edit_l2"]
                                       for r in refs]
    assert len(set(cfg["sae"]["fractions"])) == 3
    assert all(0 < fraction <= 1 for fraction in cfg["sae"]["fractions"])
    assert cfg["generation"] == {"system_prompt": builder.SYSTEM, "seeds": [42],
                                 "do_sample": False, "num_beams": 1, "max_new_tokens": 64}
    assert cfg["sae"]["operation"] == "suppress"
    assert cfg["sae"]["random_seeds"] == [19101, 19102, 19103]
    assert cfg["norm_diagnostic"]["norm_matching_case_count"] == 1
    assert cfg["norm_diagnostic"]["scaled_safety_case_count"] == 47
    assert cfg["norm_diagnostic"]["count_matched_to_LOO"] is False
    assert cfg["norm_diagnostic"]["fraction_ratios_rounded"] is False
    assert cfg["norm_diagnostic"]["LOO_norm_restoration"] is False
    assert cfg["provenance"]["cohort_sha256"] == builder.sha256(inputs["asset_bytes"])
    assert jobs[0]["expected_main_case_arms"] == 144
    assert jobs[0]["depends_on"] == [builder.source.SOURCE55, builder.FULL_ID, builder.LOO_ID]
    assert jobs[0]["independent_generalization"] is False


def test_prepare_default_is_readonly_and_apply_is_append_only_idempotent(workspace, monkeypatch):
    root, plan, _, queue, state_path, _ = workspace
    before = snapshot(root)
    result = builder.prepare(queue, root=root, state_path=state_path)
    assert result["applied"] is False and snapshot(root) == before
    monkeypatch.setattr(builder, "validate_plan", lambda *args: None)
    builder.prepare(queue, root=root, state_path=state_path, apply=True)
    after = queue.read_bytes()
    assert json.loads(after)["jobs"][:len(plan["jobs"])] == plan["jobs"]
    builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert queue.read_bytes() == after
    jobs = builder.build_inputs(root, plan, workspace[2])[1]
    jobs[0]["expected_main_case_arms"] = 143
    with pytest.raises(ValueError):
        builder.append_only(json.loads(after), jobs)


@pytest.mark.parametrize("mutation", ["source_fingerprint", "queue", "heartbeat"])
def test_apply_cas_guards_sources_and_queue_not_unrelated_heartbeat(workspace, monkeypatch,
                                                                 mutation):
    root, plan, state, queue, state_path, _ = workspace
    original_save = builder.save_fixed
    changed = False

    def save(path, raw):
        nonlocal changed
        original_save(path, raw)
        if not changed:
            changed = True
            updated = copy.deepcopy(state)
            updated["updated_at"] = "new heartbeat"
            if mutation == "source_fingerprint":
                updated["jobs"][builder.LOO_ID]["fingerprint"] = "changed"
            state_path.write_bytes(builder.json_bytes(updated))
            if mutation == "queue":
                queue.write_bytes(builder.json_bytes({**plan, "changed_queue": True}))

    monkeypatch.setattr(builder, "save_fixed", save)
    monkeypatch.setattr(builder, "validate_plan", lambda *args: None)
    if mutation == "heartbeat":
        assert builder.prepare(queue, root=root, state_path=state_path, apply=True)["applied"]
    else:
        with pytest.raises(ValueError):
            builder.prepare(queue, root=root, state_path=state_path, apply=True)


def test_complete144_physical_norms_count_difference_and_every48_input(workspace):
    root, plan, state, *_, inputs = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, _, _, _ = target_ledger(root, files, jobs[0], inputs)
    before = snapshot(root)
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert snapshot(root) == before
    assert proof["cases"] == 48 and proof["main_case_arms"] == 144
    assert proof["random_active_attempts"] == 432
    assert proof["random_active_matched"] == 150 and proof["random_active_unavailable"] == 282
    assert proof["n_noop_reused"] == 21
    assert proof["norm_matched_individual_cases"] == 1 and proof["scaled_safety_cases"] == 47
    assert proof["all_main_norm_gates_passed"] is True
    for row in proof["norm_comparisons"]:
        assert row["reference_bank_feature_count"] == 23 and row["target_bank_feature_count"] == 24
        assert row["reference_active_count"] == 22 and row["target_active_count"] == 23
        assert row["count_matched_to_reference"] is False
        assert row["actual_relative_norm_gap"] <= .01
        assert row["effect_interpretation_allowed"] is True


@pytest.mark.parametrize("mutation", [
    "frozen_bank", "frozen_audit", "frozen_asset", "config_dose", "missing_main",
    "missing_identity", "missing_RA_receipt", "duplicate_main", "RA_count", "RD_norm",
    "baseline_tokens", "baseline_raw", "sparse", "state_dtype", "state_width",
    "state_nonfinite", "state_value", "decoder", "actual_delta", "actual_norm", "cohort",
    "source_zip", "tensor_zip", "manifest_fail", "known_dev", "progress144", "summary_role",
])
def test_target_rejects_recipe_coordinate_physical_edit_and_matrix_drift(workspace, mutation):
    root, plan, state, *_, inputs = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, tensors, sync = target_ledger(root, files, jobs[0], inputs)
    main = next(row for row in values["responses.json"] if
                row["arm"] == "suppress" and row["edit_l2"] > 0)
    cid = main["case_id"]
    if mutation.startswith("frozen_"):
        path = {"frozen_bank": builder.BANK_PATH, "frozen_audit": builder.AUDIT_PATH,
                "frozen_asset": builder.cross.ASSET_PATH}[mutation]
        (root / path).write_bytes(b"{}")
    elif mutation == "config_dose":
        cfg = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        cfg["sae"]["fractions"][0] = .5
        (run / "config.toml").write_text(builder.render_toml(cfg), encoding="utf-8")
    elif mutation == "missing_main":
        values["responses.json"].remove(main)
    elif mutation == "missing_identity":
        values["responses.json"] = [r for r in values["responses.json"] if r["arm"] != "self"]
    elif mutation == "missing_RA_receipt":
        values["random_active_audit.json"].pop()
    elif mutation == "duplicate_main":
        values["responses.json"].append(copy.deepcopy(main))
    elif mutation == "RA_count":
        next(r for r in values["responses.json"] if r["arm"].startswith("random_active")
             and r["edit_l2"] > 0)["active_feature_count"] = 22
    elif mutation == "RD_norm":
        next(r for r in values["responses.json"] if
             r["arm"].startswith("random_direction"))["edit_l2"] = 999.0
    elif mutation == "baseline_tokens":
        values["prompt_token_ids.json"][cid][0] = 999
    elif mutation == "baseline_raw":
        values["baselines.json"][1]["raw_text"] = "999"
    elif mutation == "sparse":
        values["sparse_activations.json"][cid]["70000"] = 1.0
    elif mutation == "state_dtype":
        tensors["states.pt"][cid] = tensors["states.pt"][cid].float()
    elif mutation == "state_width":
        tensors["states.pt"][cid] = torch.zeros(5, dtype=torch.bfloat16)
    elif mutation == "state_nonfinite":
        tensors["states.pt"][cid][0] = float("nan")
    elif mutation == "state_value":
        tensors["states.pt"][cid][0] += 1
    elif mutation == "decoder":
        fid = inputs["selection"]["members"][0]["feature_id"]
        tensors["decoder_directions.pt"][fid][0] += 1
    elif mutation == "actual_delta":
        tensors["edit_deltas.pt"][f'cat24:{cid}:{main["fraction"]}'][0] += 1
    elif mutation == "actual_norm":
        main["edit_l2"] += 1
    elif mutation == "cohort":
        values["cohort.json"]["cases"][0]["correct_answer"] = "999"
    elif mutation == "source_zip":
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(builder.BANK_PATH, b"{}")
    elif mutation == "manifest_fail":
        values["artifact_manifest.json"]["job_returncode"] = 1
    elif mutation == "known_dev":
        main["known_development"] = False
    elif mutation == "progress144":
        values["progress.json"].update(completed=143, total=143)
    elif mutation == "summary_role":
        values["summary.json"]["evaluation_role"] = "independent_final_confirmation"
    sync()
    if mutation == "tensor_zip":
        (run / "artifacts/states.pt").write_bytes(b"changed tensor")
    with pytest.raises((ValueError, TypeError, KeyError, OSError)):
        builder.audit_run(run, root=root, plan=plan, state=state)


def test_protocol_invalid_empty_and_truncated_are_preserved_in144_denominator(workspace):
    root, plan, state, *_, inputs = workspace
    files, jobs = builder.build_inputs(root, plan, state)
    run, values, _, sync = target_ledger(root, files, jobs[0], inputs)
    rows = [r for r in values["responses.json"] if r["arm"] == "suppress" and r["edit_l2"] > 0]
    rows[0]["thinking_protocol_ok"] = False
    rows[1].update(raw_text="", answer_label="invalid", valid_complete_answer=False)
    rows[2].update(hit_max_tokens=True, output_tokens=64, answer_label="truncated",
                   valid_complete_answer=False)
    sync()
    proof = builder.audit_run(run, root=root, plan=plan, state=state)
    assert proof["cases"] == 48 and proof["main_case_arms"] == 144


def test_quantization_can_fail_norm_gate_without_losing_raw_rescues_or_denominator(
    workspace, monkeypatch,
):
    from scripts import analyze_overnight_run as analyzer

    root, plan, state, *_, _ = workspace
    coarse = make_inputs(root, plan, coarse=True)
    monkeypatch.setattr(builder, "verified_sources", lambda *args: copy.deepcopy(coarse))
    files, jobs = builder.build_inputs(root, plan, state)
    run, _, _, _ = target_ledger(root, files, jobs[0], coarse)
    monkeypatch.setattr(analyzer, "analyze", lambda *args: {
        "run_name": builder.NAME, "signals": {"development_lure_rescue_case_arms": 3},
    })
    result = builder.analyze_run(run, root=root, plan=plan, state=state)
    proof = result["audit"]
    assert proof["main_case_arms"] == 144 and proof["all_main_norm_gates_passed"] is False
    assert all(r["actual_relative_norm_gap"] > .01 for r in proof["norm_comparisons"])
    assert all(r["target_label"] == "correct" for r in proof["norm_comparisons"])
    assert all(r["completion_gate_passed"] is True for r in proof["norm_comparisons"])
    assert all(r["effect_interpretation_allowed"] is False for r in proof["norm_comparisons"])
    assert result["signals"]["norm_valid_original_cat_lure_rescue_case_arms"] == 0
    assert result["signals"]["development_lure_rescue_case_arms"] == 0
    analysis = json.loads((run / "analysis.json").read_bytes())
    assert analysis["MAIN_norm_generic_designated_foil_rescue_signal"] == 3
    assert analysis["MAIN_norm_unqualified_original_cat_lure_rescue_case_arms"] == 3
    matrix = analysis["MAIN_norm_reduction_matrix"]
    main = [r for r in matrix if r["arm"] == "suppress"]
    assert len(main) == 144
    assert sum(r["norm_matching_scope"] == "original_cat_only" for r in main) == 3
    assert sum(r["norm_matching_scope"] == "scaled_safety_not_LOO_norm_matched"
               for r in main) == 141


def source_fixture(workspace, monkeypatch):
    root, plan, state, *_, inputs = workspace
    members = [row["feature_id"] for row in inputs["selection"]["members"]]
    full = copy.deepcopy(inputs["full_values"])
    loo = copy.deepcopy(full)
    full_tensors = copy.deepcopy(inputs["full_tensors"])
    loo_tensors = copy.deepcopy(full_tensors)
    cat_id = inputs["audit"]["case_id"]
    baseline = next(row for row in full["baselines.json"] if row["case_id"] == cat_id)
    loo["selected_features.json"] = {}

    def row_and_delta(values, tensors, name, subset, label):
        delta, active = builder.physical_delta(tensors["states.pt"][cat_id],
                                               values["sparse_activations.json"][cat_id],
                                               tensors["decoder_directions.pt"], subset, 1.0)
        tensors["edit_deltas.pt"][f"{name}:{cat_id}:1.0"] = delta
        return {**baseline, "source_type": name, "arm": "suppress", "fraction": 1.0,
                "raw_text": baseline["correct_answer"] if label == "correct"
                else baseline["lure_answer"], "answer_label": label,
                "active_features": active, "active_feature_count": len(active),
                "edit_l2": float(delta.norm())}

    full["responses.json"] = [row_and_delta(full, full_tensors, "cat24", members, "correct")]
    loo["responses.json"] = []
    for fid in builder.EXCLUDED_IDS:
        name = f"cat24__leave_out_{fid}"
        subset = [m for m in members if m != fid]
        loo["selected_features.json"][name] = {"members": [m for m in inputs["selection"]["members"]
                                                           if m["feature_id"] != fid]}
        loo["responses.json"].append(row_and_delta(loo, loo_tensors, name, subset, "lure"))
    for value in (full, loo):
        for name in builder.cross.REQUIRED:
            value.setdefault(name, {})
    runs = {}
    for identifier in (builder.FULL_ID, builder.LOO_ID, builder.source.SOURCE55):
        item = next(item for item in plan["jobs"] if item["id"] == identifier)
        run = root / state["jobs"][identifier]["run_dir"]
        run.mkdir(parents=True)
        (run / "config.toml").write_bytes((root / item["config"]).read_bytes())
        with zipfile.ZipFile(run / "source.zip", "w") as archive:
            archive.writestr(item["config"], (root / item["config"]).read_bytes())
        runs[identifier] = run

    def sync():
        write_bundle(runs[builder.FULL_ID], full, full_tensors)
        write_bundle(runs[builder.LOO_ID], loo, loo_tensors)
        write_bundle(runs[builder.source.SOURCE55], full,
                     {"decoder_directions.pt": inputs["full_tensors"]["decoder_directions.pt"]})

    calls = []
    monkeypatch.setattr(builder.cross, "audit_run", lambda *args, **kwargs: calls.append("full"))
    monkeypatch.setattr(builder.composition, "audit_run", lambda *args, **kwargs: (
        calls.append("loo") or {"matched_full24_parent": {"status": "matched"}}
    ))
    bridge = [{"case_id": cat_id, "condition": "trap"}]
    monkeypatch.setattr(builder.cross, "source55_data", lambda *args: (
        inputs["selection"], bridge, {"source_job_id": builder.source.SOURCE55},
    ))
    sync()
    return full, loo, full_tensors, loo_tensors, runs, sync, calls


def test_source_verifier_replays_both_auditors_full_archives_and_real_physical_ratios(
    workspace, monkeypatch,
):
    root, plan, state, *_, inputs = workspace
    *_, calls = source_fixture(workspace, monkeypatch)
    result = REAL_VERIFIED_SOURCES(root, plan, state)
    assert calls == ["full", "loo"]
    assert result["asset_bytes"] == inputs["asset_bytes"]
    assert result["audit"]["same48_recipient_states_and_coefficients"] is True
    assert result["audit"]["same_original_decoder"] is True
    assert result["audit"]["state_dtype"] == "torch.bfloat16"
    for reference in result["audit"]["references"]:
        assert reference["fraction"] == reference["reference_edit_l2"] / reference[
            "source_full24_edit_l2"]
        assert reference["reference_active_count"] == 22 and reference["target_active_count"] == 23
        assert reference["reference_bank_feature_count"] == 23
        assert reference["target_bank_feature_count"] == 24


@pytest.mark.parametrize("mutation", [
    "source_pending", "source_fingerprint", "source_config", "asset48", "baseline_raw",
    "tokens", "sparse", "full_dtype", "loo_dtype", "loo_h0", "decoder", "LOO_members",
    "LOO_raw", "full_raw", "delta", "active_count", "source_receipt", "source_tensor",
])
def test_sources_reject_wrong_epoch_archive_coordinates_and_reference_evidence(
    workspace, monkeypatch, mutation,
):
    root, plan, state, *_, inputs = workspace
    full, loo, full_tensors, loo_tensors, runs, sync, _ = source_fixture(workspace, monkeypatch)
    cat_id = inputs["audit"]["case_id"]
    if mutation == "source_pending":
        state["jobs"][builder.LOO_ID]["status"] = "pending"
    elif mutation == "source_fingerprint":
        state["jobs"][builder.LOO_ID]["fingerprint"] = "changed"
    elif mutation == "source_config":
        (runs[builder.LOO_ID] / "config.toml").write_bytes(b"different submitted bytes")
    elif mutation == "asset48":
        loo["original_cohort.json"]["cases"].pop()
    elif mutation == "baseline_raw":
        loo["baselines.json"][0]["raw_text"] = "999"
    elif mutation == "tokens":
        loo["prompt_token_ids.json"][cat_id][0] = 999
    elif mutation == "sparse":
        loo["sparse_activations.json"][cat_id]["70000"] = 1.0
    elif mutation == "full_dtype":
        full_tensors["states.pt"][cat_id] = full_tensors["states.pt"][cat_id].float()
    elif mutation == "loo_dtype":
        loo_tensors["states.pt"][cat_id] = loo_tensors["states.pt"][cat_id].float()
    elif mutation == "loo_h0":
        loo_tensors["states.pt"][cat_id][0] += 1
    elif mutation == "decoder":
        loo_tensors["decoder_directions.pt"][builder.EXCLUDED_IDS[0]][0] += 1
    elif mutation == "LOO_members":
        next(iter(loo["selected_features.json"].values()))["members"].reverse()
    elif mutation == "LOO_raw":
        loo["responses.json"][0]["answer_label"] = "correct"
    elif mutation == "full_raw":
        full["responses.json"][0]["answer_label"] = "lure"
    elif mutation == "delta":
        next(iter(loo_tensors["edit_deltas.pt"].values()))[0] += 1
    elif mutation == "active_count":
        loo["responses.json"][0]["active_feature_count"] -= 1
    sync()
    if mutation == "source_receipt":
        path = runs[builder.LOO_ID] / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["archive_sha256"] = "0" * 64
        path.write_bytes(builder.json_bytes(receipt))
    elif mutation == "source_tensor":
        (runs[builder.LOO_ID] / "artifacts/states.pt").write_bytes(b"altered")
    with pytest.raises((ValueError, TypeError, KeyError, OSError)):
        REAL_VERIFIED_SOURCES(root, plan, state)


@pytest.mark.parametrize("condition", ["ratio_above_one", "duplicate_ratios"])
def test_source_physical_ratios_are_bounded_and_three_distinct_without_rounding(
    workspace, monkeypatch, condition,
):
    root, plan, state, *_, inputs = workspace
    full, loo, full_tensors, loo_tensors, _, sync, _ = source_fixture(workspace, monkeypatch)
    cat_id = inputs["audit"]["case_id"]
    members = [row["feature_id"] for row in inputs["selection"]["members"]]
    if condition == "ratio_above_one":
        # Three normalized opposite decoder columns cancel the excluded feature
        # in the full group. A legitimate LOO can therefore have a larger norm:
        # the bounded design must reject it rather than amplify the full bank.
        negative = -inputs["full_tensors"]["decoder_directions.pt"][builder.EXCLUDED_IDS[0]]
        for tensors in (inputs["full_tensors"], full_tensors, loo_tensors):
            for fid in (100, 101, 102):
                tensors["decoder_directions.pt"][fid] = negative.clone()
    else:
        for values in (full, loo):
            for fid in builder.EXCLUDED_IDS:
                values["sparse_activations.json"][cat_id][str(fid)] = 2.0
    for values, tensors in ((full, full_tensors), (loo, loo_tensors)):
        for row in values["responses.json"]:
            subset = members if row["source_type"] == "cat24" else [
                fid for fid in members if fid != int(row["source_type"].rsplit("_", 1)[-1])
            ]
            delta, active = builder.physical_delta(tensors["states.pt"][cat_id],
                                                   values["sparse_activations.json"][cat_id],
                                                   tensors["decoder_directions.pt"], subset, 1.0)
            row.update(edit_l2=float(delta.norm()), active_features=active,
                       active_feature_count=len(active))
            tensors["edit_deltas.pt"][f'{row["source_type"]}:{cat_id}:1.0'] = delta
    sync()
    expected_message = "can only reduce" if condition == "ratio_above_one" else "share a dose"
    with pytest.raises(ValueError, match=expected_message):
        REAL_VERIFIED_SOURCES(root, plan, state)
