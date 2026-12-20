"""Independent CPU source/receipt/protocol audits; no real queue or model writes."""

from __future__ import annotations

import copy
import io
import json
import tomllib
import zipfile

import pytest
import torch

from experiments.jobs import sae_precision_bridge as bridge
from experiments.runners.overnight_research import fingerprint
from scripts import append_greedy_precision_bridge_20261006 as builder


def tensor_bytes(value):
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def bundle(run, values, tensors, *, manifest=None):
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    raw = {name: builder.json_bytes(value) for name, value in values.items()
           if name != "artifact_manifest.json"}
    raw.update({name: tensor_bytes(value) for name, value in tensors.items()})
    final_manifest = {
        "run_name": bridge.NAME, "job": "sae_precision_bridge", "job_returncode": 0,
        "files": [{"name": name, "size": len(value), "sha256": builder.sha256(value)}
                  for name, value in raw.items()],
    }
    if manifest:
        final_manifest.update(manifest)
    raw["artifact_manifest.json"] = builder.json_bytes(final_manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, value in raw.items():
            archive.writestr(name, value)
            (artifacts / name).write_bytes(value)
    archive_raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full", "archive_sha256": builder.sha256(archive_raw),
        "archive_bytes": len(archive_raw), "baseline_rows": len(values["baselines.json"]),
        "intervention_rows": len(values["responses.json"]),
        "json_files": {name: {"size": len(value), "sha256": builder.sha256(value)}
                       for name, value in raw.items() if name.endswith(".json")},
    }
    (run / "collection_receipt.json").write_bytes(builder.json_bytes(receipt))
    (run / "collection_status.json").write_bytes(builder.json_bytes({
        "status": "collected", "compute_status": "validated_complete"}))
    (run / "exec_status.json").write_bytes(builder.json_bytes({
        "returncode": 0, "failure_codes": [], "done_marker_seen": True,
        "archive_sha256": receipt["archive_sha256"]}))
    return final_manifest


@pytest.fixture
def source_fixture(tmp_path, monkeypatch):
    run = tmp_path / builder.SOURCE_RUN
    run.mkdir(parents=True)
    config_relative = "experiments/configs/source.toml"
    config = {'run': {'name': builder.SOURCE55, 'job': 'sae_type_intervention'}}
    config_raw = builder.render_toml(config).encode()
    (tmp_path / config_relative).parent.mkdir(parents=True)
    (tmp_path / config_relative).write_bytes(config_raw)
    (run / "config.toml").write_bytes(config_raw)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr(config_relative, config_raw)
    entry = {"id": builder.SOURCE55, "config": config_relative}
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "greedy1006",
            "sessions": ["greedy1006-a"], "jobs": [entry]}
    state = {"deadline": plan["deadline"], "jobs": {builder.SOURCE55: {
        "status": "succeeded", "config": config_relative, "fingerprint": fingerprint(entry),
        "run_dir": builder.SOURCE_RUN, "finished_at": "2026-10-06T01:00:00+00:00"}}}
    members = [74064, 80014, 638, *range(100, 121)]
    selection = {"source_type": "cat24", "members": [
        {"feature_id": fid, "decoder_norm": 1.0} for fid in members]}
    decoder = {fid: torch.nn.functional.one_hot(torch.tensor(i), 5120).float()
               for i, fid in enumerate(members)}
    states, deltas, cases, baselines, rows, sparse, tokens = {}, {}, [], [], [], {}, {}
    for index, (cid, condition) in enumerate(zip(bridge.CASE_IDS, bridge.CONDITIONS, strict=True)):
        h0 = torch.zeros(5120, dtype=torch.bfloat16)
        delta = -decoder[members[0]]
        states[cid], deltas[f"cat24:{cid}:1.0"] = h0, delta
        correct, lure = ("0", "50") if index < 2 else ("50", "0")
        raw_text = lure if index == 0 else correct
        baseline = {"case_id": cid, "condition": condition, "seed": 42,
                    "prompt": f"Frozen case {index}\nAnswer:", "correct_answer": correct,
                    "lure_answer": lure, "raw_text": raw_text + "<|im_end|>"}
        baselines.append(baseline)
        cases.append({**baseline, "source_raw_text": baseline["raw_text"],
                      "source_prompt_token_ids": [10, index + 20],
                      "source_residual": h0.float().tolist(), "known_development": True})
        cases[-1].pop("raw_text")
        sparse[cid], tokens[cid] = {str(members[0]): 1.0}, [10, index + 20]
        rows.append({**baseline, "source_type": "cat24", "arm": "suppress", "fraction": 1.0,
                     "raw_text": correct + "<|im_end|>", "active_features": [
                         {"feature_id": members[0], "activation": 1.0, "removed": 1.0}],
                     "active_feature_count": 1, "edit_l2": 1.0,
                     "valid_complete_answer": True, "hit_max_tokens": False,
                     "thinking_protocol_ok": True, "reasoning_tokens": 0,
                     "answer_label": "correct"})
    values = {"baselines.json": baselines, "responses.json": rows,
              "sparse_activations.json": sparse, "prompt_token_ids.json": tokens}
    tensors = {"states.pt": states, "decoder_directions.pt": decoder, "edit_deltas.pt": deltas}
    bundle(run, values, tensors)
    frozen = {"run": run, "bank": {"selections": {"cat24": selection}}, "cases": cases,
              "config_sha256": builder.sha256(config_raw), "source_file_sha256": {},
              "decoder_sha256": {str(fid): bridge.tensor_digest(value)
                                   for fid, value in decoder.items()}}
    monkeypatch.setattr(builder, "frozen_source", lambda *_args, **_kw: copy.deepcopy(frozen))
    return {"root": tmp_path, "run": run, "plan": plan, "state": state,
            "values": values, "tensors": tensors, "frozen": frozen}


def proposal(context):
    return builder.build_inputs(context["root"], context["plan"], context["state"])


def rezip_member(raw, name, value):
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(result, "w") as target:
        for member in source.namelist():
            target.writestr(member, value if member == name else source.read(member))
    return result.getvalue()


def test_canonical_anchor_reuses_only_serialization_id_difference(source_fixture):
    context = source_fixture
    files, _jobs = proposal(context)
    root = context["root"]
    for relative in (builder.ANCHOR_PATH, builder.ASSET_PATH):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[relative])
    original = files[builder.ANCHOR_PATH]
    changed_id = rezip_member(original, "archive/.data/serialization_id", b"0" * 40)
    assert original != changed_id
    before = snapshot(root)
    assert builder.canonical_frozen_anchor_bytes(root, changed_id) == original
    assert snapshot(root) == before


def test_canonical_anchor_cannot_accept_coordinate_or_format_changes(source_fixture):
    context = source_fixture
    files, _jobs = proposal(context)
    root = context["root"]
    for relative in (builder.ANCHOR_PATH, builder.ASSET_PATH):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[relative])
    original = files[builder.ANCHOR_PATH]
    anchors = torch.load(io.BytesIO(original), weights_only=True)
    cid = next(iter(anchors["deltas"]))
    anchors["deltas"][cid][0] += 1
    with pytest.raises(ValueError, match="coordinates changed"):
        builder.canonical_frozen_anchor_bytes(root, tensor_bytes(anchors))
    with pytest.raises(ValueError):
        builder.canonical_frozen_anchor_bytes(
            root, rezip_member(original, "archive/byteorder", b"big"))
    asset = json.loads(files[builder.ASSET_PATH])
    asset["anchor_sha256"] = "0" * 64
    (root / builder.ASSET_PATH).write_bytes(builder.json_bytes(asset))
    with pytest.raises(ValueError, match="original exact byte receipt"):
        builder.canonical_frozen_anchor_bytes(
            root, rezip_member(original, "archive/.data/serialization_id", b"0" * 40))


def target_fixture(context, monkeypatch):
    files, jobs = proposal(context)
    root = context["root"]
    for relative, raw in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    monkeypatch.setattr(builder, "build_inputs", lambda *_args, **_kw: (files, jobs))
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    asset = json.loads(files[builder.ASSET_PATH])
    anchors = torch.load(io.BytesIO(files[builder.ANCHOR_PATH]), weights_only=True)
    originals = {c["case_id"]: c for c in asset["cases"]}
    rows, captured, applied, tokens, first_ids = [], {}, {}, {}, {}
    for item in bridge.planned_attempts():
        phase, cid, arm = item["phase"], item["case_id"], item["arm"]
        case = originals[cid]
        tokens[f"{phase}:{cid}"] = case["source_prompt_token_ids"]
        a = 0 if case["correct_answer"] == "0" else 1
        b = 1 - a
        first_ids[cid] = {"correct_first_token_id": a, "lure_first_token_id": b}
        raw_text = case["source_fixed_raw_text"] if arm == "fixed_alpha1" else (
            case["source_raw_text"])
        if phase == "fp32_head" and cid == bridge.TRAP_ID and arm == "fixed_alpha1":
            raw_text = "50<|im_end|>"
        label = builder.strict_numeric_label(raw_text, case["correct_answer"], case["lure_answer"])
        chosen = 0 if raw_text.startswith("0") else 1
        correct_logit, lure_logit = float(chosen == a), float(chosen == b)
        dtype = "torch.float32" if phase == "fp32_head" else "torch.bfloat16"
        logits = {**first_ids[cid], "correct_first_logit": correct_logit,
                  "lure_first_logit": lure_logit,
                  "lure_minus_correct_first_logit": lure_logit - correct_logit,
                  "global_argmax_token_id": chosen, "global_argmax_tie_count": 1,
                  "global_max_logit": max(correct_logit, lure_logit),
                  "target_first_tokens_tied": False,
                  "correct_first_is_global_max": chosen == a,
                  "lure_first_is_global_max": chosen == b,
                  "head_logits_dtype": dtype, "capture_count": 1}
        captured[":".join((phase, cid, arm))] = anchors["states"][cid].clone()
        applied[":".join((phase, cid, arm))] = (
            (anchors["states"][cid].float() + anchors["deltas"][cid]).to(torch.bfloat16)
            if arm == "fixed_alpha1" else anchors["states"][cid].clone())
        post = applied[":".join((phase, cid, arm))]
        observed_delta = post.float() - anchors["states"][cid].float()
        rows.append({"phase": phase, "case_id": cid, "arm": arm,
                     "model_id": bridge.MODEL, "seed": 42, "enable_thinking": False,
                     "prompt": case["prompt"], "condition": case["condition"],
                     "correct_answer": case["correct_answer"], "lure_answer": case["lure_answer"],
                     "evaluation_role": bridge.ROLE, "known_development": True,
                     "effective_generation_policy": bridge.POLICY, "raw_text": raw_text,
                     "answer_label": label, "evaluation_label": label,
                     "valid_complete_answer": True, "hit_max_tokens": False,
                     "thinking_protocol_ok": True, "reasoning_tokens": 0,
                     "generation_attempts": 1, "output_tokens": 2, "prefill_capture_count": 1,
                     "source_h0_bit_exact": True, "h0_sha256": case["h0_sha256"],
                     "source_h0_max_abs_difference": 0.0, "head_dtype": dtype,
                     "first_token_logits": logits,
                     "fraction": 1.0 if arm == "fixed_alpha1" else 0.0,
                     "edit_l2": case["source_actual_edit_l2"] if arm == "fixed_alpha1" else 0.0,
                     "actual_delta_sha256": case["actual_delta_sha256"] if arm == "fixed_alpha1"
                     else None,
                     "observed_post_sha256": bridge.tensor_digest(post),
                     "observed_actual_delta_sha256": bridge.tensor_digest(observed_delta),
                     "observed_edit_l2": float(observed_delta.norm()),
                     "applied_prefill_capture_count": 1, "applied_state_bit_exact": True,
                     "replacement_sha256": case["replacement_sha256"] if arm == "fixed_alpha1" else
                     case["h0_sha256"] if arm == "identity" else None})
    original = {"non_head_weights_sha256": "a" * 64, "non_head_parameter_elements": 100,
                "head_weight_sha256": "b" * 64, "head_bias_sha256": None,
                "head_weight_as_bf16_sha256": "b" * 64, "head_bias_as_bf16_sha256": None,
                "head_dtype": "torch.bfloat16", "head_shape": [2, 5120]}
    snapshots = [{"phase": phase, **original} for phase in bridge.PHASES]
    snapshots[1].update(head_dtype="torch.float32", head_weight_sha256="c" * 64)
    restoration = {"attempted": True, "passed": True, "snapshot": original}
    runtime = {"model_id": bridge.MODEL, "layer_zero_based": 55, "model_training": False,
               "status": "loaded", "evaluation_role": bridge.ROLE,
               "effective_generation_policy": bridge.POLICY, "head_path": "lm_head",
               "frozen_anchor_sha256": builder.sha256(files[builder.ANCHOR_PATH]),
               "answer_first_token_ids": first_ids, "restoration": restoration, "failure": None,
               "source_output_head_weight_hash_recorded": False}
    values = {"config_snapshot.json": config, "original_cohort.json": asset,
              "provenance_validation.json": {}, "runtime.json": runtime,
              "frozen_anchor_receipt.json": {"path": builder.ANCHOR_PATH,
                  "sha256": builder.sha256(files[builder.ANCHOR_PATH]), "no_SAE_encoding": True},
              "response_ledger.json": rows,
              "baselines.json": [r for r in rows if r["arm"] == "baseline"],
              "responses.json": [r for r in rows if r["arm"] != "baseline"],
              "attempt_ledger.json": [{**item, "status": "completed"}
                                      for item in bridge.planned_attempts()],
              "phase_weight_snapshots.json": snapshots, "prompt_token_ids.json": tokens,
              "summary.json": bridge.summarize_bridge(rows, asset, technical_completed=True,
                  source_identity=True, restoration=restoration),
              "progress.json": {"stage": "complete", "completed": 36, "total": 36}}
    run = root / "results/runs/target"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
    target = {"run": run, "root": root, "files": files, "values": values,
              "tensors": {"captured_states.pt": captured, "applied_states.pt": applied},
              "plan": context["plan"],
              "state": context["state"]}
    repack(target)
    return target


def repack(target, *, manifest=None):
    bundle(target["run"], target["values"], target["tensors"], manifest=manifest)


def audit(target):
    return builder.audit_run(target["run"], root=target["root"],
                             plan=target["plan"], state=target["state"])


def test_proposal_is_pure_deterministic_four_case_36_attempts(source_fixture):
    before = snapshot(source_fixture["root"])
    files, jobs = proposal(source_fixture)
    again, repeated = proposal(source_fixture)
    assert files == again and jobs == repeated
    assert snapshot(source_fixture["root"]) == before
    assert len(files) == 3 and len(jobs) == 1
    entry = jobs[0]
    assert entry["expected_free_generation_attempts"] == 36
    assert entry["expected_baselines"] == 12 and entry["expected_interventions"] == 24
    assert entry["depends_on"] == [builder.SOURCE55]
    asset = json.loads(files[builder.ASSET_PATH])
    assert [c["case_id"] for c in asset["cases"]] == list(bridge.CASE_IDS)
    assert asset["source_provenance"]["source_output_head_weight_hash_recorded"] is False
    assert asset["feature_selection_allowed"] is False
    assert asset["feature_reranking_allowed"] is False
    assert asset["independent_generalization"] is False
    assert "First-token" in asset["interpretation_limit"]
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    assert config["generation"] == {"system_prompt": bridge.SYSTEM, "seeds": [42],
        "do_sample": False, "num_beams": 1, "max_new_tokens": 64}
    assert config["precision_bridge"]["SAE_reencoding"] is False


@pytest.mark.parametrize("mutation", ["pending", "fingerprint", "config", "path", "sourceconfig"])
def test_completed_source_identity_cannot_drift(source_fixture, mutation):
    c = source_fixture
    prior = c["state"]["jobs"][builder.SOURCE55]
    if mutation == "pending":
        prior["status"] = "running"
    elif mutation == "fingerprint":
        prior["fingerprint"] = "0" * 64
    elif mutation == "config":
        prior["config"] = "wrong.toml"
    elif mutation == "path":
        prior["run_dir"] = "results/runs/wrong"
        (c["root"] / prior["run_dir"]).mkdir(parents=True)
    else:
        (c["run"] / "config.toml").write_text("[run]\nname='wrong'\n")
    with pytest.raises(ValueError):
        proposal(c)


@pytest.mark.parametrize("mutation", [
    "dtype", "delta", "norm", "active", "raw", "numeric_truth", "duplicate",
])
def test_source_physical_evidence_cannot_be_relabeled(source_fixture, mutation):
    c = source_fixture
    cid = bridge.CASE_IDS[0]
    if mutation == "dtype":
        c["tensors"]["states.pt"][cid] = c["tensors"]["states.pt"][cid].float()
    elif mutation == "delta":
        c["tensors"]["edit_deltas.pt"][f"cat24:{cid}:1.0"][3] = 1
    elif mutation == "norm":
        c["values"]["responses.json"][0]["edit_l2"] = 2.0
    elif mutation == "active":
        c["values"]["responses.json"][0]["active_features"] = [80014]
    elif mutation == "raw":
        c["values"]["responses.json"][0]["raw_text"] = "explanation 0"
    elif mutation == "numeric_truth":
        c["values"]["responses.json"][0]["raw_text"] = "50<|im_end|>"
    else:
        c["values"]["responses.json"].append(copy.deepcopy(c["values"]["responses.json"][0]))
    bundle(c["run"], c["values"], c["tensors"])
    with pytest.raises(ValueError):
        proposal(c)


@pytest.mark.parametrize("tensor_name", ["states.pt", "decoder_directions.pt", "edit_deltas.pt"])
def test_all_three_source_tensor_files_must_match_archive_and_remote_manifest(
    source_fixture, tensor_name
):
    torch.save({}, source_fixture["run"] / "artifacts" / tensor_name)
    with pytest.raises(ValueError, match="tensor archive/remote hash"):
        proposal(source_fixture)


def test_full_target_keeps_exact_36_denominator_and_restoration(source_fixture, monkeypatch):
    target = target_fixture(source_fixture, monkeypatch)
    before = snapshot(target["root"])
    result = audit(target)
    assert result["precision_causal_gate"] is True
    assert result["completed_free_generation_attempts"] == 36
    assert result["n_baselines"] == 12 and result["n_interventions"] == 24
    assert result["n_cases"] == 4
    assert snapshot(target["root"]) == before


@pytest.mark.parametrize("mutation", [
    "duplicate", "missing", "unknown", "tokens", "prompt", "gold", "seed", "role",
    "replacement", "delta_hash", "edit_norm", "dtype", "captured", "restored_weights",
    "trunk_weights", "argmax_type", "tie_type", "tie_relation", "target_token",
    "raw_label", "progress", "cohort", "source_zip",
])
def test_target_semantic_or_physical_drift_is_rejected(source_fixture, monkeypatch, mutation):
    t = target_fixture(source_fixture, monkeypatch)
    v, row = t["values"], t["values"]["response_ledger.json"][2]
    if mutation == "duplicate":
        v["response_ledger.json"].append(copy.deepcopy(row))
    elif mutation == "missing":
        v["response_ledger.json"].pop()
    elif mutation == "unknown":
        row["case_id"] = "foreign"
    elif mutation == "tokens":
        v["prompt_token_ids.json"][f"{row['phase']}:{row['case_id']}"] = [99]
    elif mutation in {"prompt", "gold", "seed", "role"}:
        key, value = {"prompt": ("prompt", "Changed"), "gold": ("correct_answer", "7"),
                      "seed": ("seed", 43), "role": ("evaluation_role", "final")}[mutation]
        row[key] = value
    elif mutation == "replacement":
        row["replacement_sha256"] = "0" * 64
    elif mutation == "delta_hash":
        row["actual_delta_sha256"] = "0" * 64
    elif mutation == "edit_norm":
        row["edit_l2"] = 2.0
    elif mutation == "dtype":
        row["head_dtype"] = "torch.float32"
    elif mutation == "captured":
        key = ":".join((row["phase"], row["case_id"], row["arm"]))
        t["tensors"]["captured_states.pt"][key][9] = 1
    elif mutation == "restored_weights":
        v["phase_weight_snapshots.json"][2]["head_weight_sha256"] = "d" * 64
    elif mutation == "trunk_weights":
        v["phase_weight_snapshots.json"][1]["non_head_weights_sha256"] = "d" * 64
    elif mutation in {"argmax_type", "tie_type", "tie_relation", "target_token"}:
        key, value = {"argmax_type": ("global_argmax_token_id", True),
                      "tie_type": ("global_argmax_tie_count", True),
                      "tie_relation": ("target_first_tokens_tied", True),
                      "target_token": ("correct_first_token_id", 99)}[mutation]
        row["first_token_logits"][key] = value
    elif mutation == "raw_label":
        row["raw_text"] = "50<|im_end|>"
    elif mutation == "progress":
        v["progress.json"]["total"] = 35
    elif mutation == "cohort":
        v["original_cohort.json"] = {"cases": []}
    else:
        with zipfile.ZipFile(t["run"] / "source.zip", "w") as archive:
            archive.writestr(builder.ASSET_PATH, b"{}")
    repack(t)
    with pytest.raises((ValueError, KeyError)):
        audit(t)


@pytest.mark.parametrize("mutation", ["unpacked_tensor", "receipt_sha", "scope"])
def test_archive_and_receipt_mismatch_fail_closed(source_fixture, monkeypatch, mutation):
    t = target_fixture(source_fixture, monkeypatch)
    if mutation == "unpacked_tensor":
        torch.save({}, t["run"] / "artifacts/captured_states.pt")
    else:
        path = t["run"] / "collection_receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["archive_sha256" if mutation == "receipt_sha" else "scope"] = (
            "0" * 64 if mutation == "receipt_sha" else "partial")
        path.write_bytes(builder.json_bytes(receipt))
    with pytest.raises(ValueError):
        audit(t)


@pytest.mark.parametrize("mutation", [
    "post_missing", "post_direction", "post_dtype", "post_sha", "post_extra",
    "post_capture_bool", "post_gate", "observed_norm",
])
def test_actual_post_hook_tensor_not_only_declared_hash_is_required(
    source_fixture, monkeypatch, mutation
):
    t = target_fixture(source_fixture, monkeypatch)
    row = t["values"]["response_ledger.json"][2]
    key = ":".join((row["phase"], row["case_id"], row["arm"]))
    observed = t["tensors"]["applied_states.pt"]
    if mutation == "post_missing":
        observed.pop(key)
    elif mutation == "post_direction":
        vector = observed[key]
        vector[0], vector[1] = 0, -1
        row["observed_post_sha256"] = bridge.tensor_digest(vector)
        delta = vector.float() - t["tensors"]["captured_states.pt"][key].float()
        row["observed_actual_delta_sha256"] = bridge.tensor_digest(delta)
        assert float(delta.norm()) == row["edit_l2"]
    elif mutation == "post_dtype":
        observed[key] = observed[key].float()
        row["observed_post_sha256"] = bridge.tensor_digest(observed[key])
    elif mutation == "post_sha":
        row["observed_post_sha256"] = "0" * 64
    elif mutation == "post_extra":
        observed["foreign"] = observed[key].clone()
    elif mutation == "post_capture_bool":
        row["applied_prefill_capture_count"] = True
    elif mutation == "post_gate":
        row["applied_state_bit_exact"] = False
    else:
        row["observed_edit_l2"] = 2.0
    repack(t)
    with pytest.raises(ValueError):
        audit(t)


@pytest.mark.parametrize("mutation", [
    "capture_bool", "head_capture_bool", "reasoning_bool", "technical_bool",
    "restore_bool", "runtime_model", "runtime_layer", "training", "anchor_hash",
    "source_head_hash_claim", "global_max_flag", "impossible_global_max",
    "manifest_returncode", "manifest_job", "manifest_run", "row_evaluation_label",
])
def test_runtime_typed_counts_and_first_logit_evidence_cannot_be_promoted(
    source_fixture, monkeypatch, mutation
):
    t = target_fixture(source_fixture, monkeypatch)
    v, row = t["values"], t["values"]["response_ledger.json"][2]
    manifest = None
    if mutation == "capture_bool":
        row["prefill_capture_count"] = True
    elif mutation == "head_capture_bool":
        row["first_token_logits"]["capture_count"] = True
    elif mutation == "reasoning_bool":
        row["reasoning_tokens"] = False
    elif mutation == "technical_bool":
        v["summary.json"]["technical_completed"] = 1
    elif mutation == "restore_bool":
        v["runtime.json"]["restoration"]["passed"] = 1
    elif mutation in {"runtime_model", "runtime_layer", "training", "anchor_hash",
                       "source_head_hash_claim"}:
        key, value = {
            "runtime_model": ("model_id", "Qwen/Qwen3.5-9B"),
            "runtime_layer": ("layer_zero_based", 47),
            "training": ("model_training", True),
            "anchor_hash": ("frozen_anchor_sha256", "0" * 64),
            "source_head_hash_claim": ("source_output_head_weight_hash_recorded", True),
        }[mutation]
        v["runtime.json"][key] = value
    elif mutation == "global_max_flag":
        row["first_token_logits"]["lure_first_is_global_max"] = True
    elif mutation == "impossible_global_max":
        row["first_token_logits"]["global_argmax_token_id"] = (
            row["first_token_logits"]["lure_first_token_id"])
    elif mutation.startswith("manifest_"):
        key, value = {"manifest_returncode": ("job_returncode", 1),
                      "manifest_job": ("job", "other_job"),
                      "manifest_run": ("run_name", "foreign")}[mutation]
        manifest = {key: value}
    else:
        row["evaluation_label"] = "lure"
    repack(t, manifest=manifest)
    with pytest.raises(ValueError):
        audit(t)


def test_partial_technical_failure_kept_without_precision_promotion(source_fixture, monkeypatch):
    t = target_fixture(source_fixture, monkeypatch)
    v = t["values"]
    v["response_ledger.json"] = v["response_ledger.json"][:1]
    rows = v["response_ledger.json"]
    v["baselines.json"], v["responses.json"] = rows, []
    for item in v["attempt_ledger.json"]:
        item["status"] = "completed" if item == {**bridge.planned_attempts()[0],
                                                  "status": "completed"} else "not_run"
    t["tensors"]["captured_states.pt"] = {
        ":".join((r["phase"], r["case_id"], r["arm"])):
        t["tensors"]["captured_states.pt"][":".join((r["phase"], r["case_id"], r["arm"]))]
        for r in rows}
    t["tensors"]["applied_states.pt"] = {
        ":".join((r["phase"], r["case_id"], r["arm"])):
        t["tensors"]["applied_states.pt"][":".join((r["phase"], r["case_id"], r["arm"]))]
        for r in rows}
    v["runtime.json"]["failure"] = {"stage": "diagnostic", "exception_type": "RuntimeError"}
    v["summary.json"] = bridge.summarize_bridge(rows, v["original_cohort.json"],
        technical_completed=False, source_identity=True,
        restoration=v["runtime.json"]["restoration"])
    v["progress.json"].update(stage="technical_failure", completed=1)
    repack(t)
    result = audit(t)
    assert result["precision_causal_gate"] is False
    assert result["status"] == "technical_failure_precision_diagnostic"
    assert result["expected_free_generation_attempts"] == 36
    assert result["completed_free_generation_attempts"] == 1


@pytest.mark.parametrize("invalid", ["truncated", "protocol"])
def test_invalid_outputs_stay_in_full_attempt_denominator(source_fixture, monkeypatch, invalid):
    t = target_fixture(source_fixture, monkeypatch)
    v, row = t["values"], t["values"]["response_ledger.json"][2]
    row["valid_complete_answer"] = False
    if invalid == "truncated":
        row.update(hit_max_tokens=True, output_tokens=64, evaluation_label="truncated")
    else:
        row.update(thinking_protocol_ok=False, evaluation_label="invalid")
    v["summary.json"] = bridge.summarize_bridge(v["response_ledger.json"],
        v["original_cohort.json"], technical_completed=True, source_identity=True,
        restoration=v["runtime.json"]["restoration"])
    repack(t)
    result = audit(t)
    assert result["precision_causal_gate"] is False
    assert result["completed_free_generation_attempts"] == 36
    assert result["invalid_complete_output"] == 1


def test_prepare_default_dry_and_apply_idempotent_in_temp_only(source_fixture):
    c = source_fixture
    queue, state = c["root"] / "queue.json", c["root"] / "state.json"
    queue.write_bytes(builder.json_bytes(c["plan"]))
    state.write_bytes(builder.json_bytes(c["state"]))
    before = snapshot(c["root"])
    result = builder.prepare(queue, root=c["root"], state_path=state)
    assert result["applied"] is False and result["proposed_files"] == 3
    assert snapshot(c["root"]) == before
    applied = builder.prepare(queue, root=c["root"], state_path=state, apply=True)
    assert applied["resulting_jobs"] == 2
    fixed = snapshot(c["root"])
    again = builder.prepare(queue, root=c["root"], state_path=state, apply=True)
    assert again["resulting_jobs"] == 2 and snapshot(c["root"]) == fixed


@pytest.mark.parametrize("changed", ["queue", "source_state"])
def test_apply_rejects_changed_queue_or_completed_source(source_fixture, monkeypatch, changed):
    c = source_fixture
    queue, state = c["root"] / "queue.json", c["root"] / "state.json"
    queue.write_bytes(builder.json_bytes(c["plan"]))
    state.write_bytes(builder.json_bytes(c["state"]))
    original = builder.save_fixed
    altered = False

    def save(path, raw):
        nonlocal altered
        original(path, raw)
        if not altered:
            altered = True
            if changed == "queue":
                updated = copy.deepcopy(c["plan"])
                updated["unrelated_field"] = "changed"
                queue.write_bytes(builder.json_bytes(updated))
            else:
                updated = copy.deepcopy(c["state"])
                updated["jobs"][builder.SOURCE55]["status"] = "running"
                state.write_bytes(builder.json_bytes(updated))

    monkeypatch.setattr(builder, "save_fixed", save)
    with pytest.raises(ValueError):
        builder.prepare(queue, root=c["root"], state_path=state, apply=True)
    assert all(j["id"] != bridge.NAME for j in json.loads(queue.read_bytes())["jobs"])
