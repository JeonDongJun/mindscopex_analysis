from __future__ import annotations

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_greedy_cat_component_precision import fixture_inputs

from experiments.jobs import greedy_cat_component_precision as component
from scripts import append_greedy_cat_component_precision_20261006 as builder
from scripts.append_greedy_fresh_transfer_20261006 import render_toml


def write_json(path, value):
    path.write_bytes(builder.encoded(value))


def read_json(path):
    return json.loads(path.read_bytes())


def freeze_bundle(run):
    artifacts = run / "artifacts"
    name = component.PREFIX + "01"
    manifest = {
        "run_name": name,
        "job": component.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + name,
        "files": [
            {"name": p.name, "size": p.stat().st_size, "sha256": builder.sha256(p.read_bytes())}
            for p in sorted(artifacts.iterdir())
            if p.name != "artifact_manifest.json"
        ],
    }
    write_json(artifacts / "artifact_manifest.json", manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(artifacts.iterdir()):
            archive.write(p, p.name)
    raw = (run / "artifacts.zip").read_bytes()
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": builder.sha256(raw),
            "archive_bytes": len(raw),
            "baseline_rows": len(read_json(artifacts / "baselines.json")),
            "intervention_rows": len(read_json(artifacts / "responses.json")),
            "json_files": {
                p.name: {"size": p.stat().st_size, "sha256": builder.sha256(p.read_bytes())}
                for p in artifacts.glob("*.json")
            },
        },
    )
    write_json(
        run / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete"},
    )
    write_json(
        run / "exec_status.json",
        {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": True,
            "archive_sha256": builder.sha256(raw),
        },
    )


@pytest.fixture(scope="module")
def complete_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("cat_component_source")
    asset, basis, model = fixture_inputs()
    path = root / builder.JOB_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((builder.ROOT / builder.JOB_PATH).read_bytes())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), copy.deepcopy(basis))
        )
        files, jobs = builder.build_inputs(root, {"jobs": []}, {"jobs": {}})
    for name, raw in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    config = tomllib.loads(files[builder.config_path(1)].decode())
    run = root / "results/runs" / (component.PREFIX + "01")
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.config_path(1)])
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
        archive.writestr(builder.JOB_PATH, (root / builder.JOB_PATH).read_bytes())
    own_asset = {**asset, "chunk": 1}
    attempts = component.planned_attempts(asset["cases"], 1)
    rows, captured, applied, tokens = [], {}, {}, {}
    cases = {c["case_id"]: c for c in asset["cases"]}
    reference_by_phase = {
        r["phase"]: r["first_token_logits"] for r in asset["source_curve_full_references"]
    }
    reference_by_phase[component.PHASES[2]] = asset["source_restoration_references"][0][
        "first_token_logits"
    ]
    baselines = {}
    for attempt in attempts:
        k, cid = component.key(attempt), attempt["case_id"]
        case, h0 = cases[cid], basis["states"][cid]
        post, geometry = component.expected_post(attempt, basis)
        # Degenerate zero-decoder CPU fixture: only source controls are real;
        # every other exact replacement reuses that phase's first baseline.
        actual = attempt["scope"] != "component_diagnostic" or (
            attempt["bank"] == "full24"
            and attempt["control_kind"] == "main"
            and cid in component.CASE_IDS
        )
        row = {
            **{f: v for f, v in attempt.items() if f != "status"},
            "condition_key": k,
            "model_id": component.MODEL,
            "case_id": cid,
            "family": case["condition"],
            "enable_thinking": False,
            "prompt": case["prompt"],
            "correct_answer": "0",
            "lure_answer": "50",
            "raw_text": "0<|im_end|>",
            "thinking": "",
            "answer": "0",
            "answer_label": "correct",
            "legacy_answer_label": "other",
            "input_tokens": 1,
            "output_tokens": 2,
            "elapsed_seconds": 0.01,
            "seed": 42,
            "hit_max_tokens": False,
            "reasoning_tokens": 0,
            "thinking_protocol_ok": True,
            "generation_attempts": 1,
            "condition": case["condition"],
            "known_development": True,
            "evaluation_role": component.ROLE,
            "effective_generation_policy": component.POLICY,
            "valid_complete_answer": True,
            "evaluation_label": "correct",
            "source_h0_bit_exact": True,
            "applied_state_bit_exact": True,
            "h0_sha256": component.tensor_digest(h0),
            "observed_post_sha256": component.tensor_digest(post),
            "actual_delta_sha256": component.tensor_digest(post.float() - h0.float()),
            "actual_edit_l2": component.physical_norm(post.float() - h0.float()),
            "prefill_capture_count": 1,
            "applied_prefill_capture_count": 1,
            "prompt_token_ids": [1],
            "first_token_logits": copy.deepcopy(reference_by_phase[attempt["phase"]]),
            "head_dtype": "torch.float32"
            if attempt["phase"] == component.PHASES[1]
            else "torch.bfloat16",
            "control_geometry": geometry,
            "generation_reused_noop": not actual,
            "capture_evidence_scope": "actual_current_condition"
            if actual
            else "prior_actual_identical_replacement",
            "actual_capture_calls_this_condition": 1 if actual else 0,
            "reused_from_condition_key": None if actual else baselines[(attempt["phase"], cid)],
        }
        if attempt["arm"] == "baseline":
            baselines[(attempt["phase"], cid)] = k
        attempt["status"] = "completed" if actual else "noop_reused"
        rows.append(row)
        captured[k], applied[k] = h0, post
        tokens[f"{attempt['phase']}:{cid}"] = [1]
    initial = {k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"}
    runtime = {
        "evaluation_role": component.ROLE,
        "effective_generation_policy": component.POLICY,
        "restoration": {"passed": True, "snapshot": initial},
        "source_weight_identity_passed": True,
        "loaded_initial_weight_snapshot": initial,
        "failure": None,
        "model_id": component.MODEL,
        "layer_zero_based": 55,
        "model_training": False,
        "head_path": "lm_head",
        "frozen_basis_sha256": config["component_precision"]["basis_sha256"],
        "answer_first_token_ids": {
            cid: {"correct_first_token_id": 0, "lure_first_token_id": 1} for cid in cases
        },
        "checkpoint_policy": {
            "atomic_block_conditions": 32,
            "full_ledger_every_conditions": 32,
            "actual_pre_post_preserved_each_condition": True,
        },
    }
    summary = component.summarize(
        rows,
        attempts,
        own_asset,
        technical_completed=True,
        source_identity=True,
        source_weights=True,
        restoration=runtime["restoration"],
    )
    summary["elapsed_seconds"] = 1.0
    for name, value in {
        "config_snapshot.json": config,
        "original_cohort.json": own_asset,
        "provenance_validation.json": {},
        "runtime.json": runtime,
        "baselines.json": [r for r in rows if r["arm"] == "baseline"],
        "responses.json": [r for r in rows if r["arm"] != "baseline"],
        "response_ledger.json": rows,
        "attempt_ledger.json": attempts,
        "phase_weight_snapshots.json": asset["source_weight_snapshots"],
        "prompt_token_ids.json": tokens,
        "frozen_control_receipts.json": basis["control_receipts"],
        "summary.json": summary,
        "progress.json": {
            "stage": "complete",
            "completed": 4630,
            "total": 4630,
            "elapsed_seconds": 1.0,
        },
    }.items():
        write_json(artifacts / name, value)
    torch.save(captured, artifacts / "captured_states.pt")
    torch.save(applied, artifacts / "applied_states.pt")
    for block, first in enumerate(range(0, len(attempts), 32)):
        last = min(first + 32, len(attempts))
        selected = attempts[first:last]
        keys = {component.key(a) for a in selected}
        write_json(
            artifacts / f"checkpoint_{block:04d}.json",
            {
                "first_condition_index": first,
                "end_condition_index_exclusive": last,
                "attempts": selected,
                "responses": [r for r in rows if r["condition_key"] in keys],
            },
        )
        torch.save(
            {k: v for k, v in captured.items() if k in keys},
            artifacts / f"checkpoint_pre_{block:04d}.pt",
        )
        torch.save(
            {k: v for k, v in applied.items() if k in keys},
            artifacts / f"checkpoint_post_{block:04d}.pt",
        )
    (artifacts / "frozen_basis.pt").write_bytes(files[builder.BASIS_PATH])
    (artifacts / "job.log").write_text(
        "DONE cat component precision: completed_known_development_diagnostic; "
        "4630 planned conditions\n",
        encoding="utf8",
    )
    freeze_bundle(run)
    return root, run, asset, basis, files, jobs


@pytest.fixture
def audit_fixture(tmp_path, monkeypatch, complete_fixture):
    root, run, asset, basis, files, jobs = complete_fixture
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    monkeypatch.setattr(
        builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), copy.deepcopy(basis))
    )
    return tmp_path, tmp_path / run.relative_to(root), asset, basis, files, jobs


def test_pure5files3jobs_actualmath_denominators(audit_fixture):
    root, run, asset, basis, _, _ = audit_fixture
    files, jobs = builder.build_inputs(root, {"jobs": []}, {"jobs": {}})
    again, repeated = builder.build_inputs(root, {"jobs": []}, {"jobs": {}})
    assert files == again and jobs == repeated and len(files) == 5 and len(jobs) == 3
    assert sum(j["expected_free_generation_attempts"] for j in jobs) == 13890
    for i, j in enumerate(jobs, 1):
        config = tomllib.loads(files[builder.config_path(i)].decode())
        assert config["component_precision"]["chunk"] == i
        assert j["depends_on"] == [builder.SOURCE_MAIN, builder.SOURCE_CURVE]
        assert j["analysis"][0]["argv"][0] == builder.NATIVE_PYTHON
        assert j["expected_cases"] == 9 and j["expected_baselines"] == 27
        assert j["max_attempts"] == 1 and j["independent_generalization"] is False
        assert "cpu_audit_bridge" not in str(j["analysis"])


def test_full4630_independent_readonly_audit(audit_fixture):
    root, run, _, _, _, _ = audit_fixture
    before = {
        p.relative_to(root): builder.sha256(p.read_bytes()) for p in root.rglob("*") if p.is_file()
    }
    proof = builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
    assert proof["component_precision_gate"] is True
    assert proof["planned_generations_max"] == 4630 and proof["planned_intervention_slots"] == 4572
    assert proof["unique_inputs_across_chunks"] == 9
    assert proof["n_noop_reused"] == 4556 and proof["total_generated_responses"] == 74
    assert proof["audit"]["full_all_members_CRC_SHA_unpacked_verified"] is True
    assert before == {
        p.relative_to(root): builder.sha256(p.read_bytes()) for p in root.rglob("*") if p.is_file()
    }
    assert not (run / "analysis.json").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("fraction", 1.0),
        ("fraction", True),
        ("seed", 42.0),
        ("known_development", 1),
        ("generation_attempts", 2),
        ("enable_thinking", True),
        ("head_dtype", "torch.float32"),
        ("reasoning_tokens", False),
        ("output_tokens", 65),
        ("input_tokens", 2),
        ("elapsed_seconds", float("nan")),
        ("thinking_protocol_ok", 1),
        ("evaluation_label", "lure"),
        ("prompt", "New outcome-selected prompt"),
        ("source_h0_bit_exact", 1),
        ("applied_state_bit_exact", False),
        ("actual_edit_l2", 1.0),
        ("actual_delta_sha256", "0" * 64),
        ("observed_post_sha256", "0" * 64),
        ("prefill_capture_count", True),
        ("condition_key", "other_condition"),
        ("control_kind", "selected_best"),
        ("generation_reused_noop", 1),
        ("reused_from_condition_key", "different_condition"),
    ],
)
def test_resigned_typed_raw_row_mutation_rejected(audit_fixture, field, value):
    root, run, _, _, _, _ = audit_fixture
    path = run / "artifacts/response_ledger.json"
    rows = read_json(path)
    rows[0][field] = value
    write_json(path, rows)
    freeze_bundle(run)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


@pytest.mark.parametrize(
    "kind",
    [
        "summary_bool",
        "summary_count",
        "progress_bool",
        "progress_total",
        "runtime_weight",
        "restore_sha",
        "prompt_ids",
        "answer_ids",
        "firstlogits",
        "duplicate_row",
        "missing_row",
        "actual_status",
        "unknown_arm",
        "geometry",
        "snapshot",
        "full_basis",
        "sourcezip",
        "source_config",
        "missing_done",
        "remote_failed",
        "receipt_scope",
        "archive_crc",
        "unpacked_bytes",
        "post_same_norm_other_direction",
    ],
)
def test_resigned_complete_evidence_mutations_rejected(audit_fixture, kind):
    root, run, _, _, _, _ = audit_fixture
    artifacts = run / "artifacts"
    mapping = {
        "summary_bool": ("summary.json", "component_precision_gate", 1),
        "summary_count": ("summary.json", "n_baselines", 28),
        "progress_bool": ("progress.json", "completed", True),
        "progress_total": ("progress.json", "total", 4629),
        "runtime_weight": ("runtime.json", "source_weight_identity_passed", 1),
    }
    if kind in mapping:
        name, field, value = mapping[kind]
        data = read_json(artifacts / name)
        data[field] = value
        write_json(artifacts / name, data)
    elif kind == "restore_sha":
        data = read_json(artifacts / "runtime.json")
        data["restoration"]["snapshot"]["head_weight_sha256"] = "0" * 64
        write_json(artifacts / "runtime.json", data)
    elif kind in {"prompt_ids", "answer_ids"}:
        name = "prompt_token_ids.json" if kind == "prompt_ids" else "runtime.json"
        data = read_json(artifacts / name)
        if kind == "prompt_ids":
            data[next(iter(data))] = [2]
        else:
            data["answer_first_token_ids"][component.CASE_IDS[0]]["correct_first_token_id"] = 1
        write_json(artifacts / name, data)
    elif kind in {"duplicate_row", "missing_row", "firstlogits", "geometry"}:
        data = read_json(artifacts / "response_ledger.json")
        if kind == "duplicate_row":
            data.append(data[0])
        elif kind == "missing_row":
            data.pop()
        elif kind == "firstlogits":
            data[0]["first_token_logits"]["global_max_logit"] = -1.0
        else:
            data[20]["control_geometry"]["actual_l2"] = 1.0
        write_json(artifacts / "response_ledger.json", data)
    elif kind in {"actual_status", "unknown_arm"}:
        data = read_json(artifacts / "attempt_ledger.json")
        data[0]["status" if kind == "actual_status" else "arm"] = (
            "unavailable" if kind == "actual_status" else "selected_best"
        )
        write_json(artifacts / "attempt_ledger.json", data)
    elif kind == "snapshot":
        data = read_json(artifacts / "phase_weight_snapshots.json")
        data[1]["non_head_weights_sha256"] = "0" * 64
        write_json(artifacts / "phase_weight_snapshots.json", data)
    elif kind == "full_basis":
        raw = (artifacts / "frozen_basis.pt").read_bytes()
        (artifacts / "frozen_basis.pt").write_bytes(raw + b"foreign")
    elif kind == "sourcezip":
        with zipfile.ZipFile(run / "source.zip", "a") as uploaded:
            uploaded.writestr(builder.JOB_PATH, b"foreign source")
    elif kind == "source_config":
        data = tomllib.loads((run / "config.toml").read_text())
        data["generation"]["max_new_tokens"] = 4096
        (run / "config.toml").write_text(render_toml(data), encoding="utf8")
    elif kind in {"missing_done", "remote_failed"}:
        (artifacts / "job.log").write_text(
            "none\n" if kind == "missing_done" else "JOB_FAILED returncode=1\n", encoding="utf8"
        )
    elif kind == "post_same_norm_other_direction":
        states = torch.load(artifacts / "applied_states.pt", weights_only=True)
        oldkey = next(iter(states))
        states[oldkey] = states[oldkey].clone()
        states[oldkey][3] = 1.0
        torch.save(states, artifacts / "applied_states.pt")
    freeze_bundle(run)
    if kind == "receipt_scope":
        data = read_json(run / "collection_receipt.json")
        data["scope"] = "critical_json"
        write_json(run / "collection_receipt.json", data)
    elif kind == "archive_crc":
        raw = (run / "artifacts.zip").read_bytes()
        (run / "artifacts.zip").write_bytes(raw[:-100])
    elif kind == "unpacked_bytes":
        (artifacts / "runtime.json").write_bytes(b"{}")
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})


def test_existing_semantic_key_order_keeps_original_sha(audit_fixture):
    root, _, asset, _, _, _ = audit_fixture
    path = root / builder.ASSET_PATH
    raw = json.dumps(dict(reversed(list(asset.items()))), indent=4).encode()
    path.write_bytes(raw)
    files, _ = builder.build_inputs(root, {"jobs": []}, {"jobs": {}})
    assert files[builder.ASSET_PATH] == raw
    assert tomllib.loads(files[builder.config_path(1)].decode())["provenance"][
        "cohort_sha256"
    ] == builder.sha256(raw)
    changed = read_json(path)
    changed["feature_selection_allowed"] = True
    write_json(path, changed)
    with pytest.raises(ValueError, match="semantically"):
        builder.build_inputs(root, {"jobs": []}, {"jobs": {}})


def test_crossos_serialization_id_only_preserves_registered_bytes(audit_fixture):
    root, _, _, _, files, _ = audit_fixture
    raw = files[builder.BASIS_PATH]
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as old, zipfile.ZipFile(buffer, "w") as new:
        for name in old.namelist():
            new.writestr(
                name,
                b"other platform ID"
                if name.endswith("/.data/serialization_id")
                else old.read(name),
            )
    changed = buffer.getvalue()
    assert builder.canonical_basis_bytes(root, changed) == raw


def test_same_norm_other_coordinates_canonical_refused(audit_fixture):
    root, _, _, basis, _, _ = audit_fixture
    modified = copy.deepcopy(basis)
    cid = component.CASE_IDS[0]
    modified["states"][cid][3] = 1.0
    stream = io.BytesIO()
    torch.save(modified, stream)
    with pytest.raises(ValueError, match="coordinates"):
        builder.canonical_basis_bytes(root, stream.getvalue())


def test_default_prepare_append_cas_idempotent(audit_fixture, monkeypatch):
    root, _, _, _, _, _ = audit_fixture
    queue, state = root / "queue.json", root / "state.json"
    original = {
        "deadline": "2026-10-06T23:00:00+09:00",
        "jobs": [],
        "sessions": ["test-a"],
        "session_prefix": "test",
    }
    write_json(queue, original)
    write_json(state, {"deadline": original["deadline"], "jobs": {}})
    before = queue.read_bytes()
    monkeypatch.setattr(builder, "validate_plan", lambda *_a: None)
    monkeypatch.setattr(builder, "validate_completed_sources_unchanged", lambda *_a: None)
    assert (
        builder.prepare(queue, root=root, state_path=state)["applied"] is False
        and queue.read_bytes() == before
    )
    first = builder.prepare(queue, root=root, state_path=state, apply=True)
    again = builder.prepare(queue, root=root, state_path=state, apply=True)
    assert first["resulting_jobs"] == again["resulting_jobs"] == 3
    assert read_json(state)["jobs"] == {}


def test_apply_source_changed_cas_rejected(audit_fixture, monkeypatch):
    root, _, _, _, _, _ = audit_fixture
    queue, state = root / "queue.json", root / "state.json"
    write_json(
        queue,
        {
            "deadline": "2026-10-06T23:00:00+09:00",
            "jobs": [],
            "sessions": ["test-a"],
            "session_prefix": "test",
        },
    )
    write_json(state, {"deadline": "2026-10-06T23:00:00+09:00", "jobs": {}})
    monkeypatch.setattr(
        builder, "validate_plan", lambda *_a: queue.write_bytes(b"changed concurrently")
    )
    with pytest.raises(ValueError, match="Queue_changed"):
        builder.prepare(queue, root=root, state_path=state, apply=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("chunk", True),
        ("amplitudes", [1.0]),
        ("SAE_reencoding", True),
        ("basis_sha256", "0" * 64),
        ("automatic_feature_selection", True),
    ],
)
def test_frozen_config_recipe_mutation_rejected(audit_fixture, field, value):
    root, _, asset, basis, files, _ = audit_fixture
    config = tomllib.loads(files[builder.config_path(1)].decode())
    config["component_precision"][field] = value
    with pytest.raises(ValueError):
        builder.validate_inputs(config, asset, basis, files[builder.BASIS_PATH], root=root)


def test_analyze_only_explicit_write_no_minset_claim(audit_fixture):
    root, run, _, _, _, _ = audit_fixture
    result = builder.analyze_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
    assert result["signals"]["component_precision_technical_gate"] == 1
    value = read_json(run / "analysis.json")
    assert value["n_cases"] == value["unique_items"] == 9
    assert "No best-feature/dose" in value["limitations"]
    assert value["summary"]["independent_generalization"] is False


@pytest.mark.parametrize("kind", ["status", "fingerprint", "config", "run_dir", "submitted_bytes"])
def test_exact_completed_source_guard_failure_preserves_original(tmp_path, kind):
    name, relative = "original_source", "results/runs/source"
    entry = {"id": name, "config": "experiments/configs/source.toml"}
    path = tmp_path / entry["config"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fixed config")
    run = tmp_path / relative
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(b"fixed config")
    (run / "source.zip").write_bytes(b"archived input")
    record = {
        "status": "succeeded",
        "fingerprint": builder.fingerprint(entry),
        "config": entry["config"],
        "run_dir": str(run),
    }
    state = {"jobs": {name: record}}
    verified, proof = builder.frozen_completed_source(
        tmp_path, {"jobs": [entry]}, state, name, relative
    )
    assert verified == run.resolve() and proof["source_zip_sha256"] == builder.sha256(
        b"archived input"
    )
    if kind == "status":
        record["status"] = "failed"
    elif kind == "fingerprint":
        record["fingerprint"] = "other"
    elif kind == "config":
        record["config"] = "other.toml"
    elif kind == "run_dir":
        foreign = tmp_path / "results/runs/foreign_source"
        foreign.mkdir()
        record["run_dir"] = str(foreign)
    else:
        (run / "config.toml").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Exact_completed_source"):
        builder.frozen_completed_source(tmp_path, {"jobs": [entry]}, state, name, relative)
    assert state["jobs"][name] is record and (run / "source.zip").read_bytes() == b"archived input"


def test_block_checkpoint_resigned_body_cannot_override_full_actual_evidence(audit_fixture):
    root, run, _, _, _, _ = audit_fixture
    path = run / "artifacts/checkpoint_0000.json"
    value = read_json(path)
    value["responses"][0]["raw_text"] = "50<|im_end|>"
    write_json(path, value)
    freeze_bundle(run)
    with pytest.raises(ValueError, match="Durable_response"):
        builder.audit_run(run, root=root, plan={"jobs": []}, state={"jobs": {}})
