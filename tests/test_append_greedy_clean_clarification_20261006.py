"""FULL evidence, source immutability and append-only clean-screen regressions."""

from __future__ import annotations

import copy
import io
import json
import os
import subprocess
import sys
import tomllib
import zipfile

import pytest
import torch
from test_greedy_clean_clarification import complete_rows

from experiments.jobs import greedy_clean_clarification as clean
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.generation import (
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from scripts import append_greedy_clean_clarification_20261006 as builder


@pytest.fixture(scope="module")
def actual():
    return builder.build_inputs()


@pytest.fixture
def root(tmp_path, monkeypatch, actual):
    files, _ = actual
    inventory = json.loads(files[builder.INVENTORY_PATH])
    states = files[builder.STATES_PATH]
    for relative in (*builder.HELPERS, builder.JOB_PATH):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((builder.ROOT / relative).read_bytes())
    monkeypatch.setattr(builder, "source_inputs", lambda *_: (copy.deepcopy(inventory), states))
    source = {"id": builder.parent.NAME, "config": builder.parent.CONFIG_PATH}
    state = {
        "deadline": "2026-10-06T23:00:00+09:00",
        "jobs": {
            source["id"]: {
                "status": "succeeded",
                "fingerprint": builder.fingerprint(source),
                "config": source["config"],
                "run_dir": "source136",
                "finished_at": "frozen",
            }
        },
    }
    queue = tmp_path / builder.QUEUE_PATH
    queue.parent.mkdir(parents=True, exist_ok=True)
    queue.write_bytes(builder.encoded({"deadline": state["deadline"], "jobs": [source]}))
    state_file = tmp_path / builder.STATE_PATH
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_bytes(builder.encoded(state))
    return tmp_path


def write_bundle(run, values, binaries):
    folder = run / "artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    blobs = {
        name: builder.encoded(value)
        for name, value in values.items()
        if name != "artifact_manifest.json"
    }
    blobs.update(binaries)
    blobs["job.log"] = (
        "DONE clean clarification: 48 actual generations, 16 frozen clean rewrites\n"
        "ARTIFACT_DIR=/content/mindscopex_artifacts/" + clean.NAME + "\n"
    ).encode()
    manifest = {
        "run_name": clean.NAME,
        "job": clean.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + clean.NAME,
        "files": [
            {"name": name, "size": len(raw), "sha256": builder.sha256(raw)}
            for name, raw in sorted(blobs.items())
        ],
    }
    if "artifact_manifest.json" in values:
        for key in ("run_name", "job", "job_returncode", "remote_run_dir"):
            manifest[key] = values["artifact_manifest.json"][key]
    blobs["artifact_manifest.json"] = builder.encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in blobs.items():
            archive.writestr(name, raw)
            (folder / name).write_bytes(raw)
    raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "archive_sha256": builder.sha256(raw),
        "archive_bytes": len(raw),
        "baseline_rows": 48,
        "intervention_rows": 0,
        "json_files": {
            name: {"size": len(blobs[name]), "sha256": builder.sha256(blobs[name])}
            for name in builder.REQUIRED
        },
    }
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(
        builder.encoded({"status": "collected", "compute_status": "validated_complete"})
    )
    (run / "exec_status.json").write_bytes(
        builder.encoded(
            {
                "returncode": 0,
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": receipt["archive_sha256"],
            }
        )
    )


@pytest.fixture
def target(root):
    files, _ = builder.build_inputs(root)
    inventory = json.loads(files[builder.INVENTORY_PATH])
    config = tomllib.loads(files[builder.CONFIG_PATH].decode())
    anchors = torch.load(
        io.BytesIO(files[builder.STATES_PATH]), weights_only=True, map_location="cpu"
    )
    rows, states, identities = complete_rows(inventory, anchors)
    run = root / "results/runs/target_clean_screen"
    run.mkdir(parents=True)
    (run / "config.toml").write_bytes(files[builder.CONFIG_PATH])
    with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
        for name in (builder.JOB_PATH, *builder.HELPERS):
            archive.writestr(name, (root / name).read_bytes())
    values = {
        "config_snapshot.json": config,
        "cohort.json": inventory,
        "case_metadata.json": inventory["cases"],
        "cached_source_rows.json": inventory["cached_source_rows"],
        "source_evidence.json": inventory["source_evidence"],
        "model_proof.json": inventory["source_model_proof"],
        "runtime.json": builder.runtime_recipe(config, inventory["source_model_proof"]),
        "baselines.json": rows,
        "responses.json": [],
        "sanity_identity.json": identities,
        "prompt_token_ids.json": {
            r["case_id"] + ("::ON" if r["enable_thinking"] else "::OFF"): r["prompt_token_ids"]
            for r in rows
        },
        "summary.json": clean.summary(
            rows, inventory["cached_source_rows"], inventory["cases"], identities, complete=True
        ),
        "progress.json": {
            "stage": "complete",
            "completed": 48,
            "total": 48,
            "complete": True,
            "failed": False,
            "n_baselines": 48,
            "n_responses": 0,
            "off_captured_cases": 32,
            "elapsed_seconds": 2.0,
        },
    }
    stream = io.BytesIO()
    torch.save(states, stream)
    binaries = {
        "off_prefill_states.pt": stream.getvalue(),
        "frozen_source_states.pt": files[builder.STATES_PATH],
    }
    write_bundle(run, values, binaries)
    return run, values, binaries


def test_actual_source_FULL_audit_and_proposal_readonly(actual):
    files, jobs = actual
    inventory = json.loads(files[builder.INVENTORY_PATH])
    assert len(files) == 3 and len(jobs) == 1 and jobs[0]["expected_generations"] == 48
    assert inventory["source_evidence"]["source_archive_sha256"] == builder.SOURCE_ARCHIVE_SHA
    assert len(inventory["cached_source_rows"]) == 64
    assert len(inventory["cases"]) == 32
    assert all(
        not (builder.ROOT / name).exists() or (builder.ROOT / name).read_bytes() == raw
        for name, raw in files.items()
    )


@pytest.mark.parametrize("mutation", ["status", "fingerprint", "config", "run_dir"])
def test_actual_source_state_identity_refuses_changed_source(mutation):
    plan = json.loads((builder.ROOT / builder.QUEUE_PATH).read_bytes())
    state = json.loads((builder.ROOT / builder.STATE_PATH).read_bytes())
    state["jobs"][builder.parent.NAME][mutation] = "changed"
    with pytest.raises(ValueError, match="Exact_succeeded"):
        builder.source_inputs(builder.ROOT, plan, state)


def test_subprocess_hashseed_same_frozen_proposal():
    script = (
        "import json; from scripts.append_greedy_clean_clarification_20261006 import "
        "build_inputs, sha256; f,j=build_inputs(); "
        "print(json.dumps({p:sha256(v) for p,v in f.items()},sort_keys=True))"
    )
    outputs = []
    for seed in ("11", "111"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        outputs.append(
            subprocess.check_output(
                [sys.executable, "-c", script], cwd=builder.ROOT, env=env, timeout=60
            )
        )
    assert outputs[0] == outputs[1]


def repack_torch(raw, mutate):
    stream = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as old, zipfile.ZipFile(stream, "w") as new:
        for name in old.namelist():
            changed_name, value = mutate(name, old.read(name))
            if changed_name is not None:
                new.writestr(changed_name, value)
    return stream.getvalue()


def test_canonical_existing_Torch_id_only_preserves_frozen_bytes(tmp_path, actual):
    raw = actual[0][builder.STATES_PATH]
    assert builder.canonical_frozen_state_bytes(tmp_path, raw) == raw
    changed = repack_torch(
        raw,
        lambda name, value: (
            name,
            b"0" * len(value) if name == "archive/.data/serialization_id" else value,
        ),
    )
    assert builder.sha256(changed) != builder.sha256(raw)
    path = tmp_path / builder.STATES_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(changed)
    assert builder.canonical_frozen_state_bytes(tmp_path, raw) == changed
    assert path.read_bytes() == changed
    assert builder.canonical_frozen_state_bytes(tmp_path, changed) == changed


@pytest.mark.parametrize(
    "mutation",
    [
        "coordinate",
        "dtype",
        "shape",
        "NaN",
        "missing_case",
        "missing_layer",
        "version",
        "metadata_missing",
        "extra_member",
    ],
)
def test_canonical_anchor_not_a_numerical_tolerance(tmp_path, actual, mutation):
    raw = actual[0][builder.STATES_PATH]
    if mutation in ("coordinate", "dtype", "shape", "NaN", "missing_case", "missing_layer"):
        value = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        key = next(iter(value))
        if mutation == "coordinate":
            value[key][15] = -value[key][15]
        elif mutation == "dtype":
            value[key][15] = value[key][15].float()
        elif mutation == "shape":
            value[key][15] = value[key][15][:-1]
        elif mutation == "NaN":
            value[key][15][0] = float("nan")
        elif mutation == "missing_case":
            value.pop(key)
        else:
            value[key].pop(15)
        stream = io.BytesIO()
        torch.save(value, stream)
        changed = stream.getvalue()
    elif mutation == "version":
        changed = repack_torch(
            raw, lambda name, value: (name, value + b"\n" if name == "archive/version" else value)
        )
    elif mutation == "metadata_missing":
        changed = repack_torch(
            raw,
            lambda name, value: (None if name == "archive/.data/serialization_id" else name, value),
        )
    else:
        stream = io.BytesIO(raw)
        with zipfile.ZipFile(stream, "a") as archive:
            archive.writestr("archive/extra", b"foreign")
        changed = stream.getvalue()
    path = tmp_path / builder.STATES_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(changed)
    with pytest.raises((ValueError, RuntimeError)):
        builder.canonical_frozen_state_bytes(tmp_path, raw)
    assert path.read_bytes() == changed


def test_default_no_writes_and_explicit_append_idempotent(root, monkeypatch):
    queue = root / builder.QUEUE_PATH
    before = queue.read_bytes()
    files, _ = builder.build_inputs(root)
    result = builder.prepare(queue, root=root)
    assert result["applied"] is False and queue.read_bytes() == before
    assert not any((root / name).exists() for name in files)
    monkeypatch.setattr(builder, "validate_plan", lambda *_: None)
    builder.prepare(queue, root=root, apply=True)
    once = queue.read_bytes()
    builder.prepare(queue, root=root, apply=True)
    assert queue.read_bytes() == once
    plan = json.loads(once)
    assert len(plan["jobs"]) == 2 and plan["jobs"][0] == json.loads(before)["jobs"][0]
    assert {path: (root / path).read_bytes() for path in files} == files


@pytest.mark.parametrize("mutation", ["source_status", "source_fingerprint", "queue", "input"])
def test_apply_CAS_and_frozen_input_reject(root, monkeypatch, mutation):
    queue = root / builder.QUEUE_PATH
    before = queue.read_bytes()
    files, _ = builder.build_inputs(root)
    if mutation == "input":
        path = root / builder.INVENTORY_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[builder.INVENTORY_PATH] + b" ")
        with pytest.raises(ValueError):
            builder.prepare(queue, root=root, apply=True)
    else:
        call = builder.build_inputs
        changed = False

        def proposal(*args, **kwargs):
            nonlocal changed
            value = call(*args, **kwargs)
            if not changed:
                changed = True
                if mutation == "queue":
                    queue.write_bytes(before + b" ")
                else:
                    path = root / builder.STATE_PATH
                    state = json.loads(path.read_bytes())
                    state["jobs"][builder.parent.NAME][
                        "status" if mutation == "source_status" else "fingerprint"
                    ] = "changed"
                    path.write_bytes(builder.encoded(state))
            return value

        monkeypatch.setattr(builder, "build_inputs", proposal)
        with pytest.raises(ValueError):
            builder.prepare(queue, root=root, apply=True)
    assert len(json.loads(queue.read_bytes())["jobs"]) == 1


def test_FULL_target_all48_validated_without_positive_selection(root, target):
    run, _, _ = target
    before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
    proof = builder.audit_run(run, root=root)
    assert proof["summary"]["total_generated_responses"] == 48
    assert proof["summary"]["qualified_development_pairs"] == 3
    assert proof["summary"]["cached_trap_ON_truncated"] == 7
    assert proof["source_identity_sanity_passed"] is True
    assert before == {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}


@pytest.mark.parametrize("output", ["invalid", "truncated"])
def test_bad_actual_output_remains_in_all48_denominator(root, target, output):
    run, values, binaries = target
    row = values["baselines.json"][16 if output == "invalid" else 32]
    thinking = row["enable_thinking"]
    decoded = "not a number<|im_end|>" if output == "invalid" else "unfinished reasoning"
    generated = [7, 9] if output == "invalid" else [7] * 4096
    raw = "<think>\n" + decoded if thinking else decoded
    reason, answer = split_qwen_thinking(raw)
    lure_case = LureCase(
        row["case_id"],
        row["primary_type"],
        row["prompt"],
        row["correct_answer"],
        row["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=builder.parent.MODEL,
        case_id=row["case_id"],
        family=row["primary_type"],
        enable_thinking=thinking,
        prompt=row["prompt"],
        correct_answer=row["correct_answer"],
        lure_answer=row["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=classify_lure_answer(answer, lure_case),
        input_tokens=len(row["prompt_token_ids"]),
        output_tokens=len(generated),
        elapsed_seconds=0.01,
        seed=42,
        hit_max_tokens=output == "truncated",
        reasoning_tokens=4096 if thinking else 0,
    )
    row.update(json.loads(json.dumps(numeric_behavior_row(response))))
    row.update(
        decoded_generated_text=decoded,
        generated_token_ids=generated,
        ended_with_eos=output == "invalid",
        thinking_open_tag_synthesized_from_prompt=thinking,
        hypothesized_foil_observed_this_run=False,
        behavior_label=row["answer_label"],
    )
    values["summary.json"] = clean.summary(
        values["baselines.json"],
        values["cached_source_rows.json"],
        values["case_metadata.json"],
        values["sanity_identity.json"],
        complete=True,
    )
    write_bundle(run, values, binaries)
    proof = builder.audit_run(run, root=root)
    assert proof["summary"]["total_generated_responses"] == 48
    assert proof["summary"]["invalid_numeric"] == 1
    assert proof["summary"]["truncated"] == (1 if output == "truncated" else 0)


@pytest.mark.parametrize(
    "mutation",
    [
        "gold",
        "facts",
        "question",
        "raw",
        "label",
        "tokens",
        "cache",
        "bool_count",
        "phase",
        "thinking",
        "policy",
        "budget",
        "model_revision",
        "head_dtype",
        "runtime_flag",
        "summary",
        "progress",
        "role",
        "sanity",
        "native_chat",
        "foreign_trapON",
        "duplicate",
        "missing",
        "PT_sha",
        "source_state",
        "PT_dtype",
        "PT_direction",
        "remote_job",
        "remote_run",
        "remote_rc",
    ],
)
def test_resigned_artifact_tamper_rejected(root, target, mutation):
    run, values, binaries = target
    row = values["baselines.json"][16]
    if mutation in ("gold", "facts", "question"):
        key = {"gold": "correct_answer", "facts": "facts", "question": "question"}[mutation]
        row[key] = "changed"
    elif mutation == "raw":
        row["raw_text"] = "999"
    elif mutation == "label":
        row["evaluation_label"] = "lure"
    elif mutation == "tokens":
        row["generated_token_ids"][-1] = True
    elif mutation == "cache":
        values["cached_source_rows.json"][0]["raw_text"] = "999"
    elif mutation == "bool_count":
        row["generation_attempts"] = True
    elif mutation == "phase":
        row["clarification_phase"] = "trap_OFF_sanity"
    elif mutation == "thinking":
        row["enable_thinking"] = 0
    elif mutation in ("policy", "budget"):
        row["effective_generation_policy"][
            "do_sample" if mutation == "policy" else "max_new_tokens"
        ] = True
    elif mutation in ("model_revision", "head_dtype", "runtime_flag"):
        field = {
            "model_revision": "revision",
            "head_dtype": "head_dtype",
            "runtime_flag": "source_model_proof_identity_passed",
        }[mutation]
        values["runtime.json"][field] = "changed"
    elif mutation == "summary":
        values["summary.json"]["source_identity_sanity_passed"] = 1
    elif mutation == "progress":
        values["progress.json"]["completed"] = 48.0
    elif mutation == "role":
        values["summary.json"]["evaluation_role"] = "independent_validation"
    elif mutation == "sanity":
        values["sanity_identity.json"][0]["passed"] = 1
    elif mutation == "native_chat":
        row["chat_template_messages"][0]["content"] = "newSYSTEM"
    elif mutation == "foreign_trapON":
        values["baselines.json"][32]["case_id"] = values["baselines.json"][0]["case_id"]
    elif mutation == "duplicate":
        values["baselines.json"][17] = copy.deepcopy(row)
    elif mutation == "missing":
        values["baselines.json"].pop()
    elif mutation == "PT_sha":
        row["prefill_state_sha256"]["15"] = "0" * 64
    elif mutation in ("source_state", "PT_dtype", "PT_direction"):
        name = "frozen_source_states.pt" if mutation == "source_state" else "off_prefill_states.pt"
        tensor = torch.load(io.BytesIO(binaries[name]), weights_only=True, map_location="cpu")
        identifier = values["baselines.json"][0 if mutation == "PT_direction" else 16]["case_id"]
        if mutation == "source_state":
            identifier = next(iter(tensor))
        if mutation == "PT_dtype":
            tensor[identifier][15] = tensor[identifier][15].float()
        else:
            tensor[identifier][15] = -tensor[identifier][15]
        stream = io.BytesIO()
        torch.save(tensor, stream)
        binaries[name] = stream.getvalue()
    else:
        values["artifact_manifest.json"] = {
            "run_name": clean.NAME,
            "job": clean.JOB,
            "job_returncode": 0,
            "remote_run_dir": "/content/mindscopex_artifacts/" + clean.NAME,
        }
        field = {"remote_job": "job", "remote_run": "run_name", "remote_rc": "job_returncode"}[
            mutation
        ]
        values["artifact_manifest.json"][field] = "changed"
    write_bundle(run, values, binaries)
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)


@pytest.mark.parametrize("mutation", ["critical", "crc", "sha", "exec", "source_zip", "unpacked"])
def test_transport_not_promoted_without_full_evidence(root, target, mutation):
    run, _, _ = target
    if mutation == "critical":
        path = run / "collection_receipt.json"
        value = json.loads(path.read_bytes())
        value["scope"] = "critical_json"
        path.write_bytes(builder.encoded(value))
    elif mutation == "crc":
        (run / "artifacts.zip").write_bytes(b"notZIP")
    elif mutation == "sha":
        path = run / "collection_receipt.json"
        value = json.loads(path.read_bytes())
        value["archive_sha256"] = "0" * 64
        path.write_bytes(builder.encoded(value))
    elif mutation == "exec":
        path = run / "exec_status.json"
        value = json.loads(path.read_bytes())
        value["returncode"] = 1
        path.write_bytes(builder.encoded(value))
    elif mutation == "source_zip":
        with zipfile.ZipFile(run / "source.zip", "a") as archive:
            archive.writestr(builder.JOB_PATH, b"modified job")
    else:
        (run / "artifacts/baselines.json").write_bytes(b"[]")
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        builder.audit_run(run, root=root)
