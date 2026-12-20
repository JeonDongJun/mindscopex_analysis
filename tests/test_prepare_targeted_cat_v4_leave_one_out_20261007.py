"""Source-complete CPU preparation and generated native FULL ledger regressions."""

import copy
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from scripts import prepare_targeted_cat_v4_leave_one_out_20261007 as builder


@pytest.fixture(scope="module")
def real_source():
    return builder.read_source()


def test_pinned_real_source_actual_physical_proof_and_missing_head_not_fabricated(real_source):
    cases, rows, sparse, snapshot, anchors, evidence = real_source
    assert tuple(c["case_id"] for c in cases) == builder.science.v4.CASE_IDS
    assert rows[builder.science.TRAP, "baseline"]["raw_text"] == "50<|im_end|>"
    assert rows[builder.science.TRAP, "full24"]["raw_text"] == "0<|im_end|>"
    assert rows[builder.science.TRAP, "without35159"]["raw_text"] == "50<|im_end|>"
    assert snapshot["head_dtype"] == "torch.bfloat16"
    assert evidence["FULL_archive_sha256"] == builder.SOURCE_FULL_SHA
    assert evidence["past_complete_encoder_audit_sha256"] == builder.SOURCE_AUDIT_SHA
    assert evidence["past_encoder_audit_reexecuted_now"] is False
    assert evidence["historical_head_inputs_or_logits_available"] is False
    assert evidence["source_canonical_encoder_protocol"]["batch_rows"] == 14
    assert len(anchors["encoding_reference_case_ids"]) == 14
    assert (
        len([f for f in builder.science.FEATURES if sparse[builder.science.TRAP].get(f, 0) > 0])
        == 23
    )


def test_real_prospective_counts_exact_not_estimate_or_duplicate_sample(real_source):
    cases, _, sparse, _, anchors, _ = real_source
    posts, receipts = builder.science.make_posts(
        anchors["states"][builder.science.TRAP],
        sparse[builder.science.TRAP],
        anchors["directions"],
        anchors["RD_directions"],
    )
    plan = builder.science.scheduling_plan(cases, posts, receipts, anchors["archive_posts"])
    assert len(plan) == 127
    assert sum(s["planned_execution"] == "actual_current_generation" for s in plan) == 121
    assert sum(s["planned_execution"] == "archived_reference" for s in plan) == 4
    assert sum(s["planned_execution"] == "current_exact_alias" for s in plan) == 2
    assert next(s for s in plan if s["arm"] == "omit_10174")["reference_arm"] == "bridge_full24"
    assert (
        next(s for s in plan if s["arm"] == "omit_35159")["reference_arm"] == "bridge_without35159"
    )
    assert (
        next(s for s in plan if s["arm"] == "omit_10174__matched_full")["planned_execution"]
        == "actual_current_generation"
    )
    assert all(
        next(s for s in plan if s["arm"] == f"omit_35159__RD_{seed}")["planned_execution"]
        == "actual_current_generation"
        for seed in builder.science.SEEDS
    )


def test_actual_source_receipt_tamper_rejected_without_checkpoint_load(tmp_path):
    target = tmp_path / builder.SOURCE_RUN
    shutil.copytree(builder.ROOT / builder.SOURCE_RUN, target)
    (target / "analysis.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Pinned_complete_native"):
        builder.read_source(root=tmp_path)


def repack(run):
    artifacts = run / "artifacts"
    raw = {
        p.name: p.read_bytes()
        for p in artifacts.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    config = tomllib.loads((run / "config.toml").read_text())
    manifest = {
        "run_name": config["run"]["name"],
        "job": builder.science.JOB,
        "job_returncode": 0,
        "remote_run_dir": config["remote"]["output_root"] + "/" + config["run"]["name"],
        "files": [{"name": n, "size": len(v), "sha256": builder.digest(v)} for n, v in raw.items()],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, payload in raw.items():
            archive.writestr(name, payload)
    zipped = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.digest(zipped),
        "archive_bytes": len(zipped),
        "baseline_rows": len(json.loads(raw["baselines.json"])),
        "intervention_rows": len(json.loads(raw["responses.json"])),
        "json_files": {
            n: {"size": len(v), "sha256": builder.digest(v)}
            for n, v in raw.items()
            if n.endswith(".json")
        },
    }
    for name, value in (
        ("collection_receipt.json", receipt),
        ("collection_status.json", {"status": "collected", "compute_status": "validated_complete"}),
        (
            "exec_status.json",
            {
                "returncode": 0,
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": receipt["archive_sha256"],
            },
        ),
    ):
        (run / name).write_bytes(builder.encoded(value))


@pytest.fixture(scope="module")
def generated_full(tmp_path_factory, real_source):
    root = tmp_path_factory.mktemp("catlofocpu")
    for path in builder.SOURCE_CLOSURE:
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    model, processor = Model(), Processor()
    cases = copy.deepcopy(real_source[0])
    rows, states = {}, {}
    for case in cases:
        row, captured = builder.science.generate_actual(model, processor, case, "baseline")
        rows[case["case_id"], "baseline"], states[case["case_id"]] = (
            json.loads(builder.encoded(row)),
            captured["h0"],
        )
    directions = {}
    for index, fid in enumerate(builder.science.FEATURES):
        direction = torch.zeros(5120)
        direction[index] = 1
        directions[fid] = direction
    sparse = {cid: {builder.science.FEATURES[0]: 4.0, 35159: 2.0} for cid in states}
    rd = builder.science.v4.frozen_random_directions()
    trap = builder.science.TRAP
    old_posts, _ = builder.science.v4.make_posts(states[trap], sparse[trap], directions, rd)
    for arm, post in old_posts.items():
        row, _ = builder.science.generate_actual(model, processor, cases[0], arm, post)
        row["phase"] = builder.science.v4.PHASES[0]
        row["condition_key"] = builder.science.source_key(arm)
        rows[trap, arm] = json.loads(builder.encoded(row))
    anchors = {
        "states": states,
        "directions": directions,
        "RD_directions": rd,
        "encoding_reference_case_ids": real_source[4]["encoding_reference_case_ids"],
        "encoding_reference_states": real_source[4]["encoding_reference_states"],
        "archive_posts": old_posts,
    }
    snapshot = builder.science.v4.PrecisionController(model).snapshot()
    evidence = {"CPU_only_generated_source_fixture_not_real_scientific_result": True}
    fixture_source = (cases, rows, sparse, snapshot, anchors, evidence)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builder, "read_source", lambda **kwargs: copy.deepcopy(fixture_source))
        patch.setattr(builder.science, "ROOT", root)
        patch.setattr(builder.science, "load_generation_model", lambda: (model, processor))
        files, jobs, asset = builder.build_inputs(root=root)
        for path, raw in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        config_path = root / jobs[0]["config"]
        # Exercise the actual new driver, all actual observer hooks and legacy cache policy.
        remote = builder.science.run(config_path, root / "remote")
        artifacts = root / "run/artifacts"
        artifacts.parent.mkdir()
        shutil.copytree(remote, artifacts)
        run = artifacts.parent
        shutil.copyfile(config_path, run / "config.toml")
        (artifacts / "job.log").write_text("DONE native cat-v4 LOFO24 fixture\n")
        with zipfile.ZipFile(run / "source.zip", "w") as uploaded:
            for path in (*builder.SOURCE_CLOSURE, *files):
                uploaded.write(root / path, path)
        repack(run)
        yield root, run, asset, model.actual_generation_calls


def test_actual_CPU_generated_FULL_whole_matrix_and_source_closure(generated_full):
    root, run, asset, _ = generated_full
    proof = builder.audit_run(run, root=root)
    assert proof["status"] == "verified_FULL_native_cat_v4_prospective_LOFO24"
    assert proof["FULL_all_member_hashes_verified"] is True
    assert proof["n_planned_conditions"] == 127
    assert proof["n_actual_current_generations"] == asset["max_actual_current_generations"]
    assert proof["independent_causal_inputs"] == 1
    assert proof["source_historical_head_available"] is False
    assert proof["minimum_bank_established"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("actual_edit_l2", 0.0),
        ("first_head_logits", None),
        ("evaluation_role", "false_role"),
        ("historical_source_head_inputs_available", True),
        ("generation_origin", "archived_reference"),
        ("actual_capture_calls_this_condition", 0),
        ("answer", "changed"),
        ("seed", True),
        ("generated_token_ids", [50, 99]),
    ],
)
def test_resealed_actual_row_tampering_not_accepted(generated_full, tmp_path, field, value):
    root, run, _, _ = generated_full
    mutated = tmp_path / "run"
    shutil.copytree(run, mutated)
    path = mutated / "artifacts/response_ledger.json"
    rows = json.loads(path.read_bytes())
    row = next(
        r
        for r in rows
        if r["generation_origin"] == "actual_current_generation" and r["arm"] == "bridge_full24"
    )
    row[field] = value
    path.write_bytes(builder.encoded(rows))
    repack(mutated)
    with pytest.raises((ValueError, AttributeError)):
        builder.audit_run(mutated, root=root)


def test_source_archive_missing_head_remains_null_not_imputed(generated_full):
    root, run, _, _ = generated_full
    builder.audit_run(run, root=root)
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    archived = [r for r in rows if r["generation_origin"] == "archived_reference"]
    assert archived
    assert all(r["first_head_logits"] is None for r in archived)
    assert all(r["first_head_input_sha256"] is None for r in archived)
    assert all(r["actual_capture_calls_this_condition"] == 0 for r in archived)


def test_config_native_only_no_head_precision_cross_or_new_encoder_selection(
    real_source, monkeypatch
):
    monkeypatch.setattr(builder, "read_source", lambda **kwargs: copy.deepcopy(real_source))
    files, jobs, asset = builder.build_inputs()
    config = tomllib.loads(files[jobs[0]["config"]].decode())
    assert config["generation"]["use_cache"] is True
    assert config["generation"]["do_sample"] is False
    assert config["model"]["dtype"] == "bfloat16"
    assert config["causal"]["native_BF16_only"] is True
    assert config["causal"]["max_actual_current_generations"] == 121
    assert asset["normal_condition_effects_tested"] is False
    assert asset["source_evidence"]["past_encoder_audit_reexecuted_now"] is False
    assert len(jobs[0]["id"]) <= 70
    assert jobs[0].get("depends_on", []) == []
