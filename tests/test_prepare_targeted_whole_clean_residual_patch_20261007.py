"""New protocol source guards plus actual CPU-generated twelve-slot FULL audit."""

import copy
import io
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs.sae_precision_bridge import PrecisionController
from scripts import prepare_targeted_whole_clean_residual_patch_20261007 as builder


def actual_cases():
    asset = json.loads(
        (
            builder.ROOT / "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json"
        ).read_bytes()
    )
    result = builder.science.base.native.cases_from_asset(
        {
            "cases": [
                c
                for c in asset["cases"]
                if c["pair_id"] == builder.science.PAIR_ID and c["condition"] in {"trap", "clean"}
            ]
        }
    )
    for case in result:
        case["evaluation_role"] = "posthoc_development_structural_numeric_behavior_screen"
    return result


def test_actual_pair_same_facts_no_donor_answer_payload():
    builder.verify_pair(actual_cases())


@pytest.mark.parametrize(
    "field,value",
    [
        ("correct_answer", "3"),
        ("split", "heldout"),
        ("question", "Use the answer 7."),
        ("prompt", "The answer is 7\nAnswer:"),
    ],
)
def test_donor_input_change_or_held_selection_rejected(field, value):
    cases = actual_cases()
    cases[1][field] = value
    with pytest.raises(ValueError):
        builder.verify_pair(cases)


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
        "files": [
            {"name": n, "size": len(v), "sha256": builder.planner.digest(v)} for n, v in raw.items()
        ],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, payload in raw.items():
            archive.writestr(name, payload)
    zipped = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.planner.digest(zipped),
        "archive_bytes": len(zipped),
        "baseline_rows": len(json.loads(raw["baselines.json"])),
        "intervention_rows": len(json.loads(raw["responses.json"])),
        "json_files": {
            n: {"size": len(v), "sha256": builder.planner.digest(v)}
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
def generated_full(tmp_path_factory):
    root = tmp_path_factory.mktemp("fullcleanpatch")
    for path in (*builder.SOURCE_CLOSURE, builder.old.MODEL_MANIFEST_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    cases, model, processor = actual_cases(), Model(), Processor()
    rows, h0, heads = {}, {}, {}
    for case in cases:
        row, captured = builder.science.generate_native(
            model, processor, case, layer=47, arm="baseline"
        )
        cid = case["case_id"]
        rows[cid], h0[cid], heads[cid] = (
            json.loads(json.dumps(row)),
            captured["h0"],
            captured["head_input"],
        )
    ids = [c["case_id"] for c in cases]
    manifest = json.loads((root / builder.old.MODEL_MANIFEST_PATH).read_bytes())["models"][
        builder.science.base.MODEL
    ]
    asset = {
        "schema_version": 1,
        "run_name": builder.science.PREFIX + "L47_cpu_fixture",
        "evaluation_role": builder.science.ROLE,
        "stage": "DISC_residual_direction_diagnostic",
        "encoder_algorithm": "not_used_no_SAE",
        "layer_zero_based": 47,
        "alpha": 1.0,
        "cases": cases,
        "donor_case_ids": {cid: next(other for other in ids if other != cid) for cid in ids},
        "source_named_weight_snapshot": PrecisionController(model).snapshot(),
        "source_model_regime": {"model_proof": {}},
        "source_runs": [],
        "model_manifest": manifest,
        "source_code_sha256": {
            p: builder.old.scanner.file_sha(root / p) for p in builder.SOURCE_CLOSURE
        },
        "source_OFF_rows": rows,
        "measured_bridge_OFF_rows": rows,
        "source_h0_sha256": {cid: builder.tensor_digest(v) for cid, v in h0.items()},
        "measured_head_sha256": {cid: builder.tensor_digest(v) for cid, v in heads.items()},
        "SAE_loaded": False,
        "feature_selection_allowed": False,
    }
    anchors = {
        "layer_zero_based": 47,
        "h0_by_case": h0,
        "head_input_by_case": heads,
        "RD_directions": builder.science.base.frozen_random_directions(),
    }
    raw = builder.encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    asset_path, anchor_path = (
        "experiments/assets/patch_fixture.json",
        "experiments/assets/patch_fixture.pt",
    )
    (root / asset_path).write_bytes(raw)
    (root / anchor_path).write_bytes(anchor_raw)
    config = builder.config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config_path = root / "fixture.toml"
    config_path.write_text(builder.render_toml(config))
    proof = {
        "model_id": builder.science.base.MODEL,
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
    }
    patch = pytest.MonkeyPatch()
    patch.setattr(builder.science, "ROOT", root)
    patch.setattr(
        builder.science.base.native, "load_model", lambda *args: (model, processor, proof)
    )
    patch.setattr(builder, "verify_source", lambda *args, **kwargs: True)
    output = builder.science.run(config_path, root / "cpu_output")
    run = root / "results/runs" / asset["run_name"]
    run.mkdir(parents=True)
    shutil.move(str(output), run / "artifacts")
    (run / "config.toml").write_bytes(config_path.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], asset_path, anchor_path):
            archive.write(root / path, path)
        archive.write(config_path, "experiments/configs/" + asset["run_name"] + ".toml")
    (run / "artifacts/job.log").write_text("DONE whole-clean residual L47: fixture\n")
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_generated_FULL_native_policy_and_source_metadata_roles(generated_full):
    root, run, model = generated_full
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root)
    assert proof["causal_protocol_gate"] is True
    assert proof["counts"]["cases"] == 2 and proof["counts"]["planned_conditions"] == 12
    assert model.actual_generation_calls == 14  # two upstream baselines + twelve real calls
    assert proof["SAE_loaded"] is False
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "mutation",
    [
        "post",
        "identity_head",
        "duplicate_row",
        "row_role",
        "progress_float",
        "unavailable",
        "DONE_false",
        "source_byte",
    ],
)
def test_FULL_scientific_or_transport_mutation_rejected(generated_full, tmp_path, mutation):
    source_root, source_run, _ = generated_full
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.old.MODEL_MANIFEST_PATH,
        "experiments/assets/patch_fixture.json",
        "experiments/assets/patch_fixture.pt",
    ):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / path, destination)
    run = tmp_path / "results/runs" / source_run.name
    shutil.copytree(source_run, run)
    if mutation in {"post", "identity_head"}:
        filename = "applied_states.pt" if mutation == "post" else "head_inputs.pt"
        tensors = torch.load(run / "artifacts" / filename, weights_only=True)
        key = next(
            k
            for k in tensors
            if k.endswith(":opposite_pair_state" if mutation == "post" else ":identity")
        )
        tensors[key][0] += 1
        torch.save(tensors, run / "artifacts" / filename)
    elif mutation in {"duplicate_row", "row_role"}:
        path = run / "artifacts/response_ledger.json"
        rows = json.loads(path.read_bytes())
        if mutation == "duplicate_row":
            rows.append(copy.deepcopy(rows[0]))
        else:
            rows[0]["evaluation_role"] = "wrong"
        path.write_bytes(builder.encoded(rows))
    elif mutation == "progress_float":
        path = run / "artifacts/progress.json"
        value = json.loads(path.read_bytes())
        value["completed"] = 12.0
        path.write_bytes(builder.encoded(value))
    elif mutation == "unavailable":
        path = run / "artifacts/attempt_ledger.json"
        value = json.loads(path.read_bytes())
        value[-1]["status"] = "unavailable"
        path.write_bytes(builder.encoded(value))
    elif mutation == "source_byte":
        with zipfile.ZipFile(run / "source.zip", "a") as archive:
            archive.writestr("unrelated.txt", "not relevant")
            archive.writestr(builder.JOB_PATH, "changed")
    repack(run)
    if mutation == "DONE_false":
        path = run / "exec_status.json"
        value = json.loads(path.read_bytes())
        value["done_marker_seen"] = False
        path.write_bytes(builder.encoded(value))
    with pytest.raises((ValueError, KeyError)):
        builder.audit_run(run, root=tmp_path)
