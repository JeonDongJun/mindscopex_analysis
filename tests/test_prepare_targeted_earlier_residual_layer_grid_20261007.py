"""Actual CPU native 62-slot FULL plus binary, alias, role and typed-gate mutations."""

import copy
import io
import json
import shutil
import tomllib
import zipfile
from types import FunctionType

import pytest
import torch
from test_prepare_targeted_whole_clean_residual_patch_20261007 import actual_cases
from test_prepare_targeted_whole_clean_residual_patch_20261007 import repack as old_repack
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs.sae_precision_bridge import PrecisionController
from scripts import prepare_targeted_earlier_residual_layer_grid_20261007 as builder

repack = FunctionType(old_repack.__code__, {**old_repack.__globals__, "builder": builder})


@pytest.fixture(scope="module")
def generated_full(tmp_path_factory):
    root = tmp_path_factory.mktemp("earlygrid")
    for path in (*builder.SOURCE_CLOSURE, builder.frozen.old.MODEL_MANIFEST_PATH):
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    cases, model, processor = actual_cases(), Model(), Processor()
    rows, historic, heads = {}, {}, {}
    for case in cases:
        row, captured = builder.science.generate_baseline(model, processor, case)
        cid = case["case_id"]
        rows[cid] = json.loads(json.dumps(row))
        historic[cid] = {k: captured["states"][k] for k in builder.science.HISTORICAL}
        heads[cid] = captured["head_input"]
    ids = [c["case_id"] for c in cases]
    manifest = json.loads((root / builder.frozen.old.MODEL_MANIFEST_PATH).read_bytes())["models"][
        builder.science.base.MODEL
    ]
    asset = {
        "schema_version": 1,
        "run_name": builder.science.PREFIX + "cpu_fixture",
        "evaluation_role": builder.science.ROLE,
        "stage": "earlier_paired_residual_grid",
        "encoder_algorithm": "not_used_no_SAE",
        "layers_zero_based": list(builder.science.LAYERS),
        "completed_reference_sites": list(builder.science.HISTORICAL),
        "completed_reference_runs": [],
        "alpha": 1.0,
        "cases": cases,
        "donor_case_ids": {cid: next(other for other in ids if other != cid) for cid in ids},
        "source_named_weight_snapshot": PrecisionController(model).snapshot(),
        "source_model_regime": {"model_proof": {}},
        "source_runs": [],
        "model_manifest": manifest,
        "source_code_sha256": {
            p: builder.planner.digest((root / p).read_bytes()) for p in builder.SOURCE_CLOSURE
        },
        "source_OFF_rows": rows,
        "measured_bridge_OFF_rows": rows,
        "measured_head_bridge": {"CPU_mock_upstream_authority": True},
        "historical_h0_sha256": {
            cid: {str(k): builder.tensor_digest(v) for k, v in historic[cid].items()} for cid in ids
        },
        "measured_head_sha256": {cid: builder.tensor_digest(v) for cid, v in heads.items()},
        "SAE_loaded": False,
        "feature_selection_allowed": False,
    }
    anchors = {
        "historical_h0_by_case": historic,
        "head_input_by_case": heads,
        "RD_directions": builder.science.base.frozen_random_directions(),
    }
    raw = builder.encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    ap, tp = "experiments/assets/grid_fixture.json", "experiments/assets/grid_fixture.pt"
    (root / ap).write_bytes(raw)
    (root / tp).write_bytes(anchor_raw)
    config = builder.config_for(asset, ap, raw, tp, anchor_raw)
    cp = root / "fixture.toml"
    cp.write_text(builder.render_toml(config))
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
    # Upstream three real-model authorities are not fabricated by this CPU fixture.
    # Only that dependency is mocked; native generation, numerical hooks, source
    # closure, FULL bytes, scoring, role, alias, and whole-weight guards are real.
    patch.setattr(builder, "verify_sources", lambda *args, **kwargs: True)
    output = builder.science.run(cp, root / "cpu_output")
    run = root / "results/runs" / asset["run_name"]
    run.mkdir(parents=True)
    shutil.move(str(output), run / "artifacts")
    (run / "config.toml").write_bytes(cp.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*asset["source_code_sha256"], ap, tp):
            archive.write(root / path, path)
        archive.write(cp, "experiments/configs/" + asset["run_name"] + ".toml")
    summary = json.loads((run / "artifacts/summary.json").read_bytes())
    (run / "artifacts/job.log").write_text(
        f"DONE earlier residual grid: {summary['n_generated_conditions']}/62 actual; "
        f"{summary['n_aliased_conditions']} aliases; "
        f"{summary['n_unavailable_conditions']} unavailable\n"
    )
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_CPU_FULL_noop_aliases_and_fresh_read_only_audit(generated_full):
    root, run, model = generated_full
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root)
    assert proof["causal_protocol_gate"] is True
    assert proof["n_planned_conditions"] == 62
    assert proof["n_unique_inputs"] == 2 and proof["n_site_views"] == 12
    assert proof["n_generated_conditions"] == 14
    assert proof["n_aliased_conditions"] == 48
    assert model.actual_generation_calls == 16  # upstream2 + actual14, never62 repeats
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "mutation",
    [
        "post",
        "identity_head",
        "early_state_float",
        "early_state_nan",
        "alias_forward",
        "alias_calls",
        "row_role",
        "progress_float",
        "baseline_alias",
        "site_float",
        "DONE_counts",
        "source_byte",
    ],
)
def test_full_native_receipt_tampering_rejected(generated_full, tmp_path, mutation):
    source_root, source_run, _ = generated_full
    for path in (
        *builder.SOURCE_CLOSURE,
        builder.frozen.old.MODEL_MANIFEST_PATH,
        "experiments/assets/grid_fixture.json",
        "experiments/assets/grid_fixture.pt",
    ):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / path, destination)
    run = tmp_path / "results/runs" / source_run.name
    shutil.copytree(source_run, run)
    if mutation in {"post", "identity_head", "early_state_float", "early_state_nan"}:
        name = {
            "post": "applied_states.pt",
            "identity_head": "head_inputs.pt",
            "early_state_float": "baseline_states.pt",
            "early_state_nan": "baseline_states.pt",
        }[mutation]
        path = run / "artifacts" / name
        values = torch.load(path, weights_only=True)
        if mutation.startswith("early_state"):
            cid = next(iter(values))
            if mutation == "early_state_float":
                values[cid][0] = values[cid][0].float()
            else:
                values[cid][0][0] = float("nan")
        else:
            key = next(k for k in values if k.endswith(":L00_identity"))
            values[key][0] += 1
        torch.save(values, path)
    elif mutation in {"alias_forward", "alias_calls", "row_role"}:
        path = run / "artifacts/response_ledger.json"
        values = json.loads(path.read_bytes())
        row = next(r for r in values if r["arm"] == "L00_opposite_pair_state")
        if mutation == "alias_forward":
            row["alias_of_condition_key"] = row["condition_key"]
        elif mutation == "alias_calls":
            row["generation_calls"] = 1
        else:
            row["evaluation_role"] = "not_this_protocol"
        path.write_bytes(builder.encoded(values))
    elif mutation in {"baseline_alias", "site_float"}:
        path = run / "artifacts/attempt_ledger.json"
        values = json.loads(path.read_bytes())
        if mutation == "baseline_alias":
            values[0]["status"] = "aliased"
        else:
            values[2]["layer_zero_based"] = 0.0
        path.write_bytes(builder.encoded(values))
    elif mutation == "progress_float":
        path = run / "artifacts/progress.json"
        values = json.loads(path.read_bytes())
        values["completed"] = 62.0
        path.write_bytes(builder.encoded(values))
    elif mutation == "DONE_counts":
        (run / "artifacts/job.log").write_text("DONE earlier residual grid: 62/62 actual\n")
    elif mutation == "source_byte":
        with zipfile.ZipFile(run / "source.zip", "a") as archive:
            archive.writestr("unrelated.txt", "not a source")
            archive.writestr(builder.JOB_PATH, "changed")
    repack(run)
    with pytest.raises((ValueError, KeyError)):
        builder.audit_run(run, root=tmp_path)


def test_source_missing_historical_site_rejected_before_any_generation(generated_full):
    root, run, model = generated_full
    config = tomllib.loads((run / "config.toml").read_text())
    asset, anchors = builder.load_inputs(config, root=root)
    bad = copy.deepcopy(anchors)
    del bad["historical_h0_by_case"][asset["cases"][0]["case_id"]][47]
    before = model.actual_generation_calls
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, bad)
    assert model.actual_generation_calls == before
