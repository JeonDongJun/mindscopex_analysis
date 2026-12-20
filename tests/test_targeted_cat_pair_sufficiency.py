"""Native CPU pair18/FULL/alias tests; upstream LOFO authority is a test double."""

import copy
import json
import shutil
import tomllib
import zipfile

import pytest
import test_prepare_targeted_cat_v4_leave_one_out_20261007 as oldtest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_cat_pair_sufficiency as science
from scripts import prepare_targeted_cat_pair_sufficiency_20261007 as builder

repack = science.clone(oldtest.repack, {**vars(oldtest), "builder": builder})


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def geometry():
    h0 = torch.zeros(5120, dtype=torch.bfloat16)
    directions = {}
    for index, fid in enumerate(science.FEATURES):
        direction = torch.zeros(5120)
        direction[index] = 1
        directions[fid] = direction
    sparse = {fid: 1.0 + i / 8 for i, fid in enumerate(science.FEATURES)}
    return h0, sparse, directions, science.v4.frozen_random_directions()


def test_fixed_pair_and_individuals18_not_old_FP32_efficacy_or_minimum():
    attempts = science.planned_attempts([{"case_id": science.TRAP}])
    assert len(attempts) == 18
    assert science.BANKS == {
        "pair80014_35159": (80014, 35159),
        "single80014": (80014,),
        "single35159": (35159,),
    }
    assert science.ALPHA == 1.25 and len(science.FEATURES) == 24
    assert all(s["case_id"] == science.TRAP for s in attempts)
    assert science.frozen.ROLE != science.ROLE
    assert science.frozen.planned_attempts.__globals__["FEATURES"] == science.FEATURES


def test_literal_FP64_rounded_unit_then_scaled_BF16_not_rawstrength():
    h0, sparse, directions, rd = geometry()
    h0[list(science.FEATURES).index(80014)] = 128
    sparse[80014] = 0.6
    posts, receipts = science.make_posts(h0, sparse, directions, rd)
    unit, _ = science.v4.canonical_unit(h0, sparse, directions, [80014])
    expected = science.v4.scaled_post(h0, (unit.float() - h0.float()).contiguous(), 1.25)
    assert torch.equal(posts["single80014"], expected)
    raw = (h0.float() - 1.25 * 0.6 * directions[80014]).bfloat16()
    assert not torch.equal(expected, raw)
    assert receipts["single80014"]["old_FP32_single_feature_outcome_reused"] is False


def test_positive_only_and_matched_own_realized_norm():
    h0, sparse, directions, rd = geometry()
    sparse[80014] = -100
    posts, receipts = science.make_posts(h0, sparse, directions, rd)
    assert torch.equal(posts["single80014"], h0)
    assert torch.equal(posts["pair80014_35159"], posts["single35159"])
    assert receipts["single80014"]["active_features"] == []
    for name in science.BANKS:
        target = receipts[name]["actual_l2"]
        for arm in (name + "__matched_full", *(name + "__RD_" + str(s) for s in science.SEEDS)):
            assert receipts[arm]["target_l2"] == target
            assert receipts[arm]["available"] is True
            if target:
                assert receipts[arm]["relative_gap"] <= 0.03


def test_exact_current_post_only_alias_never_archive_or_norm_only():
    h0, sparse, directions, rd = geometry()
    sparse[80014] = -1
    posts, receipts = science.make_posts(h0, sparse, directions, rd)
    plan = science.scheduling_plan(
        [{"case_id": science.TRAP}], posts, receipts, {"not_allowed": posts["pair80014_35159"]}
    )
    assert not any(s["planned_execution"] == "archived_reference" for s in plan)
    assert next(s for s in plan if s["arm"] == "single80014")["reference_arm"] == "identity"
    assert next(s for s in plan if s["arm"] == "single35159")["reference_arm"] == "pair80014_35159"
    changed = copy.deepcopy(posts)
    changed["single35159"] = changed["single35159"].roll(1)
    different = science.scheduling_plan([{"case_id": science.TRAP}], changed, receipts, {})
    assert next(s for s in different if s["arm"] == "single35159")["planned_execution"] == (
        "actual_current_generation"
    )


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("cat_pair18")
    for path in builder.SOURCE_CLOSURE:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    model, processor = Model(), Processor()
    case = {
        "case_id": science.TRAP,
        "condition": "trap",
        "prompt": "CPU toy only\nAnswer:",
        "correct_answer": "0",
        "lure_answer": "1",
    }
    row, captured = science.generate_actual(model, processor, case, "baseline")
    _, sparse, directions, rd = geometry()
    # Deliberately negative80014 makes real exact-post aliases exercise the audit.
    sparse[80014] = -1.0
    h0 = captured["h0"]
    posts, _ = science.make_posts(h0, sparse, directions, rd)
    full, full_captured = science.generate_actual(
        model, processor, case, "bridge_full24", posts["bridge_full24"]
    )
    old = {
        "cases": [case],
        "own_positive_sparse": {science.TRAP: {str(fid): value for fid, value in sparse.items()}},
        "source_named_weight_snapshot": science.v4.PrecisionController(model).snapshot(),
    }
    anchors = {
        "states": {science.TRAP: h0},
        "directions": directions,
        "RD_directions": rd,
        "encoding_reference_case_ids": ["CPU_only_14row_authority_double"] * 14,
        "encoding_reference_states": torch.zeros((14, 5120), dtype=torch.bfloat16),
        "archive_posts": {"full24": posts["bridge_full24"]},
        "source_head_inputs": {
            "baseline": captured["head_input"],
            "bridge_full24": full_captured["head_input"],
        },
    }
    source_rows = {
        "baseline": json.loads(builder.encoded(row)),
        "bridge_full24": json.loads(builder.encoded(full)),
    }
    evidence = {"FULL_archive_sha256": "a" * 64, "CPU_upstream_authority_double": True}
    patch = pytest.MonkeyPatch()
    patch.setattr(
        builder, "read_source", lambda **k: copy.deepcopy((old, anchors, source_rows, evidence))
    )
    # Only pre-existing upstream authority is replaced: every new bank/geometry,
    # native generation/hook/head, sealed runtime and FULL scorer actually executes.
    patch.setattr(builder.lofo, "validate_static", lambda *a, **k: True)
    patch.setitem(science._BOUND, "ROOT", root)
    patch.setitem(science._BOUND, "load_generation_model", lambda: (model, processor))
    files, jobs, asset = builder.build_inputs(root=root)
    for path, raw in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    assert not (root / "results/runs").exists()  # no native history on remote
    before = model.actual_generation_calls
    config_path = root / jobs[0]["config"]
    remote = science.run(config_path, root / "remote")
    assert model.actual_generation_calls - before == asset["max_actual_current_generations"]
    run = root / "results/runs/CPU_cat_pair"
    run.mkdir(parents=True)
    shutil.copytree(remote, run / "artifacts")
    shutil.copyfile(config_path, run / "config.toml")
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    (run / "artifacts/job.log").write_text(
        f"DONE native cat-v4 LOFO24: {len(rows)} collected conditions\n"
    )
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*builder.SOURCE_CLOSURE, *files):
            archive.write(root / path, path)
    repack(run)
    yield root, run, asset
    patch.undo()


def test_actual_native_FULL18_historyless_runtime_alias_HEAD_tokens_exact(full_run):
    root, run, asset = full_run
    old, anchors, rows, evidence = builder.read_source(root=root)
    expected = builder.recipe_asset(old, anchors, rows, evidence, root=root)
    assert science.v4.typed_equal(asset, expected)
    saved = torch.load(run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True)
    assert builder.tensor_tree_equal(saved, anchors)
    config = tomllib.loads((run / "config.toml").read_text())
    loaded, inputs = builder.load_inputs(config, root=root)
    assert science.v4.typed_equal(loaded, expected)
    assert builder.tensor_tree_equal(inputs, anchors)
    result = builder.audit_run(run, root=root)
    assert result["causal_protocol_gate"] is True
    assert result["n_planned_conditions"] == 18
    assert result["n_actual_current_generations"] == asset["max_actual_current_generations"]
    assert result["n_current_exact_aliases"] > 0
    assert result["n_archived_references"] == 0
    assert result["minimum_bank_established"] is False
    assert result["source_current_baseline_and_full_heads_verified"] is True


@pytest.mark.parametrize(
    "mutation", ["head", "post", "ROLE", "alias", "raw", "weight", "DONE", "receipt", "manifest"]
)
def test_resealed_FULL_scientific_tampering_rejected(full_run, tmp_path, mutation):
    root, source, _ = full_run
    run = root / "results/runs" / tmp_path.name
    shutil.copytree(source, run)
    artifacts = run / "artifacts"
    rows = json.loads((artifacts / "response_ledger.json").read_bytes())
    key = rows[2]["condition_key"]
    if mutation in ("head", "post"):
        filename = "head_inputs.pt" if mutation == "head" else "applied_states.pt"
        states = torch.load(artifacts / filename, weights_only=True)
        states[key][0] += 1
        torch.save(states, artifacts / filename)
    elif mutation == "weight":
        runtime = json.loads((artifacts / "runtime.json").read_bytes())
        runtime["final_weight_snapshot"]["head_weight_sha256"] = "0" * 64
        (artifacts / "runtime.json").write_bytes(builder.encoded(runtime))
    elif mutation == "DONE":
        (artifacts / "job.log").write_text("partial\n")
    else:
        if mutation == "ROLE":
            rows[2]["evaluation_role"] = science.frozen.ROLE
        elif mutation == "alias":
            alias = next(r for r in rows if r["generation_origin"] == "current_exact_alias")
            alias["reused_from_condition_key"] = science.TRAP + ":baseline"
        elif mutation == "raw":
            rows[2]["raw_text"] = "0"
        (artifacts / "response_ledger.json").write_bytes(builder.encoded(rows))
    repack(run)
    if mutation == "receipt":
        receipt = json.loads((run / "collection_receipt.json").read_bytes())
        receipt["baseline_rows"] = True
        (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    if mutation == "manifest":
        manifest = json.loads((artifacts / "artifact_manifest.json").read_bytes())
        manifest["job"] = "wrong_job"
        (artifacts / "artifact_manifest.json").write_bytes(builder.encoded(manifest))
        with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
            for p in artifacts.iterdir():
                if p.is_file():
                    archive.writestr(p.name, p.read_bytes())
    with pytest.raises(ValueError):
        builder.audit_run(run, root=root)
