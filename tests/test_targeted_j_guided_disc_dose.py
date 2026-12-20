"""Actual CPU native generation, frozen strengths, aliases and FULL dose boundaries."""

import io
import json
import shutil
import zipfile

import pytest
import test_targeted_j_guided_bank_causal as fixture
import torch

from experiments.jobs import targeted_j_guided_disc_dose as science
from mindscopex_analysis import j_guided_disc_dose as dose
from scripts import prepare_targeted_j_guided_disc_dose_20261007 as builder

actual_j_full = fixture.actual_full


def case_pair():
    return [
        {"case_id": k, "condition": k, "pair_id": science.frozen.PAIR_ID, "split": "discovery"}
        for k in ("trap", "clean")
    ]


def test_fixed_grid_exact44_and_two_only_not_independent44_questions():
    assert dose.DOSES == (0.25, 0.5, 1.0, 1.5, 2.0)
    assert len(dose.planned_attempts(case_pair())) == 44
    assert len(dose.arms()) == 22
    assert 1.25 not in dose.DOSES
    assert len(dose.REFERENCE_ARMS) == 4


@pytest.mark.parametrize("alpha", [1.25, 0, True, "0.5", 0.75, 1])
def test_unplanned_or_untyped_strength_rejected(alpha):
    with pytest.raises(ValueError):
        dose.dose_tag(alpha)


@pytest.mark.parametrize(
    "condition,split",
    [("counterfactual_1", "discovery"), ("trap", "heldout"), ("trap", "safety_only")],
)
def test_no_CF_math_heldout_dose_fit(condition, split):
    cases = case_pair()
    cases[0].update(condition=condition, split=split)
    with pytest.raises(ValueError):
        dose.planned_attempts(cases)


def test_selection_is_minimum_success_not_best_head_gap_and_rejects_noops():
    rows = [
        {"case_id": "trap", "arm": "baseline", "answer_label": "other"},
        {"case_id": "clean", "arm": "baseline", "answer_label": "correct"},
    ]
    attempts = dose.planned_attempts(case_pair())
    for alpha in dose.DOSES:
        arm = dose.dose_arms(alpha)[0]
        for case in case_pair():
            rows.append(
                {
                    "case_id": case["case_id"],
                    "arm": arm,
                    "answer_label": "correct" if alpha >= 0.5 else "other",
                    "actual_edit_l2": alpha,
                }
            )
            next(a for a in attempts if (a["case_id"], a["arm"]) == (case["case_id"], arm))[
                "status"
            ] = "completed"
    result = dose.selection(rows, attempts, case_pair())
    assert result["selected_alpha"] == 0.5
    assert result["CF_math_heldout_used"] is False
    rows[4]["actual_edit_l2"] = 0
    assert dose.selection(rows, attempts, case_pair())["selected_alpha"] == 1.0
    next(a for a in attempts if (a["case_id"], a["arm"]) == ("trap", dose.dose_arms(1.0)[0]))[
        "status"
    ] = "unavailable"
    assert dose.selection(rows, attempts, case_pair())["selected_alpha"] == 1.5


def test_alias_flattens_to_real_generation_and_no_replay():
    first = {
        "case_id": "trap",
        "condition_key": "trap:baseline",
        "arm": "baseline",
        "generation_calls": 1,
        "raw_text": "10",
    }
    alias = dose.alias_row(first, "a", {"available": True})
    second = dose.alias_row(alias, "b", {"available": True})
    assert second["alias_of_condition_key"] == "trap:baseline"
    assert second["generation_calls"] == 0
    assert first["generation_calls"] == 1


def repack(run):
    fixture.repack(run)
    path = run / "artifacts/artifact_manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["job"] = science.JOB
    path.write_bytes(builder.encoded(manifest))
    # Rebuild the archive/receipt after the frozen fixture's generic repack.
    artifact = {p.name: p.read_bytes() for p in (run / "artifacts").iterdir() if p.is_file()}
    with zipfile.ZipFile(run / "artifacts.zip", "w") as zipped:
        for name, raw in artifact.items():
            zipped.writestr(name, raw)
    raw_zip = (run / "artifacts.zip").read_bytes()
    receipt_path = run / "collection_receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt.update(archive_sha256=builder.planner.digest(raw_zip), archive_bytes=len(raw_zip))
    receipt["json_files"]["artifact_manifest.json"] = {
        "size": len(artifact["artifact_manifest.json"]),
        "sha256": builder.planner.digest(artifact["artifact_manifest.json"]),
    }
    receipt_path.write_bytes(builder.encoded(receipt))
    path = run / "exec_status.json"
    status = json.loads(path.read_bytes())
    status["archive_sha256"] = receipt["archive_sha256"]
    path.write_bytes(builder.encoded(status))


@pytest.fixture(scope="module")
def actual_dose_full(actual_j_full):
    root, reference, model = actual_j_full
    for path in (builder.JOB_PATH, builder.SCRIPT_PATH, builder.CORE_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    files, jobs, _ = builder.build_inputs(
        root=root, reference_run=reference, checkpoint="cpu_toy_only"
    )
    for path, raw in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(raw)
    config_path = root / jobs[0]["config"]
    patch = pytest.MonkeyPatch()
    patch.setattr(science, "ROOT", root)
    before = model.actual_generation_calls
    output = science.run(config_path, root / "dose_output")
    run = root / "results/runs" / output.name
    run.mkdir(parents=True)
    shutil.move(str(output), run / "artifacts")
    (run / "config.toml").write_bytes(config_path.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as zipped:
        for path in (*builder.SOURCE_CLOSURE, *files):
            zipped.write(root / path, path)
    (run / "artifacts/job.log").write_text("DONE own-layer native causal L55 dose: CPU fixture\n")
    repack(run)
    yield root, run, reference, model.actual_generation_calls - before
    patch.undo()


def test_actual_native_generation_FULL_exact_reference_and_denominators(actual_dose_full):
    root, run, _, calls = actual_dose_full
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root, checkpoint="cpu_toy_only")
    assert proof["causal_protocol_gate"] is True
    assert proof["n_unique_inputs"] == 2 and proof["n_planned_conditions"] == 44
    assert calls == proof["n_generated_conditions"] <= 44
    assert proof["n_reference_conditions"] == 8 and proof["reference_generation_calls"] == 0
    assert proof["sealed_receipt"]["selection"]["CF_math_heldout_used"] is False
    assert before == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "mutation",
    [
        "reference_head",
        "reference_post",
        "reference_raw",
        "selected_alpha",
        "row_role",
        "generation_calls",
        "physical_post",
        "grid",
        "DONE",
        "source_zip",
    ],
)
def test_strict_FULL_rejects_native_reference_selection_and_source_tamper(
    actual_dose_full,
    tmp_path,
    mutation,
):
    source_root, source_run, _, _ = actual_dose_full
    shutil.copytree(source_root, tmp_path, dirs_exist_ok=True)
    run = tmp_path / source_run.relative_to(source_root)
    ledger_path = run / "artifacts/response_ledger.json"
    rows = json.loads(ledger_path.read_bytes())
    if mutation == "row_role":
        rows[0]["evaluation_role"] = "unrelated"
    elif mutation == "generation_calls":
        rows[0]["generation_calls"] = 0
    if mutation in {"row_role", "generation_calls"}:
        ledger_path.write_bytes(builder.encoded(rows))
        (run / "artifacts/baselines.json").write_bytes(
            builder.encoded([r for r in rows if r["arm"] == "baseline"])
        )
    if mutation in {"reference_head", "reference_post"}:
        path = run / "artifacts/source_anchors.pt"
        anchors = torch.load(path, map_location="cpu", weights_only=True)
        key = "head_inputs" if mutation == "reference_head" else "applied_states"
        next(iter(anchors["reference_tensors"][key].values()))[0] += 1
        torch.save(anchors, path)
    elif mutation == "reference_raw":
        path = run / "artifacts/reference_rows.json"
        ref = json.loads(path.read_bytes())
        ref[0]["raw_text"] = "different"
        path.write_bytes(builder.encoded(ref))
    elif mutation == "selected_alpha":
        path = run / "artifacts/dose_selection_receipt.json"
        selection = json.loads(path.read_bytes())
        selection["selected_alpha"] = 999.0
        path.write_bytes(builder.encoded(selection))
    elif mutation == "physical_post":
        path = run / "artifacts/applied_states.pt"
        states = torch.load(path, map_location="cpu", weights_only=True)
        next(iter(states.values()))[0] += 1
        torch.save(states, path)
    elif mutation == "grid":
        path = run / "artifacts/original_cohort.json"
        asset = json.loads(path.read_bytes())
        asset["alpha_grid"].append(10.0)
        path.write_bytes(builder.encoded(asset))
    repack(run)
    if mutation == "DONE":
        path = run / "exec_status.json"
        status = json.loads(path.read_bytes())
        status["done_marker_seen"] = False
        path.write_bytes(builder.encoded(status))
    elif mutation == "source_zip":
        with pytest.warns(UserWarning, match="Duplicate name"):
            with zipfile.ZipFile(run / "source.zip", "a") as zipped:
                zipped.writestr(builder.JOB_PATH, "altered")
    with pytest.raises(ValueError):
        builder.audit_run(run, root=tmp_path, checkpoint="cpu_toy_only")


def test_config_never_changes_native_model_or_generation(actual_dose_full):
    root, run, _, _ = actual_dose_full
    import tomllib

    config = tomllib.loads((run / "config.toml").read_text())
    asset, _ = builder.load_inputs(config, root=root)
    original = asset["reference_asset"]
    raw = builder.encoded(original)
    dummy = io.BytesIO()
    torch.save({}, dummy)
    reference_config = builder.guided.config_for(original, "a", raw, "b", dummy.getvalue())
    assert config["model"] == reference_config["model"]
    assert config["generation"] == reference_config["generation"]
    assert config["generation"]["max_new_tokens"] == 64
    assert config["generation"]["use_cache"] is True
