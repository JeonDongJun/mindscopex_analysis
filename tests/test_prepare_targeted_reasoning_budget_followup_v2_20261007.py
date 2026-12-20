"""Bounded prospective source selection and actual FULL CPU followup validation."""

import copy
import json
import shutil
import tomllib
import zipfile

import pytest
import torch
from test_targeted_reasoning_budget_followup import Processor, Toy
from test_targeted_reasoning_budget_followup_v2 import recovered_fixture

from scripts import prepare_targeted_reasoning_budget_followup_v2_20261007 as builder


def test_lexicographic_eligible_cap_is_eight_total_not_two_chunks_of_nine():
    source = recovered_fixture(9)
    source["cases"].reverse()
    files, jobs, _ = builder.build_inputs(["source_fixture"], source_reader=lambda *a, **k: source)
    asset = next(json.loads(v) for p, v in files.items() if p.endswith(".json"))
    assert len(jobs) == 1 and len(asset["cases"]) == 8
    assert [c["case_id"] for c in asset["cases"]] == sorted(
        c["case_id"] for c in builder.qualified_cases(source)
    )[:8]
    assert "depends_on" not in jobs[0]  # original workflow's failed status is not rewritten
    assert jobs[0]["min_remaining_seconds"] >= 600
    assert builder.verify_selection(asset, lambda *a, **k: source)


@pytest.mark.parametrize("mutation", ["off_correct", "clean_wrong", "on_complete", "held", "CF"])
def test_only_actual_DISC_wrong_correct_truncated_pair_is_eligible(mutation):
    source = recovered_fixture()
    if mutation == "off_correct":
        source["rows"][0]["answer_label"] = "correct"
    elif mutation == "clean_wrong":
        source["rows"][1]["answer_label"] = "other"
    elif mutation == "on_complete":
        source["rows"][2]["hit_max_tokens"] = False
    else:
        source["cases"][0]["split" if mutation == "held" else "condition"] = (
            "internal_heldout_development" if mutation == "held" else "counterfactual"
        )
    _, jobs, _ = builder.build_inputs(["source_fixture"], source_reader=lambda *a, **k: source)
    assert jobs == []


@pytest.mark.parametrize("model", ["2B", "9B", "27B", "35B-A3B"])
def test_four_official_models_supported_separate_condition_not_common_metric(model):
    source = recovered_fixture()
    manifest = json.loads((builder.ROOT / builder.frozen.MANIFEST_PATH).read_bytes())["models"][
        builder.common.MODELS[model]
    ]
    source["model_manifest"], source["source_model_revision"] = manifest, manifest["revision"]
    for row in source["rows"]:
        row["model_id"] = manifest["id"]
    files, jobs, _ = builder.build_inputs(["source_fixture"], source_reader=lambda *a, **k: source)
    config = next(tomllib.loads(v.decode()) for p, v in files.items() if p.endswith(".toml"))
    assert config["model"]["id"] == manifest["id"]
    assert config["generation"]["max_new_tokens"] == 8192
    assert jobs[0]["combine_with_full96_accuracy_allowed"] is False


def repack(run):
    artifacts = run / "artifacts"
    contents = {
        p.name: p.read_bytes() for p in artifacts.iterdir() if p.name != "artifact_manifest.json"
    }
    config = tomllib.loads((run / "config.toml").read_text())
    manifest = {
        "run_name": config["run"]["name"],
        "job": builder.science.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + config["run"]["name"],
        "files": [
            {"name": k, "size": len(v), "sha256": builder.common.digest(v)}
            for k, v in contents.items()
        ],
    }
    contents["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(contents["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, raw in contents.items():
            archive.writestr(name, raw)
    zipped = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.common.digest(zipped),
        "archive_bytes": len(zipped),
        "baseline_rows": len(json.loads(contents["baselines.json"])),
        "intervention_rows": 0,
        "json_files": {
            k: {"size": len(v), "sha256": builder.common.digest(v)}
            for k, v in contents.items()
            if k.endswith(".json")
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
def actual_FULL(tmp_path_factory):
    root = tmp_path_factory.mktemp("budgetrecoveryFULL")
    for path in builder.SOURCE_CLOSURE:
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, dest)
    source = recovered_fixture()
    files, jobs, _ = builder.build_inputs(
        ["source_fixture"], root=root, source_reader=lambda *a, **k: source
    )
    for path, raw in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    config_path = root / jobs[0]["config"]
    config = tomllib.loads(config_path.read_text())
    asset = json.loads((root / config["probe"]["cohort_path"]).read_bytes())
    manifest = asset["model_manifest"]
    proof = {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "quantization_applied": False,
        "parameters_frozen": True,
        "model_eval": True,
        "SAE_loaded": False,
        "transformers_version": asset["source_transformers_version"],
    }
    model, processor = Toy().eval(), Processor()
    patch = pytest.MonkeyPatch()
    patch.setattr(builder.science, "ROOT", root)
    original_isolate = builder.science.isolated_function

    def fixture_isolate(function, bindings):
        if function is builder.science.frozen.run:
            bindings = {**bindings, "load_same_model": lambda *a: (model, processor, proof)}
        return original_isolate(function, bindings)

    patch.setattr(builder.science, "isolated_function", fixture_isolate)
    patch.setattr(builder, "audited_source", lambda *a, **k: source)
    builder.science.run(config_path, root / "cpu_output")
    run = root / "results/runs" / config["run"]["name"]
    run.mkdir(parents=True)
    shutil.move(str(root / "cpu_output" / config["run"]["name"]), run / "artifacts")
    (run / "config.toml").write_bytes(config_path.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*builder.SOURCE_CLOSURE, config["probe"]["cohort_path"], jobs[0]["config"]):
            archive.write(root / path, path)
    (run / "artifacts/job.log").write_text(
        "DONE targeted reasoning budget followup: 1 separate ON8192 generations\n"
    )
    repack(run)
    yield root, run, model
    patch.undo()


def test_actual_NATIVE_and_ALL_FULL_immutable_source_failure_audit(actual_FULL):
    root, run, model = actual_FULL
    old_globals = dict(builder.frozen.audit_run.__globals__)
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root)
    assert proof["status"] == "verified_complete_recovered_typepilot_separate_ON8192_followup"
    assert proof["FULL_all_member_hashes_verified"] is True
    assert proof["original_numeric_audit_code_identical"] is True
    assert proof["summary"]["outcomes"] == {"recovered_correct": 1}
    assert model.calls == 1
    assert builder.frozen.audit_run.__globals__ == old_globals
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "mutation",
    [
        "head_logits",
        "semantic_family",
        "score_family",
        "prefix_receipt",
        "head_tensor",
        "progress_float",
        "DONE_false",
        "collection_summary_only",
        "source_zip",
    ],
)
def test_native_science_and_transport_tamper_refused(actual_FULL, tmp_path, mutation):
    root0, run0, _ = actual_FULL
    for path in builder.SOURCE_CLOSURE:
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root0 / path, dest)
    config = tomllib.loads((run0 / "config.toml").read_text())
    ap = config["probe"]["cohort_path"]
    shutil.copyfile(root0 / ap, tmp_path / ap)
    run = tmp_path / "results/runs" / run0.name
    shutil.copytree(run0, run)
    if mutation in {"head_logits", "semantic_family", "score_family", "prefix_receipt"}:
        path = run / "artifacts/baselines.json"
        rows = json.loads(path.read_bytes())
        if mutation == "head_logits":
            rows[0]["first_head_logits"]["global_max_logit"] += 1
        elif mutation == "prefix_receipt":
            rows[0]["prefix_comparison"]["prefix_bit_exact"] = False
        else:
            rows[0]["semantic_family" if mutation == "semantic_family" else "family"] = "wrong"
        path.write_bytes(builder.encoded(rows))
    elif mutation == "head_tensor":
        path = run / "artifacts/prefill_states.pt"
        values = torch.load(path, weights_only=True)
        next(iter(values.values()))[0] += 1
        torch.save(values, path)
    elif mutation == "progress_float":
        path = run / "artifacts/progress.json"
        value = json.loads(path.read_bytes())
        value["completed"] = 1.0
        path.write_bytes(builder.encoded(value))
    elif mutation == "source_zip":
        with zipfile.ZipFile(run / "source.zip", "a") as archive:
            archive.writestr(builder.JOB_PATH, "changed")
    repack(run)
    if mutation in {"DONE_false", "collection_summary_only"}:
        path = run / ("exec_status.json" if mutation == "DONE_false" else "collection_receipt.json")
        value = json.loads(path.read_bytes())
        value["done_marker_seen" if mutation == "DONE_false" else "scope"] = (
            False if mutation == "DONE_false" else "summary"
        )
        path.write_bytes(builder.encoded(value))
    with pytest.raises((ValueError, KeyError)):
        builder.audit_run(run, root=tmp_path)


def test_config_extra_retry_or_wrong_JOB_rejected(actual_FULL):
    root, run, _ = actual_FULL
    config = tomllib.loads((run / "config.toml").read_text())
    bad = copy.deepcopy(config)
    bad["generation"]["max_retries"] = 1
    with pytest.raises(ValueError):
        builder.load_inputs(bad, root=root)


def test_existing_admission_is_not_repeated_even_when_source_still_truncated(actual_FULL):
    root, run, _ = actual_FULL
    config = tomllib.loads((run / "config.toml").read_text())
    plan = {
        "jobs": [
            {
                "id": config["run"]["name"],
                "config": "experiments/configs/" + config["run"]["name"] + ".toml",
            }
        ]
    }
    source = recovered_fixture()
    _, jobs, _ = builder.build_inputs(
        ["source_fixture"], root=root, plan=plan, source_reader=lambda *a, **k: source
    )
    assert jobs == []
    plan["jobs"].append(copy.deepcopy(plan["jobs"][0]))
    with pytest.raises(ValueError, match="Duplicate_model_case"):
        builder.admitted_cases(plan, root=root)


@pytest.mark.parametrize("mutation", ["not_lexical", "unqualified_subset", "prior_duplicates"])
def test_prospective_selection_receipt_is_rebuilt_before_followup_outcomes(mutation):
    source = recovered_fixture(9)
    files, _, _ = builder.build_inputs(["source_fixture"], source_reader=lambda *a, **k: source)
    asset = next(json.loads(v) for p, v in files.items() if p.endswith(".json"))
    if mutation == "not_lexical":
        asset["cases"].reverse()
    elif mutation == "unqualified_subset":
        asset["selection_candidate_case_ids"] = asset["selection_candidate_case_ids"][:-1]
    else:
        asset["already_admitted_case_ids"] = ["dup", "dup"]
    with pytest.raises(ValueError):
        builder.verify_selection(asset, lambda *a, **k: source)
