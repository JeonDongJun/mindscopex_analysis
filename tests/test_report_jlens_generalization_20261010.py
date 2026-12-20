"""Transport-proof regression tests; never launch a model or remote session."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts import report_jlens_generalization_20261010 as report


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def full_bundle(tmp_path):
    run = tmp_path / "owned"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    name = "research_20261010_jgen_v2_2b"
    job = "jlens_generalization_v2_20261010"
    remote = "/content/mindscopex_artifacts/" + name
    (run / "config.toml").write_text(f'[run]\nname="{name}"\njob="{job}"\n', encoding="utf-8")
    payload = {
        member: b"{}" if member.endswith(".json") else b"test log"
        for member in report.REQUIRED - {"artifact_manifest.json"}
    }
    payload["lens_quality.json"] = b"{}"
    manifest = {
        "run_name": name,
        "job": job,
        "job_returncode": 0,
        "remote_run_dir": remote,
        "files": [
            {"name": n, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for n, data in payload.items()
        ],
    }
    payload["artifact_manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for n, data in payload.items():
            archive.writestr(n, data)
            (artifacts / n).write_bytes(data)
    archive_sha = report.sha_file(run / "artifacts.zip")
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": archive_sha,
            "archive_bytes": (run / "artifacts.zip").stat().st_size,
            "not_collected_from_full_manifest": [],
            "json_files": {
                n: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
                for n, data in payload.items()
                if n.endswith(".json")
            },
        },
    )
    write_json(
        run / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete", "remote_run_dir": remote},
    )
    write_json(
        run / "exec_status.json",
        {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": False,
            "archive_sha256": archive_sha,
        },
    )
    return run


def test_exact_owned_full_bundle_without_done_is_accepted(full_bundle):
    values, hashes, receipt = report.verify_full_bundle(full_bundle)
    assert report.REQUIRED <= set(hashes)
    assert receipt["scope"] == "full"
    assert values["summary.json"] == {}
    # This is a transport-only fixture: it does NOT grant scientific verification.


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("exec_status.json", "returncode", 1),
        ("exec_status.json", "returncode", False),
        ("exec_status.json", "failure_codes", ["runtime_error"]),
        ("exec_status.json", "archive_sha256", "0" * 64),
        ("exec_status.json", "done_marker_seen", None),
        ("collection_receipt.json", "scope", "partial"),
        ("collection_receipt.json", "archive_bytes", 0),
        ("collection_receipt.json", "archive_sha256", "0" * 64),
        ("collection_status.json", "status", "failed"),
        ("collection_status.json", "compute_status", "running"),
        ("artifacts/artifact_manifest.json", "job_returncode", 1),
        ("artifacts/artifact_manifest.json", "job_returncode", False),
        ("artifacts/artifact_manifest.json", "run_name", "unknown"),
        ("artifacts/artifact_manifest.json", "job", "unknown"),
        ("artifacts/artifact_manifest.json", "remote_run_dir", "/content/wrong"),
    ],
)
def test_missing_done_does_not_weaken_other_full_guards(full_bundle, file, key, value):
    path = full_bundle / file
    changed = json.loads(path.read_text())
    changed[key] = value
    write_json(path, changed)
    with pytest.raises(ValueError):
        report.verify_full_bundle(full_bundle)


def test_done_exception_accepts_only_twelve_exact_run_job_pairs():
    assert len(report.DONE_OPTIONAL_OWN_RUNS) == 12
    for size in ("2b", "9b", "27b", "35ba3b"):
        pair = (
            "research_20261010_jgen_bridge_final_" + size,
            "jlens_generalization_final_20261010",
        )
        assert pair in report.DONE_OPTIONAL_OWN_RUNS
    for name, job in report.DONE_OPTIONAL_OWN_RUNS:
        assert (name + "_retry", job) not in report.DONE_OPTIONAL_OWN_RUNS
        assert (name, job + "_wrong") not in report.DONE_OPTIONAL_OWN_RUNS


def test_similar_unowned_config_name_without_done_rejected(full_bundle):
    path = full_bundle / "config.toml"
    path.write_text(path.read_text().replace("jgen_v2_2b", "jgen_v2_2b_retry"))
    with pytest.raises(ValueError, match="Complete_FULL_collection_receipt_required"):
        report.verify_full_bundle(full_bundle)


def test_local_member_divergence_from_collected_zip_rejected(full_bundle):
    (full_bundle / "artifacts/job.log").write_bytes(b"changed local content")
    with pytest.raises(ValueError, match="Local_artifact_differs"):
        report.verify_full_bundle(full_bundle)


def test_crc_failure_rejected(full_bundle, monkeypatch):
    real_zip = zipfile.ZipFile

    class BadCRC:
        def __init__(self, *args, **kwargs):
            self.archive = real_zip(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.archive.close()

        def __getattr__(self, name):
            return getattr(self.archive, name)

        def testzip(self):
            return "summary.json"

    monkeypatch.setattr(report.zipfile, "ZipFile", BadCRC)
    with pytest.raises(ValueError, match="Exact_complete_FULL_archive_required"):
        report.verify_full_bundle(full_bundle)


def test_actual_owned_2b_full_and_scientific_proof():
    relative = Path("results/runs/20261010-115139_research_20261010_jgen_v2_2b")
    if not (report.ROOT / relative / "artifacts.zip").is_file():
        pytest.skip("Collected integration artifact is not present on this host")
    entry = report.audit_job("actual_2b_regression", {"run_dir": str(relative)}, {})
    assert entry["FULL_verified"], entry.get("error_code")
    assert entry["native_proof_verified"]
    assert entry["lens_diagnostics"]["usable_pair_count_range"] == [4, 4]
    assert entry["phenotype_diagnostics"]["DISC_finished_correct_ON_pairs"] == 0


def test_final_export_preserves_development_presentation(tmp_path, monkeypatch):
    presentation = tmp_path / "presentation"
    presentation.mkdir()
    development = presentation / "jlens_generalization_development.json"
    development.write_bytes(b"unchanged development-only report")
    development_html = presentation / "jlens_generalization_development.html"
    development_html.write_bytes(b"unchanged development-only HTML")
    monkeypatch.setattr(report, "PRESENTATION", presentation)
    monkeypatch.setattr(report, "render_html", lambda result: "verified final report")
    report.save_report(
        {
            "runs": [{"FULL_verified": True, "scope": "FINAL_TEST"}],
            "development_counts": [],
            "final_counts": [],
        },
        tmp_path / "output",
    )
    assert development.read_bytes() == b"unchanged development-only report"
    assert development_html.read_bytes() == b"unchanged development-only HTML"
    assert (presentation / "jlens_generalization_final.json").is_file()
    assert (presentation / "jlens_generalization_final.html").is_file()
    assert (presentation / "final_counts.csv").is_file()


def test_example_copy_requires_verified_development_sources():
    assert report.verified_examples_bundle({"runs": []}) is None


def test_baseline_overview_does_not_pool_identity_or_unverified_results():
    model_id = report.MODELS[0]
    development = {
        "model_id": model_id,
        "FULL_verified": True,
        "scope": "DISC_VALID",
        "development_counts": [{"correct": 7, "available": 66}],
    }
    final = {
        "model_id": model_id,
        "FULL_verified": True,
        "scope": "FINAL_TEST",
        "final_counts": [
            {"arm": "baseline", "correct": 14, "available": 34},
            {"arm": "identity", "correct": 14, "available": 34},
        ],
    }
    assert report.baseline_overview([development, final])[0]["total_correct"] == 21
    assert report.baseline_overview([development, {**final, "FULL_verified": False}]) == []
    assert report.baseline_overview([development, final, final]) == []


def test_actual_optional_examples_bind_to_collected_development():
    state = report.ROOT / "results/analysis/jlens_generalization_20261010_v2/state.json"
    examples = (
        report.ROOT / "results/analysis/jlens_generalization_20261010_final_bridge/examples.json"
    )
    if not state.is_file() or not examples.is_file():
        pytest.skip("Optional collected examples not present on this host")
    data = report.report(state)
    if not all(e["FULL_verified"] for e in data["runs"]):
        pytest.skip("Full development artifacts not present on this host")
    assert report.verified_examples_bundle(data) is not None
