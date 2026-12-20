"""Synthetic FULL fixtures; no GPU, SAE loading or original receipt writes."""

from __future__ import annotations

import hashlib
import json
import zipfile

import pytest

from scripts import audit_targeted_type_bank_missing_done_20261007 as recovery


def encoded(value):
    return json.dumps(value, sort_keys=True).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def full(tmp_path, monkeypatch):
    def build(*, progress=None, summary=None, runtime=None):
        destination = tmp_path / "run"
        artifacts = destination / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        data = {name: {} for name in recovery.REQUIRED}
        data.update(
            {
                "progress.json": progress or {"stage": "complete", "total": 28, "completed": 28},
                "summary.json": summary
                or {
                    "n_unique_inputs": 4,
                    "n_planned_conditions": 28,
                    "n_generated_conditions": 28,
                    "n_unavailable_conditions": 0,
                    **{
                        field: True
                        for field in (
                            "technical_completed",
                            "causal_protocol_gate",
                            "identity_passed",
                            "source_replay_passed",
                            "source_weight_identity_passed",
                            "restoration_passed",
                        )
                    },
                },
                "runtime.json": runtime
                or {
                    "failure": None,
                    "loaded_initial_weight_snapshot": {"all_named": "same"},
                    "final_weight_snapshot": {"all_named": "same"},
                    "restoration": {"passed": True, "snapshot": {"all_named": "same"}},
                },
                "response_ledger.json": [{} for _ in range(28)],
                "attempt_ledger.json": [{} for _ in range(28)],
                "baselines.json": [{} for _ in range(4)],
                "responses.json": [{} for _ in range(24)],
            }
        )
        raw = {name: encoded(value) for name, value in data.items()}
        raw.pop("artifact_manifest.json")
        raw["job.log"] = b"genuine remote log without DONE\n"
        raw["physical.pt"] = b"tensor evidence fixture"
        raw["artifact_manifest.json"] = encoded(
            {
                "run_name": recovery.KNOWN_RUN_NAME,
                "job": recovery.science.JOB,
                "job_returncode": 0,
                "files": [
                    {"name": name, "size": len(content), "sha256": sha(content)}
                    for name, content in raw.items()
                ],
            }
        )
        for name, content in raw.items():
            (artifacts / name).write_bytes(content)
        with zipfile.ZipFile(destination / "artifacts.zip", "w") as archive:
            for name, content in raw.items():
                archive.writestr(name, content)
        archive_bytes = (destination / "artifacts.zip").read_bytes()
        known = sha(archive_bytes)
        monkeypatch.setattr(recovery, "KNOWN_ARCHIVE_SHA", known)
        (destination / "exec_status.json").write_bytes(
            encoded(
                {
                    "returncode": 0,
                    "failure_codes": [],
                    "done_marker_seen": False,
                    "archive_sha256": known,
                }
            )
        )
        (destination / "collection_status.json").write_bytes(
            encoded({"status": "collected", "compute_status": "validated_complete"})
        )
        (destination / "collection_receipt.json").write_bytes(
            encoded(
                {
                    "scope": "full",
                    "archive_sha256": known,
                    "archive_bytes": len(archive_bytes),
                    "baseline_rows": 4,
                    "intervention_rows": 24,
                    "json_files": {
                        name: {"size": len(raw[name]), "sha256": sha(raw[name])}
                        for name in recovery.REQUIRED
                    },
                }
            )
        )
        return destination

    return build


def change(path, field, value):
    data = json.loads(path.read_bytes())
    data[field] = value
    path.write_bytes(encoded(data))


def test_original_scientific_body_is_identical():
    recovery.assert_unmodified_scientific_body()


def test_complete_structured_fixture_can_be_read_without_modifying_receipts(full):
    run = full()
    before = {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()}
    values, hashes, receipt = recovery.verify_missing_marker_bundle(run)
    assert values["progress.json"]["completed"] == 28
    assert "physical.pt" in hashes
    assert receipt["scope"] == "full"
    assert before == {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="complete computation"):
        recovery.original.verify_full_bundle(run, recovery.REQUIRED)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("returncode", 1),
        ("returncode", False),
        ("failure_codes", ["native_failed"]),
        ("done_marker_seen", True),
        ("done_marker_seen", 0),
        ("archive_sha256", "0" * 64),
    ],
)
def test_failed_or_nonexact_execution_is_not_recoverable(full, field, value):
    run = full()
    change(run / "exec_status.json", field, value)
    with pytest.raises(ValueError, match="known_rc0_FULL"):
        recovery.verify_missing_marker_bundle(run)


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        ("collection_status.json", "status", "computed"),
        ("collection_status.json", "compute_status", "partial"),
        ("collection_receipt.json", "scope", "critical_json"),
        ("collection_receipt.json", "archive_bytes", 1),
        ("collection_receipt.json", "archive_sha256", "0" * 64),
    ],
)
def test_partial_or_uncollected_archive_is_not_recoverable(full, file, field, value):
    run = full()
    change(run / file, field, value)
    with pytest.raises(ValueError, match="known_rc0_FULL"):
        recovery.verify_missing_marker_bundle(run)


def test_unpacked_non_json_tensor_tampering_is_rejected(full):
    run = full()
    (run / "artifacts/physical.pt").write_bytes(b"changed tensor")
    with pytest.raises(ValueError, match="unpacked_artifact"):
        recovery.verify_missing_marker_bundle(run)


def test_json_receipt_tampering_is_rejected(full):
    run = full()
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    receipt["json_files"]["summary.json"]["sha256"] = "0" * 64
    (run / "collection_receipt.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="required_member_receipt"):
        recovery.verify_missing_marker_bundle(run)


@pytest.mark.parametrize("field", ["stage", "total", "completed"])
def test_incomplete_structured_progress_is_not_recoverable(full, field):
    progress = {"stage": "complete", "total": 28, "completed": 28}
    progress[field] = "running" if field == "stage" else 27
    with pytest.raises(ValueError, match="28_condition"):
        recovery.verify_missing_marker_bundle(full(progress=progress))


def test_restoration_failure_cannot_be_substituted_by_stdout_recovery(full):
    runtime = {
        "failure": None,
        "loaded_initial_weight_snapshot": {"all_named": "same"},
        "final_weight_snapshot": {"all_named": "different"},
        "restoration": {"passed": True, "snapshot": {"all_named": "same"}},
    }
    with pytest.raises(ValueError, match="whole_weights_and_hooks"):
        recovery.verify_missing_marker_bundle(full(runtime=runtime))


def test_missing_original_failed_controller_is_rejected():
    with pytest.raises(ValueError, match="failed_controller_and_log"):
        recovery.audit_recovery(
            recovery.ROOT / "results/runs" / ("20261007-005523_" + recovery.KNOWN_RUN_NAME)
        )


def test_only_role_boundary_is_adapted_without_mutation(monkeypatch):
    case = {
        "evaluation_role": "posthoc_development_structural_numeric_behavior_screen",
        "prompt": "exact original prompt",
        "correct_answer": "7",
    }
    row = {**case, "evaluation_role": recovery.science.ROLE}
    captured_args = []
    monkeypatch.setattr(recovery, "audit_row", lambda *args: captured_args.append(args))
    recovery.audit_native_causal_row(row, case, {}, {}, {})
    assert case["evaluation_role"] == "posthoc_development_structural_numeric_behavior_screen"
    assert captured_args[0][1] == row
    row["evaluation_role"] = "invented"
    with pytest.raises(ValueError, match="source_and_current_causal_roles"):
        recovery.audit_native_causal_row(row, case, {}, {}, {})
