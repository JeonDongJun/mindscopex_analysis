"""No real interpreter, model, queue, state, or network operation in these tests."""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import recover_cpu_audit_20261006 as recovery

NAME = "research_20261006_test_cpu_recovery"
JOB = "sae_cached_type_preflight"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(recovery.canonical(value) + b"\n")


def rebuild_bundle(run):
    artifacts = run / "artifacts"
    contents = {
        p.name: p.read_bytes()
        for p in artifacts.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    manifest = {
        "run_name": NAME,
        "job": JOB,
        "job_returncode": 0,
        "remote_run_dir": f"/content/mindscopex_artifacts/{NAME}",
        "files": [
            {"name": k, "size": len(v), "sha256": recovery.digest(v)} for k, v in contents.items()
        ],
    }
    write_json(artifacts / "artifact_manifest.json", manifest)
    contents["artifact_manifest.json"] = (artifacts / "artifact_manifest.json").read_bytes()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    proof = recovery.file_proof(run / "artifacts.zip")
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": proof["sha256"],
            "archive_bytes": proof["size_bytes"],
            "remote_file_manifest_available": True,
            "not_collected_from_full_manifest": [],
        },
    )
    write_json(
        run / "exec_status.json",
        {
            "returncode": 0,
            "failure_codes": [],
            "done_marker_seen": True,
            "archive_sha256": proof["sha256"],
        },
    )


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "repo"
    run = root / "results/runs" / f"20261006-160000_{NAME}"
    run.mkdir(parents=True)
    config_path = root / "experiments/configs" / f"{NAME}.toml"
    config_path.parent.mkdir(parents=True)
    config_text = (
        f'[run]\nname = "{NAME}"\njob = "{JOB}"\n'
        '[probe]\ncohort_path = "experiments/assets/cohort.json"\n'
    )
    config_path.write_text(config_text, encoding="utf8")
    (run / "config.toml").write_bytes(config_path.read_bytes())
    write_json(root / "experiments/assets/cohort.json", {"cases": []})
    write_json(
        run / "launcher_manifest.json",
        {
            "config": str(config_path),
            "session": "test-owned",
            "payload": {
                "run_name": NAME,
                "job": JOB,
                "source": "archive",
                "remote_output_root": "/content/mindscopex_artifacts",
            },
        },
    )
    write_json(
        run / "collection_status.json",
        {
            "status": "collected",
            "compute_status": "validated_complete",
            "session": "test-owned",
            "remote_run_dir": f"/content/mindscopex_artifacts/{NAME}",
        },
    )
    artifacts = run / "artifacts"
    artifacts.mkdir()
    write_json(
        artifacts / "config_snapshot.json",
        {
            "run": {"name": NAME, "job": JOB},
            "probe": {"cohort_path": "experiments/assets/cohort.json"},
        },
    )
    write_json(artifacts / "progress.json", {"complete": True, "completed": 136, "total": 136})
    write_json(artifacts / "summary.json", {"source_fidelity_gate": False})
    (artifacts / "states.pt").write_bytes(b"real fixture tensor bytes, never torch loaded")
    (artifacts / "job.log").write_text("DONE cached preflight: 136 rows\n", encoding="utf8")
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr(config_path.relative_to(root).as_posix(), config_path.read_bytes())
        archive.writestr("experiments/assets/cohort.json", b'{"cases":[]}')
    rebuild_bundle(run)
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "recover_cpu_audit_20261006.py").write_text("# frozen recovery helper\n")
    (root / recovery.AUDITORS[JOB]).write_text("from scripts import helper\n")
    (scripts / "helper.py").write_text("# frozen parent helper\n")
    log = tmp_path / "native_logs/analysis.log"
    log.parent.mkdir()
    log.write_text("CPU analysis returned 1\n", encoding="utf8")
    state = {
        "jobs": {
            NAME: {
                "status": "failed",
                "fingerprint": "1" * 64,
                "error": "analysis returned 1",
                "run_dir": str(run),
                "config": str(config_path.relative_to(root)),
                "log": str(log),
                "history": [{"phase": "analysis", "log": str(log)}],
            }
        }
    }
    write_json(root / recovery.STATE_PATH, state)
    return SimpleNamespace(root=root, run=run, state=state, log=log, config=config_path)


class FakeRunner:
    def __init__(self, fixture, *, failed_flag=None, mutation=None):
        self.fixture = fixture
        self.calls = []
        self.failed_flag = failed_flag
        self.mutation = mutation

    def __call__(self, argv, *, cwd, env, timeout):
        self.calls.append(argv)
        assert argv[0] == str(recovery.CPU_PYTHON)
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert cwd == str(self.fixture.root)
        assert 0 < timeout <= 240
        flag = argv[1] if argv[1] == "-c" else argv[2]
        if self.failed_flag == flag:
            return SimpleNamespace(returncode=1, stdout="", stderr="private error not exposed")
        if flag == "-c":
            value = {
                "platform": "linux",
                "device": "cpu",
                "torch_version": "2.11.0+cpu",
                "torch_cuda_build": None,
                "cuda_visible_devices": "",
                "python_executable": str(recovery.CPU_PYTHON),
                "machine": "x86_64",
            }
        elif flag == "--audit-run":
            value = {
                "technical_audit": "passed",
                "receipt_verified": True,
                "technical_completed": True,
                "source_fidelity_gate": False,
                "archive_sha256": recovery.file_proof(self.fixture.run / "artifacts.zip")["sha256"],
            }
            if self.mutation:
                self.mutation(self.fixture)
        elif flag == "--analyze-run":
            write_json(
                self.fixture.run / "analysis.json",
                {
                    "run_name": NAME,
                    "job": JOB,
                    "status": "completed_descriptive_cached_preflight",
                    "source_fidelity_gate": False,
                    "scientific_sae_trust_established": False,
                    "counts": {"baselines": 68, "interventions": 136},
                },
            )
            value = {"run_name": NAME, "status": "analyzed"}
        else:
            raise AssertionError("Only provenance/audit/analyze allowed")
        return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr="")


def apply(fixture, **kwargs):
    return recovery.recover_cpu_audit(
        fixture.run,
        root=fixture.root,
        apply=True,
        runner=kwargs.pop("runner", FakeRunner(fixture)),
        **kwargs,
    )


def test_default_read_only_does_not_execute_or_write(fixture):
    runner = FakeRunner(fixture)
    before = {str(p): p.read_bytes() for p in fixture.root.rglob("*") if p.is_file()}
    result = recovery.recover_cpu_audit(fixture.run, root=fixture.root, runner=runner)
    assert result["status"] == "read_only_cpu_audit_recovery_proposal"
    assert runner.calls == []
    assert before == {str(p): p.read_bytes() for p in fixture.root.rglob("*") if p.is_file()}


def test_apply_preserves_failed_state_and_raw_receives_false_fidelity(fixture):
    state_bytes = (fixture.root / recovery.STATE_PATH).read_bytes()
    raw = recovery.full_evidence(fixture.run, fixture.root)["raw_files"]
    runner = FakeRunner(fixture)
    assert apply(fixture, runner=runner)["status"] == "verified_cpu_audit_recovery"
    assert len(runner.calls) == 3
    assert (fixture.root / recovery.STATE_PATH).read_bytes() == state_bytes
    recovery.check_files(raw, fixture.root)
    receipt = recovery.object_json(fixture.run / recovery.RECEIPT_NAME)
    assert receipt["audit_proof"]["source_fidelity_gate"] is False
    assert receipt["original_failure"]["status"] == "failed"
    assert "scripts/helper.py" in receipt["auditor_sources"]


def test_merge_is_formal_hash_only_keeps_original_counts(fixture, monkeypatch):
    apply(fixture)
    monkeypatch.setattr(
        recovery, "default_runner", lambda *a, **k: pytest.fail("No render execution")
    )
    index = {"runs": [], "failed_count": 37}
    result = recovery.merge_verified_cpu_audit_recoveries(
        index,
        fixture.root / recovery.REGISTRY_PATH,
        root=fixture.root,
        state=fixture.state,
    )
    assert index == {"runs": [], "failed_count": 37}
    assert result["failed_count"] == 37 and len(result["runs"]) == 1
    row = result["runs"][0]
    assert row["source_fidelity_gate"] is False
    assert row["cpu_audit_recovery"]["original_status"] == "failed"
    assert "transport_recovery" not in row


@pytest.mark.parametrize("flag", ["-c", "--audit-run", "--analyze-run"])
def test_nonzero_cpu_command_cannot_make_receipt(fixture, flag):
    with pytest.raises(recovery.RecoveryError, match="cpu_command_failed"):
        apply(fixture, runner=FakeRunner(fixture, failed_flag=flag))
    assert not (fixture.run / recovery.RECEIPT_NAME).exists()
    assert not (fixture.root / recovery.REGISTRY_PATH).exists()


@pytest.mark.parametrize(
    "status,error",
    [
        ("pending", "analysis returned 1"),
        ("succeeded", "analysis returned 1"),
        ("failed", "analysis returned 0"),
        ("failed", "model returned 1"),
    ],
)
def test_only_original_analysis_failed_source(fixture, status, error):
    fixture.state["jobs"][NAME].update(status=status, error=error)
    write_json(fixture.root / recovery.STATE_PATH, fixture.state)
    runner = FakeRunner(fixture)
    with pytest.raises(recovery.RecoveryError):
        apply(fixture, runner=runner)
    assert runner.calls == []


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("exec_status.json", "returncode", -15),
        ("exec_status.json", "returncode", False),
        ("exec_status.json", "done_marker_seen", False),
        ("collection_receipt.json", "scope", "critical"),
        ("collection_receipt.json", "archive_bytes", 1.0),
        ("collection_receipt.json", "remote_file_manifest_available", False),
        ("collection_status.json", "remote_run_dir", "/content/foreign"),
    ],
)
def test_incomplete_remote_evidence_refused(fixture, file, key, value):
    data = recovery.object_json(fixture.run / file)
    data[key] = value
    write_json(fixture.run / file, data)
    runner = FakeRunner(fixture)
    with pytest.raises(recovery.RecoveryError):
        apply(fixture, runner=runner)
    assert runner.calls == []


def test_existing_analysis_never_overwritten(fixture):
    write_json(fixture.run / "analysis.json", {"existing_user_data": True})
    before = (fixture.run / "analysis.json").read_bytes()
    with pytest.raises(recovery.RecoveryError, match="existing_analysis"):
        apply(fixture)
    assert (fixture.run / "analysis.json").read_bytes() == before


def test_raw_mutation_during_audit_blocks_analysis(fixture):
    def mutation(f):
        (f.run / "artifacts/states.pt").write_bytes(b"changed")

    runner = FakeRunner(fixture, mutation=mutation)
    with pytest.raises(recovery.RecoveryError, match="immutable_evidence_changed"):
        apply(fixture, runner=runner)
    assert len(runner.calls) == 2
    assert not (fixture.run / "analysis.json").exists()


@pytest.mark.parametrize(
    "path",
    [
        "analysis.json",
        "artifacts/states.pt",
        "source.zip",
        "artifacts.zip",
        "collection_receipt.json",
        "exec_status.json",
    ],
)
def test_changed_analysis_or_original_evidence_hidden_on_merge(fixture, path):
    apply(fixture)
    target = fixture.run / path
    target.write_bytes(target.read_bytes() + b"changed")
    assert (
        recovery.merge_verified_cpu_audit_recoveries(
            {"runs": []},
            fixture.root / recovery.REGISTRY_PATH,
            root=fixture.root,
        )["runs"]
        == []
    )


@pytest.mark.parametrize(
    "relative",
    [
        "scripts/helper.py",
        recovery.AUDITORS[JOB],
        "experiments/assets/cohort.json",
        "scripts/recover_cpu_audit_20261006.py",
    ],
)
def test_changed_auditor_helper_or_input_hidden(fixture, relative):
    apply(fixture)
    path = fixture.root / relative
    path.write_bytes(path.read_bytes() + b"\n# changed")
    assert (
        recovery.merge_verified_cpu_audit_recoveries(
            {"runs": []},
            fixture.root / recovery.REGISTRY_PATH,
            root=fixture.root,
        )["runs"]
        == []
    )


def test_duplicate_registry_fail_closed_and_index_duplicates_preserved(fixture):
    apply(fixture)
    registry = fixture.root / recovery.REGISTRY_PATH
    valid = recovery.object_json(registry)
    existing = {"runs": [{"run_name": NAME, "existing": True}]}
    assert (
        recovery.merge_verified_cpu_audit_recoveries(existing, registry, root=fixture.root)
        == existing
    )
    valid["runs"].append(copy.deepcopy(valid["runs"][0]))
    write_json(registry, valid)
    assert (
        recovery.merge_verified_cpu_audit_recoveries({"runs": []}, registry, root=fixture.root)[
            "runs"
        ]
        == []
    )


def test_repeat_apply_refuses_without_any_original_rewrite(fixture):
    apply(fixture)
    before = (fixture.run / recovery.RECEIPT_NAME).read_bytes()
    with pytest.raises(recovery.RecoveryError, match="existing_analysis"):
        apply(fixture)
    assert (fixture.run / recovery.RECEIPT_NAME).read_bytes() == before


def test_outside_registry_and_run_fail_closed(fixture, tmp_path):
    with pytest.raises(recovery.RecoveryError, match="outside_repository"):
        recovery.recover_cpu_audit(tmp_path, root=fixture.root)
    with pytest.raises(recovery.RecoveryError, match="registry_location"):
        recovery.recover_cpu_audit(fixture.run, root=fixture.root, registry_path="other.json")
    assert recovery.merge_verified_cpu_audit_recoveries(
        {"runs": []},
        tmp_path / "outside.json",
        root=fixture.root,
    ) == {"runs": []}


def test_append_cas_and_immutable_record(fixture):
    path = fixture.root / recovery.REGISTRY_PATH
    record = {"run_name": NAME, "proof": "fixed"}
    recovery.register_receipt(path, record)
    before = path.read_bytes()
    recovery.register_receipt(path, record)
    assert path.read_bytes() == before
    with pytest.raises(recovery.RecoveryError, match="immutable_entry_changed"):
        recovery.register_receipt(path, {**record, "proof": "changed"})
    assert path.read_bytes() == before


def test_stdlib_import_does_not_load_torch():
    source = Path(recovery.__file__).read_text(encoding="utf8")
    tree = __import__("ast").parse(source)
    imports = [
        node
        for node in __import__("ast").walk(tree)
        if isinstance(node, (__import__("ast").Import, __import__("ast").ImportFrom))
    ]
    assert all(getattr(node, "module", "") != "torch" for node in imports)
    assert all(alias.name != "torch" for node in imports for alias in getattr(node, "names", []))


def test_unknown_job_is_rejected_before_any_command(fixture):
    text = (fixture.run / "config.toml").read_text().replace(JOB, "arbitrary_gpu_job")
    (fixture.run / "config.toml").write_text(text)
    runner = FakeRunner(fixture)
    with pytest.raises(recovery.RecoveryError, match="unsupported_job"):
        apply(fixture, runner=runner)
    assert runner.calls == []


def test_relative_auditor_helper_import_is_frozen(fixture):
    path = fixture.root / recovery.AUDITORS[JOB]
    path.write_text("from . import helper\n")
    proof = recovery.auditor_sources(JOB, fixture.root)
    assert "scripts/helper.py" in proof


def test_native_state_exact_path_only(fixture, monkeypatch):
    native = fixture.root.parent / "native/state.json"
    native.parent.mkdir()
    write_json(native, fixture.state)
    monkeypatch.setattr(recovery, "NATIVE_STATE", native)
    runner = FakeRunner(fixture)
    assert (
        recovery.recover_cpu_audit(
            fixture.run,
            root=fixture.root,
            state_path=native,
            runner=runner,
        )["subprocess_executed"]
        is False
    )
    with pytest.raises(recovery.RecoveryError, match="outside_repository"):
        recovery.recover_cpu_audit(
            fixture.run, root=fixture.root, state_path=native.parent / "other.json"
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("platform", "win32"),
        ("torch_version", "2.10.0+cpu"),
        ("torch_version", "2.11.0+cu130"),
        ("torch_cuda_build", "13.0"),
        ("python_executable", "/arbitrary/python"),
        ("cuda_visible_devices", "0"),
        ("device", "cuda"),
    ],
)
def test_cpu_provenance_fails_closed_before_audit(fixture, key, value):
    runner = FakeRunner(fixture)

    def call(argv, **kwargs):
        result = runner(argv, **kwargs)
        proof = json.loads(result.stdout)
        proof[key] = value
        return SimpleNamespace(returncode=0, stdout=json.dumps(proof), stderr="")

    with pytest.raises(recovery.RecoveryError, match="fixed_linux_cpu"):
        apply(fixture, runner=call)
    assert len(runner.calls) == 1


def test_audit_gate_not_passed_prevents_analysis(fixture):
    runner = FakeRunner(fixture)

    def call(argv, **kwargs):
        result = runner(argv, **kwargs)
        if "--audit-run" in argv:
            proof = json.loads(result.stdout)
            proof["technical_audit"] = "failed"
            result.stdout = json.dumps(proof)
        return result

    with pytest.raises(recovery.RecoveryError, match="original_audit_not_passed"):
        apply(fixture, runner=call)
    assert len(runner.calls) == 2


def test_original_failure_changed_during_audit_prevents_analysis(fixture):
    def mutation(f):
        f.state["jobs"][NAME]["fingerprint"] = "2" * 64
        write_json(f.root / recovery.STATE_PATH, f.state)

    runner = FakeRunner(fixture, mutation=mutation)
    with pytest.raises(recovery.RecoveryError, match="original_failure_changed"):
        apply(fixture, runner=runner)
    assert len(runner.calls) == 2


def test_registry_cas_detects_noncooperating_change(fixture, monkeypatch):
    path = fixture.root / recovery.REGISTRY_PATH
    write_json(path, {"schema_version": 1, "runs": []})
    original = recovery.canonical

    def canonical(value):
        if type(value) is dict and value.get("runs"):
            path.write_bytes(b'{"other_writer":true}')
        return original(value)

    monkeypatch.setattr(recovery, "canonical", canonical)
    with pytest.raises(recovery.RecoveryError, match="registry_cas_failed"):
        recovery.register_receipt(path, {"run_name": NAME})
    assert path.read_bytes() == b'{"other_writer":true}'
    assert not path.with_suffix(".json.lock").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("audit_returncode", False),
        ("analyze_returncode", 1),
        ("numerical_criteria_modified", True),
        ("model_reexecuted", True),
        ("recovery_kind", "transport_recovery"),
    ],
)
def test_rehashed_bad_registry_receipt_refused(fixture, field, value):
    apply(fixture)
    receipt_path = fixture.run / recovery.RECEIPT_NAME
    receipt = recovery.object_json(receipt_path)
    receipt[field] = value
    write_json(receipt_path, receipt)
    registry_path = fixture.root / recovery.REGISTRY_PATH
    registry = recovery.object_json(registry_path)
    registry["runs"][0]["receipt_proof"] = recovery.file_proof(receipt_path)
    write_json(registry_path, registry)
    assert (
        recovery.merge_verified_cpu_audit_recoveries(
            {"runs": []},
            registry_path,
            root=fixture.root,
        )["runs"]
        == []
    )


def owned_derived_fixture(request, monkeypatch):
    monkeypatch.setitem(globals(), "JOB", "fixed_direction_type_transfer")
    monkeypatch.setattr(recovery, "ROOT_OWNED_DERIVED_NAMES", frozenset([NAME]))
    fixture = request.getfixturevalue("fixture")
    write_json(
        fixture.run / "analysis.json",
        {
            "run_name": NAME,
            "job": JOB,
            "status": "completed_descriptive_cached_preflight",
            "source_fidelity_gate": False,
            "scientific_sae_trust_established": False,
            "counts": {"baselines": 68, "interventions": 136},
        },
    )
    return fixture


def test_root_owned_existing_derived_analysis_byte_exact_allowed(request, monkeypatch):
    fixture = owned_derived_fixture(request, monkeypatch)
    previous = recovery.file_proof(fixture.run / "analysis.json")
    assert apply(fixture)["status"] == "verified_cpu_audit_recovery"
    receipt = recovery.object_json(fixture.run / recovery.RECEIPT_NAME)
    assert receipt["derived_analysis_before"] == receipt["derived_analysis_after"] == previous
    assert receipt["existing_derived_analysis_recomputation_authorized"] is True
    merged = recovery.merge_verified_cpu_audit_recoveries(
        {"runs": []},
        fixture.root / recovery.REGISTRY_PATH,
        root=fixture.root,
    )
    assert len(merged["runs"]) == 1


def test_root_owned_existing_analysis_wrong_identity_refused(request, monkeypatch):
    fixture = owned_derived_fixture(request, monkeypatch)
    write_json(fixture.run / "analysis.json", {"run_name": NAME, "job": "foreign"})
    runner = FakeRunner(fixture)
    with pytest.raises(recovery.RecoveryError, match="existing_analysis_identity_mismatch"):
        apply(fixture, runner=runner)
    assert runner.calls == []


def test_changed_recomputed_owned_analysis_not_registered_raw_preserved(request, monkeypatch):
    fixture = owned_derived_fixture(request, monkeypatch)
    data = recovery.object_json(fixture.run / "analysis.json")
    data["unexpected_previous_analysis"] = "different"
    write_json(fixture.run / "analysis.json", data)
    raw = recovery.full_evidence(fixture.run, fixture.root)["raw_files"]
    runner = FakeRunner(fixture)
    with pytest.raises(
        recovery.RecoveryError, match="existing_derived_analysis_changed_raw_preserved"
    ):
        apply(fixture, runner=runner)
    assert len(runner.calls) == 3
    recovery.check_files(raw, fixture.root)
    assert not (fixture.run / recovery.RECEIPT_NAME).exists()
    assert not (fixture.root / recovery.REGISTRY_PATH).exists()
