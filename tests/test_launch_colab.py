import json
import subprocess
from pathlib import Path

import pytest

from experiments.runners.launch_colab import (
    JOB_PATHS,
    SUMMARY_REQUIRED_JOBS,
    collect_existing_run,
    launch_one,
    main,
    prepare_collection_smoke,
    requested_hardware,
    run_cmd_retry,
    session_hardware,
    validate_remote_completion,
)


def test_sae_causal_screen_jobs_are_remote_launchable() -> None:
    assert JOB_PATHS["sae_causal_screen"] == "experiments/jobs/sae_causal_screen.py"
    assert JOB_PATHS["sae_state_decomposition"] == "experiments/jobs/sae_state_decomposition.py"


def test_true_output_sensitivity_requires_a_completed_remote_summary(tmp_path: Path) -> None:
    assert JOB_PATHS["sae_output_sensitivity"] == "experiments/jobs/sae_output_sensitivity.py"
    assert "sae_output_sensitivity" in SUMMARY_REQUIRED_JOBS
    with pytest.raises(RuntimeError, match="no completed summary"):
        validate_remote_completion("sae_output_sensitivity", tmp_path,
                                   exec_returncode=0, exec_output="DONE sensitivity pilot")
    (tmp_path / "summary.json").write_text(json.dumps({"n_cases": 4}), encoding="utf-8")
    validate_remote_completion("sae_output_sensitivity", tmp_path,
                               exec_returncode=0, exec_output="DONE sensitivity pilot")


def test_session_hardware_parses_colab_status() -> None:
    output = "[mindscopex] gpu-host.example | Hardware: H100 | Variant: GPU | Status: IDLE\n"

    assert session_hardware(output) == "H100"


def test_session_hardware_returns_none_for_missing_session() -> None:
    assert session_hardware("[colab] Session 'mindscopex' not found.\n") is None


def test_requested_hardware_prefers_gpu_then_tpu_then_cpu() -> None:
    assert requested_hardware("a100", None) == "A100"
    assert requested_hardware(None, "v6e1") == "V6E1"
    assert requested_hardware(None, None) == "CPU"


def test_choice_margin_job_is_remote_launchable() -> None:
    assert JOB_PATHS["crt_choice_margins"] == "experiments/jobs/crt_choice_margins.py"


def test_choice_layer_patching_job_is_remote_launchable() -> None:
    assert JOB_PATHS["choice_layer_patching"] == "experiments/jobs/choice_layer_patching.py"


def test_canonical_subspace_patching_job_is_remote_launchable() -> None:
    assert JOB_PATHS["canonical_subspace_patching"] == (
        "experiments/jobs/canonical_subspace_patching.py"
    )


def test_residual_direction_transfer_job_is_remote_launchable() -> None:
    assert (
        JOB_PATHS["residual_direction_transfer"]
        == "experiments/jobs/residual_direction_transfer.py"
    )


def test_residual_direction_token_controls_job_is_remote_launchable() -> None:
    assert JOB_PATHS["residual_direction_token_controls"] == (
        "experiments/jobs/residual_direction_token_controls.py"
    )


def test_semantic_token_patching_job_is_remote_launchable() -> None:
    assert JOB_PATHS["semantic_token_patching"] == "experiments/jobs/semantic_token_patching.py"


def test_jacobian_lens_crt_job_is_remote_launchable() -> None:
    assert JOB_PATHS["jacobian_lens_crt"] == "experiments/jobs/jacobian_lens_crt.py"


def test_jlens_guided_steering_job_is_remote_launchable() -> None:
    assert JOB_PATHS["jlens_guided_steering"] == ("experiments/jobs/jlens_guided_steering.py")


def test_jlens_direct_steering_job_is_remote_launchable() -> None:
    assert JOB_PATHS["jlens_direct_steering"] == ("experiments/jobs/jlens_direct_steering.py")


def test_jlens_token_patching_job_is_remote_launchable() -> None:
    assert JOB_PATHS["jlens_token_patching"] == ("experiments/jobs/jlens_token_patching.py")


def test_jlens_window_patching_job_is_remote_launchable() -> None:
    assert JOB_PATHS["jlens_window_patching"] == ("experiments/jobs/jlens_window_patching.py")


def test_remote_failure_marker_overrides_colab_cli_success(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({"n_cases": 1}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="JOB_FAILED=\\[1\\]"):
        validate_remote_completion(
            "cohort_reasoning_behavior",
            tmp_path,
            exec_returncode=0,
            exec_output="JOB_FAILED returncode=1\n",
        )


def test_bootstrap_marker_template_is_not_a_failure(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({"n_cases": 1}), encoding="utf-8")
    validate_remote_completion(
        "cohort_reasoning_behavior",
        tmp_path,
        exec_returncode=0,
        exec_output='print(f"JOB_FAILED returncode={returncode}")',
    )


def test_missing_or_unfinished_summary_is_not_success(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no completed summary"):
        validate_remote_completion(
            "sae_type_intervention", tmp_path, exec_returncode=0, exec_output=""
        )
    (tmp_path / "summary.json").write_text(json.dumps({"n_cases": 2}), encoding="utf-8")
    (tmp_path / "progress.json").write_text(json.dumps({"stage": "intervention"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete progress"):
        validate_remote_completion(
            "sae_type_intervention", tmp_path, exec_returncode=0, exec_output=""
        )
    (tmp_path / "progress.json").write_text(json.dumps({"stage": "complete"}), encoding="utf-8")
    validate_remote_completion(
        "sae_type_intervention", tmp_path, exec_returncode=0, exec_output="DONE"
    )


def test_launcher_collects_failed_archive_before_raising(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "job.toml"
    config.write_text(
        '[run]\nname="test_failed_job"\njob="cohort_reasoning_behavior"\n'
        '[remote]\nsource="archive"\n',
        encoding="utf-8",
    )
    transfers = []
    monkeypatch.setattr("experiments.runners.launch_colab.timestamp", lambda: "fixed")
    monkeypatch.setattr("experiments.runners.launch_colab.git_value", lambda *args: "")
    monkeypatch.setattr("experiments.runners.launch_colab.make_source_archive",
                        lambda root, destination: destination.write_bytes(b"test archive"))
    monkeypatch.setattr(
        "experiments.runners.launch_colab.ensure_session", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd_tee",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout="JOB_FAILED returncode=1\n"
        ),
    )
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0),
    )

    def transfer(cmd, **kwargs):
        transfers.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    def unpack(source, destination):
        destination.mkdir(parents=True)
        (destination / "job.log").write_text(
            "Traceback: decimal.InvalidOperation", encoding="utf-8"
        )
        (destination / "summary.json").write_text(json.dumps({"n_cases": 1}), encoding="utf-8")

    monkeypatch.setattr("experiments.runners.launch_colab.run_cmd_retry", transfer)

    def collect(collector):
        transfers.append(["colab", "download", collector.session])
        return {
            "archive": str(collector.run_dir / "artifacts.zip"),
            "transport": "contents_api",
            "scope": "full",
            "size": 1,
            "sha256": "a" * 64,
        }

    monkeypatch.setattr("experiments.runners.launch_colab.ArtifactCollector.collect", collect)
    monkeypatch.setattr("experiments.runners.launch_colab.unpack_archive", unpack)
    with pytest.raises(RuntimeError, match="JOB_FAILED"):
        launch_one(
            config,
            root=tmp_path,
            session="test-owned",
            keep_session=True,
            default_gpu=None,
            default_tpu=None,
            exec_timeout=100,
            allocation_attempts=1,
            allocation_retry_delay=0,
            dry_run=False,
        )
    assert any(cmd[1] == "download" for cmd in transfers)
    assert (tmp_path / "results/runs/fixed_test_failed_job/artifacts/job.log").is_file()


def write_collection_manifest(tmp_path: Path) -> None:
    (tmp_path / "launcher_manifest.json").write_text(
        json.dumps(
            {
                "session": "owned-a",
                "payload": {
                    "run_name": "example",
                    "job": "cohort_reasoning_behavior",
                    "remote_output_root": "/content/mindscopex_artifacts",
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "exec_status.json").write_text(
        json.dumps(
            {
                "returncode": 0,
                "done_marker_seen": True,
                "failure_codes": [],
            }
        ),
        encoding="utf-8",
    )


def test_collection_failure_has_typed_status_and_no_model_execution(tmp_path, monkeypatch):
    from experiments.runners.artifact_transport import ArtifactCollectionError

    write_collection_manifest(tmp_path)

    def fail_collect(collector):
        raise RuntimeError("transfer unavailable")

    monkeypatch.setattr("experiments.runners.launch_colab.ArtifactCollector.collect", fail_collect)
    monkeypatch.setattr(
        "experiments.runners.launch_colab.ensure_session",
        lambda *args, **kwargs: pytest.fail("must not create a session"),
    )
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd_tee",
        lambda *args, **kwargs: pytest.fail("must not rerun model"),
    )
    with pytest.raises(ArtifactCollectionError) as error:
        collect_existing_run(tmp_path, session="owned-a", total_timeout=30)
    assert error.value.exit_code == 75
    status = json.loads((tmp_path / "collection_status.json").read_text())
    assert status["failure_kind"] == "artifact_collection"
    assert status["compute_status"] == "completed_log_only"
    assert status["preserve_remote_session"] is True
    assert status["model_reexecuted"] is False


@pytest.mark.parametrize("job", ("sae_precision_bridge", "sae_domain_transfer_preflight",
                                  "greedy_prompt_budget_cross", "pinned_model_loader_diagnostic",
                                  "sae_strength_precision_curve", "greedy_counterfactual_behavior",
                                  "greedy_clean_clarification",
                                  "greedy_structural_numeric_screen",
                                  "greedy_structural_numeric_screen_v2",
                                  "greedy_cat_component_precision",
                                  "greedy_structural_sae_pipeline",
                                  "sae_cached_type_preflight", "sae_cached_type_causal",
                                  "fixed_direction_type_transfer"))
def test_full_protocol_preserves_vm_instead_of_accepting_json_only(tmp_path, monkeypatch, job):
    from experiments.runners.artifact_transport import ArtifactCollectionError

    write_collection_manifest(tmp_path)
    path = tmp_path / "launcher_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["payload"]["job"] = job
    path.write_text(json.dumps(manifest))

    def collect(collector):
        assert collector.policy.kernel_full_archive is True
        return {"scope": "critical_json"}

    monkeypatch.setattr("experiments.runners.launch_colab.ArtifactCollector.collect", collect)
    monkeypatch.setattr("experiments.runners.launch_colab.unpack_archive",
                        lambda *args: pytest.fail("do not publish incomplete recovery"))
    monkeypatch.setattr("experiments.runners.launch_colab.ensure_session",
                        lambda *args, **kwargs: pytest.fail("do not allocate"))
    monkeypatch.setattr("experiments.runners.launch_colab.run_cmd_tee",
                        lambda *args, **kwargs: pytest.fail("do not reexecute"))
    with pytest.raises(ArtifactCollectionError) as error:
        collect_existing_run(tmp_path, session="owned-a")
    assert error.value.exit_code == 75
    status = json.loads((tmp_path / "collection_status.json").read_text())
    assert status["preserve_remote_session"] is True
    assert status["model_reexecuted"] is False
    assert status["failure_kind"] == "artifact_collection"


def test_collect_only_requires_exact_original_session(tmp_path):
    write_collection_manifest(tmp_path)
    with pytest.raises(ValueError, match="exact session"):
        collect_existing_run(tmp_path, session="someone-else")


def test_collect_only_cli_never_stops_session_on_failure(tmp_path, monkeypatch):
    import sys

    from experiments.runners.artifact_transport import ArtifactCollectionError

    monkeypatch.setattr(
        sys, "argv", ["launch_colab.py", "--collect-only", str(tmp_path), "--session", "owned-a"]
    )
    monkeypatch.setattr("experiments.runners.launch_colab.check_colab_cli", lambda: None)

    def failed(*args, **kwargs):
        raise ArtifactCollectionError("not found", run_dir=tmp_path, metadata={})

    monkeypatch.setattr("experiments.runners.launch_colab.collect_existing_run", failed)
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd",
        lambda *args, **kwargs: pytest.fail("must never stop the session"),
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 75


def test_launch_cli_preserves_session_on_collection_error_even_without_keep(tmp_path, monkeypatch):
    import sys

    from experiments.runners.artifact_transport import ArtifactCollectionError

    config = tmp_path / "example.toml"
    config.write_text('[run]\nname="example"\njob="cohort_reasoning_behavior"\n')
    monkeypatch.setattr(
        sys, "argv", ["launch_colab.py", str(config), "--session", "owned-a", "--continue-on-error"]
    )
    monkeypatch.setattr("experiments.runners.launch_colab.repo_root", lambda: tmp_path)
    monkeypatch.setattr("experiments.runners.launch_colab.check_colab_cli", lambda: None)

    def failed(*args, **kwargs):
        raise ArtifactCollectionError("transfer", run_dir=tmp_path, metadata={})

    monkeypatch.setattr("experiments.runners.launch_colab.launch_one", failed)
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd",
        lambda *args, **kwargs: pytest.fail("must not stop after collection failure"),
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 75


def test_transfer_commands_have_per_command_timeout(monkeypatch):
    observed = []

    def run(cmd, **kwargs):
        observed.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr("experiments.runners.launch_colab.subprocess.run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        run_cmd_retry(
            ["colab", "download"], attempts=2, delay=0, command_timeout=0.2, total_timeout=1
        )
    assert observed == [0.2, 0.2]


def test_prepare_collection_smoke_only_writes_local_helper(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "experiments.runners.launch_colab.subprocess.run",
        lambda *args, **kwargs: pytest.fail("no Colab calls during preparation"),
    )
    helper = prepare_collection_smoke(tmp_path, session="owned-a")
    compile(helper.read_text(encoding="utf-8"), str(helper), "exec")
    assert "model_loaded" in helper.read_text(encoding="utf-8")
    manifest = json.loads((tmp_path / "launcher_manifest.json").read_text())
    assert manifest["session"] == "owned-a"
    assert manifest["payload"]["job"] == "artifact_collection_smoke"


def test_remote_bootstrap_includes_file_manifest_and_archive_digest():
    from experiments.runners.remote_bootstrap import render_bootstrap

    code = render_bootstrap({"run_name": "test", "job": "cohort_reasoning_behavior"})
    compile(code, "remote_bootstrap", "exec")
    assert "import hashlib" in code
    assert '"job_returncode": returncode' in code
    assert "REMOTE_ARTIFACT_MANIFEST=" in code
    assert "sha256={archive_digest}" in code
    assert "artifact_sha256(fallback_path) != archive_digest" in code


def test_launcher_ingests_remote_archive_checksum_before_collection(tmp_path, monkeypatch):
    config = tmp_path / "job.toml"
    config.write_text(
        '[run]\nname="hash_ingestion"\njob="cohort_reasoning_behavior"\n'
        '[remote]\nsource="archive"\n',
        encoding="utf-8",
    )
    digest = "a" * 64
    output = (
        "DONE: behavior responses\n"
        "REMOTE_ARTIFACT_ZIP=/content/mindscopex_artifacts/hash_ingestion.zip "
        f"size=1 sha256={digest}\n"
    )
    monkeypatch.setattr("experiments.runners.launch_colab.timestamp", lambda: "fixed")
    monkeypatch.setattr("experiments.runners.launch_colab.git_value", lambda *args: "")
    monkeypatch.setattr("experiments.runners.launch_colab.make_source_archive",
                        lambda root, destination: destination.write_bytes(b"test archive"))
    monkeypatch.setattr(
        "experiments.runners.launch_colab.ensure_session", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd_retry",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0),
    )
    monkeypatch.setattr(
        "experiments.runners.launch_colab.run_cmd",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0),
    )

    def execute(cmd, *, output_path):
        output_path.write_text(output, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=output)

    def collect(collector):
        assert collector.expected_sha256 == digest
        return {
            "archive": str(collector.run_dir / "artifacts.zip"),
            "transport": "contents_api",
            "scope": "full",
            "size": 1,
            "sha256": digest,
            "members": ["summary.json", "baselines.json", "progress.json"],
        }

    def unpack(source, destination):
        destination.mkdir(parents=True)
        for name, value in {
            "summary.json": {"n_cases": 1, "n_baselines": 1},
            "baselines.json": [{"case_id": "a", "correct": True}],
            "progress.json": {"stage": "complete"},
        }.items():
            (destination / name).write_text(json.dumps(value), encoding="utf-8")

    monkeypatch.setattr("experiments.runners.launch_colab.run_cmd_tee", execute)
    monkeypatch.setattr("experiments.runners.launch_colab.ArtifactCollector.collect", collect)
    monkeypatch.setattr("experiments.runners.launch_colab.unpack_archive", unpack)
    run_dir = launch_one(
        config,
        root=tmp_path,
        session="owned-a",
        keep_session=True,
        default_gpu=None,
        default_tpu=None,
        exec_timeout=10,
        allocation_attempts=1,
        allocation_retry_delay=0,
        dry_run=False,
    )
    saved = json.loads((run_dir / "exec_status.json").read_text())
    assert saved["archive_sha256"] == digest
    assert saved["done_marker_seen"] is True
    status = json.loads((run_dir / "collection_status.json").read_text())
    assert status["compute_status"] == "validated_complete"


def test_invalid_json_receipt_preserves_previous_artifacts_archive_and_receipt(
    tmp_path, monkeypatch
):
    from experiments.runners.artifact_transport import ArtifactCollectionError

    write_collection_manifest(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "summary.json").write_text('{"n_baselines":2}', encoding="utf-8")
    (tmp_path / "artifacts.zip").write_bytes(b"previously verified archive")
    (tmp_path / "collection_receipt.json").write_text('{"verified":"previous"}', encoding="utf-8")
    candidate = tmp_path / "artifacts.candidate.zip"
    candidate.write_bytes(b"candidate archive")
    monkeypatch.setattr(
        "experiments.runners.launch_colab.ArtifactCollector.collect",
        lambda self: {
            "archive": str(candidate),
            "transport": "contents_api",
            "scope": "full",
            "size": 17,
            "sha256": "a" * 64,
            "members": ["summary.json", "baselines.json"],
        },
    )

    def unpack(source, destination):
        destination.mkdir()
        (destination / "summary.json").write_text('{"n_baselines":2}', encoding="utf-8")
        (destination / "baselines.json").write_text('[{"case_id":"one"}]', encoding="utf-8")

    monkeypatch.setattr("experiments.runners.launch_colab.unpack_archive", unpack)
    with pytest.raises(ArtifactCollectionError):
        collect_existing_run(tmp_path, session="owned-a")
    assert (artifacts / "summary.json").read_text() == '{"n_baselines":2}'
    assert not (artifacts / "baselines.json").exists()
    assert (tmp_path / "artifacts.zip").read_bytes() == b"previously verified archive"
    assert json.loads((tmp_path / "collection_receipt.json").read_text()) == {
        "verified": "previous"
    }
    status = json.loads((tmp_path / "collection_status.json").read_text())
    assert status["preserve_remote_session"] is True


def test_kernel_health_failure_is_session_reconciliation_not_model_retry(tmp_path, monkeypatch):
    from experiments.runners.artifact_transport import (
        ArtifactCollectionError,
        KernelRecoveryBlocked,
    )

    write_collection_manifest(tmp_path)

    def failed(self):
        raise KernelRecoveryBlocked("local_session_missing")

    monkeypatch.setattr("experiments.runners.launch_colab.ArtifactCollector.collect", failed)
    with pytest.raises(ArtifactCollectionError) as error:
        collect_existing_run(tmp_path, session="owned-a")
    status = error.value.metadata
    assert status["health_code"] == "local_session_missing"
    assert status["recovery_state"] == "needs_session_reconciliation"
    assert status["model_reexecuted"] is False
    assert status["compute_status"] == "completed_log_only"
