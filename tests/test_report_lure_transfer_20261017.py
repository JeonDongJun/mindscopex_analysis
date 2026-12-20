"""CPU-only tests for a separate campaign; scientific audit rules stay frozen."""

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from scripts import report_jlens_followup_20261010 as frozen
from scripts import report_lure_transfer_20261017 as adapter


@pytest.mark.parametrize("date", ["20261010", "20261017"])
@pytest.mark.parametrize("phase", sorted(frozen.PHASES))
def test_both_owned_dates_keep_exact_three_groups(date, phase):
    match = adapter.RUN_NAME.fullmatch(f"research_{date}_jfollow_r02_{phase}_9b")
    assert match is not None
    assert match.groups() == ("02", phase, "9b")


@pytest.mark.parametrize(
    "name",
    [
        "research_20261018_jfollow_r02_direction_transfer_9b",
        "research_20261017_foreign_r02_direction_transfer_9b",
        "research_20261017_jfollow_r2_direction_transfer_9b",
        "research_20261017_jfollow_r02_direction_transfer_30ba3b",
        "research_20261017_jfollow_r02_fake_9b",
    ],
)
def test_other_names_remain_rejected(name):
    assert adapter.RUN_NAME.fullmatch(name) is None


def test_private_engine_does_not_mutate_frozen_import():
    assert adapter.configure() is not frozen
    assert adapter._engine.JOB == frozen.JOB == adapter.JOB
    assert adapter._engine.FROZEN_WORKER_SHA256 == adapter.FROZEN_WORKER_SHA256
    assert frozen.RUN_NAME.fullmatch("research_20261017_jfollow_r02_clean_screen_9b") is None
    assert frozen.OUTPUT == adapter.LEGACY_OUTPUT
    assert frozen.PRESENTATION == adapter.LEGACY_PRESENTATION
    assert frozen.render_html is not adapter.render_html
    assert hashlib.sha256(adapter.FROZEN_REPORTER.read_bytes()).hexdigest() == (
        adapter.FROZEN_REPORTER_SHA256
    )
    worker = adapter.ROOT / "experiments/jobs/jlens_followup_20261010.py"
    assert hashlib.sha256(worker.read_bytes()).hexdigest() == adapter.FROZEN_WORKER_SHA256


def test_new_state_is_default_and_its_deadline_is_used(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    state.write_text(json.dumps({"jobs": {}, "deadline": future}), encoding="utf-8")
    monkeypatch.setattr(adapter, "STATE", state)
    monkeypatch.delenv("MINDSCOPEX_FOLLOWUP_FINAL", raising=False)
    result = adapter.report()
    assert result["deadline"] == future
    assert result["deadline_cutoff_report"] is False
    assert result["report_adapter"]["GPU_executed_by_reporter"] is False


def test_save_explicitly_passes_both_new_destinations(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    state.write_text('{"jobs": {}}', encoding="utf-8")
    output = tmp_path / "analysis"
    presentation = tmp_path / "presentation"
    monkeypatch.setattr(adapter, "OUTPUT", output)
    monkeypatch.setattr(adapter, "PRESENTATION", presentation)
    payload = adapter.report(state)
    adapter.save_report(payload)
    for folder in (output, presentation):
        assert (folder / "summary.json").is_file()
        html = (folder / "final.html").read_text(encoding="utf-8")
        assert "2026-10-17" in html and "22시 마감 보고:" not in html
        assert (folder / "five_line_summary.txt").is_file()
    adapter.configure()


@pytest.mark.parametrize("path", [adapter.LEGACY_OUTPUT, adapter.LEGACY_PRESENTATION])
def test_no_explicit_legacy_output_overwrite(path):
    with pytest.raises(ValueError, match="Old_report_output"):
        adapter.save_report({}, path)
    with pytest.raises(ValueError, match="Old_report_output"):
        adapter.save_report({}, presentation_root=path / "nested")


def test_existing_lock_inode_is_not_a_stale_lock(tmp_path):
    (tmp_path / ".lure-transfer-report.lock").write_bytes(b"old process")
    with adapter.derived_report_lock(tmp_path, timeout_seconds=0):
        pass
    with adapter.derived_report_lock(tmp_path, timeout_seconds=0):
        pass


def test_dead_writer_os_lock_is_released(tmp_path):
    code = (
        "import os,sys; from pathlib import Path; "
        "from scripts.report_lure_transfer_20261017 import derived_report_lock; "
        "lock=derived_report_lock(Path(sys.argv[1])); lock.__enter__(); os._exit(0)"
    )
    child = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=adapter.ROOT,
        timeout=10,
        check=False,
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr
    with adapter.derived_report_lock(tmp_path, timeout_seconds=0):
        pass


def test_live_writer_is_not_bypassed(tmp_path):
    with adapter.derived_report_lock(tmp_path, timeout_seconds=0):
        with pytest.raises(ValueError, match="Concurrent_derived_report_OS_lock_timeout"):
            with adapter.derived_report_lock(tmp_path, timeout_seconds=0):
                pytest.fail("A second writer must not enter the held report lock")


def test_missing_audit_is_cpu_only_and_fails_closed(tmp_path):
    checked = adapter.audit_run(tmp_path / "missing", root=tmp_path)
    assert checked["FULL_verified"] is False
    assert checked["native_proof_verified"] is False


def test_import_is_cpu_only_in_fresh_process():
    code = (
        "import sys; import scripts.report_lure_transfer_20261017; "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    )
    child = subprocess.run(
        [sys.executable, "-c", code],
        cwd=adapter.ROOT,
        timeout=10,
        check=False,
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr


def test_cli_keeps_native_failure_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        adapter,
        "audit_run",
        lambda _: {"FULL_verified": True, "native_proof_verified": False},
    )
    assert adapter.main(["--audit-run", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out)["native_proof_verified"] is False
