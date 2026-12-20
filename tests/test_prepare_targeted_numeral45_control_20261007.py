import json

import pytest

from scripts import prepare_targeted_numeral45_control_20261007 as helper


def stub_root(tmp_path):
    path = tmp_path / helper.builder.SCRIPT_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"frozen-builder-test")
    return tmp_path


def stub_inputs(monkeypatch):
    files = {helper.builder.ASSET_PATH: b"frozen-asset", "configs/fixed.toml": b"fixed"}
    jobs = [{"id": "controlled-test-job", "expected_generations": 16}]
    monkeypatch.setattr(helper.builder, "build_inputs", lambda *, root: (files, jobs))
    return files


def test_dryrun_has_no_writes_and_marks_future_unexecuted(monkeypatch, tmp_path):
    root = stub_root(tmp_path)
    stub_inputs(monkeypatch)
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    result = helper.prepare(root=root)
    after = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    assert before == after
    assert result["prepared"] is False
    assert result["future_SAE48_executed"] is False
    assert result["queue_writes"] == result["state_writes"] == result["GPU_calls"] == 0


def test_materialized_bytes_are_fixed_and_idempotent(monkeypatch, tmp_path):
    root = stub_root(tmp_path)
    files = stub_inputs(monkeypatch)
    first = helper.prepare(root=root, write=True)
    second = helper.prepare(root=root, write=True)
    assert first == second
    for path, raw in files.items():
        assert (root / path).read_bytes() == raw
    proposal = json.loads((root / first["proposal_path"]).read_bytes())
    assert proposal["case_count"] == 8
    assert proposal["planned_actual_generations"] == 64
    assert proposal["future_SAE48_executed"] is False
    assert proposal["future_SAE48_authority_before_actual27_FULL"] is False
    assert proposal["feature_fit_allowed"] is False


def test_materialization_rejects_existing_different_bytes(monkeypatch, tmp_path):
    root = stub_root(tmp_path)
    stub_inputs(monkeypatch)
    helper.prepare(root=root, write=True)
    (root / "configs/fixed.toml").write_bytes(b"different")
    with pytest.raises(ValueError):
        helper.prepare(root=root, write=True)
    assert (root / "configs/fixed.toml").read_bytes() == b"different"


@pytest.mark.parametrize("write", (1, 0, None, "True"))
def test_prepare_requires_exact_bool(write):
    with pytest.raises(ValueError, match="Strict_boolean"):
        helper.prepare(write=write)
