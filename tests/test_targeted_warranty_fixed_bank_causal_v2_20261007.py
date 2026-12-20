"""Cold subprocess import regression, static/actual native FULL 72 unchanged."""

import subprocess
import sys
from types import FunctionType, SimpleNamespace

import pytest
import torch

from scripts import prepare_targeted_warranty_fixed_bank_causal_v2_20261007 as builder


@pytest.fixture(autouse=True)
def small_CPU_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_both_cold_import_operands_and_original_v1_unchanged():
    old = builder.original.science.run
    new = builder.science.run
    assert "prepare_targeted_warranty_fixed_bank_causal_20261007" in old.__code__.co_names
    assert ("prepare_targeted_fixed_bank_transfer_l63_v2_20261007",) in old.__code__.co_consts
    assert "prepare_targeted_warranty_fixed_bank_causal_v2_20261007" in new.__code__.co_names
    assert ("prepare_targeted_warranty_fixed_bank_causal_v2_20261007",) in new.__code__.co_consts
    assert builder.original.science.JOB != builder.science.JOB
    assert old.__globals__ is not new.__globals__


def test_fresh_interpreter_no_helper_preimport_real_runentry_reaches_sentinel():
    code = """
import sys
from experiments.jobs import targeted_warranty_fixed_bank_causal_v2 as science
name = 'scripts.prepare_targeted_warranty_fixed_bank_causal_v2_20261007'
assert name not in sys.modules
class Stop(BaseException): pass
def sentinel(*a, **k): raise Stop()
science.run.__globals__['load_toml'] = sentinel
try:
    science.run('unused_config', 'unused_output')
except Stop:
    assert name in sys.modules
    assert sys.modules[name].science.JOB == science.JOB
    print('COLD_RUN_ENTRY_IMPORT_PASS')
else:
    raise AssertionError('native model must not load')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=builder.ROOT, text=True, capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "COLD_RUN_ENTRY_IMPORT_PASS" in result.stdout


def test_helper_private_callbacks_bound_to_v2_and_source_pending_still_zero():
    assert builder.load_inputs.__globals__["science"] is builder.science
    assert builder.audit_run.__globals__["science"] is builder.science
    assert builder.build_inputs.__globals__["science"] is builder.science
    assert builder._BOUND["validate_asset_anchors"].__globals__["science"] is builder.science
    files, jobs, status = builder.build_inputs()
    assert files == {} and jobs == [] and status["logical_conditions_if_ready"] == 72


def test_actual_historyless_CPU72_and_FULL_with_private_v2_fixture_binding(
    monkeypatch, capsys, tmp_path_factory
):
    import test_targeted_warranty_fixed_bank_causal_20261007 as old_test

    old_ns = {
        **vars(old_test),
        "builder": SimpleNamespace(
            **{key: value for key, value in vars(builder).items() if key != "__dict__"}
        ),
    }
    # Only this new helper's private dictionary receives fixture source doubles.
    fixture_fn = FunctionType(old_test.packet.__wrapped__.__code__, old_ns)
    packet = fixture_fn(tmp_path_factory)
    test_fn = FunctionType(
        old_test.test_historyless_STATIC_load_and_actual_CPU_whole72_then_FULL_audit.__code__,
        old_ns,
    )
    test_fn(packet, monkeypatch, capsys)
