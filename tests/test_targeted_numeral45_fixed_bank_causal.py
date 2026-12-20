"""Small CPU models/SAE only; no real source audit, download, queue or GPU calls."""

from __future__ import annotations

import ast
import copy
import json
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
import test_targeted_multimodel_behavior as source_test
import test_targeted_warranty_fixed_bank_causal_20261007 as old_test
import torch

from scripts import prepare_targeted_numeral45_fixed_bank_causal_20261007 as builder


@pytest.fixture(scope="module", autouse=True)
def small_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_pending_actual_source_does_not_load_bank_download_or_write(monkeypatch):
    monkeypatch.setitem(
        builder._BOUND, "generic_authorities", lambda *a, **k: pytest.fail("real bank")
    )
    files, jobs, status = builder.build_inputs()
    assert files == {} and jobs == []
    assert status["logical_conditions_if_ready"] == 48
    assert status["GPU_calls"] == status["queue_writes"] == 0
    assert status["feature_fit_allowed"] is False


def test_all8_original_prompts_gold_suffix_and_one_lineage():
    cases = builder.common.probe.cases_from_asset(builder.creator.build_asset())
    assert len(cases) == 8
    assert [c["correct_answer"] for c in cases] == ["4", "5", "40", "50", "41", "51", "49", "59"]
    assert all(c["prompt"] == c["question"] + builder.common.probe.SUFFIX for c in cases)
    assert len({c["semantic_group"] for c in cases}) == 1
    assert all(
        c["normal_control_not_reasoning_lure"] and not c["feature_fit_allowed"] for c in cases
    )
    assert len(builder.science.planned_attempts(cases)) == 48
    assert {a["arm"] for a in builder.science.planned_attempts(cases)} == set(builder.science.ARMS)


def test_launcher_requires_complete_full_for_new_normal_safety_protocol():
    from experiments.runners import launch_colab

    name = "targeted_numeral45_fixed_bank_causal"
    assert launch_colab.JOB_PATHS[name] == builder.JOB_PATH
    assert name in launch_colab.SUMMARY_REQUIRED_JOBS
    assert name in launch_colab.FULL_ARCHIVE_REQUIRED_JOBS


def test_frozen_namespace_and_correct_cold_fromlist_unchanged_source():
    frozen = builder.science.original
    assert frozen.run.__globals__ is not builder.science.run.__globals__
    new_name = "prepare_targeted_numeral45_fixed_bank_causal_20261007"
    old_name = "prepare_targeted_warranty_fixed_bank_causal_v2_20261007"
    assert new_name in builder.science.run.__code__.co_names
    assert (new_name,) in builder.science.run.__code__.co_consts
    assert old_name in frozen.run.__code__.co_names
    assert (old_name,) in frozen.run.__code__.co_consts
    assert builder.science._BOUND["make_posts"].__code__ is frozen.make_posts.__code__


@pytest.mark.parametrize("bad", [55, 47, 63.0, True, None])
def test_only_model_own63_namespace(bad):
    with pytest.raises(ValueError):
        builder.science.checked_layer(bad)


class PacketBoundary(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant(node.value.replace("all12", "all8")), node)
        return node

    def visit_For(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == "index":
            assert isinstance(node.iter, ast.Tuple)
            node.iter = ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load())
        return self.generic_visit(node)

    def visit_Dict(self, node):
        keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
        if "case_chunk_index" in keys:
            for name, value in {
                "normal_control_not_reasoning_lure": True,
                "all8_before_outcome_selection": True,
                "logical_condition_plan": 48,
                "physical_alias_protocol": "original_same_input_exact_BF16_post_actual_head_tokens",
            }.items():
                node.keys.append(ast.Constant(name))
                node.values.append(ast.Constant(value))
        return self.generic_visit(node)


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    """Reuse only an original tiny toy construction, not historical source outcomes."""
    tree = ast.parse(Path(old_test.__file__).read_text(encoding="utf8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "packet")
    node = copy.deepcopy(node)
    node.decorator_list = []
    view = {**vars(old_test), "builder": builder}
    modified = ast.fix_missing_locations(
        PacketBoundary().visit(ast.Module(body=[node], type_ignores=[]))
    )
    exec(compile(modified, old_test.__file__, "exec"), view)
    return view["packet"](tmp_path_factory)


@pytest.mark.parametrize(
    "kind",
    [
        "alpha",
        "width",
        "layer",
        "order",
        "question",
        "scope",
        "authority",
        "selection",
        "chunk_bool",
        "subset",
        "source",
        "actual48claim",
    ],
)
def test_no_refit_foreign_source_operand_change_or_omitted_control(packet, kind):
    root, assets, *_ = packet
    asset, anchors = copy.deepcopy(assets[0])
    if kind == "alpha":
        asset["alpha"] = asset["bank_authority"]["selected_alpha"] = 2.0
    elif kind == "width":
        asset["bank_authority"]["receipt"]["arm"] = "K24"
    elif kind == "layer":
        asset["layer_zero_based"] = 55
    elif kind == "order":
        asset["cases"] = list(reversed(asset["cases"]))
    elif kind == "question":
        asset["cases"][0]["prompt"] += " Answer4"
    elif kind == "scope":
        asset["cases"][0]["transfer_scope"] = "normal_math"
    elif kind == "authority":
        asset["bank_authority"]["fit_pair_ids"] = ["new_normal_fit"]
    elif kind == "selection":
        asset["all8_case_order_chunked_without_outcome_selection"] = False
    elif kind == "chunk_bool":
        asset["case_chunk_index"] = False
    elif kind == "subset":
        asset["cases"] = asset["cases"][:7]
    elif kind == "source":
        asset["bank_authority"]["source_run_directories"] = ["new_wrong_source"]
    else:
        asset["logical_condition_plan"] = 47
    with pytest.raises(ValueError):
        builder.validate_asset_anchors(asset, anchors, root=root)


def test_actual_CPU_historyless_full48_keeps_native_hooks_head_alias_and_source_audit(
    packet, monkeypatch, capsys
):
    """Execute inherited tiny native CPU fixture with unchanged scientific audit body."""
    from types import FunctionType

    original = old_test.test_historyless_STATIC_load_and_actual_CPU_whole72_then_FULL_audit
    source = Path(old_test.__file__).read_text(encoding="utf8")
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == original.__name__
    )
    node = copy.deepcopy(node)

    class Count(ast.NodeTransformer):
        def visit_Constant(self, value):
            if type(value.value) is int and value.value in (72, 12):
                return ast.copy_location(ast.Constant({72: 48, 12: 8}[value.value]), value)
            return value

    view = {**original.__globals__, "builder": builder, "FunctionType": FunctionType}
    changed = ast.fix_missing_locations(Count().visit(ast.Module(body=[node], type_ignores=[])))
    exec(compile(changed, old_test.__file__, "exec"), view)
    view[original.__name__](packet, monkeypatch, capsys)


def test_inactive_all8_keeps48logical16actual32exact_aliases_without_science_promotion(
    packet, monkeypatch, capsys, tmp_path
):
    from mindscopex_analysis.qwen_scope import QwenScopeSAE

    root, assets, sae, *_ = packet
    changed = list(packet)
    inactive_root = tmp_path / "inactive_historyless"
    for path in (*builder.SOURCE_CLOSURE, builder.frozen.base_builder.MODEL_MANIFEST_PATH):
        target = inactive_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    changed[0] = inactive_root
    changed[1] = copy.deepcopy(assets)
    changed[1][0][0]["run_name"] += "_inactive"
    changed[2] = QwenScopeSAE(
        "CPU_inactive_fixture_not_real_source",
        63,
        sae.W_enc.clone(),
        sae.W_dec.clone(),
        torch.zeros_like(sae.b_enc),
        sae.b_dec.clone(),
        50,
    )
    test_actual_CPU_historyless_full48_keeps_native_hooks_head_alias_and_source_audit(
        tuple(changed), monkeypatch, capsys
    )
    run = inactive_root / "results/runs" / changed[1][0][0]["run_name"]
    proof = builder.audit_run(run, root=inactive_root, checkpoint="CPU_fixture")
    assert proof["counts"]["planned_conditions"] == 48
    assert proof["counts"]["actual_generations"] == 16
    assert proof["counts"]["aliases"] == 32
    assert proof["counts"]["unavailable"] == 0
    attempts = json.loads((run / "artifacts/attempt_ledger.json").read_bytes())
    assert sum(row["status"] == "aliased" for row in attempts) == 32


def test_fresh_interpreter_imports_own_helper_without_preloaded_helper():
    program = r"""
import builtins,sys
from pathlib import Path
from experiments.jobs import targeted_numeral45_fixed_bank_causal as science
name='prepare_targeted_numeral45_fixed_bank_causal_20261007'
assert 'scripts.'+name not in sys.modules
class Boundary(Exception): pass
real=builtins.__import__
def imported(module,globals=None,locals=None,fromlist=(),level=0):
    result=real(module,globals,locals,fromlist,level)
    if module=='scripts' and fromlist==(name,):
        helper=getattr(result,name)
        def sentinel(*args,**kwargs): raise Boundary('OWN_NEW_HELPER')
        helper.load_inputs=sentinel
    return result
builtins.__import__=imported
science._BOUND['load_toml']=lambda *args:{'run':{'name':'cold_test'}}
science._BOUND['validate_provenance_assets']=lambda *args:{}
try:
    science.run(Path('unused'),Path('unused'))
except Boundary as error:
    assert str(error)=='OWN_NEW_HELPER'
    print('COLD_OWN_HELPER_BOUNDARY_PASS')
else:
    raise AssertionError('cold boundary not reached')
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=builder.ROOT,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "COLD_OWN_HELPER_BOUNDARY_PASS"


def test_pure_proposal_uses_all8_fixed_authority_and_bounded_operational_recipe(
    packet, monkeypatch
):
    root, assets, _, _, _, proof, record, cases, rows, h0s, heads = packet
    asset, anchors = assets[0]
    monkeypatch.setitem(
        builder._NAMESPACE, "read_recipient", lambda *a, **k: (record, cases, rows, h0s, heads)
    )
    monkeypatch.setitem(builder._NAMESPACE, "resolved_source", lambda **k: "CPU_fixture_source")
    monkeypatch.setitem(
        builder._BOUND,
        "generic_authorities",
        lambda *a, **k: [
            (
                asset["bank_authority"],
                {key: anchors[key] for key in ("feature_ids", "decoder_vectors", "decoder_bias")},
            )
        ],
    )
    monkeypatch.setitem(builder._BOUND, "recipient_model_proofs", lambda *a, **k: [proof])
    before = {
        path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }
    files, jobs, status = builder.build_inputs(root=root)
    assert len(files) == 3 and len(jobs) == 1
    assert jobs[0]["expected_condition_slots"] == 48
    assert jobs[0]["expected_unique_inputs"] == 8
    assert jobs[0]["expected_actual_generations"] is None
    assert jobs[0]["physical_exact_aliases_preserved"] is True
    assert jobs[0]["min_remaining_seconds"] == 1200
    assert jobs[0]["analysis"][0]["timeout_seconds"] == 3600
    assert jobs[0]["analysis"][0]["argv"][1] == "-X"
    assert status["logical_conditions"] == 48 and status["GPU_calls"] == 0
    raw = json.loads(next(value for path, value in files.items() if path.endswith(".json")))
    assert [c["case_id"] for c in raw["cases"]] == [c["case_id"] for c in cases]
    assert (
        raw["feature_selection_allowed"] is False and raw["all8_before_outcome_selection"] is True
    )
    assert before == {
        path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }
    assert not (root / builder.BANK_RUN).exists()
    assert not (root / record["run_directory"]).exists()


@pytest.fixture
def complete_normal_source(tmp_path, monkeypatch, capsys):
    """Actual toy-native V1 calls/FULL packing, no original run or real model loaded."""
    root = tmp_path / "source_repo"
    common, probe = builder.common, builder.common.probe
    for path in (*builder.SOURCE_CLOSURE, common.MANIFEST_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, target)
    files, jobs = common.build_inputs(
        builder.ASSET_PATH, dataset_key="numeral45control8", model_keys=("27B",), root=root
    )
    cp, raw = next(iter(files.items()))
    config = tomllib.loads(raw.decode())
    assert config["run"]["name"] == builder.SOURCE_JOB_ID
    (root / cp).parent.mkdir(parents=True, exist_ok=True)
    (root / cp).write_bytes(raw)
    manifest = json.loads((root / common.MANIFEST_PATH).read_bytes())["models"][probe.MODELS["27B"]]
    proof = {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "quantization_applied": False,
        "model_eval": True,
        "parameters_frozen": True,
        "SAE_loaded": False,
    }
    monkeypatch.setattr(probe, "ROOT", root)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        probe,
        "load_model",
        lambda *a: (source_test.Toy(5120, True).eval(), source_test.Processor(), proof),
    )
    probe.run(root / cp, root / "native_toy_output")
    destination = root / "native_toy_output" / config["run"]["name"]
    log = capsys.readouterr().out
    run = root / "results/runs" / builder.SOURCE_JOB_ID
    run.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(destination, run / "artifacts")
    (run / "config.toml").write_bytes(raw)
    (run / "artifacts/job.log").write_text(log)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (
            common.JOB_PATH,
            common.BUILDER_PATH,
            common.MANIFEST_PATH,
            builder.ASSET_PATH,
            cp,
        ):
            archive.write(root / path, path)
    source_test.collection(run, config, root)
    record = {
        "status": "succeeded",
        "fingerprint": builder.fingerprint(jobs[0]),
        "run_dir": str(run),
    }
    return root, run, config, {"jobs": jobs}, {"jobs": {builder.SOURCE_JOB_ID: record}}


def test_new_source_adapter_reaudits_actual_V1_FULL16_keeps_all_OFF8(complete_normal_source):
    root, run, _, plan, state = complete_normal_source
    record, cases, rows, h0s, heads = builder.read_recipient(run, root=root, plan=plan, state=state)
    assert record["kind"] == builder.KIND
    assert record["all8_prespecified_included_without_outcome_filter"] is True
    assert record["proof"]["status"] == "verified_complete_multimodel_behavior"
    assert len(cases) == len(rows) == len(h0s) == len(heads) == 8
    assert set(h0s) == {case["case_id"] for case in cases}
    assert all(h0.dtype == torch.bfloat16 and h0.shape == (5120,) for h0 in h0s.values())
    assert all(row["enable_thinking"] is False for row in rows.values())
    assert all(case["transfer_scope"] == builder.science.SCOPE for case in cases)


@pytest.mark.parametrize("mutation", ["missing_row", "metadata", "head", "residual63"])
def test_resealed_source_adapter_cannot_accept_missing_or_wrong_actual_inputs(
    complete_normal_source, mutation
):
    root, run, config, _, _ = complete_normal_source
    if mutation in {"missing_row", "metadata"}:
        path = run / "artifacts/baselines.json"
        rows = json.loads(path.read_bytes())
        if mutation == "missing_row":
            rows.pop()
        else:
            rows[0]["correct_answer"] = "999"
        path.write_bytes(builder.encoded(rows))
        if mutation == "missing_row":
            summary_path = run / "artifacts/summary.json"
            summary = json.loads(summary_path.read_bytes())
            summary["n_baselines"] = len(rows)
            summary_path.write_bytes(builder.encoded(summary))
    else:
        path = run / "artifacts/prefill_states.pt"
        cache = torch.load(path, weights_only=True)
        entry = next(value for key, value in cache.items() if key.endswith("::OFF"))
        if mutation == "head":
            entry["head_input"][0] += 1
        else:
            entry["residuals"][63] = entry["residuals"][63].float()
        torch.save(cache, path)
    source_test.collection(run, config, root)
    with pytest.raises(ValueError):
        builder.read_recipient(run, root=root)
