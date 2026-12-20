"""Own-layer SAE/hash/encoding/namespace gates; CPU toy only, no GPU/download."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mindscopex_analysis import targeted_type_feature_scanner as core
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import scan_targeted_type_features_multilayer_20261007 as wrapper

ROOT = Path(__file__).resolve().parents[1]


def fixed_inputs(root):
    for path in (wrapper.MANIFEST_PATH, wrapper.CORE_PATH):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes())


def toy_sae(layer, width=2):
    encoder = torch.zeros(4, width)
    fid = (47, 55, 63).index(layer)
    encoder[fid, 0] = 2
    return QwenScopeSAE("CPU toy", layer, encoder, torch.ones(width, 4),
                        torch.full((4,), -1.), torch.zeros(width), 3)


def candidate_pair():
    return {"pair_id": "one", "primary_type": "premise", "semantic_group": "one_family",
            "split": "discovery", "discovery_candidate": True,
            "whole_family_FULL_collected": True, "behavior_gate": "B_OTHER",
            "trap_case_id": "one_trap", "clean_case_id": "one_clean"}


def test_actual_manifest_and_frozen_core_SHA_read_only():
    raw = (ROOT / wrapper.MANIFEST_PATH).read_bytes()
    result = wrapper.load_manifest(ROOT)
    assert wrapper.planner.digest(raw) == wrapper.MANIFEST_SHA
    assert [entry["layer"] for entry in result["layers"]] == [47, 55, 63]
    assert len({entry["lfs_sha256"] for entry in result["layers"]}) == 3
    assert all(entry["checkpoint_full_file_sha256_verified_locally"] is False
               for entry in result["layers"])
    protocol = wrapper.encoder_protocol(47)
    assert protocol["frozen_core_source_sha256"] == wrapper.CORE_SHA
    assert (ROOT / wrapper.MANIFEST_PATH).read_bytes() == raw


@pytest.mark.parametrize("layers", [(55, 55), (), (True,), (15,), (47.0,)])
def test_invalid_or_duplicate_layers_refused(layers):
    with pytest.raises(ValueError):
        wrapper.checked_layers(layers)


def test_canonical_layer_namespace_changes_but_frozen_core_and_numeric_values_do_not():
    before = (ROOT / wrapper.CORE_PATH).read_bytes()
    original_algorithm, original_layer = core.ALGORITHM, core.LAYER
    h0 = torch.tensor([3., 2.], dtype=torch.bfloat16)
    original = core.canonical_encode(h0, toy_sae(55))
    wrapped = wrapper.canonical_layer_encode(h0, toy_sae(55))
    assert wrapped["indices"] == original["indices"]
    assert wrapped["values"] == original["values"]
    assert wrapped["algorithm"] == original["algorithm"]
    assert wrapped["layer_zero_based"] == 55
    other = wrapper.canonical_layer_encode(h0, toy_sae(47))
    assert other["algorithm"] != wrapped["algorithm"]
    assert core.ALGORITHM == original_algorithm and core.LAYER == original_layer
    assert (ROOT / wrapper.CORE_PATH).read_bytes() == before


def test_each_layer_encodes_and_selects_own_IDs_not_L55_ID_copy():
    pair = candidate_pair()
    ids = []
    for layer in wrapper.LAYERS:
        sae = toy_sae(layer)
        encodings = {
            "one_trap": wrapper.canonical_layer_encode(torch.tensor([3., 0.],
                dtype=torch.bfloat16), sae),
            "one_clean": wrapper.canonical_layer_encode(torch.zeros(2, dtype=torch.bfloat16), sae),
        }
        result = wrapper.compile_layer_banks([pair], encodings, layer)
        bank = result["banks"][0]
        ids.append(bank["feature_ids"])
        assert bank["bank_id"].startswith(f"L{layer}_")
        assert bank["layer_zero_based"] == layer
        assert bank["scope"] == "family_exploratory_candidate"
        assert bank["feature_IDs_copied_from_other_layer"] is False
        assert result["selection_recipe"]["rank_proves_layer_influence"] is False
    assert ids == [[0], [1], [2]]


def test_encoding_from_another_layer_cannot_fit_bank():
    encoded = wrapper.canonical_layer_encode(torch.ones(2, dtype=torch.bfloat16), toy_sae(55))
    with pytest.raises(ValueError, match="own_layer"):
        wrapper.compile_layer_banks([candidate_pair()], {"one_trap": encoded,
                                   "one_clean": encoded}, 47)


@pytest.mark.parametrize("mutation", ["manifest", "encoder"])
def test_manifest_or_frozen_encoder_mutation_refused(tmp_path, mutation):
    fixed_inputs(tmp_path)
    path = wrapper.MANIFEST_PATH if mutation == "manifest" else wrapper.CORE_PATH
    with (tmp_path / path).open("ab") as handle:
        handle.write(b"altered")
    with pytest.raises(ValueError):
        if mutation == "manifest":
            wrapper.load_manifest(tmp_path)
        else:
            wrapper.encoder_protocol(47, root=tmp_path)


def test_wrong_local_layer_file_size_or_SHA_rejected_before_torchload(tmp_path, monkeypatch):
    path = tmp_path / "not_layer47.sae.pt"
    path.write_bytes(b"not official")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("no unverified torch load"))
    with pytest.raises(ValueError, match="size_and_SHA"):
        wrapper.load_local_layer_sae(path, 47, wrapper.load_manifest())


def test_default_waiting_never_loads_any_SAE_or_source_model(tmp_path, monkeypatch):
    fixed_inputs(tmp_path)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes()
              for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(wrapper, "load_local_layer_sae", lambda *a: pytest.fail("no candidates"))
    result, tensors = wrapper.scan_runs_multilayer([], root=tmp_path)
    assert result["status"] == "waiting_FULL_sources"
    assert tensors is None
    assert all(row["SAE_loaded"] is False for row in result["layer_status"])
    assert {p.relative_to(tmp_path).as_posix(): p.read_bytes()
            for p in tmp_path.rglob("*") if p.is_file()} == before


def ready_fixture(tmp_path, monkeypatch):
    fixed_inputs(tmp_path)
    run = tmp_path / "results/runs/20261007-000000_fixture"
    artifact = run / "artifacts"
    artifact.mkdir(parents=True)
    cases, rows, saved, anchor = [], [], {}, {}
    for condition in ("trap", "clean"):
        cid = "one_" + condition
        vectors = {}
        for layer in wrapper.LAYERS:
            vector = torch.zeros(5120, dtype=torch.bfloat16)
            vector[0] = layer - 45 if condition == "trap" else 0
            vectors[layer] = vector
        saved[cid] = vectors
        anchor[cid] = {"shape_dtype_and_h0_sha256": {
            str(layer): core.tensor_sha(vector) for layer, vector in vectors.items()}}
        cases.append({"case_id": cid, "condition": condition, "split": "discovery"})
        rows.append({"case_id": cid, "enable_thinking": False, "raw_text": "3<|im_end|>",
                     "generated_token_ids": [1, 2], "prompt_token_ids": [3, 4]})
    torch.save(saved, artifact / "off_prefill_states.pt")
    record = {"run_directory": run.relative_to(tmp_path).as_posix(),
              "status": "verified_FULL_behavior_and_cached_states",
              "job": wrapper.planner.STRUCTURAL_JOB, "source_audit_file_sha256": {},
              "cache": {"file": "off_prefill_states.pt", "file_sha256":
                        core.file_sha(artifact / "off_prefill_states.pt"), "cases": anchor}}
    for filename, value in (("case_metadata.json", cases), ("baselines.json", rows)):
        (artifact / filename).write_bytes(wrapper.planner.encoded(value))
        record["source_audit_file_sha256"][filename] = core.file_sha(artifact / filename)
    for filename, field in (("config.toml", "source_config_sha256"),
                            ("source.zip", "source_zip_sha256"),
                            ("artifacts.zip", "archive_sha256"),
                            ("collection_receipt.json", "receipt_sha256")):
        (run / filename).write_bytes(b"fixture only " + filename.encode())
        record[field] = core.file_sha(run / filename)
    cohort = {"paired_gates": [candidate_pair()], "source_runs": [record["run_directory"]],
              "dataset_sha256": "e" * 64, "asset_path": "fixture_only",
              "model_regime": {"key": "named_fixture", "model_proof": {
                  "named_parameter_snapshot": {"weights": "a" * 64}}},
              "all_cohort_cases_FULL_verified": True,
              "required_later_evaluation_case_ids": {"internal_heldout_development": ["hold"],
                                                      "safety_only": ["CF"]}}
    monkeypatch.setattr(wrapper.planner, "plan_runs", lambda *a, **k: {
        "sources": [record], "cohorts": [cohort]})
    paths, load_calls = {}, []
    for layer in wrapper.LAYERS:
        path = tmp_path / f"toy{layer}.pt"
        path.write_bytes(b"not used as actual checkpoint")
        paths[layer] = path

    def fake_load(path, layer, manifest):
        load_calls.append(layer)
        return toy_sae(layer, 5120), {"layer_zero_based": layer, "file_sha256": str(layer)}

    monkeypatch.setattr(wrapper, "load_local_layer_sae", fake_load)
    return run, paths, load_calls


def test_real_adapter_flow_keeps_own_layer_h0_and_bank_namespaces(tmp_path, monkeypatch):
    _, paths, calls = ready_fixture(tmp_path, monkeypatch)
    report, tensors = wrapper.scan_runs_multilayer([], checkpoint_paths=paths, root=tmp_path)
    assert calls == [47, 55, 63]
    assert report["status"] == "candidate_bundles_only"
    assert len(report["bundles"]) == len(tensors) == 3
    for bundle, expected_fid in zip(report["bundles"], (0, 1, 2), strict=True):
        layer = bundle["layer_zero_based"]
        assert bundle["selection"]["banks"][0]["feature_ids"] == [expected_fid]
        assert bundle["selection"]["banks"][0]["requested_widths"] == [8, 24]
        assert bundle["fit_case_ids"] == ["one_clean", "one_trap"]
        assert "CF" not in bundle["signed_topk50_encodings"]
        assert "hold" not in bundle["signed_topk50_encodings"]
        actual = tensors[bundle["tensor_bundle_key"]]
        assert actual["layer_zero_based"] == layer
        assert actual["h0_by_case"]["one_trap"][0] == layer - 45
        assert core.tensor_sha(actual["decoder_vectors"]) == bundle["decoder_tensor_sha256"]
        assert bundle["encoder_protocol"]["frozen_core_source_sha256"] == wrapper.CORE_SHA
        assert bundle["rank_proves_layer_influence"] is False
    assert report["feature_ID_copy_between_layers"] is False


def test_missing_file_waits_one_layer_without_using_other_layer_SAE(tmp_path, monkeypatch):
    _, paths, calls = ready_fixture(tmp_path, monkeypatch)
    paths[47].unlink()
    report, tensors = wrapper.scan_runs_multilayer([], checkpoint_paths=paths, root=tmp_path)
    assert calls == [55, 63]
    assert report["layer_status"][0]["status"] == "waiting_existing_local_pinned_SAE"
    assert len(tensors) == 2
    assert all(bundle["layer_zero_based"] != 47 for bundle in report["bundles"])


@pytest.mark.parametrize("filename", ["artifacts/baselines.json", "artifacts/off_prefill_states.pt",
                                      "source.zip"])
def test_source_mutation_after_audit_rejected(tmp_path, monkeypatch, filename):
    run, paths, _ = ready_fixture(tmp_path, monkeypatch)
    with (run / filename).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="changed_after"):
        wrapper.scan_runs_multilayer([], checkpoint_paths=paths, root=tmp_path)


def test_local_output_is_multilayer_and_never_changes_frozen55_files(tmp_path, monkeypatch):
    _, paths, _ = ready_fixture(tmp_path, monkeypatch)
    report, tensors = wrapper.scan_runs_multilayer([], checkpoint_paths=paths, root=tmp_path)
    output = "results/analysis/targeted_20261007/multilayer_fixture"
    manifest = wrapper.save_multilayer_bundle(output, report, tensors, root=tmp_path)
    bank = json.loads((tmp_path / output / "feature_bank.json").read_bytes())
    assert bank["layers_zero_based"] == manifest["layers_zero_based"] == [47, 55, 63]
    assert all("layer_zero_based" in bundle for bundle in bank["bundles"])
    wrapper.save_multilayer_bundle(output, report, tensors, root=tmp_path)
    changed = copy.deepcopy(report)
    changed["status"] = "different"
    with pytest.raises(ValueError, match="frozen"):
        wrapper.save_multilayer_bundle(output, changed, tensors, root=tmp_path)
    with pytest.raises(ValueError, match="Dedicated"):
        wrapper.save_multilayer_bundle("results/runs/original", report, tensors, root=tmp_path)


def test_pure_default_CLI_no_network_or_model_or_SAE_load():
    script = ROOT / "scripts/scan_targeted_type_features_multilayer_20261007.py"
    completed = subprocess.run([sys.executable, "-B", str(script)], check=True,
                               capture_output=True, timeout=15)
    result = json.loads(completed.stdout)
    assert result["status"] == "waiting_FULL_sources"
    assert result["model_generation_calls"] == result["queue_writes"] == 0
    assert all(row["SAE_loaded"] is False for row in result["layer_status"])
