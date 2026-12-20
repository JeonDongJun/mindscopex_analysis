"""Small preparation tests: no full checkpoint download, GPU or model execution."""

import copy
import json
import tomllib
from types import SimpleNamespace

import pytest
import torch

from scripts import prepare_multisize_sae_transfer_20261008 as h


def official():
    return json.loads((h.ROOT / h.SAE_MANIFEST_PATH).read_bytes())


def test_manifest_reparses_own_size_FP32_headers_without_torch_load(monkeypatch):
    monkeypatch.setattr(
        h.torch, "load", lambda *a, **k: pytest.fail("No tensors in metadata audit")
    )
    value = h.validate_manifest(official())
    assert value["checkpoint_prefix_bytes_total"] == 36864
    for key, model in value["models"].items():
        assert model["official_config"]["base_model"] == model["model_id"] + "-Base"
        assert [e["layer"] for e in model["sites"]] == list(h.SITES[key])
        for entry in model["sites"]:
            assert entry["base_to_posttrained_transfer"] is True
            assert entry["exact_SAE_training_match"] is False
            assert entry["tensor_metadata"]["W_dec"]["shape"] == [entry["d_model"], entry["d_sae"]]
            assert entry["tensor_metadata"]["W_enc"]["dtype"] == "float32"


@pytest.mark.parametrize(
    "field,value",
    [
        ("sae_training_model_id", "Qwen/Qwen3.5-2B"),
        ("target_model_id", "Qwen/Qwen3-1.7B-Base"),
        ("exact_SAE_training_match", True),
        ("base_to_posttrained_transfer", False),
        ("d_model", 5120),
        ("top_k", 100),
        ("feature_namespace", "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50/layer55"),
        ("lfs_sha256", "0" * 64),
        ("layer_zero_based", True),
    ],
)
def test_manifest_rejects_cross_model_or_exact_match_fictions(field, value):
    manifest = official()
    manifest["models"]["2B"]["sites"][0][field] = value
    with pytest.raises(ValueError):
        h.validate_manifest(manifest)


def test_bounded_metadata_parser_rejects_changed_header():
    value = official()
    entry = value["models"]["2B"]["sites"][0]
    entry["metadata_pickle_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reparse"):
        h.validate_manifest(value)


@pytest.fixture
def sealed_root(tmp_path, monkeypatch):
    """Real literal source metadata with tiny heads and mocked FULL audit authority."""
    paths = (h.DATASET_PATH, h.MODEL_MANIFEST_PATH, h.SAE_MANIFEST_PATH)
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((h.ROOT / path).read_bytes())
    closure = (h.JOB_PATH, h.SCRIPT_PATH, h.AUDIT_PATH, h.SAE_MANIFEST_PATH)
    for path in closure[:-1]:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test-only sealed code")
    monkeypatch.setattr(h, "SOURCE_CLOSURE", closure)
    original = json.loads((h.ROOT / h.DATASET_PATH).read_bytes())
    cases = h.source.native.cases_from_asset(original)
    models = json.loads((h.ROOT / h.MODEL_MANIFEST_PATH).read_bytes())["models"]
    records, reads = {}, []
    for key in h.MODEL_KEYS:
        rows = {
            r["case_id"]: r
            for r in json.loads(
                (h.ROOT / h.SOURCE_RUNS[key] / "artifacts/baselines.json").read_bytes()
            )
        }
        model = models[h.source.native.MODELS[key]]
        head = torch.zeros(model["hidden_size"], dtype=torch.bfloat16)
        heads = {case["case_id"]: head.clone() for case in cases}
        for cid, row in rows.items():
            row["first_head_input_sha256"] = h.tensor_digest(heads[cid])
        snapshot = {"head_dtype": "torch.bfloat16", "head_weight_sha256": "a" * 64}
        evidence = {"run_directory": h.SOURCE_RUNS[key], "scientific_status": h.source.STATUS}
        proof = {"model_id": model["id"]}
        records[key] = evidence, cases, rows, heads, proof, snapshot, model

    def read_source(key, *, root):
        reads.append(key)
        return copy.deepcopy(records[key])

    monkeypatch.setattr(h, "read_source", read_source)
    monkeypatch.setattr(h, "load_sae", lambda *a, **k: pytest.fail("No SAE load during prepare"))
    monkeypatch.setattr(
        h.source.native, "load_model", lambda *a, **k: pytest.fail("No model during prepare")
    )
    return SimpleNamespace(root=tmp_path, records=records, reads=reads)


def save_proposals(root, files):
    for path, raw in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def test_build_pure_exact_three_unchanged_posttrained_models(sealed_root):
    files, jobs, info = h.build_inputs(root=sealed_root.root)
    assert len(files) == 9 and len(jobs) == 3
    assert sealed_root.reads == list(h.MODEL_KEYS)
    assert info["new_compute_calls"] == info["queue_writes"] == 0
    assert info["SAE_loaded"] is False
    for entry in jobs:
        assert entry["model_id"] == h.source.native.MODELS[entry["model_key"]]
        assert entry["layers_zero_based"] == list(h.SITES[entry["model_key"]])
        assert entry["max_attempts"] == 1
        assert entry["collection_timeout_seconds"] == 600
        assert entry["max_collection_attempts"] == 3
        assert entry["analysis"][0]["timeout_seconds"] == 6000
        assert entry["expected_unique_inputs"] == 100
        assert entry["maximum_condition_slots"] == 3400
        assert not (sealed_root.root / entry["config"]).exists()


def test_runtime_load_is_history_free_and_preserves_full_case_metadata(sealed_root, monkeypatch):
    files, jobs, _ = h.build_inputs(root=sealed_root.root)
    save_proposals(sealed_root.root, files)
    monkeypatch.setattr(h, "read_source", lambda *a, **k: pytest.fail("No history at GPU entry"))
    for entry in jobs:
        config = tomllib.loads(files[entry["config"]].decode())
        asset, cases, model, anchors = h.load_inputs(config, root=sealed_root.root)
        assert model["id"] == entry["model_id"]
        assert len(cases) == len(anchors["head_inputs"]) == 100
        assert cases == sealed_root.records[entry["model_key"]][1]
        assert set(anchors) == {"baseline_rows", "head_inputs", "named_weight_snapshot"}
        assert asset["source_residual_captures_available"] is False
        assert asset["fresh_capture_before_feature_selection_required"] is True
        assert asset["HELD_CF_numeric_encodings_used_for_fit"] is False
        assert asset["recipient_condition_routing"] is False
        assert asset["fit_recipe"] == "eligible_premise_DISC_and_known_equal_family_pool"
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert asset["alphas"] == [0.5, 1.25]
        assert config["causal"]["RD_norm_reference_arm"] == "K24"


@pytest.mark.parametrize("which", ["model", "thinking", "code", "anchors", "dataset"])
def test_runtime_rejects_stale_or_changed_inputs(sealed_root, which):
    files, jobs, _ = h.build_inputs(root=sealed_root.root)
    save_proposals(sealed_root.root, files)
    config = tomllib.loads(files[jobs[0]["config"]].decode())
    if which == "model":
        config["model"]["id"] += "-Base"
    elif which == "thinking":
        config["generation"]["thinking_modes"] = [True]
    else:
        path = {
            "code": h.JOB_PATH,
            "anchors": config["provenance"]["anchor_path"],
            "dataset": h.DATASET_PATH,
        }[which]
        (sealed_root.root / path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        h.load_inputs(config, root=sealed_root.root)


def test_same_name_protocol_files_cannot_be_overwritten(sealed_root):
    files, _, _ = h.build_inputs(root=sealed_root.root)
    path = next(p for p in files if p.endswith(".json"))
    target = sealed_root.root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"old different protocol")
    with pytest.raises(ValueError, match="immutable"):
        h.build_inputs(root=sealed_root.root)


def tiny_sae(tmp_path):
    state = {
        "W_enc": torch.zeros(3, 2),
        "W_dec": torch.ones(2, 3),
        "b_enc": torch.zeros(3),
        "b_dec": torch.zeros(2),
    }
    path = tmp_path / "tiny.pt"
    torch.save(state, path)
    entry = h.expected_site("2B", 17)
    entry.update(
        file_bytes=path.stat().st_size, lfs_sha256=h.file_sha(path), d_model=2, d_sae=3, top_k=2
    )
    return path, state, entry


def test_full_checkpoint_verifies_local_bytes_before_tensor_load(tmp_path, monkeypatch):
    path, _, entry = tiny_sae(tmp_path)
    entry["lfs_sha256"] = "0" * 64
    monkeypatch.setattr(h.torch, "load", lambda *a, **k: pytest.fail("Must hash before torch.load"))
    with pytest.raises(ValueError, match="SHA"):
        h.load_pinned_sae(path, entry, 17)


def test_checkpoint_records_Base_transfer_not_exact_match(tmp_path):
    path, _, entry = tiny_sae(tmp_path)
    sae, receipt = h.load_pinned_sae(path, entry, 17)
    assert sae.d_model == 2 and sae.d_sae == 3 and sae.top_k == 2
    assert receipt["full_checkpoint_file_sha256_verified_locally"] is True
    assert receipt["base_to_posttrained_transfer"] is True
    assert receipt["exact_SAE_training_match"] is False
    assert receipt["sae_training_model_id"].endswith("-Base")
    assert not receipt["target_model_id"].endswith("-Base")


@pytest.mark.parametrize("failure", ["dimension", "dtype", "nonfinite", "layer", "missing"])
def test_checkpoint_rejects_incorrect_coordinates(tmp_path, failure):
    path, state, entry = tiny_sae(tmp_path)
    layer = 17
    if failure == "dimension":
        state["W_dec"] = torch.ones(3, 2)
    elif failure == "dtype":
        state["W_enc"] = state["W_enc"].double()
    elif failure == "nonfinite":
        state["b_enc"][0] = float("nan")
    elif failure == "layer":
        layer = 20
    elif failure == "missing":
        del state["b_dec"]
    torch.save(state, path)
    entry.update(file_bytes=path.stat().st_size, lfs_sha256=h.file_sha(path))
    with pytest.raises(ValueError):
        h.load_pinned_sae(path, entry, layer)


def test_default_build_fails_if_a_fresh_FULL_source_differs(monkeypatch):
    key = "2B"
    saved = json.loads((h.ROOT / h.SOURCE_RUNS[key] / "analysis.json").read_bytes())
    changed = {**saved, "status": "unverified"}
    monkeypatch.setattr(h.source, "audit_run", lambda *a, **k: changed)
    with pytest.raises(ValueError, match="FULL"):
        h.read_source(key)


def test_source_closure_contains_all_new_scientific_boundaries():
    assert set((h.JOB_PATH, h.SCRIPT_PATH, h.AUDIT_PATH, h.SAE_MANIFEST_PATH)) <= set(
        h.SOURCE_CLOSURE
    )
    assert "experiments/jobs/targeted_multimodel_behavior_v2.py" in h.SOURCE_CLOSURE
    assert "src/mindscopex_analysis/targeted_type_feature_scanner.py" in h.SOURCE_CLOSURE
    assert len(h.SOURCE_CLOSURE) == len(set(h.SOURCE_CLOSURE))
