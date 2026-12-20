"""CPU fake native loaders only; no checkpoint/model download or GPU execution."""

from __future__ import annotations

import copy
import hashlib
import json
import types
from pathlib import Path

import pytest
import torch

from mindscopex_analysis import pinned_qwen35_9b as loader
from mindscopex_analysis import pinned_weight_provenance as provenance


def fixed_config():
    return {"model": {
        "id": loader.MODEL_ID, "revision": loader.MODEL_REVISION,
        "dtype": "bfloat16", "device_map": "auto", "attn_implementation": "sdpa",
        "block_path_template": "model.language_model.layers.{layer}",
    }, "provenance": {
        "model_revision": loader.MODEL_REVISION,
        "model_config_sha256": loader.MODEL_CONFIG_SHA256,
    }}


def source_proof():
    return {
        "verified": True, "transformers_commit": None, "transformers_version": "5.18.0",
        "source_sha256": dict(provenance.PYPI_SOURCE_SHA256),
        "authority": "pypi_release_wheel", "wheel_sha256": provenance.PYPI_WHEEL_SHA256,
        "source_scope": "five_native_modules_and_actual_loading_seam_binding",
        "transitive_dependencies_verified": False,
    }


def observer_receipt():
    return {
        "schema_version": 1, "repo_id": loader.MODEL_ID,
        "requested_revision": loader.MODEL_REVISION,
        "manifest_sha256": loader._canonical_hash(loader.pinned_weight_manifest()),
        "source_proof": source_proof(), "resolution_calls": 1, "load_calls": 1,
        "actual_loading_seam_binding_verified": True,
        "index": {
            "filename": "model.safetensors.index.json", "snapshot_revision": loader.MODEL_REVISION,
            "size": 79_657, "sha256": loader.MODEL_INDEX_SHA256,
            "git_blob_sha1": loader.MODEL_INDEX_GIT_BLOB_SHA1, "verified": True,
        },
        "shards": [{
            "filename": name, "snapshot_revision": loader.MODEL_REVISION, "size": size,
            "sha256": digest, "verified": True,
        } for name, size, digest in loader.SHARDS],
        "actual_consumed_files_exact": True, "loading_policy_passed": True,
        "file_stats_unchanged_after_load": True, "observer_restored": True,
        "weights_revision_established": True, "failure_reason": None,
        "forward_calls": 0, "generation_calls": 0, "weight_cast_calls": 0,
        "scientific_pass": False, "native_loader_signature_variant": "pypi_5_18_0",
        "loading_info": {
            "missing_keys": [], "unexpected_keys": sorted(loader.IGNORED_MTP_KEYS),
            "allowed_unexpected_keys": sorted(loader.IGNORED_MTP_KEYS),
            "mismatched_count": 0, "error_count": 0, "conversion_error_count": 0,
        },
    }


class NeverForwardModel(torch.nn.Module):
    """A one-element expanded head avoids allocating a real 2GB output layer."""

    def __init__(self, config, state):
        super().__init__()
        self.config = config
        self.head = torch.nn.Module()
        self.head.register_parameter("weight", torch.nn.Parameter(
            torch.zeros(1, dtype=state["head_dtype"]).expand(state["head_shape"]),
        ))
        self.other = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        self.model = types.SimpleNamespace(language_model=types.SimpleNamespace(
            layers=[object() for _ in range(state["actual_layers"])],
        ))
        self.generation_config = types.SimpleNamespace(
            renormalize_logits=state["renormalize"], watermarking_config=state["watermark"],
        )
        self._state = state

    def forward(self, *_args, **_kwargs):
        pytest.fail("forward must never run")

    def generate(self, *_args, **_kwargs):
        pytest.fail("generation must never run")

    def to(self, *_args, **_kwargs):
        pytest.fail("a model cast/move must never run")

    def get_output_embeddings(self):
        return self.head

    def _get_logits_processor(self, *_args, **_kwargs):
        pytest.fail("logits processor must never run during loading")

    def eval(self):
        self._state["calls"].append(("eval",))
        if not self._state["eval_noop"]:
            return super().eval()
        return self


NeverForwardModel._get_logits_processor.__module__ = loader.GENERATION_MODULE


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    state = {
        "calls": [], "head_dtype": torch.bfloat16, "head_shape": loader.HEAD_SHAPE,
        "actual_layers": 32, "renormalize": None, "watermark": None,
        "eval_noop": False, "load_error": None, "observer_error": None,
        "receipt": observer_receipt(), "observer_options": None,
    }
    text = types.SimpleNamespace(
        hidden_size=4096, num_hidden_layers=32, layer_types=["full_attention"] * 32,
        use_cache=True, _attn_implementation="sdpa",
    )
    config = types.SimpleNamespace(model_type="qwen3_5", text_config=text)
    raw = {
        "model_type": "qwen3_5", "text_config": {
            "hidden_size": 4096, "num_hidden_layers": 32, "use_cache": True,
            "layer_types": ["full_attention"] * 32,
        },
    }
    processor = object()

    class AutoConfig:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            state["calls"].append(("config", repo, kwargs))
            return config

    class AutoProcessor:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            state["calls"].append(("processor", repo, kwargs))
            return processor

    class AutoModel:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            state["calls"].append(("model", repo, kwargs))
            if state["load_error"] is not None:
                raise state["load_error"]
            model = NeverForwardModel(kwargs["config"], state)
            state["model"] = model
            if "modify_after" in state:
                state["modify_after"](model)
            return model

    class FakeObserver:
        def __init__(self, manifest, **kwargs):
            assert manifest == loader.pinned_weight_manifest()
            state["observer_options"] = kwargs

        def __enter__(self):
            state["calls"].append(("observer_enter",))
            if state["observer_error"] is not None:
                raise state["observer_error"]
            return self

        def __exit__(self, _kind, error, _traceback):
            state["calls"].append(("observer_exit",))
            if error is not None:
                state["receipt"]["weights_revision_established"] = False
                state["receipt"]["failure_reason"] = "caller_loader_failed"
            return False

        def receipt(self):
            return copy.deepcopy(state["receipt"])

    generation = types.ModuleType(loader.GENERATION_MODULE)
    generation.__file__ = __file__
    runtime = types.SimpleNamespace(
        torch=torch, auto_config=AutoConfig, auto_processor=AutoProcessor,
        auto_model=AutoModel, model_class=NeverForwardModel, modeling_module=object(),
        generation_module=generation,
    )
    monkeypatch.setattr(loader.importlib.metadata, "version", lambda _: "5.18.0")
    monkeypatch.setattr(provenance, "verify_package_sources", lambda _: source_proof())
    monkeypatch.setattr(provenance, "PinnedWeightObserver", FakeObserver)
    monkeypatch.setattr(provenance, "_source_file_sha", lambda _: loader.GENERATION_SOURCE_SHA256)
    monkeypatch.setattr(loader, "_runtime", lambda: runtime)
    monkeypatch.setattr(loader, "_raw_config", lambda _: copy.deepcopy(raw))
    return types.SimpleNamespace(
        state=state, config=config, raw=raw, processor=processor, runtime=runtime,
        receipt_path=tmp_path / "output" / "model_proof.json",
    )


def test_loader_preserves_original_arguments_and_no_missing_commit_repair(fixture):
    data = fixture
    model, processor, proof = loader.load_verified_model(
        fixed_config(), receipt_path=data.receipt_path,
    )
    assert processor is data.processor
    assert model is data.state["model"]
    assert [row[0] for row in data.state["calls"]] == [
        "config", "processor", "observer_enter", "model", "observer_exit", "eval",
    ]
    assert data.state["calls"][0] == (
        "config", loader.MODEL_ID, {"revision": loader.MODEL_REVISION, "trust_remote_code": True},
    )
    assert data.state["calls"][1] == (
        "processor", loader.MODEL_ID,
        {"revision": loader.MODEL_REVISION, "trust_remote_code": True},
    )
    assert data.state["calls"][3] == ("model", loader.MODEL_ID, {
        "revision": loader.MODEL_REVISION, "config": data.config, "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa", "device_map": "auto", "trust_remote_code": True,
    })
    assert data.state["observer_options"]["ignored_unexpected_keys"] == loader.IGNORED_MTP_KEYS
    assert data.state["observer_options"]["package_policy"] == provenance.official_pypi_518_policy()
    assert not hasattr(data.config, "_commit_hash")
    assert not hasattr(model.config.text_config, "_commit_hash")
    assert model.generation_config.renormalize_logits is None
    assert proof["source_package_verified"] is True
    assert proof["weights_revision_established"] is True
    assert proof["source_package_proof"]["transformers_commit"] is None
    assert proof["scientific_pass"] is False
    assert all(parameter.requires_grad is False for parameter in model.parameters())
    assert loader.validate_model_proof(proof) is True
    assert json.loads(data.receipt_path.read_text(encoding="utf-8")) == proof
    assert proof["raw_config_metadata"]["actual_model"]["outer_commit"] == {
        "attribute_present": False, "value": None, "status": "missing",
    }
    assert "https://" not in json.dumps(proof)
    assert str(data.receipt_path) not in json.dumps(proof)


@pytest.mark.parametrize("renormalize", [None, False])
def test_official_is_true_semantics_record_none_or_false_without_mutation(fixture, renormalize):
    fixture.state["renormalize"] = renormalize
    model, _, proof = loader.load_verified_model(fixed_config())
    assert model.generation_config.renormalize_logits is renormalize
    assert proof["generation_config_observation"]["renormalize_logits"] is renormalize
    assert proof["generation_config_observation"]["renormalize_logits_effective_enabled"] is False
    assert proof["generation_config_observation"]["configuration_mutated"] is False


@pytest.mark.parametrize("field,value", [
    ("id", "Qwen/Qwen3.5-27B"), ("revision", "main"), ("dtype", "float32"),
    ("device_map", "cuda:0"), ("attn_implementation", "eager"), ("trust_remote_code", False),
    ("trust_remote_code", 1), ("block_path_template", "wrong.{layer}"),
])
def test_requested_model_change_is_rejected_before_package_load(fixture, field, value):
    config = fixed_config()
    config["model"][field] = value
    with pytest.raises(loader.PinnedModelError, match="requested_model_policy_mismatch"):
        loader.load_verified_model(config, receipt_path=fixture.receipt_path)
    assert fixture.state["calls"] == []
    evidence = json.loads(fixture.receipt_path.read_text())
    assert evidence["weights_revision_established"] is False
    assert evidence["failure_reason"] == "requested_model_policy_mismatch"


@pytest.mark.parametrize("key,value", [
    ("model_revision", "0" * 40), ("model_config_sha256", "0" * 64),
])
def test_requested_provenance_cannot_override_the_frozen_pin(fixture, key, value):
    config = fixed_config()
    config["provenance"][key] = value
    with pytest.raises(loader.PinnedModelError, match="requested_model_policy_mismatch"):
        loader.load_verified_model(config)
    assert fixture.state["calls"] == []


def test_version_mismatch_fails_before_auto_load_and_is_safe(fixture, monkeypatch):
    monkeypatch.setattr(loader.importlib.metadata, "version", lambda _: "SECRET/?token=private")
    with pytest.raises(loader.PinnedModelError, match="transformers_version_mismatch"):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    assert fixture.state["calls"] == []
    evidence = fixture.receipt_path.read_text()
    assert "SECRET" not in evidence
    assert json.loads(evidence)["transformers_version"] is None


def test_package_hash_failure_no_auto_load_or_untrusted_exception_text(fixture, monkeypatch):
    def fail(_policy):
        raise provenance.WeightProvenanceError("package_source_sha256_mismatch")

    monkeypatch.setattr(provenance, "verify_package_sources", fail)
    with pytest.raises(loader.PinnedModelError, match="package_source_proof_failed"):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    assert fixture.state["calls"] == []
    assert json.loads(fixture.receipt_path.read_text())["loader_policy_passed"] is False


@pytest.mark.parametrize("when", ["load", "observer"])
def test_loader_error_saves_original_failure_as_safe_unverified_evidence(fixture, when):
    if when == "load":
        fixture.state["load_error"] = RuntimeError("SECRET /private/path?token=key")
        reason = "native_loader_failed"
    else:
        fixture.state["observer_error"] = provenance.WeightProvenanceError(
            "checkpoint_sha256_mismatch",
        )
        reason = "actual_weight_provenance_failed"
    with pytest.raises(loader.PinnedModelError, match=reason) as error:
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    saved = fixture.receipt_path.read_text()
    assert "SECRET" not in saved and "SECRET" not in str(error.value)
    assert json.loads(saved)["loader_policy_passed"] is False
    assert json.loads(saved)["failure_reason"] == reason


@pytest.mark.parametrize("field,value", [
    ("head_dtype", torch.float32), ("head_shape", (3, 2)), ("actual_layers", 31),
    ("renormalize", True), ("renormalize", 0), ("watermark", {"private": "SECRET"}),
    ("eval_noop", True),
])
def test_actual_head_topology_generation_and_eval_changes_fail_not_repair(fixture, field, value):
    fixture.state[field] = value
    with pytest.raises(loader.PinnedModelError):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    evidence = json.loads(fixture.receipt_path.read_text())
    assert evidence["loader_policy_passed"] is False
    assert "SECRET" not in json.dumps(evidence)
    if field == "head_dtype":
        assert fixture.state["model"].head.weight.dtype is torch.float32


@pytest.mark.parametrize("field,value", [
    ("hidden_size", 5120), ("num_hidden_layers", True), ("use_cache", 1),
    ("_attn_implementation", "eager"), ("layer_types", ["linear_attention"] * 32),
])
def test_loaded_config_actual_topology_or_backend_mismatch(fixture, field, value):
    setattr(fixture.config.text_config, field, value)
    with pytest.raises(loader.PinnedModelError):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    assert json.loads(fixture.receipt_path.read_text())["loader_policy_passed"] is False


@pytest.mark.parametrize("commit", ["0" * 40, "SECRET/?token=private", 42])
def test_conflicting_raw_commit_metadata_is_rejected_without_rewriting(fixture, commit):
    fixture.config._commit_hash = commit
    with pytest.raises(loader.PinnedModelError, match="raw_commit_metadata_conflicts_with_pin"):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    assert fixture.config._commit_hash == commit
    assert "SECRET" not in fixture.receipt_path.read_text()


def test_matching_raw_commit_metadata_is_not_required_but_preserved(fixture):
    fixture.config._commit_hash = loader.MODEL_REVISION
    _, _, proof = loader.load_verified_model(fixed_config())
    assert proof["raw_config_metadata"]["actual_model"]["outer_commit"] == {
        "attribute_present": True, "value": loader.MODEL_REVISION, "status": "matched",
    }


@pytest.mark.parametrize("mode", ["source_sha", "method_module", "method_file", "module_name"])
def test_generation_disabled_claim_requires_official_source_and_actual_binding(
    fixture, monkeypatch, mode,
):
    if mode == "source_sha":
        monkeypatch.setattr(provenance, "_source_file_sha", lambda _: "0" * 64)
    elif mode == "method_module":
        monkeypatch.setattr(NeverForwardModel._get_logits_processor, "__module__", "unknown")
    elif mode == "module_name":
        monkeypatch.setattr(fixture.runtime.generation_module, "__name__", "unknown")
    else:
        monkeypatch.setattr(fixture.runtime.generation_module, "__file__", "/private/other.py")
    with pytest.raises(loader.PinnedModelError, match="generation_source_or_binding_mismatch"):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    assert json.loads(fixture.receipt_path.read_text())["loader_policy_passed"] is False


def test_receipt_write_errors_are_safe_and_do_not_leak_paths(fixture, monkeypatch):
    def private_write(*_args, **_kwargs):
        raise PermissionError("SECRET /private/folder?token=key")

    monkeypatch.setattr(Path, "write_text", private_write)
    with pytest.raises(loader.PinnedModelError, match="receipt_write_failed") as error:
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    assert "SECRET" not in str(error.value)


def test_frozen_manifest_matches_published_four_shards_and_no_network():
    first = loader.pinned_weight_manifest()
    assert first["n_shards"] == 4
    assert first["total_shard_bytes"] == 19_306_310_880
    assert first["index"]["sha256"] == loader.MODEL_INDEX_SHA256
    assert first["index"]["git_blob_sha1"] == loader.MODEL_INDEX_GIT_BLOB_SHA1
    assert len(loader.IGNORED_MTP_KEYS) == len(set(loader.IGNORED_MTP_KEYS)) == 15
    first["shards"].clear()
    assert len(loader.pinned_weight_manifest()["shards"]) == 4


@pytest.fixture
def raw_fixture(tmp_path, monkeypatch):
    path = tmp_path / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots" / loader.MODEL_REVISION
    path.mkdir(parents=True)
    path = path / "config.json"
    raw = {"model_type": "qwen3_5", "text_config": {
        "hidden_size": 4096, "num_hidden_layers": 32, "use_cache": True,
        "layer_types": ["full_attention"] * 32,
    }}
    data = json.dumps(raw).encode()
    path.write_bytes(data)
    monkeypatch.setattr(loader, "MODEL_CONFIG_SHA256", hashlib.sha256(data).hexdigest())
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(path)

    runtime = types.SimpleNamespace(hf_hub_download=download)
    return types.SimpleNamespace(path=path, raw=raw, runtime=runtime, calls=calls)


def test_config_bytes_and_cache_namespace_are_frozen(raw_fixture):
    data = raw_fixture
    assert loader._raw_config(data.runtime) == data.raw
    assert data.calls == [{"repo_id": loader.MODEL_ID, "filename": "config.json",
                           "revision": loader.MODEL_REVISION}]
    data.path.write_bytes(data.path.read_bytes() + b" ")
    with pytest.raises(loader.PinnedModelError, match="pinned_config_sha256_mismatch"):
        loader._raw_config(data.runtime)


@pytest.mark.parametrize("mode", ["revision", "repo", "filename", "missing"])
def test_config_downloaded_from_wrong_snapshot_cannot_prove_pin(raw_fixture, mode):
    data = raw_fixture
    path = str(data.path)
    if mode == "revision":
        path = path.replace(loader.MODEL_REVISION, "0" * 40)
    elif mode == "repo":
        path = path.replace("models--Qwen--Qwen3.5-9B", "models--Qwen--Qwen3.5-27B")
    elif mode == "filename":
        path = str(data.path.with_name("another.json"))
    else:
        data.path.unlink()
    data.runtime.hf_hub_download = lambda **_: path
    with pytest.raises(loader.PinnedModelError, match="pinned_config_path_mismatch"):
        loader._raw_config(data.runtime)


@pytest.mark.parametrize("field,value", [
    ("hidden_size", 4097), ("num_hidden_layers", 31), ("use_cache", 1),
    ("layer_types", ["linear_attention"] * 32), ("layer_types", ["full_attention"] * 31),
])
def test_raw_config_shape_or_nonbool_cache_unsupported_even_with_authorized_bytes(
    raw_fixture, monkeypatch, field, value,
):
    data = raw_fixture
    data.raw["text_config"][field] = value
    payload = json.dumps(data.raw).encode()
    data.path.write_bytes(payload)
    monkeypatch.setattr(loader, "MODEL_CONFIG_SHA256", hashlib.sha256(payload).hexdigest())
    with pytest.raises(loader.PinnedModelError, match="pinned_config_topology_mismatch"):
        loader._raw_config(data.runtime)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(model_id="Qwen/other"),
    lambda p: p.update(revision="0" * 40),
    lambda p: p.update(config_sha256="0" * 64),
    lambda p: p.update(weights_revision_established=1),
    lambda p: p.update(source_package_verified=1),
    lambda p: p.update(loader_policy_passed=1),
    lambda p: p.update(all_parameters_frozen=1),
    lambda p: p.update(model_training=0),
    lambda p: p.update(scientific_pass=0),
    lambda p: p.update(forward_calls=False),
    lambda p: p.update(head_dtype="torch.float32"),
    lambda p: p.update(head_shape=[5120, 5120]),
    lambda p: p.update(transformers_version="5.18.1"),
    lambda p: p["requested_config_proof"].update(forward_calls=False),
    lambda p: p["source_package_proof"].update(verified=1),
    lambda p: p["source_package_proof"].update(transformers_commit="0" * 40),
    lambda p: p["source_package_proof"].update(wheel_sha256="0" * 64),
    lambda p: p["source_package_proof"]["source_sha256"].pop(provenance.HUB_MODULE),
    lambda p: p["source_package_proof"].update(transitive_dependencies_verified=0),
    lambda p: p["weight_observer_receipt"].update(resolution_calls=True),
    lambda p: p["weight_observer_receipt"].update(load_calls=True),
    lambda p: p["weight_observer_receipt"].update(actual_loading_seam_binding_verified=1),
    lambda p: p["weight_observer_receipt"].update(weights_revision_established=False),
    lambda p: p["weight_observer_receipt"].update(actual_consumed_files_exact=False),
    lambda p: p["weight_observer_receipt"].update(observer_restored=False),
    lambda p: p["weight_observer_receipt"].update(failure_reason="load_failed"),
    lambda p: p["weight_observer_receipt"].update(manifest_sha256="0" * 64),
    lambda p: p["weight_observer_receipt"]["index"].update(sha256="0" * 64),
    lambda p: p["weight_observer_receipt"]["shards"][0].update(sha256="0" * 64),
    lambda p: p["weight_observer_receipt"]["shards"].reverse(),
    lambda p: p["weight_observer_receipt"]["shards"].pop(),
    lambda p: p["weight_observer_receipt"]["shards"][0].update(size=True),
    lambda p: p["weight_observer_receipt"]["loading_info"].update(error_count=False),
    lambda p: p["weight_observer_receipt"]["loading_info"].update(unexpected_keys=["unknown"]),
    lambda p: p["generation_config_observation"].update(configuration_mutated=True),
    lambda p: p["generation_config_observation"].update(renormalize_logits=0),
    lambda p: p["generation_config_observation"].update(source_sha256="0" * 64),
    lambda p: p["generation_config_observation"].update(watermarking_config={}),
    lambda p: p["raw_config_metadata"]["actual_model"]["outer_commit"].update(value="0" * 40),
    lambda p: p["raw_config_metadata"]["actual_model"]["outer_commit"].update(attribute_present=0),
])
def test_consumers_reject_boolean_spoofs_missing_bytes_or_different_proof(fixture, mutation):
    _, _, proof = loader.load_verified_model(fixed_config())
    mutation(proof)
    with pytest.raises(loader.PinnedModelError, match="model_proof_invalid"):
        loader.validate_model_proof(proof)


def test_proof_failure_is_not_hidden_by_declared_true_flags(fixture):
    fixture.state["receipt"]["actual_consumed_files_exact"] = False
    with pytest.raises(loader.PinnedModelError, match="model_proof_invalid"):
        loader.load_verified_model(fixed_config(), receipt_path=fixture.receipt_path)
    saved = json.loads(fixture.receipt_path.read_text())
    assert saved["loader_policy_passed"] is False
    assert saved["failure_reason"] == "model_proof_invalid"


def test_unknown_model_exception_has_fixed_safe_code():
    error = loader.PinnedModelError("SECRET /private/path?token=key")
    assert str(error) == "native_loader_failed"
    assert error.reason_code == "native_loader_failed"
