"""Fake native loader/files only: no Torch, Transformers, network, or GPU execution."""

from __future__ import annotations

import copy
import hashlib
import inspect
import io
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest

from mindscopex_analysis import pinned_weight_provenance as provenance

REPO = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
IGNORED = "mtp.layers.0.weight"


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    snapshot = tmp_path / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    names = [f"model-{number:05d}-of-00004.safetensors" for number in range(1, 5)]
    mapping = {f"model.layers.{number}.weight": name for number, name in enumerate(names)}
    mapping[IGNORED] = names[0]
    index = {"metadata": {"total_size": 48}, "weight_map": mapping}
    index_bytes = json.dumps(index, indent=2).encode()
    index_path = snapshot / "model.safetensors.index.json"
    index_path.write_bytes(index_bytes)
    blob = hashlib.sha1(b"blob " + str(len(index_bytes)).encode() + b"\0" + index_bytes)
    siblings = [{"rfilename": index_path.name, "size": len(index_bytes),
                 "blob_id": blob.hexdigest()}]
    paths = []
    for number, name in enumerate(names):
        payload = f"fake shard {number} binary bytes".encode()
        path = snapshot / name
        path.write_bytes(payload)
        paths.append(str(path))
        siblings.append({"rfilename": name, "size": len(payload), "lfs": {
            "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        }})
    info = {"id": REPO, "sha": REVISION, "siblings": siblings}
    manifest = provenance.manifest_from_model_info(
        info, repo_id=REPO, revision=REVISION,
        expected_index_sha256=hashlib.sha256(index_bytes).hexdigest(),
    )
    state = {
        "shard_calls": [], "load_calls": [], "paths": paths,
        "resolve_error": None, "load_error": None, "mutate_on_load": False,
        "metadata": {"total_size": 48, "weight_map": mapping,
                     "all_checkpoint_keys": list(mapping)},
        "load_info": types.SimpleNamespace(
            missing_keys=set(), unexpected_keys={IGNORED}, mismatched_keys=set(),
            error_msgs=[], conversion_errors={},
        ),
    }

    def get_checkpoint_shard_files(
        pretrained_model_name_or_path, index_filename, cache_dir=None, force_download=False,
        proxies=None, local_files_only=False, token=None, user_agent=None, revision=None,
        subfolder="", _commit_hash=None, tqdm_class=None, **deprecated_kwargs,
    ):
        state["shard_calls"].append({"repo": pretrained_model_name_or_path,
                                     "index": index_filename, "token": token,
                                     "user_agent": user_agent, "extras": deprecated_kwargs})
        if state["resolve_error"]:
            raise RuntimeError(state["resolve_error"])
        state["resolve_return"] = (state["paths"], state["metadata"])
        return state["resolve_return"]

    def load(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        state["load_calls"].append(
            (model, state_dict, checkpoint_files, load_config, expected_keys),
        )
        if state["load_error"]:
            raise RuntimeError(state["load_error"])
        if state["mutate_on_load"]:
            path = Path(paths[0])
            path.write_bytes(path.read_bytes() + b"tampered")
        state["load_return"] = (state["load_info"], {"opaque_unchanged": object()})
        return state["load_return"]

    get_checkpoint_shard_files.__module__ = provenance.HUB_MODULE
    load.__module__ = provenance.MODELING_MODULE
    base = type("NativeBase", (), {"_load_pretrained_model": staticmethod(load)})
    model_class = type(provenance.MODEL_CLASS, (base,), {"__module__": provenance.MODEL_MODULE})
    modules = {}
    for name in provenance.SOURCE_MODULES:
        module = types.ModuleType(name)
        module.__file__ = __file__
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
    modeling = modules[provenance.MODELING_MODULE]
    modeling.get_checkpoint_shard_files = get_checkpoint_shard_files
    setattr(modules[provenance.MODEL_MODULE], provenance.MODEL_CLASS, model_class)
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    policy = {
        "transformers_commit": provenance.SUPPORTED_TRANSFORMERS_COMMIT,
        "source_sha256": {name: source_sha for name in provenance.SOURCE_MODULES},
    }
    distribution = types.SimpleNamespace(read_text=lambda _name: json.dumps({
        "url": "https://private.invalid/?token=NEVER_OUTPUT_TOKEN",
        "vcs_info": {"commit_id": provenance.SUPPORTED_TRANSFORMERS_COMMIT},
    }))
    monkeypatch.setattr(provenance.importlib.metadata, "distribution", lambda _name: distribution)
    config = types.SimpleNamespace(
        pretrained_model_name_or_path=REPO, download_kwargs={"revision": REVISION},
        hf_quantizer=None, is_quantized=False, ignore_mismatched_sizes=False, weights_only=True,
    )
    return types.SimpleNamespace(
        snapshot=snapshot, index_path=index_path, manifest=manifest, info=info,
        state=state, modeling=modeling, model_class=model_class, base=base,
        original_shards=get_checkpoint_shard_files, original_load=load,
        modules=modules, policy=policy, load_config=config,
    )


def observer(data, *, verified=True, **kwargs):
    return provenance.PinnedWeightObserver(
        data.manifest, modeling_module=data.modeling, model_class=data.model_class,
        package_policy=data.policy if verified else None, source_modules=data.modules,
        ignored_unexpected_keys=[IGNORED], **kwargs,
    )


def resolve(data, **kwargs):
    return data.modeling.get_checkpoint_shard_files(
        REPO, str(data.index_path), revision=REVISION, **kwargs,
    )


def execute(data, *, files=None, config=None, state_dict=None):
    paths = data.state["paths"] if files is None else files
    return data.model_class._load_pretrained_model(
        data.model_class(), state_dict, paths,
        data.load_config if config is None else config,
    )


def assert_restored(data):
    assert data.modeling.get_checkpoint_shard_files is data.original_shards
    assert "_load_pretrained_model" not in vars(data.model_class)
    assert inspect.getattr_static(data.model_class, "_load_pretrained_model") is (
        inspect.getattr_static(data.base, "_load_pretrained_model")
    )


def test_native_two_seams_preserve_arguments_objects_and_results(fixture):
    data = fixture
    monitor = observer(data)
    user_agent = {"arbitrary": object()}
    with monitor:
        result = resolve(data, token="NEVER_OUTPUT_TOKEN", user_agent=user_agent, test_extra=73)
        assert result is data.state["resolve_return"]
        returned = execute(data)
        assert returned is data.state["load_return"]
        assert data.state["load_calls"][0][2] is data.state["paths"]
        assert data.state["load_calls"][0][3] is data.load_config
        assert data.state["shard_calls"][0]["user_agent"] is user_agent
        assert data.state["shard_calls"][0]["extras"] == {"test_extra": 73}
    receipt = monitor.receipt()
    assert receipt["weights_revision_established"] is True
    assert receipt["source_proof"]["verified"] is True
    assert receipt["observer_restored"] is True
    assert receipt["resolution_calls"] == receipt["load_calls"] == 1
    assert receipt["loading_info"]["unexpected_keys"] == [IGNORED]
    assert receipt["forward_calls"] == receipt["generation_calls"] == 0
    assert receipt["weight_cast_calls"] == 0
    assert receipt["scientific_pass"] is False
    payload = json.dumps(receipt)
    assert "NEVER_OUTPUT_TOKEN" not in payload
    assert "https://" not in payload and str(data.snapshot) not in payload
    assert_restored(data)


def test_missing_authoritative_source_policy_never_establishes_loaded_revision(fixture):
    monitor = observer(fixture, verified=False)
    with monitor:
        resolve(fixture)
        execute(fixture)
    assert monitor.receipt()["actual_consumed_files_exact"] is True
    assert monitor.receipt()["weights_revision_established"] is False
    assert_restored(fixture)


def test_missing_commit_metadata_not_repaired(fixture):
    model = fixture.model_class()
    model.config = types.SimpleNamespace(_commit_hash=None)
    with observer(fixture) as monitor:
        resolve(fixture)
        fixture.model_class._load_pretrained_model(
            model, None, fixture.state["paths"], fixture.load_config,
        )
    assert model.config._commit_hash is None
    assert monitor.receipt()["weights_revision_established"] is True


def test_owned_static_descriptor_is_restored_exactly(fixture):
    fixture.model_class._load_pretrained_model = staticmethod(fixture.original_load)
    descriptor = inspect.getattr_static(fixture.model_class, "_load_pretrained_model")
    with observer(fixture) as monitor:
        resolve(fixture)
        execute(fixture)
    assert inspect.getattr_static(fixture.model_class, "_load_pretrained_model") is descriptor
    assert monitor.receipt()["observer_restored"] is True


def test_manifest_metadata_get_is_pinned_and_does_not_download_weights(fixture):
    calls = []

    def model_info(**kwargs):
        calls.append(kwargs)
        return fixture.info

    result = provenance.fetch_pinned_weight_manifest(
        repo_id=REPO, revision=REVISION, model_info=model_info,
        expected_index_sha256=fixture.manifest["index"]["sha256"],
    )
    assert result == fixture.manifest
    assert calls == [{"repo_id": REPO, "revision": REVISION,
                      "files_metadata": True, "timeout": 15}]


@pytest.mark.parametrize("mutation,reason", [
    (lambda x: x.update(id="Qwen/other"), "model_info_repo_mismatch"),
    (lambda x: x.update(sha="0" * 40), "model_info_revision_mismatch"),
    (lambda x: x["siblings"].append(copy.deepcopy(x["siblings"][0])),
     "duplicate_model_info_filename"),
    (lambda x: x["siblings"].pop(), "checkpoint_shard_count_mismatch"),
    (lambda x: x["siblings"][1].update(size=True), "invalid_checkpoint_size"),
    (lambda x: x["siblings"][1].pop("lfs"), "checkpoint_lfs_metadata_missing"),
    (lambda x: x["siblings"][1]["lfs"].update(size=2), "checkpoint_lfs_size_mismatch"),
    (lambda x: x["siblings"][1]["lfs"].update(sha256="bad"), "invalid_checkpoint_digest"),
    (lambda x: x["siblings"][1].update(rfilename="../bad.safetensors"),
     "invalid_checkpoint_filename"),
    (lambda x: x["siblings"][0].update(blob_id="url?secret"), "invalid_checkpoint_digest"),
])
def test_manifest_rejects_unpinned_or_malformed_metadata(fixture, mutation, reason):
    info = copy.deepcopy(fixture.info)
    mutation(info)
    with pytest.raises(provenance.WeightProvenanceError, match=reason):
        provenance.manifest_from_model_info(info, repo_id=REPO, revision=REVISION)


@pytest.mark.parametrize("revision", ["main", "v1.0", "A" * 40, "0" * 39, None])
def test_branch_or_invalid_revision_rejected_before_get(fixture, revision):
    def never_get(**_kwargs):
        pytest.fail("metadata request must not occur")

    with pytest.raises(provenance.WeightProvenanceError, match="invalid_checkpoint_digest"):
        provenance.fetch_pinned_weight_manifest(
            repo_id=REPO, revision=revision, model_info=never_get,
        )


@pytest.mark.parametrize("mutation", [
    lambda x: x.update(extra_token="secret"),
    lambda x: x.update(total_shard_bytes=1),
    lambda x: x.update(schema_version=True),
    lambda x: x["shards"].append(copy.deepcopy(x["shards"][0])),
    lambda x: x["index"].update(extra_path="C:/private"),
])
def test_frozen_manifest_internal_tampering_rejected(fixture, mutation):
    mutation(fixture.manifest)
    with pytest.raises(provenance.WeightProvenanceError):
        observer(fixture)


@pytest.mark.parametrize("mode,reason", [
    ("same_size", "checkpoint_sha256_mismatch"),
    ("size", "checkpoint_size_mismatch"),
    ("missing", "checkpoint_file_missing_or_outside_cache"),
])
def test_actual_shard_bytes_not_blob_name_are_verified(fixture, mode, reason):
    path = Path(fixture.state["paths"][0])
    if mode == "same_size":
        path.write_bytes(b"X" * path.stat().st_size)
    elif mode == "size":
        path.write_bytes(b"tiny")
    else:
        path.unlink()
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError, match=reason), monitor:
        resolve(fixture)
    assert monitor.receipt()["weights_revision_established"] is False
    assert fixture.state["load_calls"] == []
    assert_restored(fixture)


def test_index_git_blob_proof_required_even_without_extra_sha256(fixture):
    fixture.manifest["index"]["sha256"] = None
    data = fixture.index_path.read_bytes()
    fixture.index_path.write_bytes(data.replace(b"weight", b"WEIGHT", 1))
    with pytest.raises(provenance.WeightProvenanceError,
                       match="checkpoint_index_git_blob_mismatch"):
        with observer(fixture):
            resolve(fixture)
    assert_restored(fixture)


@pytest.mark.parametrize("mode,reason", [
    ("revision", "checkpoint_snapshot_revision_mismatch"),
    ("repo", "checkpoint_snapshot_repo_mismatch"),
    ("filename", "checkpoint_filename_mismatch"),
    ("duplicate", "checkpoint_filename_mismatch"),
])
def test_resolved_path_namespace_and_inventory_are_checked(fixture, mode, reason):
    paths = list(fixture.state["paths"])
    if mode == "revision":
        paths[0] = paths[0].replace(REVISION, "0" * 40)
    elif mode == "repo":
        paths[0] = paths[0].replace("models--Qwen--Qwen3.5-9B", "models--Qwen--Qwen3.5-27B")
    elif mode == "filename":
        paths[0] = str(Path(paths[0]).with_name("decoy.safetensors"))
    else:
        paths[1] = paths[0]
    fixture.state["paths"] = paths
    with pytest.raises(provenance.WeightProvenanceError, match=reason), observer(fixture):
        resolve(fixture)
    assert_restored(fixture)


@pytest.mark.parametrize("mode", ["wrong_map", "missing_key", "wrong_path_count", "wrong_order"])
def test_resolution_inventory_and_index_map_cannot_be_replaced(fixture, mode):
    if mode == "wrong_map":
        fixture.state["metadata"]["weight_map"] = {"model.bad.weight": "bad.safetensors"}
    elif mode == "missing_key":
        fixture.state["metadata"]["all_checkpoint_keys"] = []
    elif mode == "wrong_path_count":
        fixture.state["paths"] = fixture.state["paths"][:-1]
    else:
        fixture.state["paths"] = list(reversed(fixture.state["paths"]))
    with pytest.raises(provenance.WeightProvenanceError), observer(fixture):
        resolve(fixture)
    assert_restored(fixture)


def test_verified_decoy_snapshot_cannot_prove_different_actual_loaded_files(fixture):
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError,
                       match="actual_loaded_checkpoint_files_mismatch"), monitor:
        resolve(fixture)
        execute(fixture, files=list(reversed(fixture.state["paths"])))
    assert not monitor.receipt()["actual_consumed_files_exact"]
    assert not monitor.receipt()["weights_revision_established"]
    assert_restored(fixture)


def test_state_dict_bypassing_verified_checkpoint_is_forbidden(fixture):
    with pytest.raises(provenance.WeightProvenanceError,
                       match="unsupported_model_or_state_dict_loading"), observer(fixture):
        resolve(fixture)
        execute(fixture, state_dict={"in_memory": object()})
    assert_restored(fixture)


@pytest.mark.parametrize("field,value", [
    ("pretrained_model_name_or_path", "other/repo"),
    ("download_kwargs", {"revision": "main"}),
    ("hf_quantizer", object()), ("is_quantized", True), ("is_quantized", 0),
    ("ignore_mismatched_sizes", True), ("weights_only", False), ("weights_only", 1),
])
def test_actual_loading_policy_cannot_add_conversions_or_loose_sizes(fixture, field, value):
    setattr(fixture.load_config, field, value)
    with pytest.raises(provenance.WeightProvenanceError,
                       match="unsupported_actual_load_policy"), observer(fixture):
        resolve(fixture)
        execute(fixture)
    assert fixture.state["load_calls"] == []
    assert_restored(fixture)


@pytest.mark.parametrize("field,value", [
    ("missing_keys", {"model.layers.3.weight"}),
    ("unexpected_keys", {"model.unapproved.weight"}),
    ("mismatched_keys", {"model.layers.0.weight"}),
    ("error_msgs", ["SECRET /private/path"]),
    ("conversion_errors", {"private": "SECRET"}),
])
def test_loading_problems_are_preserved_as_safe_failed_receipts(fixture, field, value):
    setattr(fixture.state["load_info"], field, value)
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError,
                       match="checkpoint_loading_policy_failed"), monitor:
        resolve(fixture)
        execute(fixture)
    receipt = monitor.receipt()
    assert receipt["weights_revision_established"] is False
    assert receipt["failure_reason"] == "checkpoint_loading_policy_failed"
    assert "SECRET" not in json.dumps(receipt)
    assert_restored(fixture)


def test_no_implicit_mtp_whitelist(fixture):
    monitor = provenance.PinnedWeightObserver(
        fixture.manifest, modeling_module=fixture.modeling, model_class=fixture.model_class,
    )
    with pytest.raises(provenance.WeightProvenanceError,
                       match="checkpoint_loading_policy_failed"), monitor:
        resolve(fixture)
        execute(fixture)


def test_only_exact_mtp_keys_can_be_explicit_exceptions(fixture):
    with pytest.raises(provenance.WeightProvenanceError,
                       match="unsupported_unexpected_key_exception"):
        provenance.PinnedWeightObserver(
            fixture.manifest, modeling_module=fixture.modeling, model_class=fixture.model_class,
            ignored_unexpected_keys=["model.layers.0.weight"],
        )


def test_duplicate_explicit_mtp_exception_rejected(fixture):
    with pytest.raises(provenance.WeightProvenanceError,
                       match="duplicate_allowed_unexpected_key"):
        provenance.PinnedWeightObserver(
            fixture.manifest, modeling_module=fixture.modeling, model_class=fixture.model_class,
            ignored_unexpected_keys=[IGNORED, IGNORED],
        )


@pytest.mark.parametrize("where", ["before_load", "inside_load", "after_load"])
def test_checkpoint_mutation_fails_and_always_restores(fixture, where):
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError,
                       match="verified_checkpoint_changed_before_or_after_load"), monitor:
        resolve(fixture)
        path = Path(fixture.state["paths"][0])
        if where == "before_load":
            path.write_bytes(path.read_bytes() + b"mutation")
        elif where == "inside_load":
            fixture.state["mutate_on_load"] = True
        execute(fixture)
        if where == "after_load":
            path.write_bytes(path.read_bytes() + b"mutation")
    assert monitor.receipt()["weights_revision_established"] is False
    assert_restored(fixture)


@pytest.mark.parametrize("where", ["resolve_error", "load_error", "caller"])
def test_errors_restore_and_do_not_include_private_messages_in_receipt(fixture, where):
    monitor = observer(fixture)
    if where != "caller":
        fixture.state[where] = "TOKEN123 https://private/path?secret=key"
    with pytest.raises((provenance.WeightProvenanceError, RuntimeError)):
        with monitor:
            resolve(fixture)
            execute(fixture)
            if where == "caller":
                raise RuntimeError("TOKEN123 /private")
    assert monitor.receipt()["weights_revision_established"] is False
    assert "TOKEN123" not in json.dumps(monitor.receipt())
    assert_restored(fixture)


@pytest.mark.parametrize("mode", ["no_load", "double_resolution", "double_load", "load_first"])
def test_partial_duplicate_and_out_of_order_observation_cannot_pass(fixture, mode):
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError), monitor:
        if mode == "load_first":
            execute(fixture)
        else:
            resolve(fixture)
            if mode == "double_resolution":
                resolve(fixture)
            elif mode == "double_load":
                execute(fixture)
                execute(fixture)
    assert monitor.receipt()["weights_revision_established"] is False
    assert_restored(fixture)


def test_missing_observation_never_leaves_hooks_attached(fixture):
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError,
                       match="incomplete_checkpoint_loading_observation"), monitor:
        pass
    assert_restored(fixture)


def test_concurrent_observer_is_rejected_without_detaching_outer_observer(fixture):
    outer, inner = observer(fixture), observer(fixture)
    with outer:
        current = fixture.modeling.get_checkpoint_shard_files
        with pytest.raises(provenance.WeightProvenanceError,
                           match="concurrent_checkpoint_observer_forbidden"):
            inner.__enter__()
        assert fixture.modeling.get_checkpoint_shard_files is current
        resolve(fixture)
        execute(fixture)
    assert outer.receipt()["weights_revision_established"] is True
    assert_restored(fixture)


@pytest.mark.parametrize("mode", ["class_name", "class_module", "module_name", "signature"])
def test_unknown_class_module_or_signature_fail_closed(fixture, mode):
    if mode == "class_name":
        fixture.model_class.__name__ = "UnknownModel"
    elif mode == "class_module":
        fixture.model_class.__module__ = "remote_custom_code"
    elif mode == "module_name":
        fixture.modeling.__name__ = "somewhere.else"
    else:
        fixture.modeling.get_checkpoint_shard_files = lambda *_args, **_kwargs: None
    original = fixture.modeling.get_checkpoint_shard_files
    with pytest.raises(provenance.WeightProvenanceError):
        observer(fixture).__enter__()
    assert fixture.modeling.get_checkpoint_shard_files is original
    assert "_load_pretrained_model" not in vars(fixture.model_class)


@pytest.mark.parametrize("mode", ["commit", "missing_commit", "source_sha", "missing_source",
                                  "unknown_policy", "binding"])
def test_authoritative_package_proof_is_not_an_observed_version_label(fixture, monkeypatch, mode):
    if mode in ("commit", "missing_commit"):
        commit = "0" * 40 if mode == "commit" else None
        dist = types.SimpleNamespace(read_text=lambda _: json.dumps({
            "vcs_info": {"commit_id": commit},
        }))
        monkeypatch.setattr(provenance.importlib.metadata, "distribution", lambda _: dist)
    elif mode == "source_sha":
        fixture.policy["source_sha256"][provenance.MODELING_MODULE] = "0" * 64
    elif mode == "missing_source":
        fixture.policy["source_sha256"].pop(provenance.HUB_MODULE)
    elif mode == "unknown_policy":
        fixture.policy["transformers_commit"] = "1" * 40
    else:
        fixture.original_shards.__module__ = "unverified.hook"
    with pytest.raises(provenance.WeightProvenanceError):
        observer(fixture).__enter__()
    assert_restored(fixture)


@pytest.mark.parametrize("buffer_size", [0, -1, True, 16 * 1024 * 1024 + 1])
def test_hash_memory_budget_is_bounded(fixture, buffer_size):
    with pytest.raises(provenance.WeightProvenanceError, match="invalid_hash_buffer_size"):
        observer(fixture, chunk_bytes=buffer_size)


def test_receipt_is_an_independent_copy_not_mutable_internal_pass(fixture):
    monitor = observer(fixture)
    with monitor:
        resolve(fixture)
        execute(fixture)
    receipt = monitor.receipt()
    receipt["weights_revision_established"] = False
    receipt["shards"].clear()
    assert monitor.receipt()["weights_revision_established"] is True
    assert len(monitor.receipt()["shards"]) == 4


def test_same_observer_cannot_be_reused_as_a_new_receipt(fixture):
    monitor = observer(fixture)
    with monitor:
        resolve(fixture)
        execute(fixture)
    assert monitor.receipt()["weights_revision_established"] is True
    with pytest.raises(provenance.WeightProvenanceError, match="observer_reentry_forbidden"):
        monitor.__enter__()
    assert monitor.receipt()["weights_revision_established"] is False
    assert_restored(fixture)


def test_source_policy_requires_actual_function_file_not_only_module_version(fixture):
    code = fixture.original_load.__code__.replace(co_filename="/unverified/replaced_module.py")
    foreign_load = types.FunctionType(
        code, fixture.original_load.__globals__, fixture.original_load.__name__,
        fixture.original_load.__defaults__, fixture.original_load.__closure__,
    )
    foreign_load.__module__ = provenance.MODELING_MODULE
    fixture.base._load_pretrained_model = staticmethod(foreign_load)
    with pytest.raises(provenance.WeightProvenanceError,
                       match="actual_loader_source_binding_mismatch"):
        observer(fixture).__enter__()
    assert_restored(fixture)


@pytest.mark.parametrize("field,value", [
    ("missing_keys", None), ("unexpected_keys", False), ("mismatched_keys", False),
    ("error_msgs", None), ("conversion_errors", False),
])
def test_missing_or_falsy_loading_fields_are_not_success(fixture, field, value):
    setattr(fixture.state["load_info"], field, value)
    monitor = observer(fixture)
    with pytest.raises(provenance.WeightProvenanceError), monitor:
        resolve(fixture)
        execute(fixture)
    assert monitor.receipt()["weights_revision_established"] is False
    assert_restored(fixture)


def test_index_duplicate_keys_are_rejected_even_if_file_digest_is_authorized(fixture):
    payload = fixture.index_path.read_bytes()
    value = json.dumps(fixture.state["metadata"]["weight_map"]).encode()
    payload = b'{"metadata":{},"weight_map":' + value + b',"weight_map":' + value + b'}'
    fixture.index_path.write_bytes(payload)
    index = fixture.manifest["index"]
    index.update(size=len(payload), sha256=hashlib.sha256(payload).hexdigest(), git_blob_sha1=(
        hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
    ))
    with pytest.raises(provenance.WeightProvenanceError,
                       match="duplicate_checkpoint_index_key"), observer(fixture):
        resolve(fixture)
    assert_restored(fixture)


def test_validated_manifest_includes_full_file_metadata_but_no_model_info_secrets(fixture):
    fixture.info["token"] = "NEVER_OUTPUT_TOKEN"
    fixture.info["url"] = "https://secret.invalid/path"
    result = provenance.manifest_from_model_info(
        fixture.info, repo_id=REPO, revision=REVISION,
    )
    assert "NEVER_OUTPUT_TOKEN" not in json.dumps(result)
    assert "https://" not in json.dumps(result)


@pytest.fixture
def wheel_fixture(fixture, monkeypatch):
    """Fake native 5.18 seam; source authority is mocked, file-byte checks are real."""
    data = fixture
    original = data.original_shards

    def get_checkpoint_shard_files(
        pretrained_model_name_or_path, index_filename, cache_dir=None, force_download=False,
        proxies=None, local_files_only=False, token=None, user_agent=None, revision=None,
        subfolder="", tqdm_class=None, **deprecated_kwargs,
    ):
        return original(
            pretrained_model_name_or_path, index_filename, cache_dir, force_download,
            proxies, local_files_only, token, user_agent, revision, subfolder,
            tqdm_class=tqdm_class, **deprecated_kwargs,
        )

    get_checkpoint_shard_files.__module__ = provenance.HUB_MODULE
    data.original_shards = get_checkpoint_shard_files
    data.modeling.get_checkpoint_shard_files = get_checkpoint_shard_files
    data.policy = provenance.official_pypi_518_policy()
    data.distribution = types.SimpleNamespace(version="5.18.0", read_text=lambda _: None)
    monkeypatch.setattr(provenance.importlib.metadata, "distribution", lambda _: data.distribution)
    monkeypatch.setattr(
        provenance, "_source_file_sha",
        lambda module: provenance.PYPI_SOURCE_SHA256[module.__name__],
    )
    return data


def test_official_policy_is_frozen_not_a_version_string():
    policy = provenance.official_pypi_518_policy()
    assert policy["transformers_version"] == "5.18.0"
    assert policy["wheel_size"] == 12_579_646
    assert policy["wheel_sha256"] == (
        "d79e5a515a572ee3deb33eb0d578be47d91e70c75d54cf21bf6eede6edef14a9"
    )
    assert set(policy["source_sha256"]) == provenance.SOURCE_MODULES
    policy["source_sha256"].clear()
    assert len(provenance.official_pypi_518_policy()["source_sha256"]) == 5


def test_pypi_native_signature_without_commit_metadata_establishes_files(wheel_fixture):
    data = wheel_fixture
    model = data.model_class()
    model.config = types.SimpleNamespace()
    with observer(data) as monitor:
        result = resolve(data, token="NEVER_OUTPUT_TOKEN", test_extra=17)
        assert result is data.state["resolve_return"]
        returned = data.model_class._load_pretrained_model(
            model, None, data.state["paths"], data.load_config,
        )
        assert returned is data.state["load_return"]
    receipt = monitor.receipt()
    assert receipt["weights_revision_established"] is True
    assert receipt["native_loader_signature_variant"] == "pypi_5_18_0"
    assert receipt["source_proof"]["transformers_commit"] is None
    assert receipt["source_proof"]["transformers_version"] == "5.18.0"
    assert receipt["source_proof"]["transitive_dependencies_verified"] is False
    assert not hasattr(model.config, "_commit_hash")
    assert "NEVER_OUTPUT_TOKEN" not in json.dumps(receipt)
    assert_restored(data)


def test_pypi_without_policy_is_observation_not_revision_proof(wheel_fixture):
    monitor = observer(wheel_fixture, verified=False)
    with monitor:
        resolve(wheel_fixture)
        execute(wheel_fixture)
    assert monitor.receipt()["weights_revision_established"] is False
    assert monitor.receipt()["native_loader_signature_variant"] == "pypi_5_18_0"
    assert_restored(wheel_fixture)


@pytest.mark.parametrize("mode", [
    "version", "version_missing", "direct_url", "vcs", "wheel_sha", "wheel_size",
    "source_sha", "extra_policy", "binding", "old_signature",
])
def test_pypi_policy_fail_closed_for_wrong_package_or_seam(wheel_fixture, monkeypatch, mode):
    data = wheel_fixture
    if mode == "version":
        data.distribution.version = "5.18.1"
    elif mode == "version_missing":
        del data.distribution.version
    elif mode == "direct_url":
        data.distribution.read_text = lambda _: '{"url":"https://private/?token=SECRET"}'
    elif mode == "vcs":
        data.distribution.read_text = lambda _: json.dumps({
            "vcs_info": {"commit_id": provenance.SUPPORTED_TRANSFORMERS_COMMIT},
        })
    elif mode == "wheel_sha":
        data.policy["wheel_sha256"] = "0" * 64
    elif mode == "wheel_size":
        data.policy["wheel_size"] -= 1
    elif mode == "source_sha":
        monkeypatch.setattr(provenance, "_source_file_sha", lambda _: "0" * 64)
    elif mode == "extra_policy":
        data.policy["token"] = "SECRET"
    elif mode == "binding":
        data.original_load.__module__ = "unknown.loading"
    else:
        signature = inspect.signature(data.original_shards)
        params = list(signature.parameters.values())
        params.insert(-2, inspect.Parameter(
            "_commit_hash", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None,
        ))
        data.original_shards.__signature__ = signature.replace(parameters=params)
    monitor = observer(data)
    with pytest.raises(provenance.WeightProvenanceError):
        monitor.__enter__()
    assert monitor.receipt()["weights_revision_established"] is False
    assert "SECRET" not in json.dumps(monitor.receipt())
    assert_restored(data)


@pytest.fixture
def wheel_bytes_fixture(monkeypatch):
    """A tiny zip exercises verification, without fetching/installing a real wheel."""
    bodies = {name: f"# {name}\n".encode() for name in provenance.SOURCE_MODULES}

    def payload_for(bodies):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for name, body in sorted(bodies.items()):
                archive.writestr(name.replace(".", "/") + ".py", body)
        return stream.getvalue()

    payload = payload_for(bodies)
    monkeypatch.setattr(provenance, "PYPI_WHEEL_SIZE", len(payload))
    monkeypatch.setattr(provenance, "PYPI_WHEEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(provenance, "PYPI_SOURCE_SHA256", {
        name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()
    })
    metadata = {"info": {"version": "5.18.0"}, "urls": [{
        "filename": provenance.PYPI_WHEEL_FILENAME, "size": len(payload),
        "digests": {"sha256": hashlib.sha256(payload).hexdigest()},
        "yanked": False, "packagetype": "bdist_wheel",
        "url": "https://private.invalid/?token=SECRET",
    }]}
    return types.SimpleNamespace(
        payload=payload, metadata=metadata, bodies=bodies, payload_for=payload_for,
    )


def test_pypi_wheel_verification_never_executes_or_returns_url(wheel_bytes_fixture):
    data = wheel_bytes_fixture
    result = provenance.policy_from_pypi_wheel(data.metadata, data.payload)
    assert result == provenance.official_pypi_518_policy()
    assert "SECRET" not in json.dumps(result)
    assert "url" not in json.dumps(result)


@pytest.mark.parametrize("mode", [
    "version", "duplicate", "missing", "size_bool", "sha", "yanked", "package_type",
    "bytes", "bytearray", "source_bytes", "source_missing", "source_duplicate", "not_zip",
])
def test_wheel_authority_rejects_tampered_metadata_or_bytes(
    wheel_bytes_fixture, monkeypatch, mode,
):
    data = wheel_bytes_fixture
    metadata, payload = copy.deepcopy(data.metadata), data.payload
    row = metadata["urls"][0]
    if mode == "version":
        metadata["info"]["version"] = "5.18.1"
    elif mode == "duplicate":
        metadata["urls"].append(copy.deepcopy(row))
    elif mode == "missing":
        metadata["urls"] = []
    elif mode == "size_bool":
        row["size"] = True
    elif mode == "sha":
        row["digests"]["sha256"] = "0" * 64
    elif mode == "yanked":
        row["yanked"] = True
    elif mode == "package_type":
        row["packagetype"] = "sdist"
    elif mode == "bytes":
        payload = b"bad" + payload[3:]
    elif mode == "bytearray":
        payload = bytearray(payload)
    else:
        bodies = dict(data.bodies)
        if mode == "source_bytes":
            bodies[provenance.HUB_MODULE] = b"# different bytes\n"
            payload = data.payload_for(bodies)
        elif mode == "source_missing":
            del bodies[provenance.HUB_MODULE]
            payload = data.payload_for(bodies)
        elif mode == "source_duplicate":
            stream = io.BytesIO(payload)
            with zipfile.ZipFile(stream, "a") as archive:
                with pytest.warns(UserWarning, match="Duplicate"):
                    archive.writestr("transformers/utils/hub.py", bodies[provenance.HUB_MODULE])
            payload = stream.getvalue()
        else:
            payload = b"not a zip"
        # Authorize container bytes for this unit test: source members must STILL match.
        monkeypatch.setattr(provenance, "PYPI_WHEEL_SIZE", len(payload))
        monkeypatch.setattr(provenance, "PYPI_WHEEL_SHA256", hashlib.sha256(payload).hexdigest())
        row.update(size=len(payload), digests={"sha256": hashlib.sha256(payload).hexdigest()})
    with pytest.raises(provenance.WeightProvenanceError) as error:
        provenance.policy_from_pypi_wheel(metadata, payload)
    assert "SECRET" not in str(error.value)
