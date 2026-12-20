"""Observe and verify pinned HF checkpoint bytes without changing model computation.

This helper supports only the native Qwen3.5/B70 and official PyPI 5.18.0 seams.
It never performs inference, changes tensors, repairs commit metadata, installs
packages, or prints cache paths. A source-policy-free receipt is deliberately
NOT sufficient to establish the revision of weights loaded into the model.
The observer temporarily replaces two Python call boundaries in its own
process, passes through their arguments/results, and restores both in finally.
Do not use it concurrently with another model load in the same process.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import json
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SUPPORTED_TRANSFORMERS_COMMIT = "b70d02fc724d04c916832ca4ead03ff05e8fb1ee"
SUPPORTED_PYPI_VERSION = "5.18.0"
PYPI_WHEEL_FILENAME = "transformers-5.18.0-py3-none-any.whl"
PYPI_WHEEL_SIZE = 12_579_646
PYPI_WHEEL_SHA256 = "d79e5a515a572ee3deb33eb0d578be47d91e70c75d54cf21bf6eede6edef14a9"
MODEL_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"
MODEL_CLASS = "Qwen3_5ForConditionalGeneration"
MODELING_MODULE = "transformers.modeling_utils"
HUB_MODULE = "transformers.utils.hub"
SOURCE_MODULES = frozenset((
    MODEL_MODULE, MODELING_MODULE, HUB_MODULE,
    "transformers.configuration_utils", "transformers.models.auto.auto_factory",
))
PYPI_SOURCE_SHA256 = {
    MODELING_MODULE: "3b615a8d21cbbf8e4193422db7d168b4567ad25688aa585ffe440bd6cb128ba3",
    HUB_MODULE: "30e2df23859fab4d0da05e68a2e14790dc8a076e93d67005ec3148ad4377ac3e",
    "transformers.configuration_utils":
        "d2a79a113f041bdb58b4cb1c4b95442dcfd943851e21be69209f2b3f0f105138",
    "transformers.models.auto.auto_factory":
        "e3dfc3e7bc858498cf61ef58b3240f57e3490e785a160281f5a8b3ab20966f76",
    MODEL_MODULE: "d0c8561d91e31e50d9a57b74196c5a7ad023e42ebe9f84004d0a535310879939",
}
_SHARD_PARAMETERS = (
    "pretrained_model_name_or_path", "index_filename", "cache_dir", "force_download",
    "proxies", "local_files_only", "token", "user_agent", "revision", "subfolder",
    "_commit_hash", "tqdm_class", "deprecated_kwargs",
)
_PYPI_SHARD_PARAMETERS = tuple(name for name in _SHARD_PARAMETERS if name != "_commit_hash")
_LOAD_PARAMETERS = ("model", "state_dict", "checkpoint_files", "load_config", "expected_keys")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_FILENAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}\Z")
_TENSOR_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,250}\Z")


class WeightProvenanceError(ValueError):
    """An allowlisted reason code, never a path, credential, or exception message."""

    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(reason: str):
    raise WeightProvenanceError(reason)


def _value(obj: Any, name: str, default=None):
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _filename(value):
    if (not isinstance(value, str) or not _FILENAME.fullmatch(value)
            or ".." in value or value in (".", "..")):
        _fail("invalid_checkpoint_filename")
    return value


def _size(value):
    if type(value) is not int or value <= 0:
        _fail("invalid_checkpoint_size")
    return value


def _digest(value, *, git=False):
    if not isinstance(value, str) or not (_COMMIT if git else _SHA256).fullmatch(value):
        _fail("invalid_checkpoint_digest")
    return value


def manifest_from_model_info(
    info, *, repo_id: str, revision: str, index_filename="model.safetensors.index.json",
    expected_shard_count=4, expected_index_sha256: str | None = None,
) -> dict:
    """Sanitize official model_info(files_metadata=True), without trusting filenames as hashes.

    The caller should freeze the returned manifest BEFORE model loading. A full
    40-hex revision is mandatory; branches, cached `refs/main`, and guessed LFS
    digests are forbidden. A non-LFS index is bound by its Git blob SHA1, with an
    optional independently frozen SHA256 in addition.
    """
    if (not isinstance(repo_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id)):
        _fail("invalid_repo_id")
    _digest(revision, git=True)
    if _value(info, "id", _value(info, "modelId")) != repo_id:
        _fail("model_info_repo_mismatch")
    if _value(info, "sha") != revision:
        _fail("model_info_revision_mismatch")
    if type(expected_shard_count) is not int or expected_shard_count <= 0:
        _fail("invalid_expected_shard_count")
    _filename(index_filename)
    if expected_index_sha256 is not None:
        _digest(expected_index_sha256)
    siblings = _value(info, "siblings")
    if not isinstance(siblings, (list, tuple)):
        _fail("model_info_files_metadata_missing")
    seen, selected = set(), {}
    for row in siblings:
        name = _value(row, "rfilename")
        if not isinstance(name, str):
            _fail("model_info_filename_missing")
        if name in seen:
            _fail("duplicate_model_info_filename")
        seen.add(name)
        if name == index_filename or name.endswith(".safetensors"):
            _filename(name)
            selected[name] = row
    index_row = selected.pop(index_filename, None)
    if index_row is None:
        _fail("checkpoint_index_missing")
    if len(selected) != expected_shard_count:
        _fail("checkpoint_shard_count_mismatch")
    index = {
        "filename": index_filename, "size": _size(_value(index_row, "size")),
        "git_blob_sha1": _digest(
            _value(index_row, "blob_id", _value(index_row, "blobId")), git=True,
        ),
        "sha256": expected_index_sha256,
    }
    shards = []
    for name, row in sorted(selected.items()):
        lfs = _value(row, "lfs")
        if lfs is None:
            _fail("checkpoint_lfs_metadata_missing")
        size = _size(_value(row, "size"))
        if _value(lfs, "size") != size or type(_value(lfs, "size")) is not int:
            _fail("checkpoint_lfs_size_mismatch")
        shards.append({
            "filename": name, "size": size,
            "sha256": _digest(_value(lfs, "sha256", _value(lfs, "oid"))),
        })
    return {
        "schema_version": 1, "repo_id": repo_id, "revision": revision,
        "authority": "hf_model_info_full_revision_files_metadata",
        "index": index, "shards": shards, "n_shards": len(shards),
        "total_shard_bytes": sum(s["size"] for s in shards),
    }


def fetch_pinned_weight_manifest(*, repo_id, revision, model_info=None, **kwargs):
    """Only a metadata GET when explicitly called; never download checkpoint bytes."""
    _digest(revision, git=True)
    if model_info is None:
        from huggingface_hub import HfApi

        model_info = HfApi().model_info
    info = model_info(repo_id=repo_id, revision=revision, files_metadata=True, timeout=15)
    return manifest_from_model_info(info, repo_id=repo_id, revision=revision, **kwargs)


def _validated_manifest(manifest):
    if not isinstance(manifest, Mapping) or set(manifest) != {
        "schema_version", "repo_id", "revision", "authority", "index", "shards",
        "n_shards", "total_shard_bytes",
    }:
        _fail("invalid_frozen_manifest")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        _fail("invalid_frozen_manifest")
    if manifest["authority"] != "hf_model_info_full_revision_files_metadata":
        _fail("invalid_frozen_manifest_authority")
    index, shards = manifest["index"], manifest["shards"]
    if not isinstance(index, Mapping) or set(index) != {
        "filename", "size", "git_blob_sha1", "sha256",
    } or not isinstance(shards, list):
        _fail("invalid_frozen_manifest")
    siblings = [{
        "rfilename": index["filename"], "size": index["size"],
        "blob_id": index["git_blob_sha1"],
    }]
    for shard in shards:
        if not isinstance(shard, Mapping) or set(shard) != {"filename", "size", "sha256"}:
            _fail("invalid_frozen_manifest")
        siblings.append({"rfilename": shard["filename"], "size": shard["size"],
                         "lfs": {"size": shard["size"], "sha256": shard["sha256"]}})
    rebuilt = manifest_from_model_info(
        {"id": manifest["repo_id"], "sha": manifest["revision"], "siblings": siblings},
        repo_id=manifest["repo_id"], revision=manifest["revision"],
        index_filename=index["filename"], expected_shard_count=manifest["n_shards"],
        expected_index_sha256=index["sha256"],
    )
    if rebuilt != manifest:
        _fail("frozen_manifest_internal_mismatch")
    return rebuilt


def _signature(function, expected, *, shard=False):
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        _fail("unsupported_loader_signature")
    parameters = tuple(signature.parameters.values())
    if tuple(p.name for p in parameters) != expected:
        _fail("unsupported_loader_signature")
    for parameter in parameters[:-1] if shard else parameters:
        if parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
            _fail("unsupported_loader_signature")
    if shard:
        if parameters[-1].kind is not inspect.Parameter.VAR_KEYWORD:
            _fail("unsupported_loader_signature")
    elif parameters[-1].default is not None:
        _fail("unsupported_loader_signature")
    return signature


def _stat(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate_checkpoint_index_key")
        result[key] = value
    return result


def official_pypi_518_policy() -> dict:
    """Frozen authority, checked against PyPI JSON and the wheel bytes (2026-10-06).

    No download or installation occurs here. This authorizes only five native
    source files, not all transitive dependencies or a fabricated Git commit.
    """
    return {
        "authority": "pypi_release_wheel", "transformers_version": SUPPORTED_PYPI_VERSION,
        "wheel_filename": PYPI_WHEEL_FILENAME, "wheel_size": PYPI_WHEEL_SIZE,
        "wheel_sha256": PYPI_WHEEL_SHA256, "source_sha256": dict(PYPI_SOURCE_SHA256),
    }


def policy_from_pypi_wheel(metadata, wheel_bytes: bytes) -> dict:
    """Verify caller-fetched official release JSON and wheel in memory; never execute it.

    The caller controls a read-only GET. Neither arbitrary metadata nor a
    different wheel hash can become a new trusted package policy through this
    function. Wheel paths and download URLs are never returned or recorded.
    """
    if (not isinstance(metadata, Mapping) or not isinstance(metadata.get("info"), Mapping)
            or metadata["info"].get("version") != SUPPORTED_PYPI_VERSION
            or not isinstance(metadata.get("urls"), list)):
        _fail("unsupported_pypi_release_metadata")
    matching = [row for row in metadata["urls"] if isinstance(row, Mapping)
                and row.get("filename") == PYPI_WHEEL_FILENAME]
    if len(matching) != 1:
        _fail("pypi_wheel_inventory_mismatch")
    row = matching[0]
    if (row.get("packagetype") != "bdist_wheel" or row.get("yanked") is not False
            or type(row.get("size")) is not int or row["size"] != PYPI_WHEEL_SIZE
            or not isinstance(row.get("digests"), Mapping)
            or row["digests"].get("sha256") != PYPI_WHEEL_SHA256):
        _fail("pypi_wheel_metadata_mismatch")
    if (not isinstance(wheel_bytes, bytes) or len(wheel_bytes) != PYPI_WHEEL_SIZE
            or hashlib.sha256(wheel_bytes).hexdigest() != PYPI_WHEEL_SHA256):
        _fail("pypi_wheel_bytes_mismatch")
    try:
        with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as archive:
            names = archive.namelist()
            for name, expected in PYPI_SOURCE_SHA256.items():
                member = name.replace(".", "/") + ".py"
                if names.count(member) != 1:
                    _fail("pypi_wheel_source_inventory_mismatch")
                if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                    _fail("pypi_wheel_source_sha256_mismatch")
    except WeightProvenanceError:
        raise
    except Exception:
        raise WeightProvenanceError("pypi_wheel_source_proof_unavailable") from None
    return official_pypi_518_policy()


def _source_file_sha(module):
    return hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()


def verify_package_sources(policy, *, source_modules=None) -> dict:
    """Require exact native hashes AND either pinned VCS or official wheel authority.

    Policy interface: {transformers_commit: B70_SHA,
    source_sha256: {canonical_module_name: independently_expected_sha256}}.
    PyPI 5.18.0 uses ``official_pypi_518_policy()``. Its absent VCS metadata is
    recorded as None, never substituted with a requested model/package commit.
    No policy means an explicitly unverified observation, not a permissive pass.
    """
    if policy is None:
        return {"verified": False, "reason": "authoritative_source_policy_not_supplied"}
    vcs_policy = isinstance(policy, Mapping) and set(policy) == {
        "transformers_commit", "source_sha256",
    } and policy["transformers_commit"] == SUPPORTED_TRANSFORMERS_COMMIT
    wheel_policy = isinstance(policy, Mapping) and dict(policy) == official_pypi_518_policy()
    if (not (vcs_policy or wheel_policy)
            or not isinstance(policy["source_sha256"], Mapping)
            or set(policy["source_sha256"]) != SOURCE_MODULES):
        _fail("unsupported_package_source_policy")
    for digest in policy["source_sha256"].values():
        _digest(digest)
    try:
        distribution = importlib.metadata.distribution("transformers")
        text = distribution.read_text("direct_url.json")
        raw = json.loads(text) if text else {}
        actual_commit = raw.get("vcs_info", {}).get("commit_id")
        actual_version = getattr(distribution, "version", None)
        if vcs_policy and actual_commit != policy["transformers_commit"]:
            _fail("installed_transformers_commit_unverified")
        if wheel_policy and actual_version != SUPPORTED_PYPI_VERSION:
            _fail("installed_transformers_version_mismatch")
        if wheel_policy and text is not None:
            _fail("installed_transformers_wheel_origin_unverified")
        files = {}
        for name in sorted(SOURCE_MODULES):
            module = (
                source_modules[name] if source_modules is not None
                else importlib.import_module(name)
            )
            if getattr(module, "__name__", None) != name:
                _fail("package_source_module_mismatch")
            actual_sha = _source_file_sha(module)
            if actual_sha != policy["source_sha256"][name]:
                _fail("package_source_sha256_mismatch")
            files[name] = actual_sha
    except WeightProvenanceError:
        raise
    except Exception:
        raise WeightProvenanceError("package_source_proof_unavailable") from None
    return {
        "verified": True, "transformers_commit": actual_commit,
        "transformers_version": actual_version, "source_sha256": files,
        "authority": "pypi_release_wheel" if wheel_policy else "installed_vcs_commit",
        "wheel_sha256": PYPI_WHEEL_SHA256 if wheel_policy else None,
        "source_scope": "five_native_modules_and_actual_loading_seam_binding",
        "transitive_dependencies_verified": False,
    }


class PinnedWeightObserver:
    """Scoped, sequential native-loader observer; no generation or tensor operations.

    Instantiate with the actual ``transformers.modeling_utils`` module and
    native Qwen3_5ForConditionalGeneration class. Its inherited static loading
    seam is restored as an inherited attribute, not left as a new override.
    ``ignored_unexpected_keys`` is an exact explicit key list (e.g. the frozen
    15 MTP keys), not a regex and not an implicit blanket exception.
    """

    def __init__(
        self, manifest, *, modeling_module, model_class, package_policy=None,
        source_modules=None, ignored_unexpected_keys=(), chunk_bytes=2 * 1024 * 1024,
    ):
        self.manifest = _validated_manifest(manifest)
        self.module, self.model_class = modeling_module, model_class
        self.policy, self.source_modules = package_policy, source_modules
        if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 16 * 1024 * 1024:
            _fail("invalid_hash_buffer_size")
        self.chunk_bytes = chunk_bytes
        self.allowed_unexpected = self._keys(ignored_unexpected_keys)
        if len(self.allowed_unexpected) != len(tuple(ignored_unexpected_keys)):
            _fail("duplicate_allowed_unexpected_key")
        if any(not key.startswith("mtp.") for key in self.allowed_unexpected):
            _fail("unsupported_unexpected_key_exception")
        self._receipt = {
            "schema_version": 1, "repo_id": self.manifest["repo_id"],
            "requested_revision": self.manifest["revision"],
            "manifest_sha256": hashlib.sha256(json.dumps(
                self.manifest, sort_keys=True, separators=(",", ":"),
            ).encode()).hexdigest(),
            "source_proof": {"verified": False}, "resolution_calls": 0, "load_calls": 0,
            "actual_loading_seam_binding_verified": False,
            "index": None, "shards": [], "actual_consumed_files_exact": False,
            "loading_policy_passed": False, "file_stats_unchanged_after_load": False,
            "observer_restored": False, "weights_revision_established": False,
            "failure_reason": None, "forward_calls": 0, "generation_calls": 0,
            "weight_cast_calls": 0, "scientific_pass": False,
        }
        self._paths, self._stats, self._weight_map = None, {}, None
        self._entered = False
        self._original_shards = self._original_descriptor = None
        self._class_had_own_descriptor = False

    @staticmethod
    def _keys(values):
        if not isinstance(values, (list, tuple, set, frozenset)):
            _fail("invalid_loading_key_collection")
        if any(not isinstance(key, str) or not _TENSOR_KEY.fullmatch(key) for key in values):
            _fail("invalid_loading_tensor_key")
        return set(values)

    def _checkpoint_path(self, value, filename):
        if not isinstance(value, (str, Path)):
            _fail("invalid_checkpoint_path_type")
        path = Path(value).absolute()
        if path.name != filename:
            _fail("checkpoint_filename_mismatch")
        parts = path.parts
        if len(parts) < 4 or parts[-3] != "snapshots" or parts[-2] != self.manifest["revision"]:
            _fail("checkpoint_snapshot_revision_mismatch")
        expected_repo = "models--" + self.manifest["repo_id"].replace("/", "--")
        if path.parent.parent.parent.name != expected_repo:
            _fail("checkpoint_snapshot_repo_mismatch")
        cache_root = path.parent.parent.parent.parent
        if not path.is_file() or not path.resolve().is_relative_to(cache_root.resolve()):
            _fail("checkpoint_file_missing_or_outside_cache")
        return path

    def _hash_file(self, path, expected, *, index=False):
        before = _stat(path)
        if before[2] != expected["size"]:
            _fail("checkpoint_size_mismatch")
        digest = hashlib.sha256()
        git = hashlib.sha1(b"blob " + str(before[2]).encode() + b"\0") if index else None
        with path.open("rb") as stream:
            while chunk := stream.read(self.chunk_bytes):
                digest.update(chunk)
                if git is not None:
                    git.update(chunk)
        after = _stat(path)
        if before != after:
            _fail("checkpoint_changed_during_hash")
        actual_sha = digest.hexdigest()
        if expected["sha256"] is not None and actual_sha != expected["sha256"]:
            _fail("checkpoint_sha256_mismatch")
        if git is not None and git.hexdigest() != expected["git_blob_sha1"]:
            _fail("checkpoint_index_git_blob_mismatch")
        self._stats[path] = after
        return {"filename": path.name, "snapshot_revision": self.manifest["revision"],
                "size": after[2], "sha256": actual_sha, "verified": True,
                **({"git_blob_sha1": git.hexdigest()} if git is not None else {})}

    def _observe_resolution(self, original, signature, args, kwargs):
        self._receipt["resolution_calls"] += 1
        if self._receipt["resolution_calls"] != 1 or self._receipt["load_calls"]:
            _fail("unexpected_checkpoint_resolution_count_or_order")
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        if (arguments["pretrained_model_name_or_path"] != self.manifest["repo_id"]
                or arguments["revision"] != self.manifest["revision"]
                or arguments.get("_commit_hash") not in (None, self.manifest["revision"])
                or arguments["subfolder"] != ""):
            _fail("checkpoint_resolution_request_mismatch")
        expected = self.manifest["index"]
        path = self._checkpoint_path(arguments["index_filename"], expected["filename"])
        self._receipt["index"] = self._hash_file(path, expected, index=True)
        if expected["size"] > 2 * 1024 * 1024:
            _fail("unsupported_checkpoint_index_size")
        payload = json.loads(path.read_bytes(), object_pairs_hook=_unique_json)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            _fail("invalid_checkpoint_index_weight_map")
        self._keys(list(weight_map))
        names = sorted(set(weight_map.values()))
        if names != [row["filename"] for row in self.manifest["shards"]]:
            _fail("checkpoint_index_manifest_shards_mismatch")
        self._weight_map = weight_map
        result = original(*args, **kwargs)
        if (not isinstance(result, tuple) or len(result) != 2
                or not isinstance(result[0], list) or not isinstance(result[1], Mapping)):
            _fail("unsupported_checkpoint_resolution_result")
        paths, metadata = result
        if (len(paths) != self.manifest["n_shards"]
                or metadata.get("weight_map") != weight_map
                or metadata.get("all_checkpoint_keys") != list(weight_map)):
            _fail("checkpoint_resolution_metadata_mismatch")
        actual_paths = []
        for value, shard in zip(paths, self.manifest["shards"], strict=True):
            actual_path = self._checkpoint_path(value, shard["filename"])
            if actual_path in actual_paths:
                _fail("duplicate_resolved_checkpoint_path")
            actual_paths.append(actual_path)
            self._receipt["shards"].append(self._hash_file(actual_path, shard))
        self._paths = actual_paths
        return result

    def _observe_load(self, original, signature, args, kwargs):
        self._receipt["load_calls"] += 1
        if self._receipt["load_calls"] != 1 or self._paths is None:
            _fail("unexpected_checkpoint_load_count_or_order")
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        if type(values["model"]) is not self.model_class or values["state_dict"] is not None:
            _fail("unsupported_model_or_state_dict_loading")
        paths = values["checkpoint_files"]
        if not isinstance(paths, list) or [Path(p).absolute() for p in paths] != self._paths:
            _fail("actual_loaded_checkpoint_files_mismatch")
        load_config = values["load_config"]
        download = _value(load_config, "download_kwargs")
        if (not isinstance(download, Mapping)
                or download.get("revision") != self.manifest["revision"]
                or _value(load_config, "pretrained_model_name_or_path") != self.manifest["repo_id"]
                or _value(load_config, "hf_quantizer") is not None
                or _value(load_config, "is_quantized") is not False
                or _value(load_config, "ignore_mismatched_sizes") is not False
                or _value(load_config, "weights_only") is not True):
            _fail("unsupported_actual_load_policy")
        self._unchanged()
        self._receipt["actual_consumed_files_exact"] = True
        result = original(*args, **kwargs)
        if not isinstance(result, tuple) or len(result) != 2:
            _fail("unsupported_checkpoint_load_result")
        loading_info = result[0]
        missing = self._keys(_value(loading_info, "missing_keys"))
        unexpected = self._keys(_value(loading_info, "unexpected_keys"))
        mismatched = _value(loading_info, "mismatched_keys")
        errors = _value(loading_info, "error_msgs")
        conversions = _value(loading_info, "conversion_errors")
        if (not isinstance(mismatched, (list, tuple, set, frozenset))
                or not isinstance(errors, (list, tuple)) or not isinstance(conversions, Mapping)):
            _fail("unsupported_loading_info_schema")
        self._receipt["loading_info"] = {
            "missing_keys": sorted(missing), "unexpected_keys": sorted(unexpected),
            "allowed_unexpected_keys": sorted(self.allowed_unexpected),
            "mismatched_count": len(mismatched), "error_count": len(errors),
            "conversion_error_count": len(conversions),
        }
        if (missing or mismatched or errors or conversions
                or not unexpected.issubset(self.allowed_unexpected)
                or not self.allowed_unexpected.issubset(self._weight_map)):
            _fail("checkpoint_loading_policy_failed")
        self._receipt["loading_policy_passed"] = True
        self._unchanged()
        self._receipt["file_stats_unchanged_after_load"] = True
        return result

    def _unchanged(self):
        if any(_stat(path) != fingerprint for path, fingerprint in self._stats.items()):
            _fail("verified_checkpoint_changed_before_or_after_load")

    def __enter__(self):
        if self._entered:
            self._receipt["failure_reason"] = "observer_reentry_forbidden"
            self._receipt["weights_revision_established"] = False
            _fail("observer_reentry_forbidden")
        self._entered = True
        try:
            if (getattr(self.module, "__name__", None) != MODELING_MODULE
                    or not isinstance(self.model_class, type)
                    or self.model_class.__module__ != MODEL_MODULE
                    or self.model_class.__name__ != MODEL_CLASS):
                _fail("unsupported_native_model_class_or_module")
            self._receipt["source_proof"] = verify_package_sources(
                self.policy, source_modules=self.source_modules,
            )
            self._original_shards = self.module.get_checkpoint_shard_files
            if getattr(self._original_shards, "_pinned_weight_provenance_observer", False):
                _fail("concurrent_checkpoint_observer_forbidden")
            source_proof = self._receipt["source_proof"]
            if source_proof.get("authority") == "pypi_release_wheel":
                shard_signature = _signature(
                    self._original_shards, _PYPI_SHARD_PARAMETERS, shard=True,
                )
            elif source_proof["verified"]:
                shard_signature = _signature(self._original_shards, _SHARD_PARAMETERS, shard=True)
            else:
                try:
                    shard_signature = _signature(
                        self._original_shards, _SHARD_PARAMETERS, shard=True,
                    )
                except WeightProvenanceError:
                    shard_signature = _signature(
                        self._original_shards, _PYPI_SHARD_PARAMETERS, shard=True,
                    )
            self._receipt["native_loader_signature_variant"] = (
                "pypi_5_18_0" if "_commit_hash" not in shard_signature.parameters else "vcs_b70"
            )
            descriptor = inspect.getattr_static(self.model_class, "_load_pretrained_model")
            if not isinstance(descriptor, staticmethod):
                _fail("unsupported_native_load_descriptor")
            original_load = descriptor.__func__
            load_signature = _signature(original_load, _LOAD_PARAMETERS)
            if self._receipt["source_proof"]["verified"]:
                modules = self.source_modules
                if modules is None:
                    modules = {name: importlib.import_module(name) for name in SOURCE_MODULES}
                for obj, source_name in (
                    (self._original_shards, HUB_MODULE), (original_load, MODELING_MODULE),
                    (self.model_class, MODEL_MODULE),
                ):
                    if (getattr(obj, "__module__", None) != source_name
                            or Path(inspect.getfile(obj)).resolve()
                            != Path(inspect.getfile(modules[source_name])).resolve()):
                        _fail("actual_loader_source_binding_mismatch")
                self._receipt["actual_loading_seam_binding_verified"] = True
            self._class_had_own_descriptor = "_load_pretrained_model" in vars(self.model_class)
            self._original_descriptor = descriptor

            @functools.wraps(self._original_shards)
            def observe_shards(*args, **kwargs):
                return self._guard(self._observe_resolution, self._original_shards,
                                   shard_signature, args, kwargs)

            @functools.wraps(original_load)
            def observe_load(*args, **kwargs):
                return self._guard(self._observe_load, original_load, load_signature, args, kwargs)

            observe_shards._pinned_weight_provenance_observer = True
            self.module.get_checkpoint_shard_files = observe_shards
            self.model_class._load_pretrained_model = staticmethod(observe_load)
            return self
        except Exception as error:
            self._receipt["failure_reason"] = (
                error.reason_code if isinstance(error, WeightProvenanceError)
                else "loader_observer_initialization_failed"
            )
            self._restore()
            if isinstance(error, WeightProvenanceError):
                raise
            raise WeightProvenanceError("loader_observer_initialization_failed") from None

    def _guard(self, function, *args):
        try:
            return function(*args)
        except Exception as error:
            reason = (
                error.reason_code if isinstance(error, WeightProvenanceError)
                else "loader_observation_failed"
            )
            self._receipt["failure_reason"] = reason
            if isinstance(error, WeightProvenanceError):
                raise
            raise WeightProvenanceError(reason) from None

    def _restore(self):
        if self._original_shards is not None:
            self.module.get_checkpoint_shard_files = self._original_shards
        if self._original_descriptor is not None:
            if self._class_had_own_descriptor:
                self.model_class._load_pretrained_model = self._original_descriptor
            elif "_load_pretrained_model" in vars(self.model_class):
                delattr(self.model_class, "_load_pretrained_model")
        self._receipt["observer_restored"] = (
            self._original_shards is not None
            and self.module.get_checkpoint_shard_files is self._original_shards
            and self._original_descriptor is not None
            and inspect.getattr_static(self.model_class, "_load_pretrained_model")
            is self._original_descriptor
        )

    def __exit__(self, kind, error, traceback):
        if error is not None and self._receipt["failure_reason"] is None:
            self._receipt["failure_reason"] = (
                error.reason_code if isinstance(error, WeightProvenanceError)
                else "caller_loader_failed"
            )
        try:
            if error is None:
                if self._receipt["resolution_calls"] != 1 or self._receipt["load_calls"] != 1:
                    _fail("incomplete_checkpoint_loading_observation")
                self._unchanged()
        except Exception as validation_error:
            self._receipt["failure_reason"] = (
                validation_error.reason_code if isinstance(validation_error, WeightProvenanceError)
                else "loader_final_validation_failed"
            )
            raise WeightProvenanceError(self._receipt["failure_reason"]) from None
        finally:
            self._restore()
            self._receipt["weights_revision_established"] = bool(
                error is None and self._receipt["failure_reason"] is None
                and self._receipt["source_proof"]["verified"]
                and self._receipt["actual_consumed_files_exact"]
                and self._receipt["loading_policy_passed"]
                and self._receipt["file_stats_unchanged_after_load"]
                and self._receipt["observer_restored"]
            )
        return False

    def receipt(self):
        """Safe JSON payload. No local paths, raw exception text, URLs or tokens."""
        return copy.deepcopy(self._receipt)
