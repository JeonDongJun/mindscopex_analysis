"""CPU-only official pinned SAE metadata verification; never load tensor data.

The default command is read-only and prints a manifest. It fetches the public
HF metadata, config, README, and only the first 4096 bytes of each checkpoint.
Publishing this manifest does not authorize a full download, feature fit or edit.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import io
import json
import math
import pickle
import pickletools
import re
import struct
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
REVISION = "13d4221569f7ca5d3c1e605e3e3dc95117e4807c"
MODEL = "Qwen/Qwen3.5-27B"
LAYERS = (47, 55, 63)
PREFIX_BYTES = 4096
FILE_BYTES = 3355793787
EXPECTED_FILE_SHA = {
    47: "f4a60172d5e78c9eb0976851154b12faf84d550a4bb54862f41496b7deca187f",
    55: "4ae6b9621e8cb28b3a4f3c0f7849c40d936026f083604370fc7de1d22565c427",
    63: "d8a7ebc708259b87af5177c187f0f3ff16b2e639e1050939677a5c743c1912eb",
}
SHAPES = {
    "W_enc": [81920, 5120],
    "W_dec": [5120, 81920],
    "b_enc": [81920],
    "b_dec": [5120],
}
STRIDES = {"W_enc": [1, 81920], "W_dec": [81920, 1], "b_enc": [1], "b_dec": [1]}
OFFICIAL_CONFIG = {
    "model_type": "topk_sae",
    "hf_repo_id": REPO,
    "base_model": MODEL,
    "d_model": 5120,
    "d_sae": 81920,
    "k": 50,
    "num_layers": 64,
    "layers": list(range(64)),
    "hook_point": "resid_post",
    "dtype": "float32",
}
ALLOWED_OPS = {
    "PROTO",
    "EMPTY_DICT",
    "BINPUT",
    "MARK",
    "BINUNICODE",
    "GLOBAL",
    "BININT",
    "BININT1",
    "BININT2",
    "TUPLE",
    "BINPERSID",
    "TUPLE1",
    "TUPLE2",
    "NEWFALSE",
    "EMPTY_TUPLE",
    "REDUCE",
    "BINGET",
    "SETITEMS",
    "STOP",
}
ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "experiments/assets/targeted_27b_sae_layer_manifest_20261007.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


class FloatStorageMetadata:
    """Marker, not torch storage; no device, memory allocation or executable code."""


def rebuild_tensor_metadata(storage, offset, size, stride, requires_grad, hooks):
    if not isinstance(storage, dict) or storage.get("dtype") != "float32":
        raise ValueError("Float32_storage_metadata_required")
    if type(offset) is not int or offset != 0 or requires_grad is not False or hooks:
        raise ValueError("Unexpected_tensor_rebuild_metadata")
    if not isinstance(size, tuple) or not isinstance(stride, tuple) or len(size) != len(stride):
        raise ValueError("Shape_and_stride_tuples_required")
    if any(type(v) is not int or v <= 0 for v in (*size, *stride)):
        raise ValueError("Positive_integer_tensor_dimensions_required")
    if math.prod(size) != storage["numel"]:
        raise ValueError("Storage_shape_size_mismatch")
    return {"shape": list(size), "stride": list(stride), "storage_offset": offset, **storage}


class MetadataUnpickler(pickle.Unpickler):
    """Allow only three benign metadata constructors; never import pickle globals."""

    def find_class(self, module, name):
        allowed = {
            ("torch", "FloatStorage"): FloatStorageMetadata,
            ("torch._utils", "_rebuild_tensor_v2"): rebuild_tensor_metadata,
            ("collections", "OrderedDict"): collections.OrderedDict,
        }
        if (module, name) not in allowed:
            raise ValueError("Untrusted_pickle_global_forbidden")
        return allowed[module, name]

    def persistent_load(self, pid):
        if (
            not isinstance(pid, tuple)
            or len(pid) != 5
            or pid[0] != "storage"
            or pid[1] is not FloatStorageMetadata
            or type(pid[2]) is not str
            or not re.fullmatch(r"[0-9]+", pid[2])
            or pid[3] != "cpu"
            or type(pid[4]) is not int
            or pid[4] <= 0
        ):
            raise ValueError("Unexpected_storage_persistent_id")
        return {"dtype": "float32", "storage_key": pid[2], "saved_location": "cpu", "numel": pid[4]}


def parse_checkpoint_prefix(raw, layer):
    if layer not in LAYERS or len(raw) != PREFIX_BYTES or raw[:4] != b"PK\x03\x04":
        raise ValueError("Exact_bounded_checkpoint_prefix_required")
    flags, compression = struct.unpack_from("<HH", raw, 6)
    if flags != 0x0808 or compression != 0:
        raise ValueError("Pinned_uncompressed_ZIP_protocol_required")
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    start = 30 + name_len + extra_len
    name = raw[30 : 30 + name_len].decode("ascii")
    if name != f"layer{layer}.ae/data.pkl" or start >= len(raw):
        raise ValueError("Layer_specific_first_pickle_member_required")
    payload = raw[start:]
    stop = None
    for op, _, pos in pickletools.genops(payload):
        if op.name not in ALLOWED_OPS:
            raise ValueError("Untrusted_pickle_opcode_forbidden")
        if op.name == "STOP":
            stop = pos + 1
            break
    if stop is None or stop > 2048:
        raise ValueError("Bounded_complete_metadata_pickle_required")
    pickle_raw = payload[:stop]
    result = MetadataUnpickler(io.BytesIO(pickle_raw)).load()
    if type(result) is not dict or set(result) != set(SHAPES):
        raise ValueError("Exactly_four_SAE_tensors_required")
    for key, tensor in result.items():
        if tensor["shape"] != SHAPES[key] or tensor["stride"] != STRIDES[key]:
            raise ValueError("Official_checkpoint_tensor_coordinates_changed")
    return {
        "first_zip_member": name,
        "metadata_pickle_bytes": len(pickle_raw),
        "metadata_pickle_sha256": digest(pickle_raw),
        "tensor_metadata": result,
        "range_prefix_sha256": digest(raw),
        "range_prefix_base64": base64.b64encode(raw).decode("ascii"),
        "tensor_storage_bytes_downloaded": False,
    }


def read_small(url, limit, *, opener=urllib.request.urlopen):
    if not url.startswith("https://huggingface.co/"):
        raise ValueError("Official_Hugging_Face_URL_required")
    with opener(url, timeout=30) as response:
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("Metadata_response_size_limit_exceeded")
        return raw


def read_checkpoint_prefix(url, *, opener=urllib.request.urlopen):
    if not url.startswith(f"https://huggingface.co/{REPO}/resolve/{REVISION}/"):
        raise ValueError("Official_pinned_checkpoint_URL_required")
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{PREFIX_BYTES - 1}"})
    with opener(request, timeout=30) as response:
        # A server ignoring Range must be closed BEFORE any huge body is read.
        if response.status != 206:
            raise ValueError("Server_ignored_bounded_Range_request")
        expected = f"bytes 0-{PREFIX_BYTES - 1}/{FILE_BYTES}"
        if response.headers.get("Content-Range") != expected:
            raise ValueError("Exact_content_range_required")
        raw = response.read(PREFIX_BYTES + 1)
        if len(raw) != PREFIX_BYTES:
            raise ValueError("Exact_prefix_length_required")
        return raw


def build_manifest(api_raw, config_raw, readme_raw, prefixes, *, acquired_at_utc):
    api = json.loads(api_raw)
    config = json.loads(config_raw)
    if api.get("id") != REPO or api.get("sha") != REVISION:
        raise ValueError("Official_repository_immutable_revision_required")
    if config != OFFICIAL_CONFIG:
        raise ValueError("Official_SAE_config_changed")
    readme = readme_raw.decode("utf8")
    for key, shape in SHAPES.items():
        expected_shape = f"({', '.join(str(n) for n in shape)}{',' if len(shape) == 1 else ''})"
        if f"| `{key}` | `{expected_shape}` |" not in readme:
            raise ValueError("Official_README_shape_declaration_missing")
    siblings = api.get("siblings", [])
    if len({s.get("rfilename") for s in siblings}) != len(siblings):
        raise ValueError("Duplicate_official_repository_file")
    files = {s["rfilename"]: s for s in siblings}
    layers = []
    for layer in LAYERS:
        filename = f"layer{layer}.sae.pt"
        source = files.get(filename, {})
        lfs = source.get("lfs", {})
        if source.get("size") != FILE_BYTES or lfs.get("size") != FILE_BYTES:
            raise ValueError("Pinned_SAE_checkpoint_size_changed")
        if lfs.get("sha256") != EXPECTED_FILE_SHA[layer]:
            raise ValueError("Pinned_SAE_checkpoint_LFS_SHA_changed")
        layers.append(
            {
                "layer": layer,
                "filename": filename,
                "file_bytes": FILE_BYTES,
                "git_blob_id": source["blobId"],
                "lfs_sha256": lfs["sha256"],
                "resolve_url": f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}",
                "checkpoint_full_file_sha256_verified_locally": False,
                "module_path": f"model.language_model.layers.{layer}",
                "hook_point": "block_output_resid_post",
                "token_position": "last_actual_native_prefill_token",
                "feature_namespace": f"{REPO}@{REVISION}/layer{layer}",
                **parse_checkpoint_prefix(prefixes[layer], layer),
            }
        )
    return {
        "schema_version": 1,
        "role": "official_pinned_metadata_only_not_feature_fit",
        "repo_id": REPO,
        "revision": REVISION,
        "model_id": MODEL,
        "acquired_at_utc": acquired_at_utc,
        "sources": {
            "api_url": f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true",
            "api_response_sha256": digest(api_raw),
            "config_url": f"https://huggingface.co/{REPO}/raw/{REVISION}/config.json",
            "config_sha256": digest(config_raw),
            "readme_url": f"https://huggingface.co/{REPO}/raw/{REVISION}/README.md",
            "readme_sha256": digest(readme_raw),
        },
        "official_config": config,
        "layers": layers,
        "full_checkpoint_downloaded": False,
        "checkpoint_prefix_bytes_each": PREFIX_BYTES,
        "checkpoint_prefix_bytes_total": len(LAYERS) * PREFIX_BYTES,
        "feature_fit_performed": False,
        "gpu_used": False,
        "queue_modified": False,
        "required_future_feature_fit_contract": {
            "fit_independently_per_layer": True,
            "copy_feature_ids_between_layers_allowed": False,
            "source_model_regimes_may_be_pooled": False,
            "source_h0_required_fields": [
                "source_run",
                "FULL_archive_sha256",
                "source_h0_artifact_path",
                "source_h0_artifact_sha256",
                "case_id",
                "actual_input_prompt_sha256",
                "layer",
                "module_path",
                "token_position",
                "source_h0_tensor_sha256",
                "source_h0_dtype",
                "model_checkpoint_identity",
                "source_generation_protocol",
            ],
            "discovery_only_selection": True,
            "whole_family_heldout_not_used_for_feature_selection": True,
            "encoding_numeric_protocol_must_be_declared_separately": True,
        },
        "limits": [
            "Official LFS SHA is an expected publisher hash, not a local full-file hash receipt.",
            "Tensor metadata was inspected in bounded official checkpoint prefixes; "
            "no weights loaded.",
            "Identical SAE shape and repo do not establish identical features across layers.",
            "No shared intuition feature, causal influence, heldout gain "
            "or model compatibility proof.",
        ],
    }


def fetch_manifest(*, small_reader=read_small, prefix_reader=read_checkpoint_prefix):
    base = f"https://huggingface.co/{REPO}"
    api_raw = small_reader(
        f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", 1048576
    )
    config_raw = small_reader(f"{base}/raw/{REVISION}/config.json", 8192)
    readme_raw = small_reader(f"{base}/raw/{REVISION}/README.md", 32768)
    prefixes = {
        layer: prefix_reader(f"{base}/resolve/{REVISION}/layer{layer}.sae.pt?download=true")
        for layer in LAYERS
    }
    return build_manifest(
        api_raw,
        config_raw,
        readme_raw,
        prefixes,
        acquired_at_utc=datetime.now(UTC).isoformat(),
    )


def validate_saved_manifest(value):
    if (
        value.get("repo_id") != REPO
        or value.get("revision") != REVISION
        or value.get("model_id") != MODEL
    ):
        raise ValueError("Pinned_saved_manifest_required")
    if value.get("official_config") != OFFICIAL_CONFIG:
        raise ValueError("Pinned_saved_SAE_config_required")
    if [entry.get("layer") for entry in value.get("layers", [])] != list(LAYERS):
        raise ValueError("Exact_selected_layers_required")
    for entry in value["layers"]:
        layer = entry["layer"]
        raw = base64.b64decode(entry["range_prefix_base64"], validate=True)
        actual = parse_checkpoint_prefix(raw, layer)
        if any(entry.get(k) != v for k, v in actual.items()):
            raise ValueError("Stored_checkpoint_prefix_metadata_changed")
        if (
            entry.get("lfs_sha256") != EXPECTED_FILE_SHA[layer]
            or entry.get("file_bytes") != FILE_BYTES
        ):
            raise ValueError("Stored_checkpoint_LFS_identity_changed")
        expected_site = {
            "filename": f"layer{layer}.sae.pt",
            "module_path": f"model.language_model.layers.{layer}",
            "hook_point": "block_output_resid_post",
            "token_position": "last_actual_native_prefill_token",
            "feature_namespace": f"{REPO}@{REVISION}/layer{layer}",
        }
        if any(entry.get(k) != v for k, v in expected_site.items()):
            raise ValueError("Stored_layer_feature_namespace_or_hook_changed")
        if entry.get("checkpoint_full_file_sha256_verified_locally") is not False:
            raise ValueError("Metadata_manifest_cannot_claim_full_file_verification")
    if (
        value.get("full_checkpoint_downloaded") is not False
        or value.get("feature_fit_performed") is not False
    ):
        raise ValueError("Metadata_only_manifest_required")
    if (
        value.get("required_future_feature_fit_contract", {}).get(
            "copy_feature_ids_between_layers_allowed"
        )
        is not False
    ):
        raise ValueError("Layer_specific_feature_namespace_required")
    return {
        "status": "verified_saved_metadata_only",
        "layers": list(LAYERS),
        "full_weights_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-asset", nargs="?", const=str(ASSET))
    args = parser.parse_args()
    result = (
        validate_saved_manifest(json.loads(Path(args.audit_asset).read_bytes()))
        if args.audit_asset
        else fetch_manifest()
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
