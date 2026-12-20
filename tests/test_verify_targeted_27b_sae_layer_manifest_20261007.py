"""No network/GPU/full-SAE downloads; inspect frozen official metadata only."""

from __future__ import annotations

import base64
import copy
import json
import struct

import pytest

from scripts import verify_targeted_27b_sae_layer_manifest_20261007 as subject


@pytest.fixture
def manifest():
    return json.loads(subject.ASSET.read_bytes())


@pytest.fixture
def source_parts(manifest):
    api = {
        "id": subject.REPO,
        "sha": subject.REVISION,
        "siblings": [
            {
                "rfilename": row["filename"],
                "size": row["file_bytes"],
                "blobId": row["git_blob_id"],
                "lfs": {"sha256": row["lfs_sha256"], "size": row["file_bytes"]},
            }
            for row in manifest["layers"]
        ],
    }
    readme = "\n".join(
        f"| `{key}` | `({', '.join(str(n) for n in shape)}{',' if len(shape) == 1 else ''})` |"
        for key, shape in subject.SHAPES.items()
    ).encode()
    prefixes = {r["layer"]: base64.b64decode(r["range_prefix_base64"]) for r in manifest["layers"]}
    return api, copy.deepcopy(subject.OFFICIAL_CONFIG), readme, prefixes


def build(parts):
    api, config, readme, prefixes = parts
    return subject.build_manifest(
        subject.encoded(api),
        subject.encoded(config),
        readme,
        prefixes,
        acquired_at_utc="2026-10-07T00:00:00+00:00",
    )


@pytest.mark.parametrize("layer", subject.LAYERS)
def test_real_official_checkpoint_metadata_is_layer_specific(manifest, layer):
    row = next(r for r in manifest["layers"] if r["layer"] == layer)
    actual = subject.parse_checkpoint_prefix(base64.b64decode(row["range_prefix_base64"]), layer)
    assert actual["metadata_pickle_bytes"] == 386
    assert actual["tensor_storage_bytes_downloaded"] is False
    assert {
        key: value["shape"] for key, value in actual["tensor_metadata"].items()
    } == subject.SHAPES
    assert all(t["dtype"] == "float32" for t in actual["tensor_metadata"].values())
    assert subject.EXPECTED_FILE_SHA[layer] == row["lfs_sha256"]


def test_saved_manifest_audit_and_contract(manifest):
    assert subject.validate_saved_manifest(manifest)["full_weights_verified"] is False
    contract = manifest["required_future_feature_fit_contract"]
    assert contract["fit_independently_per_layer"] is True
    assert contract["copy_feature_ids_between_layers_allowed"] is False
    assert "source_h0_tensor_sha256" in contract["source_h0_required_fields"]
    assert len({r["feature_namespace"] for r in manifest["layers"]}) == 3


def test_pure_builder_has_no_download_or_fit(source_parts):
    value = build(source_parts)
    assert value["full_checkpoint_downloaded"] is False
    assert value["feature_fit_performed"] is False
    assert value["checkpoint_prefix_bytes_total"] == 12288
    assert subject.validate_saved_manifest(value)["status"] == "verified_saved_metadata_only"


@pytest.mark.parametrize(
    "mutation", ["commit", "repo", "config", "sha", "size", "duplicate", "readme", "cross_layer"]
)
def test_official_builder_rejects_inconsistent_identity(source_parts, mutation):
    api, config, readme, prefixes = source_parts
    if mutation == "commit":
        api["sha"] = "0" * 40
    elif mutation == "repo":
        api["id"] = "user/not_official"
    elif mutation == "config":
        config["d_model"] = 4096
    elif mutation == "sha":
        api["siblings"][0]["lfs"]["sha256"] = "0" * 64
    elif mutation == "size":
        api["siblings"][0]["size"] -= 1
    elif mutation == "duplicate":
        api["siblings"].append(copy.deepcopy(api["siblings"][0]))
    elif mutation == "readme":
        readme = b"No documented tensor shapes"
    elif mutation == "cross_layer":
        prefixes[47] = prefixes[55]
    with pytest.raises(ValueError):
        build((api, config, readme, prefixes))


@pytest.mark.parametrize(
    "mutation",
    [
        "config",
        "layer",
        "full_sha_claim",
        "full_download",
        "fit",
        "copy_ids",
        "shape",
        "prefix_hash",
    ],
)
def test_saved_audit_rejects_claim_or_coordinate_changes(manifest, mutation):
    if mutation == "config":
        manifest["official_config"]["k"] = 51
    elif mutation == "layer":
        manifest["layers"][0]["feature_namespace"] = manifest["layers"][1]["feature_namespace"]
    elif mutation == "full_sha_claim":
        manifest["layers"][0]["checkpoint_full_file_sha256_verified_locally"] = True
    elif mutation == "full_download":
        manifest["full_checkpoint_downloaded"] = True
    elif mutation == "fit":
        manifest["feature_fit_performed"] = True
    elif mutation == "copy_ids":
        manifest["required_future_feature_fit_contract"][
            "copy_feature_ids_between_layers_allowed"
        ] = True
    elif mutation == "shape":
        manifest["layers"][0]["tensor_metadata"]["W_enc"]["shape"] = [5120, 81920]
    else:
        manifest["layers"][0]["range_prefix_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        subject.validate_saved_manifest(manifest)


class Response:
    def __init__(self, raw, *, status=206, content_range=None):
        self.raw = raw
        self.status = status
        self.headers = {"Content-Range": content_range or f"bytes 0-4095/{subject.FILE_BYTES}"}
        self.read_count = 0

    def read(self, limit):
        self.read_count += 1
        return self.raw[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_ignored_range_is_closed_before_reading_any_huge_body():
    response = Response(b"a" * 4096, status=200)
    with pytest.raises(ValueError, match="ignored_bounded_Range"):
        subject.read_checkpoint_prefix(
            f"https://huggingface.co/{subject.REPO}/resolve/{subject.REVISION}/layer47.sae.pt",
            opener=lambda *_args, **_kwargs: response,
        )
    assert response.read_count == 0


@pytest.mark.parametrize(
    "raw_bytes,content_range", [(4095, None), (4097, None), (4096, "bytes 0-4095/999")]
)
def test_non_exact_range_response_is_rejected(raw_bytes, content_range):
    response = Response(b"a" * raw_bytes, content_range=content_range)
    with pytest.raises(ValueError):
        subject.read_checkpoint_prefix(
            f"https://huggingface.co/{subject.REPO}/resolve/{subject.REVISION}/layer47.sae.pt",
            opener=lambda *_args, **_kwargs: response,
        )


def test_successful_range_is_exact_and_bounded():
    response = Response(b"a" * 4096)
    requests = []

    def opener(request, **kwargs):
        requests.append((request.get_header("Range"), kwargs["timeout"]))
        return response

    assert (
        len(
            subject.read_checkpoint_prefix(
                f"https://huggingface.co/{subject.REPO}/resolve/{subject.REVISION}/layer47.sae.pt",
                opener=opener,
            )
        )
        == 4096
    )
    assert requests == [("bytes=0-4095", 30)]


def test_small_metadata_limit_and_official_domain():
    with pytest.raises(ValueError, match="size_limit"):
        subject.read_small(
            "https://huggingface.co/test", 4, opener=lambda *_a, **_k: Response(b"abcde")
        )
    with pytest.raises(ValueError, match="Official"):
        subject.read_small("https://huggingface.co.attacker/test", 4)


def fake_prefix(payload):
    name = b"layer47.ae/data.pkl"
    header = struct.pack("<4s5H3I2H", b"PK\x03\x04", 0, 0x0808, 0, 0, 0, 0, 0, 0, len(name), 0)
    return (header + name + payload).ljust(4096, b"\x00")


def test_untrusted_pickle_global_never_executes():
    with pytest.raises(ValueError, match="global_forbidden"):
        subject.parse_checkpoint_prefix(fake_prefix(b"\x80\x02cos\nsystem\n."), 47)


def test_untrusted_pickle_opcode_never_executes():
    with pytest.raises(ValueError, match="opcode_forbidden"):
        subject.parse_checkpoint_prefix(fake_prefix(b"\x80\x02\x82\x01."), 47)


def test_metadata_requires_float_storage_and_own_shape():
    with pytest.raises(ValueError, match="storage_metadata"):
        subject.rebuild_tensor_metadata({}, 0, (1,), (1,), False, {})
    with pytest.raises(ValueError, match="size_mismatch"):
        subject.rebuild_tensor_metadata({"dtype": "float32", "numel": 2}, 0, (1,), (1,), False, {})
