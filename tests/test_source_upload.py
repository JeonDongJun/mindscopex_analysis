"""No Colab, network or model calls: exact-byte chunk and bounded transport tests."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.runners.source_upload import (
    CHUNK_BYTES,
    assembly_script,
    split_source,
    upload_source_archive,
    validate_target,
)


@pytest.mark.parametrize("remote", ("/source.zip", "/content/../source.zip", "/content/a.zip",
    "/content/a_source.zip/", "/content/sub/a_source.zip", "/content/.hidden_source.zip"))
def test_reject_unscoped_remote_target(remote):
    with pytest.raises(ValueError):
        validate_target(remote)


def test_parts_reconstruct_identical_bytes_without_original_mutation(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(bytes(range(256)) * 7)
    before = source.read_bytes()
    r = split_source(source, "/content/fixture_source.zip", tmp_path / "parts", chunk_bytes=300)
    assert b"".join(Path(p["local"]).read_bytes() for p in r["pieces"]) == before
    assert r["sha256"] == hashlib.sha256(before).hexdigest() and r["size"] == len(before)
    assert all(p["size"] <= 300 for p in r["pieces"])
    assert source.read_bytes() == before
    assert split_source(source, r["remote"], tmp_path / "parts", chunk_bytes=300) == r


def test_changed_existing_part_rejected(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(b"fixture")
    r = split_source(source, "/content/fixture_source.zip", tmp_path / "parts")
    Path(r["pieces"][0]["local"]).write_bytes(b"modified")
    with pytest.raises(ValueError):
        split_source(source, r["remote"], tmp_path / "parts")


def test_generated_remote_helper_is_valid_python_and_has_exact_hashes(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(b"fixture")
    r = split_source(source, "/content/fixture_source.zip", tmp_path / "parts")
    text = assembly_script(r)
    compile(text, "fixture_remote_assembly", "exec")
    assert r["sha256"] in text and "os.replace(tmp,t)" in text
    assert "rmtree" not in text and "unlink" not in text and "restart" not in text


def test_transport_never_calls_model_and_requires_exact_remote_marker(tmp_path):
    source = tmp_path / "source.zip"
    data = b"fixture"
    source.write_bytes(data)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[1] == "exec":
            marker = f"SOURCE_UPLOAD_VERIFIED sha256={hashlib.sha256(data).hexdigest()} size=7"
            return SimpleNamespace(returncode=0, stdout=marker + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    r = upload_source_archive(source, "/content/fixture_source.zip", session="owned-a",
                              run_dir=tmp_path, runner=run)
    assert [a[1] for a in calls] == ["upload", "exec"]
    assert r["scientific_model_executed"] is False
    assert r["part_size_limit_bytes"] == CHUNK_BYTES
    assert json.loads((tmp_path / "source_upload_receipt.json").read_bytes()) == r


def test_invalid_remote_receipt_not_published(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(b"fixture")
    def run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="NOT_VERIFIED\n", stderr="")
    with pytest.raises(RuntimeError, match="SHA_marker"):
        upload_source_archive(source, "/content/fixture_source.zip", session="owned-a",
                              run_dir=tmp_path, runner=run)
    assert not (tmp_path / "source_upload_receipt.json").exists()
