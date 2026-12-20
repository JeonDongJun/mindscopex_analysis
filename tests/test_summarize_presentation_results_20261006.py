import json
import zipfile

import pytest

from scripts.summarize_presentation_results_20261006 import behavior_counts, digest, verify_files


def test_labels_preserve_lure_and_truncated_in_full_denominator():
    rows = [dict(enable_thinking=mode, answer_label=label, elapsed_seconds=1,
                 hit_max_tokens=trunc) for mode, label, trunc in
            [(False, "correct", False), (False, "lure", False), (False, "other", False),
             (True, "correct", False), (True, "other", True)]]
    off, on = behavior_counts(rows)
    observed = (off["correct"], off["hypothesized_foil"], off["other"], off["questions"])
    assert observed == (1, 1, 1, 3)
    assert (on["correct"], on["truncated"], on["other"], on["questions"]) == (1, 1, 0, 2)


def test_evaluation_label_is_authoritative_over_legacy_label():
    r = dict(enable_thinking=False, answer_label="other", evaluation_label="hypothesized_foil",
             elapsed_seconds=1, hit_max_tokens=False)
    assert behavior_counts([r])[0]["hypothesized_foil"] == 1


def test_unknown_scoring_label_never_silently_disappears():
    r = dict(enable_thinking=False, answer_label="unknown", elapsed_seconds=1, hit_max_tokens=False)
    with pytest.raises(ValueError):
        behavior_counts([r])


def artifact_fixture(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    raw = b'{"value": 1}'
    manifest = {"job_returncode": 0, "files": [dict(name="response.json", size=len(raw),
                                                   sha256=digest(raw))]}
    (artifacts / "response.json").write_bytes(raw)
    manifest_bytes = json.dumps(manifest).encode()
    (artifacts / "artifact_manifest.json").write_bytes(manifest_bytes)
    with zipfile.ZipFile(tmp_path / "artifacts.zip", "w") as z:
        z.writestr("response.json", raw)
        z.writestr("artifact_manifest.json", manifest_bytes)
    receipt = dict(scope="full", archive_sha256=digest((tmp_path / "artifacts.zip").read_bytes()))
    (tmp_path / "collection_receipt.json").write_text(json.dumps(receipt))
    (tmp_path / "analysis.json").write_text(json.dumps(dict(file_sha256={
        "response.json": digest(raw), "artifact_manifest.json": digest(manifest_bytes)})))
    return tmp_path


@pytest.mark.parametrize("mutation", ("extracted", "zip", "receipt", "audit"))
def test_file_verification_rejects_changed_evidence(tmp_path, mutation):
    run = artifact_fixture(tmp_path)
    if mutation == "extracted":
        (run / "artifacts/response.json").write_bytes(b"changed")
    elif mutation == "zip":
        with zipfile.ZipFile(run / "artifacts.zip", "a") as z:
            z.writestr("unexpected.txt", "changed")
    elif mutation == "receipt":
        d = json.loads((run / "collection_receipt.json").read_bytes())
        d["scope"] = "critical_json"
        (run / "collection_receipt.json").write_text(json.dumps(d))
    else:
        (run / "analysis.json").write_text(json.dumps(
            dict(file_sha256={"response.json": "0" * 64})))
    with pytest.raises(ValueError):
        verify_files(run)
