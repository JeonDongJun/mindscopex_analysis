"""Publish prior controller SCI evidence after stdlib byte checks; no tensor reaudit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import export_targeted_route_decode_transfer_20261007 as presentation  # noqa: E402

SCOPE = "reused_previous_controller_audit_no_fresh_tensor_recompute"
PRESENTATION_SHA = "cb3d97cbb9ff0f63582c98c779ca54fd38f67456bd83165fb31a02057bb2dcf9"
OUTPUT = presentation.OUTPUT
PREFIX = "research_20261007_route_decode_transfer_0a398a54c687_"
RUNS = tuple("results/runs/20261007-" + stamp + "_" + PREFIX + chunk
             for stamp, chunk in (("054143", "math"), ("054157", "h01"),
                                  ("063200", "h02"), ("063835", "h03")))
NOTE = ("기존 controller가 통과한 과학 감사 증거를 재사용했습니다. 현재 FULL ZIP·원본 파일·"
        "설정·동결 코드의 SHA/CRC만 다시 확인했고, SAE·tensor·개입 수치는 새로 재계산하지 "
        "않았습니다. 모델 생성·원 analysis·큐·상태 변경0.")


def object_json(path):
    value = json.loads(Path(path).read_bytes())
    if type(value) is not dict:
        raise ValueError("Object_metadata_required")
    return value


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for raw in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(raw)
    return result.hexdigest()


def path_in(root, value, scope=None):
    if not isinstance(value, str) or not value:
        raise ValueError("Explicit_path_required")
    # Historical native paths are mapped only from this exact repository mount.
    if value.startswith("/mnt/d/dev/colab/"):
        value = value[len("/mnt/d/dev/colab/"):]
    path = Path(value)
    candidate = root / path
    target = candidate.resolve()
    if (not target.is_relative_to(root / scope if scope else root)
            or candidate.is_symlink() or not target.is_file() and not target.is_dir()):
        raise ValueError("Existing_scoped_regular_path_required")
    return target


def zip_names(packed):
    infos = packed.infolist()
    names = [info.filename for info in infos if not info.is_dir()]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate_archive_member")
    for info in infos:
        path = PurePosixPath(info.filename)
        if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
                or (info.external_attr >> 16) & 0o170000 == 0o120000):
            raise ValueError("Unsafe_archive_member")
    if packed.testzip() is not None:
        raise ValueError("Archive_CRC_failed")
    return names


def full_bytes(run, *, expected_sha, expected_members=None):
    receipt = object_json(run / "collection_receipt.json")
    archive = run / "artifacts.zip"
    if (receipt.get("scope") != "full" or type(receipt.get("archive_bytes")) is not int
            or receipt["archive_bytes"] != archive.stat().st_size
            or receipt.get("archive_sha256") != expected_sha or file_sha(archive) != expected_sha
            or receipt.get("remote_file_manifest_available") is not True
            or receipt.get("not_collected_from_full_manifest") != []):
        raise ValueError("Unchanged_FULL_receipt_required")
    verified = {}
    with zipfile.ZipFile(archive) as packed:
        names = zip_names(packed)
        manifest = json.loads(packed.read("artifact_manifest.json"))
        if (type(manifest) is not dict or type(manifest.get("job_returncode")) is not int
                or manifest["job_returncode"] != 0 or type(manifest.get("files")) is not list):
            raise ValueError("Typed_completed_remote_manifest_required")
        declared = {row["name"]: row for row in manifest["files"]}
        if (len(declared) != len(manifest["files"])
                or set(declared) | {"artifact_manifest.json"} != set(names)):
            raise ValueError("Exact_FULL_manifest_inventory_required")
        for name in names:
            raw = packed.read(name)
            local = path_in(run, "artifacts/" + name, "artifacts")
            digest = hashlib.sha256(raw).hexdigest()
            if local.read_bytes() != raw:
                raise ValueError("Archived_extracted_member_changed")
            if name in declared and (type(declared[name].get("size")) is not int
                    or declared[name]["size"] != len(raw)
                    or declared[name].get("sha256") != digest):
                raise ValueError("FULL_member_hash_or_size_changed")
            if name.endswith(".json"):
                json.loads(raw)
                info = receipt.get("json_files", {}).get(name, {})
                if (type(info.get("size")) is not int or info["size"] != len(raw)
                        or info.get("sha256") != digest):
                    raise ValueError("JSON_receipt_member_changed")
            verified[name] = digest
        if set(receipt.get("json_files", {})) != {n for n in names if n.endswith(".json")}:
            raise ValueError("Exact_JSON_receipt_inventory_required")
    if expected_members is not None and not presentation.typed(verified, expected_members):
        raise ValueError("Prior_SCI_all_member_hashes_changed")
    return verified, manifest


def source_records(value):
    if type(value) is dict:
        run = value.get("run_directory", value.get("run_dir"))
        proof = value.get("proof", {})
        digest = value.get("archive_sha256", proof.get("archive_sha256")
                           if type(proof) is dict else None)
        if isinstance(run, str) and isinstance(digest, str):
            yield value, run, digest
        for child in value.values():
            yield from source_records(child)
    elif type(value) is list:
        for child in value:
            yield from source_records(child)


def verify_source_inputs(asset, root):
    records, seen = [], {}
    for record, run_path, digest in source_records(asset):
        run = path_in(root, run_path, "results/runs")
        if run in seen and seen[run] != digest:
            raise ValueError("Conflicting_historical_source_archive")
        if run not in seen:
            members, _ = full_bytes(run, expected_sha=digest)
            records.append({"run_directory": run.relative_to(root).as_posix(),
                            "archive_sha256": digest, "file_sha256": members})
            seen[run] = digest
        for key, filename in (("config_sha256", "config.toml"),
                              ("source_config_sha256", "config.toml"),
                              ("source_zip_sha256", "source.zip"),
                              ("receipt_sha256", "collection_receipt.json")):
            if key in record and file_sha(run / filename) != record[key]:
                raise ValueError("Historical_source_input_changed_" + key)
        for key in ("artifact_file_sha256", "source_audit_file_sha256", "file_sha256"):
            if key in record:
                expected = record[key]
                if type(expected) is not dict or any(
                        file_sha(path_in(run, "artifacts/" + name, "artifacts")) != digest
                        for name, digest in expected.items()):
                    raise ValueError("Historical_source_member_changed")
    if not records:
        raise ValueError("Frozen_historical_source_proof_inputs_required")
    return records


def read_verified(run_dir, *, root=ROOT, plan, state):
    root = Path(root).resolve()
    run = path_in(root, str(run_dir), "results/runs")
    proof_raw = (run / "analysis.json").read_bytes()
    proof = object_json(run / "analysis.json")
    jobs = [job for job in plan["jobs"] if job["id"] == proof.get("run_name")]
    if len(jobs) != 1:
        raise ValueError("Exactly_one_original_queue_job_required")
    job = jobs[0]
    if job["id"] not in {PREFIX + chunk for chunk in ("math", "h01", "h02", "h03")}:
        raise ValueError("Four_prespecified_decode_transfer_chunks_only")
    current = state["jobs"][job["id"]]
    fingerprint = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    if (current.get("status") != "succeeded" or current.get("fingerprint") != fingerprint
            or current.get("config") != job["config"] or type(current.get("attempts")) is not int
            or current["attempts"] != 1
            or path_in(root, current["run_dir"], "results/runs") != run):
        raise ValueError("Original_controller_succeeded_immutable_job_required")
    config_path = path_in(root, job["config"])
    config_raw = config_path.read_bytes()
    config = tomllib.loads(config_raw.decode("utf8"))
    if (config["run"] != {"name": job["id"], "job": presentation.JOB}
            or (run / "config.toml").read_bytes() != config_raw
            or proof.get("status") != presentation.STATUS or proof.get("job") != presentation.JOB
            or path_in(root, proof["run_dir"], "results/runs") != run):
        raise ValueError("Submitted_config_and_prior_SCI_identity_required")
    helper = "scripts/prepare_targeted_route_temporal_transfer_20261007.py"
    analysis = job.get("analysis", [])
    if (len(analysis) != 1 or not isinstance(analysis[0].get("argv"), list)
            or helper not in analysis[0]["argv"] or "--analyze-run" not in analysis[0]["argv"]):
        raise ValueError("Original_frozen_controller_analysis_command_required")
    history = [entry for entry in current.get("history", []) if entry.get("phase") == "analysis"]
    if not history or current.get("log") != history[-1].get("log"):
        raise ValueError("Original_controller_analysis_history_required")
    log = Path(current["log"]).resolve()
    if (not log.is_file() or log.is_symlink()
            or log.name != job["id"] + "_attempt1_analysis0.log"):
        raise ValueError("Exact_original_analysis_stdout_required")
    logged = json.loads(log.read_bytes())
    if not presentation.typed(logged, proof):
        raise ValueError("Prior_controller_stdout_and_saved_SCI_proof_differ")
    hashes, manifest = full_bytes(run, expected_sha=proof["archive_sha256"],
                                 expected_members=proof["artifact_file_sha256"])
    launcher, collection, execution, upload = (object_json(run / name) for name in (
        "launcher_manifest.json", "collection_status.json", "exec_status.json",
        "source_upload_receipt.json"))
    if (launcher.get("session") != current["session"]
            or path_in(root, launcher["config"]) != config_path
            or launcher["payload"].get("source") != "archive"
            or launcher["payload"].get("job") != presentation.JOB
            or launcher["payload"].get("run_name") != job["id"]
            or collection.get("status") != "collected"
            or collection.get("compute_status") != "validated_complete"
            or collection.get("session") != current["session"]
            or manifest.get("run_name") != job["id"] or manifest.get("job") != presentation.JOB
            or collection.get("remote_run_dir") != config["remote"]["output_root"] + "/" + job["id"]
            or manifest.get("remote_run_dir") != collection.get("remote_run_dir")
            or type(execution.get("returncode")) is not int or execution["returncode"] != 0
            or execution.get("done_marker_seen") is not True or execution.get("failure_codes") != []
            or execution.get("archive_sha256") != proof["archive_sha256"]):
        raise ValueError("Unchanged_original_execution_and_collection_required")
    source_sha = file_sha(run / "source.zip")
    if (upload.get("status") != "verified_complete_source_upload"
            or upload.get("source_sha256") != source_sha
            or type(upload.get("source_size_bytes")) is not int
            or upload["source_size_bytes"] != (run / "source.zip").stat().st_size
            or upload.get("session") != current["session"]
            or upload.get("remote") != launcher["payload"].get("remote_source_archive")
            or upload.get("original_source_bytes_changed") is not False):
        raise ValueError("Original_source_upload_SHA_CRC_identity_required")
    asset, rows, attempts, trajectories = (json.loads((run / "artifacts" / name).read_bytes())
        for name in ("original_cohort.json", "response_ledger.json", "attempt_ledger.json",
                     "trajectory_ledger.json"))
    expected_cases = 6 if job["id"].endswith("_math") else 8
    progress = object_json(run / "artifacts/progress.json")
    if (len(asset["cases"]) != expected_cases
            or type(proof.get("n_unique_inputs")) is not int
            or proof["n_unique_inputs"] != expected_cases
            or progress.get("stage") != "complete"
            or type(progress.get("completed")) is not int
            or type(progress.get("total")) is not int
            or progress["completed"] != expected_cases * 6
            or progress["total"] != expected_cases * 6
            or not presentation.typed(object_json(run / "artifacts/config_snapshot.json"), config)):
        raise ValueError("Typed_complete_original_chunk_metadata_required")
    if not presentation.typed(asset.get("bank_authority"), proof.get("posthoc_bank_authority")):
        raise ValueError("Prior_audited_frozen_bank_authority_changed")
    closure = asset["source_code_sha256"]
    if (type(closure) is not dict or not closure
            or any(closure.get(path) != pin for path, pin in presentation.PINS.items())
            or file_sha(root / "scripts/export_targeted_route_decode_transfer_20261007.py")
            != PRESENTATION_SHA):
        raise ValueError("Frozen_presentation_and_executed_source_closure_required")
    with zipfile.ZipFile(run / "source.zip") as packed:
        names = set(zip_names(packed))
        for path, pin in closure.items():
            current_file = path_in(root, path)
            if (path not in names or file_sha(current_file) != pin
                    or hashlib.sha256(packed.read(path)).hexdigest() != pin):
                raise ValueError("Current_and_executed_frozen_source_differ")
        inputs = {job["config"]: hashlib.sha256(config_raw).hexdigest()}
        for name in ("cohort", "anchor"):
            inputs[config["provenance"][name + "_path"]] = config["provenance"][name + "_sha256"]
        for path, pin in inputs.items():
            if (path not in names or file_sha(path_in(root, path)) != pin
                    or hashlib.sha256(packed.read(path)).hexdigest() != pin):
                raise ValueError("Submitted_scientific_input_bytes_changed")
        if not presentation.typed(json.loads(packed.read(config["probe"]["cohort_path"])), asset):
            raise ValueError("Archived_and_collected_cohort_metadata_changed")
    records = verify_source_inputs(asset, root)
    item = presentation.presentation_data(proof, asset, rows, attempts, trajectories)
    item.update(source_run_directory=run.relative_to(root).as_posix(), authority_scope=SCOPE,
                fresh_tensor_recompute=False, fresh_scientific_audit_performed=False,
                previous_controller_scientific_audit_reused=True, new_model_generation_calls=0,
                original_analysis_sha256=hashlib.sha256(proof_raw).hexdigest(),
                original_analysis_stdout_sha256=file_sha(log), original_job_fingerprint=fingerprint,
                current_code_sha256=closure, source_zip_sha256=source_sha,
                config_sha256=hashlib.sha256(config_raw).hexdigest(),
                collection_receipt_sha256=file_sha(run / "collection_receipt.json"),
                verified_FULL_file_sha256=hashes, verified_historical_source_inputs=records,
                evidence_reuse_note=NOTE)
    if (run / "analysis.json").read_bytes() != proof_raw:
        raise ValueError("Prior_SCI_analysis_changed_during_presentation_verification")
    return item


def write_derived(path, raw, *, immutable=False):
    if path.exists() and path.read_bytes() == raw:
        return
    if immutable and path.exists():
        raise ValueError("Immutable_presentation_export_changed")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def csv_bytes(rows):
    output = io.StringIO(newline="")
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def save_export(items, *, root=ROOT, output=OUTPUT):
    root = Path(root).resolve()
    destination = (root / output).resolve()
    if not destination.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Presentation_output_only")
    rendered, paths = [], []
    presentation.landing([{**item, "export_name": "preview.json"} for item in items])
    for item in items:
        if item.get("authority_scope") != SCOPE or item.get("fresh_tensor_recompute") is not False:
            raise ValueError("Explicit_prior_evidence_reuse_scope_required")
        raw = presentation.encoded(item)
        name = "decode_transfer_" + item["archive_sha256"][:12] + "_" + presentation.sha(raw)[:12]
        write_derived(destination / (name + ".json"), raw, immutable=True)
        rendered.append({**item, "export_name": name + ".json"})
        paths.append(str(destination / (name + ".json")))
    document, readme = presentation.landing(rendered)
    readme = readme.replace(
        "frozen audit_run으로 실제 FULL 재감사. 모델 생성·원source·큐·상태 변경0.", NOTE)
    document = document.replace("<h2>해석 범위</h2>", "<p>" + NOTE + "</p><h2>해석 범위</h2>")
    files = {"report.html": document.encode("utf8"), "README.md": readme.encode("utf8"),
             "endpoints.csv": csv_bytes(presentation.endpoints(items)),
             "first_token_endpoints.csv": csv_bytes(presentation.prefix_endpoints(items)),
             "conditions.csv": csv_bytes([row for item in items for row in item["conditions"]])}
    for name, raw in files.items():
        write_derived(destination / name, raw)
        paths.append(str(destination / name))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    plan, state = object_json(args.queue), object_json(args.state)
    items = [read_verified(run, plan=plan, state=state) for run in args.run or RUNS]
    saved = save_export(items) if args.save else []
    print(json.dumps({"status": SCOPE, "complete_chunks": len(items),
                      "actual_conditions": sum(item["actual_generations"] for item in items),
                      "fresh_tensor_recompute": False, "new_model_generation_calls": 0,
                      "saved_paths": saved}, ensure_ascii=False))


if __name__ == "__main__":
    main()
