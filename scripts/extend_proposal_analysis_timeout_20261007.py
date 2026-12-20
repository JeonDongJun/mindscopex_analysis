"""Extend only prospective local-audit timeouts; never edit an admitted job or queue."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = "experiments/queues/targeted_validation_20261007.json"
METADATA = "prospective_cpu_analysis_timeout_extension"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _jobs(proposal):
    if not isinstance(proposal, dict):
        raise ValueError("Proposal_object_required")
    keys = [key for key in ("jobs", "new_jobs") if key in proposal]
    if len(keys) != 1 or not isinstance(proposal[keys[0]], list) or not proposal[keys[0]]:
        raise ValueError("Exactly_one_nonempty_prospective_jobs_list_required")
    jobs = proposal[keys[0]]
    if any(not isinstance(job, dict) or not isinstance(job.get("id"), str) or not job["id"]
           or not isinstance(job.get("config"), str) or not job["config"] for job in jobs):
        raise ValueError("Original_job_identity_and_config_required")
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate_prospective_job_ID_refused")
    return keys[0], jobs


def extend_timeouts(proposal, *, queue, analysis_timeout_seconds, proposal_sha256):
    """Pure transformation; config, argv, scientific fields and source stay untouched."""
    if (type(analysis_timeout_seconds) is not int
            or not 900 <= analysis_timeout_seconds <= 3600):
        raise ValueError("Exact_integer_analysis_timeout_between900_and3600_required")
    if (not isinstance(proposal_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", proposal_sha256) is None):
        raise ValueError("Original_proposal_raw_SHA256_required")
    key, jobs = _jobs(proposal)
    if (not isinstance(queue, dict) or not isinstance(queue.get("jobs"), list)
            or any(not isinstance(job, dict) or not isinstance(job.get("id"), str)
                   or not job["id"] for job in queue["jobs"])):
        raise ValueError("Readable_existing_queue_job_identities_required")
    existing = {job["id"] for job in queue["jobs"]}
    admitted_configs = {job.get("config") for job in queue["jobs"]
                        if isinstance(job.get("config"), str)}
    if any(job["id"] in existing for job in jobs):
        raise ValueError("Already_admitted_job_ID_cannot_be_rewritten")
    if any(job["config"] in admitted_configs for job in jobs):
        raise ValueError("Already_admitted_aliased_job_config_cannot_be_rewritten")
    result = copy.deepcopy(proposal)
    for original, job in zip(jobs, result[key], strict=True):
        if METADATA in original:
            raise ValueError("Already_derived_timeout_proposal_cannot_be_chained")
        analysis = job.get("analysis")
        if not isinstance(analysis, list) or not analysis:
            raise ValueError("Existing_nonempty_local_analysis_recipe_required")
        old = []
        for step in analysis:
            if (not isinstance(step, dict) or not isinstance(step.get("argv"), list)
                    or not step["argv"] or any(not isinstance(arg, str) or not arg
                                              for arg in step["argv"])):
                raise ValueError("Original_explicit_analysis_argv_required")
            timeout = step.get("timeout_seconds")
            if type(timeout) is not int or not 0 < timeout <= 3600:
                raise ValueError("Original_declared_positive_exact_integer_timeout_required")
            if analysis_timeout_seconds < timeout:
                raise ValueError("Analysis_timeout_shortening_refused")
            old.append(timeout)
            step["timeout_seconds"] = analysis_timeout_seconds
        job[METADATA] = {
            "schema_version": 1, "original_proposal_sha256": proposal_sha256,
            "original_job_sha256": digest(encoded(original)),
            "original_analysis": copy.deepcopy(original["analysis"]),
            "original_analysis_timeouts_seconds": old,
            "requested_analysis_timeout_seconds": analysis_timeout_seconds,
            "prospective_only_before_queue_entry": True,
            "analysis_argv_changed": False, "scientific_config_changed": False,
            "model_generation_or_sampling_changed": False,
            "deadline_policy_changed": False, "queue_or_state_modified": False,
        }
        restored = copy.deepcopy(job)
        restored.pop(METADATA)
        restored["analysis"] = copy.deepcopy(original["analysis"])
        if encoded(restored) != encoded(original):
            raise ValueError("Only_analysis_timeout_and_transparent_provenance_may_change")
    return result


def save_fixed(path, raw):
    """Same immutable save semantics, with exclusive creation and no heavy imports."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Derived_output_must_not_be_a_symlink")
    if path.exists():
        if not path.is_file() or path.read_bytes() != raw:
            raise ValueError("Existing_different_derived_file_cannot_be_overwritten")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        if not path.is_file() or path.read_bytes() != raw:
            raise ValueError("Concurrent_different_derived_file_cannot_be_overwritten") from None


def prepare(proposal_path, output_path, *, analysis_timeout_seconds, queue_path=None, root=ROOT):
    root = Path(root).resolve()

    def resolve(path):
        path = Path(path)
        return (path if path.is_absolute() else root / path).resolve()

    proposal_path, output_path = resolve(proposal_path), resolve(output_path)
    queue_path = resolve(queue_path if queue_path is not None else QUEUE)
    if output_path in {proposal_path, queue_path}:
        raise ValueError("Only_a_separate_derived_output_file_may_be_saved")
    source_raw, queue_raw = proposal_path.read_bytes(), queue_path.read_bytes()
    result = extend_timeouts(json.loads(source_raw), queue=json.loads(queue_raw),
                             analysis_timeout_seconds=analysis_timeout_seconds,
                             proposal_sha256=digest(source_raw))
    raw = encoded(result)
    if proposal_path.read_bytes() != source_raw or queue_path.read_bytes() != queue_raw:
        raise ValueError("Original_proposal_or_queue_changed_during_readonly_validation")
    save_fixed(output_path, raw)
    _, jobs = _jobs(result)
    return {"prepared": True, "output": str(output_path), "jobs": len(jobs),
            "original_proposal_sha256": digest(source_raw), "derived_proposal_sha256": digest(raw),
            "analysis_timeout_seconds": analysis_timeout_seconds, "GPU_calls": 0,
            "queue_writes": 0, "state_writes": 0, "scientific_config_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-timeout-seconds", type=int, required=True)
    parser.add_argument("--queue", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.proposal, args.output,
                             analysis_timeout_seconds=args.analysis_timeout_seconds,
                             queue_path=args.queue), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
