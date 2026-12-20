"""Append transport-only aliases without resetting or replaying completed science."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)

PREFIX = "research_20261006_greedy_l55_cat_component_precision_c"


def propose(plan, state, *, root=ROOT):
    result = copy.deepcopy(plan)
    proofs = []
    by_id = {j["id"]: j for j in plan["jobs"]}
    if plan["deadline"] != state["deadline"]:
        raise ValueError("Deadline_mismatch")
    for chunk in (1, 2, 3):
        name = PREFIX + f"{chunk:02d}"
        original, prior = by_id[name], state["jobs"][name]
        alias = name + "_transport_retry"
        if alias in by_id:
            if fingerprint({**by_id[alias], "id": name}) != fingerprint(original):
                raise ValueError("Existing_transport_alias_changed_science")
            continue
        if (prior.get("status") != "failed" or prior.get("attempts") != 1
                or prior.get("run_dir") or prior.get("fingerprint") != fingerprint(original)):
            raise ValueError("Only_failed_unexecuted_original_launch_may_be_retried")
        log = Path(prior["log"])
        raw = log.read_bytes()
        text = raw.decode("utf8", errors="replace")
        if ("colab exec" in text or "REMOTE_ARTIFACT_ZIP" in text
                or "EOF occurred" not in text or "/source.zip " not in text):
            raise ValueError("Exact_pre_execution_source_upload_failure_required")
        matches = re.findall(r"colab upload -s [\w-]+ (\S+/source\.zip) ", text)
        if not matches or len(set(matches)) != 1:
            raise ValueError("One_exact_failed_source_archive_required")
        run = Path(matches[0]).parent
        if (not run.resolve().is_relative_to((Path(root) / "results/runs").resolve())
                or any((run / p).exists() for p in
                       ("artifacts", "artifacts.zip", "exec_status.json", "analysis.json"))):
            raise ValueError("Prior_remote_execution_or_output_must_not_exist")
        archive = run / "source.zip"
        if not archive.is_file() or archive.is_symlink():
            raise ValueError("Original_source_archive_required")
        proofs.append({"original_job": name, "retry_job": alias,
                       "failed_log_sha256": hashlib.sha256(raw).hexdigest(),
                       "failed_source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                       "same_frozen_config": original["config"], "prior_model_executed": False})
        result["jobs"].append({**copy.deepcopy(original), "id": alias})
    return result, proofs


def prepare(queue, state_path, *, apply=False, root=ROOT):
    queue, state_path = Path(queue), Path(state_path)
    before, state_before = queue.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    proposed, proofs = propose(plan, state, root=root)
    validate_plan(proposed, root)
    if apply:
        if queue.read_bytes() != before:
            raise ValueError("Queue_CAS_changed")
        current = json.loads(state_path.read_bytes())
        for proof in proofs:
            name = proof["original_job"]
            if current["jobs"][name] != state["jobs"][name]:
                raise ValueError("Original_failed_state_changed")
        atomic_json(queue, proposed)
    return {"applied": apply, "new_jobs": len(proofs), "proofs": proofs,
            "completed_model_runs_repeated": 0, "original_failed_state_preserved": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "experiments/queues/greedy_20261006.json")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, args.state, apply=args.apply), indent=2))


if __name__ == "__main__":
    main()
