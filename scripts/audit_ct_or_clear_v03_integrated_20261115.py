"""Read-only provenance/coverage audit for the new Clear v0.3 experiment.

This does not select features or adjudicate ambiguous answers. Partial snapshots
are permitted; --require-frontier-complete requires all fixed C/T jobs.
"""
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = "07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93"
FRONTIER = ROOT / "results/ct_or_clear_v03_frontier_20261115"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    # A live writer can leave one unfinished terminal line. Do not interpret it.
    if data and not data.endswith(b"\n"):
        data = data.rsplit(b"\n", 1)[0] if b"\n" in data else b""
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def audit(require_complete=False, release=None):
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    dataset_path = ROOT / "experiments/assets/ct_or_clear_v03_20261115/dataset.json"
    data = read(dataset_path)
    check(digest(dataset_path) == DATA_SHA, "Dataset bytes changed")
    cases = {c["case_id"]: c for c in data["cases"]}
    worlds = {w["world_id"]: w for w in data["worlds"]}
    check(len(cases) == 5760 and len(worlds) == 720, "Frozen bank dimensions differ")
    plan = read(FRONTIER / "run_plan.json")
    plan_sha = digest(FRONTIER / "run_plan.json")
    check(plan["dataset_sha256"] == DATA_SHA, "Frontier source hash mismatch")
    stages = {}
    all_requests = 0
    any_holdout = False
    for folder in sorted(FRONTIER.glob("stage_*")):
        if not (folder / "jobs.json").exists():
            continue
        stage = folder.name.removeprefix("stage_")
        jfile = read(folder / "jobs.json")
        jobs = {j["job_id"]: j for j in jfile["jobs"]}
        check(len(jobs) == len(jfile["jobs"]), f"{stage}: duplicate jobs")
        check(jfile["run_plan_sha256"] == plan_sha, f"{stage}: plan hash mismatch")
        expected_partition = "new_template_holdout" if stage == "holdout" else "new_discovery"
        if stage == "holdout":
            any_holdout = True
        for jid, j in jobs.items():
            c = cases.get(j["case"]["case_id"])
            check(c == j["case"], f"{jid}: case content differs from frozen bank")
            if c:
                check(c["partition"] == expected_partition, f"{jid}: wrong partition")
                if stage in ("initial", "holdout"):
                    check(c["variant"] == 0 and c["role"] in ("control", "trap"), f"{jid}: wrong fixed form")
        requests = lines(folder / "requests.jsonl")
        all_requests += len(requests)
        requested = collections.Counter()
        for r in requests:
            jid = r["job_id"]
            requested[jid] += 1
            check(jid in jobs, f"{stage}: request outside frozen job bank")
            if jid not in jobs:
                continue
            j, p = jobs[jid], r["payload"]
            check(p["model"] == j["model"], f"{jid}: requested model differs")
            check(p["messages"][-1]["content"] == j["case"]["question"], f"{jid}: question mutated")
            check(p.get("reasoning") == {"enabled": False, "effort": "none"}, f"{jid}: OFF request changed")
            check(p.get("max_tokens") == 1024, f"{jid}: token budget changed")
            route = p.get("provider", {})
            check(route.get("require_parameters") is True and route.get("allow_fallbacks") is False,
                  f"{jid}: provider guard changed")
            check(len(route.get("only", [])) == 1, f"{jid}: provider is not singly pinned")
        responses = lines(folder / "responses.jsonl")
        ids = [r["job_id"] for r in responses]
        check(len(ids) == len(set(ids)), f"{stage}: duplicate final response records")
        raw = {r["job_id"]: r["response"] for r in lines(folder / "raw_api_responses.jsonl") if "response" in r}
        counts = collections.defaultdict(collections.Counter)
        pairs = collections.defaultdict(dict)
        for r in responses:
            jid = r["job_id"]
            check(jid in jobs and requested[jid] > 0, f"{jid}: response lacks frozen request")
            counts[r["model"]]["responses"] += 1
            counts[r["model"]]["status_" + r["status"]] += 1
            if r["status"] != "ok":
                continue
            evidence = r["off_evidence"]
            check(evidence.get("reasoning_tokens") == 0 and evidence.get("reasoning_tokens") is not None,
                  f"{jid}: missing/nonzero OFF telemetry counted valid")
            check(not evidence.get("trace_fields") and not evidence.get("visible_thinking_tags"),
                  f"{jid}: reasoning trace counted valid")
            rr = raw.get(jid)
            check(rr is not None, f"{jid}: valid response lacks raw API record")
            if rr:
                details = rr.get("usage", {}).get("completion_tokens_details", {})
                check(details.get("reasoning_tokens") == 0 and details.get("reasoning_tokens") is not None,
                      f"{jid}: raw OFF telemetry differs")
                check(rr.get("provider") == r.get("provider"), f"{jid}: raw provider differs")
                choices = rr.get("choices", [])
                msg = choices[0].get("message", {}) if choices else {}
                check(not msg.get("reasoning") and not msg.get("reasoning_details"), f"{jid}: raw reasoning trace")
                check(not re.search(r"</?(?:think|thinking|analysis)\b", str(msg.get("content", "")), re.I),
                      f"{jid}: raw visible reasoning tag")
            outcome = r["grade"]["outcome"]
            counts[r["model"]][r["role"] + "_" + outcome] += 1
            if stage in ("initial", "holdout"):
                pairs[r["model"], r["world_id"]][r["role"]] = outcome
        for (model, _), pair in pairs.items():
            if "control" in pair and "trap" in pair:
                counts[model]["guard_OK_C_T_pairs"] += 1
                if pair == {"control": "correct", "trap": "lure"}:
                    counts[model]["strict_TSP_worlds"] += 1
        stages[stage] = {
            "frozen_jobs": len(jobs), "responses": len(responses),
            "missing_responses": len(set(jobs) - set(ids)), "actual_attempts": len(requests),
            "counts": {m: dict(c) for m, c in sorted(counts.items())},
        }
    if any_holdout:
        check(release is not None and release.exists(), "Holdout jobs exist without supplied root release")
    if release is not None and release.exists():
        receipt = read(release)
        policy = Path(receipt["policy_file"])
        if not policy.is_absolute():
            policy = ROOT / policy
        check(receipt.get("released") is True and receipt.get("dataset_sha256") == DATA_SHA, "Invalid root release")
        check(policy.exists() and digest(policy) == receipt["policy_sha256"], "Frozen policy bytes differ")
    if require_complete:
        for stage, expected in (("initial", 3840), ("holdout", 1920)):
            check(stage in stages and stages[stage]["frozen_jobs"] == expected
                  and stages[stage]["missing_responses"] == 0, f"{stage}: fixed campaign incomplete")
    check(all_requests + plan.get("preflight_calls", 0) <= 8000, "Actual attempt cap exceeded")
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "passed" if not errors else "failed", "require_complete": require_complete,
        "dataset_sha256": digest(dataset_path), "frontier_plan_sha256": plan_sha,
        "stages": stages, "actual_attempts_including_preflight": all_requests + plan.get("preflight_calls", 0),
        "errors": errors,
        "limits": "Mechanical snapshot audit; independent semantic item review and SAE/GPU hook tests are separate. Missing partial jobs are not negative findings.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-frontier-complete", action="store_true")
    parser.add_argument("--release", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ct_or_clear_v03_integrated_20261115/root_audit.json")
    args = parser.parse_args()
    result = audit(args.require_frontier_complete, args.release)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "actual_attempts_including_preflight", "errors")}))
    raise SystemExit(bool(result["errors"]))
