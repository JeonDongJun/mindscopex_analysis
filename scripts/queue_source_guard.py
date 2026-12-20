"""Protect frozen prerequisites while allowing unrelated supervisor heartbeats."""


def validate_completed_sources_unchanged(before, after, additions):
    if before.get("deadline") != after.get("deadline"):
        raise ValueError("Source state deadline changed during preparation")
    source_ids = {identifier for entry in additions for identifier in entry["depends_on"]}
    immutable_keys = ("status", "fingerprint", "config", "run_dir", "finished_at")
    for identifier in sorted(source_ids):
        previous = before.get("jobs", {}).get(identifier, {})
        current = after.get("jobs", {}).get(identifier, {})
        if previous.get("status") != "succeeded" or current.get("status") != "succeeded":
            raise ValueError(f"Completed source prerequisite changed: {identifier}")
        if any(previous.get(key) != current.get(key) for key in immutable_keys):
            raise ValueError(f"Completed source identity changed: {identifier}")
