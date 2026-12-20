"""Pure scheduling and guarded temporary-workspace commit tests; no real queue writes."""

import copy
import json

import pytest

from scripts import prioritize_targeted_pending_20261007 as scheduling


def fixture(tmp_path, *, all_pending=False):
    root = tmp_path
    for asset in (scheduling.ASSET, scheduling.DOSE_ASSET):
        (root / asset).parent.mkdir(parents=True, exist_ok=True)
        (root / asset).write_bytes((scheduling.ROOT / asset).read_bytes())
    jobs = []
    names = [
        "running_first",
        "other_pending_A",
        scheduling.PRIORITY[3],
        "collecting_mid",
        scheduling.DOSE,
        "other_pending_B",
        scheduling.PRIORITY[2],
        "terminal_last",
        scheduling.PRIORITY[1],
    ]
    for name in names:
        path = "experiments/configs/" + name + ".toml"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(
            (scheduling.ROOT / path).read_bytes()
            if name in scheduling.PRIORITY
            else f'[run]\nname="{name}"\n'.encode()
        )
        jobs.append(
            {
                "id": name,
                "config": path,
                "timeout_seconds": 3600,
                "max_attempts": 1,
                "model_id": scheduling.MODEL,
                "dataset_sha256": scheduling.ASSET_SHA,
                "untouched_nested": {"marker": name, "flag": False},
            }
        )
    plan = {
        "deadline": "2026-10-07T07:30:00+09:00",
        "session_prefix": scheduling.PREFIX,
        "sessions": [scheduling.PREFIX + "-" + v for v in ("a", "b", "c")],
        "adopt_sessions": [],
        "jobs": jobs,
    }
    special = {
        "running_first": "running",
        "collecting_mid": "collecting",
        "terminal_last": "succeeded",
        scheduling.PRIORITY[1]: "running",
    }
    state = {
        "session_prefix": scheduling.PREFIX,
        "jobs": {
            j["id"]: {
                "status": "pending" if all_pending else special.get(j["id"], "pending"),
                "fingerprint": scheduling.fingerprint(j),
            }
            for j in jobs
        },
        "owned_sessions": {"do_not_touch": {"PID": 1234}},
    }
    queue, state_path = root / scheduling.QUEUE, root / "state.json"
    queue.parent.mkdir(parents=True)
    queue.write_bytes(scheduling.encoded(plan))
    state_path.write_bytes(scheduling.encoded(state))
    return root, plan, state, queue, state_path


def test_stable_pending_slot_order_preserves_nonpending_exact_objects(tmp_path):
    root, plan, state, queue, state_path = fixture(tmp_path)
    original = copy.deepcopy((plan, state))
    before = queue.read_bytes(), state_path.read_bytes()
    proposed, receipt = scheduling.propose(plan, state, root=root)
    assert (plan, state) == original
    assert (queue.read_bytes(), state_path.read_bytes()) == before
    assert receipt["prioritized_pending_names"] == [
        scheduling.DOSE,
        scheduling.PRIORITY[2],
        scheduling.PRIORITY[3],
    ]
    assert receipt["skipped_nonpending_priority"] == {scheduling.PRIORITY[1]: "running"}
    for index, job in enumerate(plan["jobs"]):
        if state["jobs"][job["id"]]["status"] != "pending":
            assert proposed["jobs"][index] is job
    assert [j["id"] for j in proposed["jobs"] if j["id"].startswith("other_pending")] == [
        "other_pending_A",
        "other_pending_B",
    ]
    assert all(proposed["jobs"][i] in plan["jobs"] for i in range(len(plan["jobs"])))
    assert receipt["queue_writes_performed"] == 0


def test_all_pending_priority_and_idempotent_second_proposal(tmp_path):
    root, plan, state, _, _ = fixture(tmp_path, all_pending=True)
    first, receipt = scheduling.propose(plan, state, root=root)
    assert [j["id"] for j in first["jobs"]][:4] == list(scheduling.PRIORITY)
    second, repeated = scheduling.propose(first, state, root=root)
    assert second == first
    assert repeated["changed"] is False
    assert receipt["all_definition_fingerprints_unchanged"] is True


@pytest.mark.parametrize(
    "status", ["running", "collecting", "analyzing", "succeeded", "failed", "skipped_condition"]
)
def test_inprogress_and_terminal_priority_never_moved(tmp_path, status):
    root, plan, state, _, _ = fixture(tmp_path)
    state["jobs"][scheduling.DOSE]["status"] = status
    result, receipt = scheduling.propose(plan, state, root=root)
    index = next(i for i, j in enumerate(plan["jobs"]) if j["id"] == scheduling.DOSE)
    assert result["jobs"][index] is plan["jobs"][index]
    assert receipt["skipped_nonpending_priority"][scheduling.DOSE] == status


@pytest.mark.parametrize(
    "mutation", ["plan_prefix", "state_prefix", "adopt", "sessions", "duplicate", "fingerprint"]
)
def test_foreign_batch_duplicate_and_definition_changes_fail_closed(tmp_path, mutation):
    root, plan, state, _, _ = fixture(tmp_path)
    if mutation == "plan_prefix":
        plan["session_prefix"] = "foreign"
    elif mutation == "state_prefix":
        state["session_prefix"] = "foreign"
    elif mutation == "adopt":
        plan["adopt_sessions"] = [plan["sessions"][0]]
    elif mutation == "sessions":
        plan["sessions"][0] = "foreign-a"
    elif mutation == "duplicate":
        plan["jobs"].append(plan["jobs"][0])
    else:
        state["jobs"][plan["jobs"][0]["id"]]["fingerprint"] = "edited"
    with pytest.raises(ValueError):
        scheduling.propose(plan, state, root=root)


@pytest.mark.parametrize("missing", ["dose", "state"])
def test_missing_dose_admission_or_state_returns_waiting_without_permutation(tmp_path, missing):
    root, plan, state, _, _ = fixture(tmp_path)
    if missing == "dose":
        plan["jobs"] = [j for j in plan["jobs"] if j["id"] != scheduling.DOSE]
    else:
        del state["jobs"][scheduling.DOSE]
    result, receipt = scheduling.propose(plan, state, root=root)
    assert result is plan
    assert receipt["status"] == "waiting_priority_admission_or_live_state"
    assert receipt["changed"] is False and receipt["queue_writes_performed"] == 0


@pytest.mark.parametrize("mutation", ["model", "asset"])
def test_priority_actual_model_and_asset_are_verified(tmp_path, mutation):
    root, plan, state, _, _ = fixture(tmp_path)
    path = root / ("experiments/configs/" + scheduling.PRIORITY[2] + ".toml")
    path.write_bytes(
        path.read_bytes().replace(b"Qwen/Qwen3.5-27B", b"Qwen/Qwen3.5-9B")
        if mutation == "model"
        else path.read_bytes().replace(scheduling.ASSET_SHA.encode(), b"0" * 64)
    )
    with pytest.raises(ValueError):
        scheduling.propose(plan, state, root=root)


def test_guarded_opt_in_changes_only_temporary_queue_order_and_counts_actual_write(tmp_path):
    root, plan, state, queue, state_path = fixture(tmp_path)
    before, before_state = queue.read_bytes(), state_path.read_bytes()
    proposed, receipt = scheduling.propose(plan, state, root=root)
    committed = scheduling.apply_guarded(
        queue, state_path, before, before_state, proposed, receipt, root=root
    )
    assert committed["status"] == "applied" and committed["queue_writes_performed"] == 1
    assert committed["state_writes_performed"] == 0
    assert json.loads(queue.read_bytes()) == proposed
    assert state_path.read_bytes() == before_state
    second, repeated = scheduling.propose(proposed, state, root=root)
    untouched = queue.read_bytes()
    no_write = scheduling.apply_guarded(
        queue, state_path, untouched, before_state, second, repeated, root=root
    )
    assert no_write["queue_writes_performed"] == 0 and no_write["status"] == "unchanged"
    assert queue.read_bytes() == untouched


@pytest.mark.parametrize("changed", ["queue", "state", "config", "proposed"])
def test_CAS_and_forged_permutation_fail_without_any_queue_replacement(tmp_path, changed):
    root, plan, state, queue, state_path = fixture(tmp_path)
    before, before_state = queue.read_bytes(), state_path.read_bytes()
    proposed, receipt = scheduling.propose(plan, state, root=root)
    if changed == "queue":
        queue.write_bytes(before + b"\n")
    elif changed == "state":
        state_path.write_bytes(before_state + b"\n")
    elif changed == "config":
        config = root / receipt["priority_config_proofs"][scheduling.DOSE]["config_path"]
        config.write_bytes(config.read_bytes() + b"\n")
    else:
        proposed = copy.deepcopy(proposed)
        proposed["jobs"][0]["max_attempts"] = 2
    unchanged = queue.read_bytes()
    with pytest.raises(ValueError):
        scheduling.apply_guarded(
            queue, state_path, before, before_state, proposed, receipt, root=root
        )
    assert queue.read_bytes() == unchanged


def test_live_state_change_between_first_CAS_and_atomic_replace_is_rejected(tmp_path, monkeypatch):
    root, plan, state, queue, state_path = fixture(tmp_path)
    before, before_state = queue.read_bytes(), state_path.read_bytes()
    proposed, receipt = scheduling.propose(plan, state, root=root)
    real_fsync = scheduling.os.fsync

    def external_supervisor_update_after_temporary_write(fd):
        real_fsync(fd)
        state_path.write_bytes(before_state + b"\n")

    monkeypatch.setattr(scheduling.os, "fsync", external_supervisor_update_after_temporary_write)
    with pytest.raises(ValueError, match="before_atomic_replace"):
        scheduling.apply_guarded(
            queue, state_path, before, before_state, proposed, receipt, root=root
        )
    assert queue.read_bytes() == before
    assert not list(queue.parent.glob("*.priority.tmp"))


def test_forward_heartbeat_only_does_not_block_live_scheduling(tmp_path, monkeypatch):
    root, plan, state, queue, state_path = fixture(tmp_path)
    state["updated_at"] = "2026-10-06T17:30:00+00:00"
    state_path.write_bytes(scheduling.encoded(state))
    before, before_state = queue.read_bytes(), state_path.read_bytes()
    proposed, receipt = scheduling.propose(plan, state, root=root)
    real_fsync = scheduling.os.fsync

    def heartbeat(fd):
        real_fsync(fd)
        state_path.write_bytes(
            scheduling.encoded({**state, "updated_at": "2026-10-06T17:30:01+00:00"})
        )

    monkeypatch.setattr(scheduling.os, "fsync", heartbeat)
    result = scheduling.apply_guarded(
        queue, state_path, before, before_state, proposed, receipt, root=root
    )
    assert result["status"] == "applied"
    assert result["state_writes_performed"] == 0
    assert result["only_forward_top_level_heartbeat_ignored"] is True
    assert json.loads(state_path.read_bytes())["updated_at"].endswith("01+00:00")


@pytest.mark.parametrize("change", ["job", "active", "protected", "PID", "backwards", "naive"])
def test_heartbeat_cannot_hide_any_scheduling_change(tmp_path, change):
    _, _, state, _, _ = fixture(tmp_path)
    state["updated_at"] = "2026-10-06T17:30:00+00:00"
    other = copy.deepcopy(state)
    other["updated_at"] = "2026-10-06T17:30:01+00:00"
    if change == "job":
        other["jobs"][scheduling.DOSE]["status"] = "running"
    elif change == "active":
        other["active_sessions"] = {scheduling.PREFIX + "-a": scheduling.DOSE}
    elif change == "protected":
        other["protected_sessions"] = {scheduling.PREFIX + "-a": scheduling.DOSE}
    elif change == "PID":
        other["owned_sessions"]["do_not_touch"]["PID"] += 1
    elif change == "backwards":
        other["updated_at"] = "2026-10-06T17:29:00+00:00"
    else:
        other["updated_at"] = "2026-10-06T17:30:01"
    assert not scheduling.guarded_state_equal(scheduling.encoded(state), scheduling.encoded(other))
