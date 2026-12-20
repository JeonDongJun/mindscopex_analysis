import copy
import json

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts.retry_source_upload_failures_20261006 import PREFIX, propose


def fixture(tmp_path):
    jobs, states = [], {}
    for chunk in (1, 2, 3):
        name = PREFIX + f"{chunk:02d}"
        job = {"id": name, "config": name + ".toml"}
        run = tmp_path / "results/runs" / name
        run.mkdir(parents=True)
        (run / "source.zip").write_bytes(b"archive")
        log = tmp_path / (name + ".log")
        log.write_text(f"colab upload -s owned-a {run.as_posix()}/source.zip remote\n"
                       "EOF occurred\n")
        states[name] = {"status": "failed", "attempts": 1,
                        "fingerprint": fingerprint(job), "log": str(log)}
        jobs.append(job)
    return {"deadline": "23:00", "jobs": jobs}, {"deadline": "23:00", "jobs": states}


def test_preserves_science_original_failures_and_idempotent_aliases(tmp_path):
    plan, state = fixture(tmp_path)
    before = json.dumps([plan, state], sort_keys=True)
    p, proofs = propose(plan, state, root=tmp_path)
    assert len(p["jobs"]) == 6 and len(proofs) == 3
    assert before == json.dumps([plan, state], sort_keys=True)
    for old, new in zip(plan["jobs"], p["jobs"][3:], strict=True):
        assert {**new, "id": old["id"]} == old
    again, proofs = propose(p, state, root=tmp_path)
    assert again == p and not proofs


@pytest.mark.parametrize("kind", ("completed", "exec", "artifacts", "fingerprint"))
def test_reject_any_possible_completed_or_remote_execution(tmp_path, kind):
    plan, state = fixture(tmp_path)
    row = state["jobs"][PREFIX + "01"]
    if kind == "completed":
        row["status"] = "succeeded"
    elif kind == "fingerprint":
        row["fingerprint"] = "changed"
    elif kind == "exec":
        from pathlib import Path
        log = Path(row["log"])
        log.write_text(log.read_text() + "colab exec\n")
    else:
        (tmp_path / "results/runs" / (PREFIX + "01") / "artifacts").mkdir()
    with pytest.raises(ValueError):
        propose(plan, state, root=tmp_path)


def test_changed_alias_cannot_modify_science(tmp_path):
    plan, state = fixture(tmp_path)
    p, _ = propose(plan, state, root=tmp_path)
    bad = copy.deepcopy(p)
    bad["jobs"][-1]["config"] = "other.toml"
    with pytest.raises(ValueError):
        propose(bad, state, root=tmp_path)
