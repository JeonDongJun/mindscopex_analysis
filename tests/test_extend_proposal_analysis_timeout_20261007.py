"""CPU-light prospective scheduler changes; no model, audit, queue or state execution."""

import copy
import json
import os
import subprocess
import sys

import pytest

from scripts import extend_proposal_analysis_timeout_20261007 as utility


def proposal(key="new_jobs"):
    return {"GPU_calls": 0, "applied": False, "opaque_metadata": {"unchanged": [1, None]}, key: [{
        "id": "prospective_p02", "config": "experiments/configs/prospective.toml",
        "decoding": "greedy", "depends_on": [], "min_remaining_seconds": 1200,
        "timeout_seconds": 3600, "max_attempts": 1, "scientific_flag": False,
        "analysis": [{
            "argv": ["/native/cpu/python", "-X", "pycache_prefix=/isolated", "audit.py",
                     "--analyze-run", "{run_dir}", "--queue", "unchanged.json"],
            "timeout_seconds": 900, "unknown_analysis_key": {"preserve": True},
        }], "native_analysis_cache_isolation": {"already_preserved": True},
    }]}


def extend(value=None, queue=None, target=2400):
    value = proposal() if value is None else value
    return utility.extend_timeouts(value, queue={"jobs": []} if queue is None else queue,
        analysis_timeout_seconds=target, proposal_sha256=utility.digest(utility.encoded(value)))


@pytest.mark.parametrize("key", ["jobs", "new_jobs"])
def test_only_timeout_and_explicit_provenance_change_without_mutating_source(key):
    value = proposal(key)
    before = utility.encoded(value)
    result = extend(value)
    assert utility.encoded(value) == before
    new, old = result[key][0], value[key][0]
    metadata = new.pop(utility.METADATA)
    assert metadata["original_analysis_timeouts_seconds"] == [900]
    assert metadata["requested_analysis_timeout_seconds"] == 2400
    assert metadata["original_proposal_sha256"] == utility.digest(before)
    assert metadata["original_analysis"] == old["analysis"]
    new["analysis"][0]["timeout_seconds"] = 900
    assert utility.encoded(result) == before
    assert metadata["analysis_argv_changed"] is False
    assert metadata["deadline_policy_changed"] is False


@pytest.mark.parametrize("target", [899, 3601, 0, -1, True, 2400.0, "2400", None])
def test_new_timeout_is_bounded_exact_integer(target):
    with pytest.raises(ValueError):
        extend(target=target)


@pytest.mark.parametrize("old", [True, 900.0, "900", None, 0, -1, 3601])
def test_original_timeout_must_be_declared_positive_integer(old):
    value = proposal()
    value["new_jobs"][0]["analysis"][0]["timeout_seconds"] = old
    with pytest.raises(ValueError):
        extend(value)


def test_shortening_any_step_is_refused_and_source_unchanged():
    value = proposal()
    value["new_jobs"][0]["analysis"].append({"argv": ["same.py"], "timeout_seconds": 3000})
    before = utility.encoded(value)
    with pytest.raises(ValueError, match="shortening"):
        extend(value)
    assert utility.encoded(value) == before
    result = extend(value, target=3600)
    assert [a["timeout_seconds"] for a in result["new_jobs"][0]["analysis"]] == [3600, 3600]


def test_equal_timeout_is_transparent_and_never_shortens():
    result = extend(target=900)
    assert result["new_jobs"][0]["analysis"][0]["timeout_seconds"] == 900
    assert result["new_jobs"][0][utility.METADATA]["original_analysis_timeouts_seconds"] == [900]


@pytest.mark.parametrize("mutation", ["both_keys", "empty", "no_analysis", "empty_analysis",
                                     "no_argv", "argv_string", "argv_empty", "argv_nonstring",
                                     "duplicate", "missing_config", "derived", "bad_queue"])
def test_malformed_or_ambiguous_prospective_recipes_fail_closed(mutation):
    value, queue = proposal(), {"jobs": []}
    job = value["new_jobs"][0]
    if mutation == "both_keys":
        value["jobs"] = copy.deepcopy(value["new_jobs"])
    elif mutation == "empty":
        value["new_jobs"] = []
    elif mutation == "no_analysis":
        job.pop("analysis")
    elif mutation == "empty_analysis":
        job["analysis"] = []
    elif mutation == "no_argv":
        job["analysis"][0].pop("argv")
    elif mutation == "argv_string":
        job["analysis"][0]["argv"] = "shell command"
    elif mutation == "argv_empty":
        job["analysis"][0]["argv"] = []
    elif mutation == "argv_nonstring":
        job["analysis"][0]["argv"] = [True]
    elif mutation == "duplicate":
        value["new_jobs"].append(copy.deepcopy(job))
    elif mutation == "missing_config":
        job.pop("config")
    elif mutation == "derived":
        job[utility.METADATA] = {}
    else:
        queue = {"jobs": [None]}
    with pytest.raises(ValueError):
        extend(value, queue)


@pytest.mark.parametrize("same_id", [True, False])
def test_already_queued_id_or_aliased_config_is_never_rewritten(same_id):
    old = proposal()["new_jobs"][0]
    queue = {"jobs": [{"id": old["id"] if same_id else "short_alias",
                       "config": "different.toml" if same_id else old["config"]}]}
    before = utility.encoded(queue)
    with pytest.raises(ValueError, match="admitted"):
        extend(queue=queue)
    assert utility.encoded(queue) == before


def files(tmp_path):
    source = tmp_path / "experiments/plans/original.json"
    queue = tmp_path / utility.QUEUE
    source.parent.mkdir(parents=True)
    queue.parent.mkdir(parents=True)
    source.write_bytes(b" \n" + utility.encoded(proposal()))
    queue.write_bytes(utility.encoded({"jobs": [{"id": "unrelated", "config": "old.toml"}]}))
    return source, queue, tmp_path / "experiments/plans/derived.json"


def test_prepare_saves_only_new_derived_file_and_records_raw_not_canonical_proposal_SHA(tmp_path):
    source, queue, output = files(tmp_path)
    before = {p: p.read_bytes() for p in (source, queue)}
    result = utility.prepare(source, output, analysis_timeout_seconds=2400, root=tmp_path)
    assert result["queue_writes"] == result["state_writes"] == result["GPU_calls"] == 0
    data = json.loads(output.read_bytes())
    metadata = data["new_jobs"][0][utility.METADATA]
    assert metadata["original_proposal_sha256"] == utility.digest(before[source])
    assert metadata["original_proposal_sha256"] != utility.digest(utility.encoded(proposal()))
    assert {p: p.read_bytes() for p in (source, queue)} == before
    assert utility.prepare(source, output, analysis_timeout_seconds=2400, root=tmp_path) == result
    output.write_bytes(b"existing different derived file")
    with pytest.raises(ValueError, match="overwritten"):
        utility.prepare(source, output, analysis_timeout_seconds=2400, root=tmp_path)
    assert output.read_bytes() == b"existing different derived file"


@pytest.mark.parametrize("target", ["source", "queue"])
def test_source_or_queue_can_never_be_output(tmp_path, target):
    source, queue, _ = files(tmp_path)
    with pytest.raises(ValueError, match="separate"):
        utility.prepare(source, source if target == "source" else queue,
                        analysis_timeout_seconds=2400, root=tmp_path)


def test_queue_changed_during_validation_prevents_any_derived_write(tmp_path, monkeypatch):
    source, queue, output = files(tmp_path)
    original = utility.extend_timeouts

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        queue.write_bytes(utility.encoded({"jobs": [{"id": "prospective_p02"}]}))
        return result

    monkeypatch.setattr(utility, "extend_timeouts", change)
    with pytest.raises(ValueError, match="changed_during"):
        utility.prepare(source, output, analysis_timeout_seconds=2400, root=tmp_path)
    assert not output.exists()


def test_cli_uses_no_model_or_heavy_import_and_writes_only_named_new_output(tmp_path):
    source, queue, output = files(tmp_path)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    script = utility.ROOT / "scripts/extend_proposal_analysis_timeout_20261007.py"
    result = subprocess.run([sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pycache"),
                             str(script), "--proposal", str(source), "--output", str(output),
                             "--analysis-timeout-seconds", "2400", "--queue", str(queue)],
                            env=env, capture_output=True, check=True, text=True, timeout=20)
    assert json.loads(result.stdout)["prepared"] is True and output.is_file()
    probe = subprocess.run([sys.executable, "-X", "pycache_prefix=" + str(tmp_path / "pycache"),
                           "-c", "import sys; from scripts import "
                           "extend_proposal_analysis_timeout_20261007; "
                           "assert 'torch' not in sys.modules"], cwd=utility.ROOT, env=env,
                          capture_output=True, check=True, text=True, timeout=20)
    assert not probe.stdout
