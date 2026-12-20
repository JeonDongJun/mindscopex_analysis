"""Lightweight owned-session/deadline and presentation lifecycle regressions."""

import copy
import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import run_layer_data_20261007 as batch

NOW = datetime(2026, 10, 7, 4, 0, tzinfo=UTC)


def jobs():
    return [
        {
            "id": batch.PREFIX + str(i),
            "config": f"experiments/configs/test_{i}.toml",
            "model_id": model,
            "max_attempts": 1,
            "collection_timeout_seconds": 600,
            "max_collection_attempts": 3,
            "depends_on": [],
            "unknown_note": {"keep": i},
        }
        for i, model in enumerate(batch.MODELS)
    ]


def fixture_plan():
    return batch.plan_for(jobs(), now=NOW)


def input_files():
    files = {}
    for i, entry in enumerate(jobs()):
        files[entry["config"]] = (
            f'[run]\nname="{entry["id"]}"\njob="layer_data_causal_screen_20261007"\n'
            f'[model]\nid="{entry["model_id"]}"\n'
        ).encode()
        files[f"experiments/assets/test_{i}.json"] = b"{}"
    return files


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "PLAN", tmp_path / "experiments/queues/layer_data_20261007.json")
    monkeypatch.setattr(batch, "OUTPUT", tmp_path / "results/analysis/layer_data_20261007")
    monkeypatch.setattr(batch, "SNAPSHOT", batch.OUTPUT / "state.json")
    monkeypatch.setattr(batch, "NATIVE", tmp_path / "native")
    return tmp_path


def test_exact_four_owned_models_finite_safety_and_no_job_mutation():
    entries = jobs()
    before = copy.deepcopy(entries)
    plan = batch.plan_for(entries, now=NOW)
    assert batch.validate_owned(plan, now=NOW) == NOW + timedelta(hours=6)
    assert entries == plan["jobs"] == before
    plan["jobs"][0]["unknown_note"]["keep"] = "new"
    assert entries == before


@pytest.mark.parametrize(
    "key,value",
    [
        ("sessions", ["foreign-a"]),
        ("adopt_sessions", ["ldx1007-a"]),
        ("session_prefix", "targeted1007"),
        ("remote_health_probes", False),
        ("cleanup_reserve_seconds", 300.0),
        ("checkpoint_interval_seconds", 301),
        ("queue_extension_grace_seconds", 1),
        ("session_retry_seconds", False),
        ("collection_retry_delay_seconds", 600),
        ("planned_models", batch.MODELS[:3]),
        ("prespecified_layers_zero_based", [55]),
    ],
)
def test_foreign_or_altered_safety_policy_rejected(key, value):
    plan = fixture_plan()
    plan[key] = value
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


@pytest.mark.parametrize("hours", [0, -1, 5, 7, 100])
def test_deadline_extension_or_shortening_not_silent(hours):
    plan = fixture_plan()
    plan["deadline"] = (NOW + timedelta(hours=hours)).isoformat()
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


def test_naive_dates_and_expired_launch_rejected_but_final_report_allowed():
    plan = fixture_plan()
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW + timedelta(hours=7))
    batch.validate_owned(plan, now=NOW + timedelta(hours=7), allow_expired=True)
    plan["started_at_utc"] = NOW.replace(tzinfo=None).isoformat()
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)
    with pytest.raises(ValueError):
        batch.plan_for(jobs(), now=NOW.replace(tzinfo=None))


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_attempts", 2),
        ("max_attempts", True),
        ("collection_timeout_seconds", 601),
        ("max_collection_attempts", 2),
        ("depends_on", ["foreign"]),
        ("model_id", "different-model"),
        ("id", "foreign-job"),
    ],
)
def test_job_inventory_and_one_actual_attempt(key, value):
    plan = fixture_plan()
    plan["jobs"][0][key] = value
    with pytest.raises(ValueError):
        batch.validate_owned(plan, now=NOW)


def test_exact_four_no_duplicate_or_fifth_jobs():
    for entries in (jobs()[:3], jobs() + [jobs()[0]], [jobs()[0]] * 4):
        with pytest.raises(ValueError):
            batch.validate_owned(batch.plan_for(entries, now=NOW), now=NOW)


def test_commands_are_explicit_no_global_status_prune_or_shell():
    argv = batch.commands(fixture_plan(), now=NOW)
    assert "--watchdog" in argv["controller"]
    assert argv["credentials"][argv["credentials"].index("--sessions") + 1 :][:3] == batch.SESSIONS
    assert argv["credentials"][-4:] == [
        "--interval-seconds",
        "120",
        "--expiry-margin-seconds",
        "600",
    ]
    assert argv["report"][0] == str(batch.CPU_PYTHON)
    assert argv["report"][-1] == "--report"
    assert not any(
        v in {"status", "prune", "reset", "start", "bash", "-c"}
        for command in argv.values()
        for v in command
    )


def test_prepare_default_pure_and_keeps_verbatim_helper_jobs(isolated, monkeypatch):
    expected = jobs()
    monkeypatch.setattr(
        batch,
        "helper",
        lambda: SimpleNamespace(
            build_inputs=lambda **kwargs: (input_files(), expected, {"planned_slots": 3190})
        ),
    )
    before = list(isolated.rglob("*"))
    result = batch.prepare(now=NOW)
    assert list(isolated.rglob("*")) == before
    assert result["new_jobs"] == expected
    assert result["applied"] is False and result["GPU_or_API_calls"] == 0
    assert len(result["proposed_files"]) == 8


def test_conflicting_input_refused_before_any_materialization(isolated):
    files = input_files()
    old = batch.input_path(next(iter(files)))
    old.parent.mkdir(parents=True)
    old.write_bytes(b"user changes")
    with pytest.raises(ValueError, match="byte_exact"):
        batch.check_inputs(files, jobs())
    assert len([p for p in isolated.rglob("*") if p.is_file()]) == 1
    assert old.read_bytes() == b"user changes"


@pytest.mark.parametrize(
    "relative",
    ["../outside.json", "/tmp/outside.json", "results/foo.json", "experiments\\foo.json"],
)
def test_escaping_or_noncanonical_input_rejected(isolated, relative):
    with pytest.raises(ValueError):
        batch.input_path(relative)


def test_apply_uses_one_locked_new_queue_no_foreign_state(isolated, monkeypatch):
    files, expected = input_files(), jobs()
    fake_lock = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
    monkeypatch.setitem(sys.modules, "fcntl", fake_lock)
    monkeypatch.setattr(batch.sys, "platform", "linux")
    monkeypatch.setattr(
        batch,
        "helper",
        lambda: SimpleNamespace(build_inputs=lambda **kwargs: (files, expected, {})),
    )
    monkeypatch.setattr(batch, "validate_plan", lambda plan, root: plan)
    result = batch.prepare(now=NOW, apply=True)
    assert result["applied"] is True
    assert json.loads(batch.PLAN.read_bytes())["jobs"] == expected
    for name, raw in files.items():
        assert (isolated / name).read_bytes() == raw
    before = batch.PLAN.read_bytes()
    with pytest.raises(ValueError, match="Never_replace"):
        batch.prepare(now=NOW, apply=True)
    assert batch.PLAN.read_bytes() == before


def test_dry_run_never_creates_native_lock_or_starts_process(isolated, monkeypatch):
    batch.PLAN.parent.mkdir(parents=True)
    batch.PLAN.write_text(json.dumps(fixture_plan()), encoding="utf-8")
    original_commands = batch.commands
    monkeypatch.setattr(batch, "commands", lambda plan: original_commands(plan, now=NOW))
    monkeypatch.setattr(batch.subprocess, "Popen", lambda *a, **k: pytest.fail("GPU launch"))
    result = batch.run(dry_run=True)
    assert result["GPU_or_API_calls"] == 0
    assert not batch.NATIVE.exists()


def record(i, model, **extra):
    row = {
        "model_id": model,
        "case_id": f"case_{i}",
        "condition_key": f"base_{i}",
        "diagnostic_scope": "baseline_behavior",
        "layer_zero_based": None,
        "unit_id": None,
        "arm": "baseline",
        "condition": "numeric_control",
        "primary_type": "relation",
        "split": "safety_only",
        "correct_answer": "5",
        "answer": "5",
        "answer_label": "correct",
        "valid_complete_answer": True,
        "hit_max_tokens": False,
        "generation_calls": 1,
        "alias_of": None,
        "elapsed_seconds": 0.5,
    }
    row.update(extra)
    return row


def science_proof(model, extras=()):
    rows = [record(i, model) for i in range(100)]
    rows.extend(extras)
    n = 2890 if model == batch.MODELS[2] else 100
    attempts = [{"key": r["condition_key"]} for r in rows]
    attempts += [{"key": f"unavailable_{i}"} for i in range(n - len(rows))]
    return {
        "status": batch.AUDIT_STATUS,
        "archive_sha256": "a" * 64,
        "rows": rows,
        "attempts": attempts,
        "file_sha256": {},
        "attempt_counts": {},
        "layer_effect_counts": [],
        "summary": {},
        "elapsed_seconds": 78,
    }


def arm(i=0, **extra):
    fields = dict(
        condition_key="arm_" + str(i),
        arm="donor",
        unit_id="unit1",
        layer_zero_based=55,
        diagnostic_scope="forward_steering",
        answer="7",
        answer_label="other",
    )
    fields.update(extra)
    return record(i, batch.MODELS[2], **fields)


def test_reverse_and_last_layer_not_in_forward_damage(isolated, monkeypatch):
    extra = [
        arm(),
        arm(1, diagnostic_scope="reverse_clean_donor_sensitivity"),
        arm(2, layer_zero_based=63, diagnostic_scope="direct_readout_control"),
    ]
    proof = science_proof(batch.MODELS[2], extra)
    rows, attempts = batch.scoped_rows(proof, batch.MODELS[2])
    rows = [{"job_id": "test", **r} for r in rows]
    groups, counts = batch.aggregate(rows, {"test": attempts})
    forward = [g for g in groups if g["diagnostic_scope"] == "forward_steering"]
    reverse = [g for g in groups if g["diagnostic_scope"] == "reverse_clean_donor_sensitivity"]
    readout = [g for g in groups if g["diagnostic_scope"] == "direct_readout_control"]
    assert sum(g["damaged"] for g in forward) == 1
    assert sum(g["damaged"] for g in reverse) == 1
    assert sum(g["damaged"] for g in readout) == 1
    assert counts["test"]["planned_slots"] == 2890
    assert counts["test"]["available_slots"] == 103
    assert counts["test"]["unavailable_slots"] == 2787


def test_alias_slots_not_actual_generations_or_timing():
    row = arm(generation_calls=0, alias_of="base_0", elapsed_seconds=999)
    rows, _ = batch.scoped_rows(science_proof(batch.MODELS[2], [row]), batch.MODELS[2])
    assert len(rows) == 101 and sum(r["generation_calls"] for r in rows) == 100
    timings = batch.timing_rows(rows)
    assert len(timings) == 1 and timings[0]["sum_seconds"] == 50
    assert timings[0]["actual_generation_calls"] == 100


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generation_calls": False},
        {"generation_calls": 2},
        {"valid_complete_answer": 1},
        {"elapsed_seconds": -1},
        {"elapsed_seconds": float("nan")},
        {"layer_zero_based": True},
        {"layer_zero_based": 63},
        {"alias_of": "foreign", "generation_calls": 0},
    ],
)
def test_invalid_row_accounting_refused(kwargs):
    with pytest.raises(ValueError):
        batch.scoped_rows(science_proof(batch.MODELS[2], [arm(**kwargs)]), batch.MODELS[2])


def test_invalid_and_truncated_outputs_are_damage_not_scored_numeric():
    rows, _ = batch.scoped_rows(
        science_proof(
            batch.MODELS[2],
            [
                arm(valid_complete_answer=False, answer="5", answer_label="invalid"),
                arm(
                    1,
                    valid_complete_answer=False,
                    answer="5",
                    answer_label="truncated",
                    hit_max_tokens=True,
                ),
            ],
        ),
        batch.MODELS[2],
    )
    assert all(r["damaged"] and r["after"] is None for r in rows[-2:])
    assert rows[-2]["invalid_not_truncated"] and rows[-1]["truncated"]


def test_timing_exact_median_nearest_rank_p90():
    result = batch.timing_statistics(list(range(1, 11)))
    assert result["median_seconds"] == 5.5 and result["p90_seconds"] == 9
    assert result["sum_seconds"] == 55
    assert batch.timing_statistics([])["median_seconds"] is None


def install_result(root, entry, proof):
    run = root / "results/runs" / entry["id"]
    (run / "artifacts").mkdir(parents=True)
    config = root / entry["config"]
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes(b"config")
    (run / "config.toml").write_bytes(b"config")
    metadata = [
        {
            "case_id": "case_0",
            "condition": "trap",
            "primary_type": "premise",
            "question": "What is 2 + 3?",
            "correct_answer": "5",
        }
    ]
    for name, data in (
        ("progress.json", {"elapsed_seconds": 77}),
        ("runtime.json", {"elapsed_seconds": 78}),
        ("case_metadata.json", metadata),
    ):
        raw = json.dumps(data).encode()
        (run / "artifacts" / name).write_bytes(raw)
        proof["file_sha256"][name] = hashlib.sha256(raw).hexdigest()
    (run / "analysis.json").write_text(json.dumps(proof), encoding="utf-8")
    return {"status": "succeeded", "run_dir": str(run), "fingerprint": batch.fingerprint(entry)}


def test_all_actual_shaped_jobs_fresh_audits_match_typed_receipts(isolated, monkeypatch):
    plan, state, proofs = fixture_plan(), {"jobs": {}}, {}
    for entry in plan["jobs"]:
        proof = science_proof(entry["model_id"])
        state["jobs"][entry["id"]] = install_result(isolated, entry, proof)
        proofs[entry["id"]] = proof
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda plan, **k: original(plan, now=NOW, **k))
    calls = []

    def audit(run, root):
        calls.append(run.name)
        return proofs[run.name]

    result = batch.collect_report(plan, state, auditor=audit)
    assert len(calls) == 4
    assert result["status"] == "complete_fresh_FULL_verified"
    assert result["final_fresh_scientific_verification"] is True
    assert len(result["rows"]) == 400
    assert result["actual_generation_calls"] == 400
    assert all(r["total_runtime_elapsed_seconds"] == 78 for r in result["runs"])
    markup = batch.render_report(result).decode()
    assert "What is 2 + 3?" in markup and "독립" in markup


@pytest.mark.parametrize(
    "status",
    [
        "pending",
        "running",
        "collecting",
        "analysis_waiting",
        "analyzing",
        "blocked_dependency",
        "failed",
    ],
)
def test_pending_never_calls_science_or_counts_as_failure(isolated, monkeypatch, status):
    plan = fixture_plan()
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda plan, **k: original(plan, now=NOW, **k))
    result = batch.collect_report(
        plan,
        {"jobs": {j["id"]: {"status": status} for j in plan["jobs"]}},
        auditor=lambda *a, **k: pytest.fail("premature science audit"),
    )
    assert result["status"] == "partial_or_pending"
    assert result["rows"] == [] and result["actual_generation_calls"] == 0
    assert all(r["scientific_status"] == "not_yet_verified" for r in result["runs"])


def test_saved_typed_receipt_mismatch_refuses_all_counts(isolated, monkeypatch):
    plan, proof = fixture_plan(), science_proof(batch.MODELS[0])
    record_state = install_result(isolated, plan["jobs"][0], proof)
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda plan, **k: original(plan, now=NOW, **k))
    changed = copy.deepcopy(proof)
    changed["rows"][0]["generation_calls"] = True
    result = batch.collect_report(
        plan, {"jobs": {plan["jobs"][0]["id"]: record_state}}, auditor=lambda *a, **k: changed
    )
    assert result["rows"] == []
    assert result["runs"][0]["scientific_status"] == "fresh_audit_failed"
    assert result["final_fresh_scientific_verification"] is False


def test_preview_cannot_claim_final_success_or_run_fresh_auditor(isolated, monkeypatch):
    plan, state = fixture_plan(), {"jobs": {}}
    for entry in plan["jobs"]:
        state["jobs"][entry["id"]] = install_result(
            isolated, entry, science_proof(entry["model_id"])
        )
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda plan, **k: original(plan, now=NOW, **k))
    monkeypatch.setattr(batch, "helper", lambda: pytest.fail("fresh heavy helper"))
    result = batch.collect_report(plan, state, fresh=False)
    assert result["status"] == "partial_or_pending"
    assert result["cached_controller_summary_display_only"] is True
    assert result["final_fresh_scientific_verification"] is False
    assert all(
        r["scientific_status"] == "cached_controller_audit_display_only" for r in result["runs"]
    )


@pytest.mark.parametrize(
    "flags", [["--apply"], ["--dry-run", "--apply", "--prepare"], ["--dry-run", "--report"]]
)
def test_conflicting_cli_flags_refuse_before_operations(flags):
    with pytest.raises(SystemExit):
        batch.main(flags)


def test_fresh_examples_are_family_balanced_and_not_model_selected():
    known = {
        "case_id": "known",
        "condition": "trap",
        "primary_type": "premise",
        "question": "Known source",
        "correct_answer": "5",
    }
    fresh = [
        {
            **known,
            "case_id": f"fresh_{i}",
            "source_scope": "fresh_same_structure_parameter_variation",
            "semantic_group": f"family_{i}",
            "question": "New fixed input",
        }
        for i in range(6)
    ]
    metadata = [known] * 10 + fresh + [{**fresh[0], "case_id": "other_variant"}]
    selected = batch.select_examples(metadata)
    assert [c["case_id"] for c in selected[:6]] == [f"fresh_{i}" for i in range(6)]
    assert "other_variant" not in {c["case_id"] for c in selected}


@pytest.mark.parametrize("bad", [-1, float("nan"), True])
def test_invalid_total_elapsed_refuses_counts(isolated, monkeypatch, bad):
    plan, proof = fixture_plan(), science_proof(batch.MODELS[0])
    record_state = install_result(isolated, plan["jobs"][0], proof)
    run = isolated / "results/runs" / plan["jobs"][0]["id"]
    raw = json.dumps({"elapsed_seconds": bad}).encode()
    (run / "artifacts/runtime.json").write_bytes(raw)
    proof["file_sha256"]["runtime.json"] = hashlib.sha256(raw).hexdigest()
    proof["elapsed_seconds"] = bad
    (run / "analysis.json").write_text(json.dumps(proof), encoding="utf-8")
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda p, **k: original(p, **{**k, "now": NOW}))
    result = batch.collect_report(
        plan, {"jobs": {plan["jobs"][0]["id"]: record_state}}, auditor=lambda *a, **k: proof
    )
    assert result["rows"] == [] and not result["runs"][0]["available"]


@pytest.mark.parametrize(
    "timeout,failing_refresher", [(False, False), (True, False), (False, True)]
)
def test_finite_run_only_owns_children_and_reports_after_cleanup(
    isolated, monkeypatch, timeout, failing_refresher
):
    batch.PLAN.parent.mkdir(parents=True)
    batch.PLAN.write_text(json.dumps(fixture_plan()), encoding="utf-8")
    monkeypatch.setattr(batch.sys, "platform", "linux")
    monkeypatch.setattr(batch, "CLI_PYTHON", isolated / "fake_cli_python")
    batch.CLI_PYTHON.write_text("fixture", encoding="utf-8")
    monkeypatch.setitem(
        sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None)
    )
    original = batch.validate_owned
    monkeypatch.setattr(batch, "validate_owned", lambda p, **k: original(p, **{**k, "now": NOW}))
    events, children = [], []

    class Child:
        pid = 100

        def __init__(self, controller):
            self.controller, self.running = controller, True

        def poll(self):
            return None if self.running else 0

        def wait(self, timeout):
            assert 0 < timeout <= 6 * 3600 + 600
            if self.controller and self.running and timeout > 20:
                events.append("wait_controller")
                if test_timeout:
                    raise batch.subprocess.TimeoutExpired("fixture", timeout)
            self.running = False
            return 0

        def terminate(self):
            events.append("terminate_owned")
            self.running = False

        def kill(self):
            pytest.fail("unexpected kill")

    test_timeout = timeout

    def popen(argv, **kwargs):
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        assert kwargs["env"]["MKL_NUM_THREADS"] == "1"
        assert kwargs["env"]["PYTHONPYCACHEPREFIX"] == str(batch.NATIVE / "cpu_pycache")
        assert "shell" not in kwargs
        if children and failing_refresher:
            raise OSError("synthetic local launch failure")
        child = Child(controller=not children)
        children.append(child)
        return child

    def final_report(argv, **kwargs):
        assert all(not c.running for c in children)
        assert kwargs["timeout"] == 3600 and argv[-1] == "--report"
        events.append("report")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "Popen", popen)
    monkeypatch.setattr(batch.subprocess, "run", final_report)
    if failing_refresher:
        with pytest.raises(OSError):
            batch.run()
        assert "report" not in events and len(children) == 1
    else:
        result = batch.run()
        assert result["controller_returncode"] == (124 if timeout else 0)
        assert events[-1] == "report" and len(children) == 2
    assert all(not c.running for c in children)
