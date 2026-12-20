"""No-GPU audits, exact transport guards and unpooled scientific summaries."""

import hashlib
import json
import subprocess
import sys
import tomllib
import zipfile

import pytest

from scripts import report_lure_features_20261018 as report


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def full_bundle(tmp_path):
    run = tmp_path / "owned"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    name = "research_20261018_lure_frozen_confirmation_2b"
    remote = "/content/mindscopex_artifacts/" + name
    (run / "config.toml").write_text(
        f'[run]\nname="{name}"\njob="{report.JOB}"\n'
        '[model]\nid="Qwen/Qwen3.5-2B"\n[probe]\nphase="frozen_confirmation"\n',
        encoding="utf-8",
    )
    payload = {
        name: b"{}" if name.endswith(".json") else b"not a science proof"
        for name in report.REQUIRED
    }
    payload["artifact_manifest.json"] = json.dumps(
        {
            "run_name": name,
            "job": report.JOB,
            "job_returncode": 0,
            "remote_run_dir": remote,
            "files": [
                {"name": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in payload.items()
            ],
        }
    ).encode()
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, raw in payload.items():
            archive.writestr(name, raw)
            (artifacts / name).write_bytes(raw)
    digest = report.legacy.previous.sha_file(run / "artifacts.zip")
    write_json(
        run / "collection_receipt.json",
        {
            "scope": "full",
            "archive_sha256": digest,
            "archive_bytes": (run / "artifacts.zip").stat().st_size,
            "not_collected_from_full_manifest": [],
            "json_files": {
                name: {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in payload.items()
                if name.endswith(".json")
            },
        },
    )
    write_json(
        run / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete", "remote_run_dir": remote},
    )
    write_json(
        run / "exec_status.json",
        {"returncode": 0, "failure_codes": [], "done_marker_seen": True, "archive_sha256": digest},
    )
    return run


def test_complete_transport_is_not_scientific_success(full_bundle):
    _, phase, values, hashes, _ = report.verify_full(full_bundle)
    assert phase == "frozen_confirmation"
    assert report.REQUIRED <= hashes.keys()
    assert "results.json" in values
    assert report.audit_run(full_bundle, root=full_bundle.parent)["verified"] is False


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("exec_status.json", "returncode", False),
        ("exec_status.json", "returncode", 1),
        ("exec_status.json", "done_marker_seen", False),
        ("exec_status.json", "failure_codes", ["runtime_error"]),
        ("exec_status.json", "archive_sha256", "0" * 64),
        ("collection_status.json", "compute_status", "running"),
        ("collection_receipt.json", "scope", "partial"),
        ("collection_receipt.json", "archive_bytes", 0),
        ("collection_receipt.json", "not_collected_from_full_manifest", ["captured_states.pt"]),
    ],
)
def test_transport_is_fail_closed(full_bundle, file, key, value):
    path = full_bundle / file
    data = report.read(path)
    data[key] = value
    write_json(path, data)
    with pytest.raises(ValueError):
        report.verify_full(full_bundle)


def test_changed_member_is_not_accepted(full_bundle):
    (full_bundle / "artifacts/captured_states.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Local_bytes_must_equal"):
        report.verify_full(full_bundle)


def test_foreign_namespace_rejected(full_bundle):
    path = full_bundle / "config.toml"
    path.write_text(path.read_text().replace("20261018", "20261019"), encoding="utf-8")
    with pytest.raises(ValueError, match="Owned_Oct18"):
        report.verify_full(full_bundle)


def row(cid, *, answer="2", label="other", condition="trap", world="shared", digit="3"):
    return {
        "case_id": cid,
        "pair_id": world,
        "world_id": world,
        "split": "CONFIRM",
        "semantic_lineage": "new_rule",
        "condition": condition,
        "correct_answer": digit,
        "answer": answer,
        "answer_label": label,
        "new_rule_relative_to_this_fit_dataset": True,
    }


def edit(
    before,
    *,
    arm="fixed_candidate",
    answer="3",
    label="correct",
    seed=0,
    layer=31,
    norm=4.0,
    alpha=0.5,
    candidate="frozen_L31",
):
    return dict(
        before,
        arm=arm,
        layer=layer,
        region="last_prefill",
        candidate_id=candidate,
        alpha=alpha,
        random_direction_seed=seed,
        status="available",
        actual_BF16_edit_l2=norm,
        answer=answer,
        answer_label=label,
        repair=before["answer_label"] != "correct" and label == "correct",
        harm=before["answer_label"] == "correct" and label != "correct",
    )


def test_sentence_variants_are_one_world_not_three_discoveries():
    behavior = [row(str(i)) for i in range(3)]
    effects = report.effect_counts([edit(b) for b in behavior], behavior)
    assert len(effects) == 1
    assert effects[0]["repairs"] == 3
    assert effects[0]["repaired_worlds"] == 1
    assert effects[0]["cases"] == 3


def test_lure_and_OTHER_and_digits_never_pool():
    behavior = [row("a", label="lure"), row("b"), row("c", digit="4")]
    effects = report.effect_counts([edit(b) for b in behavior], behavior)
    assert len(effects) == 3
    assert {e["baseline_error"] for e in effects} == {"lure", "other"}
    assert {e["answer_digit"] for e in effects} == {"3", "4"}


def test_unavailable_and_BF16_noop_are_not_zero_effect_samples():
    behavior = [row("a"), row("b"), row("c")]
    rows = [
        edit(behavior[0]),
        edit(behavior[1], norm=0.0),
        dict(edit(behavior[2]), status="unavailable"),
    ]
    effect = report.effect_counts(rows, behavior)[0]
    assert effect["planned"] == 3 and effect["available"] == 2
    assert effect["unavailable"] == 1 and effect["BF16_noop"] == 1
    assert effect["actual_nonzero"] == effect["repairs"] == 1


def test_RD_uses_same_case_own_layer_norm_not_arm_alpha_label():
    base = row("a")
    rows = [
        edit(base, alpha=0.5),
        edit(base, arm="random_direction", seed=19101, alpha=1.0, norm=4.01),
    ]
    comparison = report.rd_comparisons(rows, [base])
    assert len(comparison) == 1 and comparison[0]["same_case_matched_count"] == 1
    assert comparison[0]["alpha"] == 0.5
    rows[-1]["actual_BF16_edit_l2"] = 9
    assert report.rd_comparisons(rows, [base]) == []


def test_SAE_RD_matches_suppression_not_amplification():
    base = row("a")
    rows = [
        edit(base, arm="SAE_suppression", alpha=1.0),
        edit(base, arm="SAE_amplification", alpha=-1.0, norm=8),
        edit(base, arm="random_direction", seed=19101, alpha=1.0),
    ]
    assert report.rd_comparisons(rows, [base])[0]["same_case_matched_count"] == 1


def test_counterfactual_and_ordinary_harm_are_separate():
    behavior = [
        row("a", label="correct", condition="counterfactual"),
        row("b", label="correct", condition="ordinary"),
    ]
    rows = [edit(b, label="other", answer="1") for b in behavior]
    summaries = report.policy_summary(rows, behavior)
    assert {s["condition"]: s["harms"] for s in summaries} == {
        "trap": 0,
        "counterfactual": 1,
        "ordinary": 1,
    }
    assert sum(s["after_output_one"] for s in summaries) == 2


def test_actual_intervention_is_not_hidden_when_no_latest_baseline():
    entry = {
        "verified": True,
        "model_id": "Qwen/Qwen3.5-9B",
        "phase": "sae_discovery",
        "effects": [{"actual_nonzero": 1, "layer": 23}],
        "baseline_counts": [],
    }
    assert "sae_discovery" in report.five_lines([entry])[2]
    assert "비제로 개입 없음" not in report.five_lines([entry])[2]


def test_failures_are_not_zeros_or_verified():
    lines = report.five_lines([{"verified": False, "status": "failed"}])
    assert "0/1" in lines[0]
    assert "오답 0개로 세지" in lines[0]


def test_missing_run_and_cli_fail_closed(tmp_path, capsys):
    checked = report.audit_run(tmp_path / "missing", root=tmp_path)
    assert not checked["verified"] and not checked["FULL_verified"]
    assert report.main(["--audit-run", str(tmp_path / "missing")]) == 1
    assert json.loads(capsys.readouterr().out)["verified"] is False


def test_save_only_new_separate_destinations(tmp_path):
    payload = {"status": "partial", "runs": [], "five_line_summary": report.five_lines([])}
    output, slides = tmp_path / "output", tmp_path / "presentation"
    report.save_report(payload, output, presentation_root=slides)
    for path in (output, slides):
        assert (path / "summary.json").is_file()
        assert (path / "final.html").is_file()
        assert (path / "five_line_summary.txt").is_file()
        assert (path / "effects.csv").is_file()


def test_cpu_only_import_in_clean_process():
    code = (
        "import sys; import scripts.report_lure_features_20261018; "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=report.ROOT, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


def test_old_reporter_and_worker_files_stay_frozen():
    assert hashlib.sha256(report.previous.FROZEN_REPORTER.read_bytes()).hexdigest() == (
        report.previous.FROZEN_REPORTER_SHA256
    )
    worker = report.ROOT / "experiments/jobs/jlens_followup_20261010.py"
    assert hashlib.sha256(worker.read_bytes()).hexdigest() == report.previous.FROZEN_WORKER_SHA256


def test_capture_instrumentation_not_an_independent_accuracy_trial():
    values = {
        "results.json": {"planned_inventory": {"capture_case_ids": []}},
        "summary.json": {},
        "stage_complete.json": {},
        "behavior.json": [],
        "capture_instrumentation.json": [{"case_id": "unexpected"}],
    }
    values["results.json"]["capture_instrumentation"] = values["capture_instrumentation.json"]
    config = {"probe": {"phase": "frozen_confirmation"}}
    with pytest.raises(ValueError, match="Exact_current_instrumentation"):
        report.verify_capture_and_calls(values, [], config)


def test_freeze_content_is_linked_to_real_candidate_metadata():
    cases = [{"case_id": "a", "pair_id": "p", "split": "DISC", "semantic_lineage": "rule"}]
    values = {
        "candidate_metadata.json": [],
        "candidate_freeze.json": {},
        "results.json": {"planned_inventory": {"confirmation_case_ids": []}},
        "_hashes": {"candidate_metadata.json": "0" * 64},
    }
    with pytest.raises(ValueError, match="Outcome_independent_DISC_candidate_freeze"):
        report.verify_sae_scope(values, cases, {"probe": {}}, [])


@pytest.fixture
def actual_source_bundle(tmp_path):
    path = report.ROOT / "experiments/configs/research_20261018_lure_frozen_confirmation_9b.toml"
    if not path.is_file():
        pytest.skip("Prepared frozen Oct18 configuration is not present in this checkout")
    config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    probe = config["probe"]
    files = {
        str(path.relative_to(report.ROOT)).replace("\\", "/"),
        "experiments/jobs/lure_features_20261018.py",
        *report.HELPERS.values(),
        *config["provenance"]["worker_contract_sources"],
        probe["dataset_path"],
        probe["model_manifest_path"],
        probe["bank_path"],
        probe["bank_manifest_path"],
    }
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.toml").write_bytes(path.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for name in sorted(files):
            archive.writestr(name, (report.ROOT / name).read_bytes())
    write_json(
        run / "source_upload_receipt.json",
        {
            "status": "verified_complete_source_upload",
            "source_sha256": report.legacy.previous.sha_file(run / "source.zip"),
            "source_size_bytes": (run / "source.zip").stat().st_size,
        },
    )
    return run, config


def test_actual_frozen_uploaded_source_contract_is_CPU_valid(actual_source_bundle):
    run, config = actual_source_bundle
    cases, model, bank, parent = report.verify_source(run, config, root=report.ROOT)
    assert len(cases) == 216 and parent is None
    assert model["id"] == config["model"]["id"] == bank["model_id"]
    assert {c["split"] for c in cases} == {"DISC", "CONFIRM"}
    assert len({c["world_id"] for c in cases}) == 117


def test_changed_source_receipt_is_not_accepted(actual_source_bundle):
    run, config = actual_source_bundle
    receipt = report.read(run / "source_upload_receipt.json")
    receipt["source_sha256"] = "0" * 64
    write_json(run / "source_upload_receipt.json", receipt)
    with pytest.raises(ValueError, match="Verified_complete_source_upload"):
        report.verify_source(run, config, root=report.ROOT)


def test_unpinned_transitive_sources_are_not_accepted(actual_source_bundle):
    run, config = actual_source_bundle
    config["provenance"]["development_job_source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Uploaded_source_member_SHA"):
        report.verify_source(run, config, root=report.ROOT)


def test_world_repair_that_breaks_other_query_is_exposed():
    trap = row("trap", label="other", condition="trap")
    counter = row("counter", label="correct", condition="counterfactual")
    summary = report.paired_world_summary(
        [edit(trap), edit(counter, label="other")], [trap, counter]
    )[0]
    assert summary["complete_two_query_worlds"] == 1
    assert summary["trap_repair_with_counterfactual_harm"] == 1
    assert summary["both_queries_correct_after"] == 0


def test_loaded_vector_receipt_cannot_disagree_with_uploaded_manifest(tmp_path, monkeypatch):
    own_run = tmp_path / "source"
    snapshot = {"head_shape": [10, 4]}
    write_json(
        own_run / "artifacts/followup.json", {"native_proof": {"initial_weight_snapshot": snapshot}}
    )
    own = {
        "verified": True,
        "archive_sha256": "a" * 64,
        "artifact_sha256": {"followup.json": "b" * 64, "captured_states.pt": "c" * 64},
        "phase_ledgers": {
            "behavior": [
                {"case_id": "t1", "answer_label": "lure"},
                {"case_id": "c1", "answer_label": "correct"},
                {"case_id": "t2", "answer_label": "other"},
                {"case_id": "c2", "answer_label": "correct"},
            ]
        },
    }
    reference = {"verified": True, "archive_sha256": "e" * 64}
    monkeypatch.setattr(
        report.previous, "audit_run", lambda path, **_: own if path == "own" else reference
    )
    monkeypatch.setattr(report.legacy.previous, "canonical_run", lambda *_, **__: own_run)
    origin = {
        "source_run_dir": "own",
        "reference_9B_direction_run": "reference",
        "source_archive_sha256": "a" * 64,
        "source_followup_sha256": "b" * 64,
        "captured_states_sha256": "c" * 64,
        "reference_9B_direction_archive_sha256": "e" * 64,
        "frozen_before_current_CONFIRM_generation": True,
        "model_reexecuted": False,
        "source_pairs": [
            {
                "pair_id": "p1",
                "family": "rule1",
                "trap": "t1",
                "clean": "c1",
                "own_trap_label": "lure",
                "own_clean_label": "correct",
            },
            {
                "pair_id": "p2",
                "family": "rule2",
                "trap": "t2",
                "clean": "c2",
                "own_trap_label": "other",
                "own_clean_label": "correct",
            },
        ],
    }
    direction = {
        "layer": 15,
        "shape": [4],
        "dtype": "torch.float32",
        "direction_l2": 2.0,
        "direction_sha256": "d" * 64,
        "candidate_id": "frozen_L15",
        "fit_scope": "frozen",
        "fit_pair_ids": ["p1", "p2"],
        "families": ["rule1", "rule2"],
    }
    bank = {
        "model_id": "Qwen/Qwen3.5-9B",
        "model_revision": "r",
        "bank_path": "bank.pt",
        "bank_sha256": "f" * 64,
        "source_provenance": origin,
        "expected_initial_weight_snapshot": snapshot,
        "directions": [direction],
    }
    config = {
        "model": {"id": bank["model_id"], "revision": "r"},
        "probe": {
            "bank_sha256": bank["bank_sha256"],
            "bank_path": "bank.pt",
            "direction_layers": [15],
            "phase": "frozen_confirmation",
        },
    }
    observed = {**direction, "direction_shape": [4]}
    values = {
        "native_proof.json": {"initial_weight_snapshot": snapshot},
        "candidate_freeze.json": {
            "bank_sha256": bank["bank_sha256"],
            "frozen_before_new_confirmation_outputs": True,
            "source_provenance": origin,
        },
        "candidate_metadata.json": [observed],
    }
    assert (
        report.verify_bank_origin(bank, config, values, root=tmp_path)[
            "direction_tensor_independently_recomputed_by_reporter"
        ]
        is False
    )
    observed["direction_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Actual_loaded_vector_receipts"):
        report.verify_bank_origin(bank, config, values, root=tmp_path)


def test_pending_five_line_summary_does_not_say_analysis_already_done():
    assert "비교했습니다" not in " ".join(report.five_lines([]))
