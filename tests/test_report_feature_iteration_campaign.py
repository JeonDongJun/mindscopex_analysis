"""CPU-only campaign protocol, frozen-policy gates and concise dashboard tests."""

import hashlib
import json
import subprocess
import sys
import tomllib
import zipfile

import pytest

from scripts import report_feature_iteration_campaign as report
from scripts import report_lure_features_20261018 as frozen


def sample_entry():
    baseline, edits = [], []
    for index, gold in enumerate(("1", "2", "3")):
        row = {
            "case_id": f"case{index}",
            "pair_id": f"world{index}",
            "world_id": f"world{index}",
            "split": "CONFIRM",
            "condition": "trap",
            "semantic_lineage": "newA" if index < 2 else "newB",
            "new_rule_relative_to_this_fit_dataset": True,
            "correct_answer": gold,
            "answer_label": "lure",
            "answer": "9",
            "valid_complete_answer": True,
        }
        baseline.append(row)
        for arm, seed in [
            ("SAE_suppression", 0),
            ("SAE_amplification", 0),
            ("random_SAE_feature", 0),
        ] + [("random_direction", s) for s in (19101, 19102, 19103)]:
            repairs = arm == "SAE_suppression"
            edits.append(
                dict(
                    row,
                    arm=arm,
                    random_direction_seed=seed,
                    candidate_id="feature",
                    actual_BF16_edit_l2=1.0,
                    status="available",
                    repair=repairs,
                    harm=False,
                    answer_label="correct" if repairs else "other",
                )
            )
    candidate = {
        "candidate_id": "feature",
        "layer": 15,
        "region": "last_prefill",
        "feature_id": 42,
        "families": ["fitA", "fitB"],
        "selected": True,
        "control_feature_id": 71,
    }
    return {
        "verified": True,
        "FULL_verified": True,
        "native_proof_verified": True,
        "model_id": "Qwen/Qwen3.5-9B",
        "model_revision": "revision",
        "phase": "causal_sae_discovery",
        "dataset_sha256": "a" * 64,
        "run_dir": "results/runs/source",
        "archive_sha256": "b" * 64,
        "artifact_sha256": {"results.json": "c" * 64},
        "source_job_sha256": "d" * 64,
        "selected_policy": {"candidates": [candidate]},
        "fixed_policy": None,
        "phase_ledgers": {"behavior": baseline, "interventions": edits},
    }


@pytest.mark.parametrize("phase", sorted(report.PHASES))
def test_owned_regex_keeps_engine_phase_size_groups(phase):
    assert report.RUN_NAME.fullmatch(f"research_20261018_iter_c03_{phase}_9b").groups() == (
        phase,
        "9b",
    )
    assert report.RUN_NAME.fullmatch(f"research_20261019_iter_c03_{phase}_9b") is None


def test_private_engine_and_frozen_sources_not_modified():
    assert report.engine.JOB == "lure_feature_iteration_v1"
    assert frozen.JOB == "lure_features_20261018"
    assert report.engine is not frozen
    assert hashlib.sha256(report.FROZEN.read_bytes()).hexdigest() == report.FROZEN_SHA256
    assert "scripts.prepare_feature_iteration_dataset" in report._adapted_source.__code__.co_names
    assert frozen.RUN_NAME.fullmatch("research_20261018_iter_c00_causal_sae_discovery_9b") is None


def test_three_worlds_two_new_rules_three_digits_and_better_controls_pass():
    gate = report.gate_policy(sample_entry())
    assert gate["eligible"] is True
    assert gate["new_rule_repaired_worlds"] == 3
    assert len(gate["improved_new_rules"]) == 2
    assert len(gate["repaired_gold_labels"]) == 3
    assert gate["matched_net_gain"] == 3
    assert gate["best_RD_samecase_net_gain"] == gate["matched_SAE_control_net_gain"] == 0
    assert gate["designated_lure_repairs"] == 3 and gate["OTHER_valid_repairs"] == 0
    assert gate["designated_lure_specific_gate"] is True
    assert gate["gate_version"] == "v1strict_lure"


def test_malformed_output_fixes_are_not_generalization_evidence():
    entry = sample_entry()
    for row in entry["phase_ledgers"]["behavior"]:
        row["valid_complete_answer"] = False
    gate = report.gate_policy(entry)
    assert gate["eligible"] is False
    assert gate["repairs"] == gate["net_correct_gain"] == 0
    assert gate["format_only_repairs_excluded"] == gate["raw_net_correct_gain"] == 3
    assert (
        report.baseline_opportunities(entry["phase_ledgers"]["behavior"], [])[
            "new_rule_trap_errors"
        ]
        == 0
    )


def test_designated_lure_specific_evidence_is_separate_from_other_repairs():
    entry = sample_entry()
    for row in entry["phase_ledgers"]["behavior"]:
        row["answer_label"] = "lure"
    gate = report.gate_policy(entry)
    assert gate["designated_lure_repairs"] == 3 and gate["OTHER_valid_repairs"] == 0
    assert gate["designated_lure_specific_gate"] is True


def test_other_only_repairs_are_reported_but_not_discovery_or_stop_evidence():
    entry = sample_entry()
    for row in entry["phase_ledgers"]["behavior"]:
        row["answer_label"] = "other"
    gate = report.gate_policy(entry)
    assert gate["repairs"] == gate["OTHER_valid_repairs"] == 3
    assert gate["matched_net_gain"] == 3
    assert gate["new_rule_repaired_worlds"] == 3
    assert gate["designated_lure_repaired_worlds"] == 0
    assert gate["eligible"] is gate["designated_lure_specific_gate"] is False
    entry["policy_gate"] = gate
    assert not report.select_frozen_policy({"runs": [entry]})
    assert (
        report.baseline_opportunities(entry["phase_ledgers"]["behavior"], [])[
            "sufficient_for_prespecified_gate"
        ]
        is False
    )


@pytest.mark.parametrize(
    "problem",
    [
        "one_rule",
        "one_digit",
        "one_world",
        "not_new",
        "no_control",
        "no_nonzero",
        "sham_tie",
        "RD_tie",
    ],
)
def test_gate_rejects_unsupported_generalization(problem):
    entry = sample_entry()
    rows = entry["phase_ledgers"]["interventions"]
    for row in rows:
        if problem == "one_rule":
            row["semantic_lineage"] = "newA"
        elif problem == "one_digit":
            row["correct_answer"] = "1"
        elif problem == "one_world":
            row["world_id"] = "same_world"
        elif problem == "not_new":
            row["new_rule_relative_to_this_fit_dataset"] = False
        elif problem == "no_control" and row["arm"] == "random_SAE_feature":
            row["status"] = "unavailable"
        elif problem == "no_nonzero":
            row["actual_BF16_edit_l2"] = 0.0
        elif problem == "sham_tie" and row["arm"] == "random_SAE_feature":
            row["repair"] = True
        elif (
            problem == "RD_tie"
            and row["arm"] == "random_direction"
            and row["random_direction_seed"] == 19101
        ):
            row["repair"] = True
    assert report.gate_policy(entry)["eligible"] is False


@pytest.mark.parametrize("condition", ["counterfactual", "ordinary"])
def test_even_one_protected_query_harm_fails(condition):
    entry = sample_entry()
    before = dict(
        entry["phase_ledgers"]["behavior"][0],
        case_id="protected",
        condition=condition,
        answer_label="correct",
    )
    entry["phase_ledgers"]["behavior"].append(before)
    entry["phase_ledgers"]["interventions"].append(
        dict(
            before,
            arm="SAE_suppression",
            candidate_id="feature",
            random_direction_seed=0,
            actual_BF16_edit_l2=1.0,
            status="available",
            repair=False,
            harm=True,
        )
    )
    assert report.gate_policy(entry)["eligible"] is False


def test_inadequate_error_opportunity_is_explicit():
    entry = sample_entry()
    before = entry["phase_ledgers"]["behavior"]
    assert report.baseline_opportunities(before, [])["sufficient_for_prespecified_gate"] is True
    for row in before:
        row["semantic_lineage"] = "one_rule"
    assert report.baseline_opportunities(before, [])["sufficient_for_prespecified_gate"] is False


def test_policy_provenance_and_stable_ID_are_preserved():
    entry = sample_entry()
    entry["policy_gate"] = report.gate_policy(entry)
    chosen = report.select_frozen_policy({"runs": [entry]})
    assert len(chosen) == 1
    policy = chosen[0]
    assert len(policy["candidates"]) == 1 and len(policy["policy_id"]) == 20
    assert policy["source_provenance"]["source_archive_sha256"] == entry["archive_sha256"]
    entry["phase"] = "sae_confirmation"
    entry["fixed_policy"] = policy
    assert report.select_frozen_policy({"runs": [entry]}) == [policy]
    assert report.confirmation_gate({"runs": [entry]}, policy) is True
    entry["phase"] = "causal_sae_discovery"
    assert report.confirmation_gate({"runs": [entry]}, policy) is False


def test_missing_run_fails_closed_no_GPU():
    result = report.audit_run("results/runs/does-not-exist")
    assert not result["verified"] and not result["FULL_verified"]


def test_each_cycle_has_exactly_three_honest_lines():
    summary = {"runs": [], "decision": "PENDING"}
    lines = report.three_lines(summary)
    assert len(lines) == 3 and all("\n" not in line for line in lines)
    assert "아직 미확인" in lines[0]
    assert "0점으로 처리하지" in lines[1]
    assert "실행·파일 검증 중" in lines[2]


def test_effect_numbers_have_plain_labels_not_cryptic_triplets():
    entry = sample_entry()
    entry.update(baseline_counts=[])
    entry["policy_gate"] = report.gate_policy(entry)
    text = report.three_lines({"runs": [entry], "decision": "CONFIRM_FROZEN_POLICY"})[1]
    assert "순개선 3(무작위 0·다른특징 0)" in text
    assert "대조대비 3/0/0" not in text


def test_dashboard_reads_completed_snapshots_without_heavy_reaudit(tmp_path, monkeypatch):
    cycle_file = tmp_path / "cycle_report.json"
    cycle_file.write_text(
        json.dumps(
            {"runs": [], "decision": "NEEDS_HARDER_DATA", "three_lines": ["첫째", "둘째", "셋째"]}
        ),
        encoding="utf-8",
    )
    state = tmp_path / "campaign.json"
    state.write_text(
        json.dumps(
            {
                "status": "running",
                "cycles": [
                    {
                        "index": 0,
                        "kind": "discovery",
                        "state_path": "not-read",
                        "report_path": str(cycle_file),
                        "decision": "PENDING",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        report, "audit_run", lambda *_, **__: pytest.fail("Dashboard must not re-audit history")
    )
    payload = report.write_dashboard(state, tmp_path / "output")
    assert payload["cycles"][0]["three_lines"] == ["첫째", "둘째", "셋째"]
    assert payload["cycles"][0]["decision"] == "NEEDS_HARDER_DATA"
    assert payload["historical_context"]["mixed_with_new_cohort_metrics"] is False
    assert len(payload["historical_context"]["three_lines"]) == 3
    html = (tmp_path / "output/index.html").read_text(encoding="utf-8")
    assert "http-equiv='refresh' content='60'" in html
    assert "1주기" in html and "이전 실험 요약 (10/18)" in html
    assert (tmp_path / "output/cycles.csv").is_file()
    assert (tmp_path / "output/three_line_summaries.txt").is_file()


def test_pending_dashboard_has_scheduler_status_not_unverified_performance(tmp_path):
    scheduler = tmp_path / "state.json"
    scheduler.write_text(
        json.dumps(
            {
                "jobs": {
                    "research_20261018_iter_c00_causal_sae_discovery_2b": {
                        "status": "succeeded",
                        "session": "gpu-a",
                        "secret": "MUST_NOT_PUBLISH",
                        "history": [
                            {"started_at": "2026-10-18T14:32:43+00:00", "log": "MUST_NOT_PUBLISH"}
                        ],
                    },
                    "research_20261018_iter_c00_causal_sae_discovery_9b": {"status": "running"},
                }
            }
        ),
        encoding="utf-8",
    )
    campaign = tmp_path / "campaign_state.json"
    campaign.write_text(
        json.dumps(
            {
                "status": "running",
                "max_cycles": 12,
                "updated_at_utc": "2026-10-18T14:38:58+00:00",
                "deadline": "2026-10-19T14:28:45+00:00",
                "cycles": [
                    {
                        "index": 0,
                        "kind": "discovery",
                        "state_path": str(scheduler),
                        "report_path": str(tmp_path / "missing.json"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    campaign.with_name("protocol.json").write_text(
        json.dumps({"started_at_utc": "2026-10-18T14:28:45+00:00"}), encoding="utf-8"
    )
    payload = report.write_dashboard(campaign, tmp_path / "out")
    assert not payload["cycles"][0]["runs"]
    assert all(not r["performance_claim_allowed"] for r in payload["cycles"][0]["scheduler_rows"])
    page = (tmp_path / "out/index.html").read_text(encoding="utf-8")
    assert "실행·회수 완료" in page and "실행 중" in page and "성능 판정 대기" in page
    assert "10/18 23:28:45 KST" in page and "10/19 23:28:45 KST" in page
    assert "최대 12주기" in page and "MUST_NOT_PUBLISH" not in page
    assert "Base→후학습" in page and "형식 오류" in page


def test_save_cycle_does_not_need_raw_tokens(tmp_path):
    summary = {"runs": [], "decision": "PENDING"}
    summary["three_lines"] = report.three_lines(summary)
    report.save_cycle(summary, tmp_path)
    assert (tmp_path / "cycle_report.json").is_file()
    assert len((tmp_path / "three_line_summary.txt").read_text(encoding="utf-8").splitlines()) == 3


def test_import_never_imports_torch_or_transformers():
    command = (
        "import sys; import scripts.report_feature_iteration_campaign; "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", command], cwd=report.ROOT, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def real_cycle_source(tmp_path):
    config_path = (
        report.ROOT / "experiments/configs/research_20261018_iter_c00_causal_sae_discovery_9b.toml"
    )
    if not config_path.is_file():
        pytest.skip("Campaign preparation not present in this checkout")
    config = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    probe = config["probe"]
    paths = {
        config_path.relative_to(report.ROOT).as_posix(),
        "experiments/jobs/lure_feature_iteration_v1.py",
        "scripts/prepare_feature_iteration_dataset.py",
        *report.engine.HELPERS.values(),
        *config["provenance"]["worker_contract_sources"],
        probe["dataset_path"],
        probe["model_manifest_path"],
        probe["bank_path"],
        probe["bank_manifest_path"],
    }
    (tmp_path / "config.toml").write_bytes(config_path.read_bytes())
    with zipfile.ZipFile(tmp_path / "source.zip", "w") as zipped:
        for path in sorted(paths):
            zipped.writestr(path, (report.ROOT / path).read_bytes())
    (tmp_path / "source_upload_receipt.json").write_text(
        json.dumps(
            {
                "status": "verified_complete_source_upload",
                "source_sha256": report.engine.legacy.previous.sha_file(tmp_path / "source.zip"),
                "source_size_bytes": (tmp_path / "source.zip").stat().st_size,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path, config


def test_actual_cycle_source_validator_and_helper_SHA_contract(real_cycle_source):
    run, config = real_cycle_source
    cases, model, bank, parent = report.verify_source(run, config, root=report.ROOT)
    assert len(cases) == 216 and parent is None
    assert model["id"] == "Qwen/Qwen3.5-9B" == bank["model_id"]
    assert {c["curriculum"]["cycle_index"] for c in cases} == {0}
    assert all(c["correct_answer"] in set("123456789") for c in cases)


def test_cycle_index_cannot_be_relabelled(real_cycle_source):
    run, config = real_cycle_source
    config["probe"]["cycle_index"] = 1
    # Exact uploaded config or explicit requested-cycle binding must reject this.
    with pytest.raises(ValueError):
        report.verify_source(run, config, root=report.ROOT)
