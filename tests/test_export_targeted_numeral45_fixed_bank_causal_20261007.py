"""Tiny stdlib presentation fixtures, not real source/scientific audit evidence."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from types import SimpleNamespace

import pytest

from scripts import export_targeted_numeral45_fixed_bank_causal_20261007 as report


def fixture(*, inactive=False):
    asset = dict(
        cases=report.dataset.build_asset()["cases"],
        alpha=1.25,
        normal_control_not_reasoning_lure=True,
        all8_before_outcome_selection=True,
        logical_condition_plan=48,
        recipient_source={"CPU_presentation_fixture_only": True},
        bank_authority=dict(
            fit_pair_ids=["warranty_exclusion_precedence__p01"],
            selected_alpha=1.25,
            receipt={"arm": "K8"},
        ),
        run_name="toy",
    )
    proof = dict(
        status=report.STATUS,
        job=report.JOB,
        layer=63,
        archive_sha256="fixture_archive",
        counts=dict(
            planned_conditions=48,
            actual_generations=16 if inactive else 48,
            aliases=32 if inactive else 0,
            unavailable=0,
            cases=8,
        ),
    )
    for gate in (
        "technical_completed",
        "causal_protocol_gate",
        "identity_passed",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
        "FULL_all_member_hashes_verified",
    ):
        proof[gate] = True
    attempts, rows = [], []
    for case in asset["cases"]:
        for arm in report.ARMS:
            cid = case["case_id"]
            alias = inactive and arm not in {"baseline", "identity"}
            key = cid + ":" + arm
            post = cid + ":" + ("baseline" if arm in {"baseline", "identity"} or alias else arm)
            attempt = dict(case_id=cid, arm=arm, status="aliased" if alias else "completed")
            row = dict(
                case_id=cid,
                arm=arm,
                condition_key=key,
                answer=case["correct_answer"],
                answer_label="correct",
                valid_complete_answer=True,
                generation_calls=0 if alias else 1,
                actual_edit_l2=0.0 if arm in {"baseline", "identity"} or alias else 10.0,
                observed_post_sha256=post,
                raw_text=case["correct_answer"],
                prompt_token_ids=[1, 2, 3],
                generated_token_ids=[int(case["correct_answer"][0]), 999],
                first_head_logits=dict(
                    head_logits_dtype="torch.bfloat16",
                    capture_count=1,
                    global_argmax_token_id=int(case["correct_answer"][0]),
                    correct_first_token_id=int(case["correct_answer"][0]),
                ),
            )
            if alias:
                row["alias_of_condition_key"] = attempt["alias_of_condition_key"] = (
                    cid + ":baseline"
                )
            attempts.append(attempt)
            rows.append(row)
    return proof, asset, rows, attempts


def test_complete_all8_48conditions_correct_group_and_actual_ids():
    item = report.presentation_data(*fixture())
    assert item["counts"]["planned_logical_conditions"] == 48
    assert item["counts"]["actual_generations"] == 48
    assert item["counts"]["unique_inputs"] == 8
    assert [g["unique_inputs"] for g in item["groups"]] == [4, 4]
    assert [g["K8_correct"] for g in item["groups"]] == [4, 4]
    assert item["conditions"][0]["first_output_token_id"] == 4
    assert item["independent_final_validation"] is False


def test_inactive_16actual32aliases_stay48logical_not48independent():
    item = report.presentation_data(*fixture(inactive=True))
    assert item["counts"]["actual_generations"] == 16
    assert item["counts"]["exact_physical_aliases"] == 32
    assert item["unique_case_physical_posts"] == 8
    assert not any(c["physically_active"] for c in item["cases"])


@pytest.mark.parametrize(
    "gate",
    [
        "technical_completed",
        "causal_protocol_gate",
        "identity_passed",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
        "FULL_all_member_hashes_verified",
    ],
)
def test_parser_success_without_any_one_scientific_gate_is_not_publishable(gate):
    data = fixture()
    data[0][gate] = False
    with pytest.raises(ValueError):
        report.presentation_data(*data)


@pytest.mark.parametrize(
    "change",
    [
        "case_subset",
        "operand",
        "gold",
        "digit",
        "order",
        "alpha",
        "layer",
        "bank",
        "count_bool",
        "missingrow",
        "statustruthy",
        "head_dtype",
        "identity_raw",
        "generation_bool",
    ],
)
def test_no_refit_foreign_case_wrong_scope_incomplete_or_fabricated_zero(change):
    proof, asset, rows, attempts = fixture()
    if change == "case_subset":
        asset["cases"].pop()
    elif change == "operand":
        asset["cases"][0]["facts"]["left_operand"] = 9
    elif change == "gold":
        asset["cases"][0]["correct_answer"] = "0"
    elif change == "digit":
        asset["cases"][0]["expected_first_decimal_digit"] = "5"
    elif change == "order":
        asset["cases"] = list(reversed(asset["cases"]))
    elif change == "alpha":
        asset["alpha"] = 1.0
    elif change == "layer":
        proof["layer"] = True
    elif change == "bank":
        asset["bank_authority"]["receipt"]["arm"] = "K24"
    elif change == "count_bool":
        proof["counts"]["cases"] = True
    elif change == "missingrow":
        rows.pop()
    elif change == "statustruthy":
        attempts[0]["status"] = True
    elif change == "head_dtype":
        rows[0]["first_head_logits"]["head_logits_dtype"] = "torch.float32"
    elif change == "identity_raw":
        rows[1]["raw_text"] = "99"
    else:
        rows[0]["generation_calls"] = True
    with pytest.raises(ValueError):
        report.presentation_data(proof, asset, rows, attempts)


@pytest.mark.parametrize("change", ["otherinput", "post", "tokens", "head", "chain"])
def test_alias_requires_prior_actual_same_input_same_physical_state_and_head(change):
    proof, asset, rows, attempts = fixture(inactive=True)
    if change == "otherinput":
        rows[8]["alias_of_condition_key"] = attempts[8]["alias_of_condition_key"] = rows[0][
            "condition_key"
        ]
    elif change == "post":
        rows[2]["observed_post_sha256"] = "different"
    elif change == "tokens":
        rows[2]["generated_token_ids"] = [99]
    elif change == "head":
        rows[2]["first_head_logits"]["global_argmax_token_id"] = 99
    else:
        rows[3]["alias_of_condition_key"] = attempts[3]["alias_of_condition_key"] = rows[2][
            "condition_key"
        ]
    with pytest.raises(ValueError):
        report.presentation_data(proof, asset, rows, attempts)


def test_unavailable_never_answer0_invalid_stays_null_and_harm_kept():
    proof, asset, rows, attempts = fixture()
    attempts[-1]["status"] = "unavailable"
    rows.pop()
    proof["counts"].update(actual_generations=47, unavailable=1)
    rows[2].update(answer="99", answer_label="other", raw_text="99")
    rows[8].update(
        answer="5", answer_label="correct", raw_text="5 unfinished", valid_complete_answer=False
    )
    item = report.presentation_data(proof, asset, rows, attempts)
    assert item["cases"][0]["transition"] == "harmed"
    assert item["cases"][1]["outputs"]["fixed_bank"]["actual_final_answer"] is None
    assert item["conditions"][-1]["actual_final_answer"] is None
    assert report.display(item["conditions"][-1]) == "미확보"
    assert item["groups"][0]["damage"] == 1


def test_outputs_roundtrip_real_questions_tokenids_no_nat_and_manifest_all_files():
    item = report.presentation_data(*fixture())
    item["cases"][0]["prompt_verbatim"] = "<script>x</script>"
    files = report.outputs(item)
    assert b"&lt;script&gt;" in files["report.html"] and b"<script>" not in files["report.html"]
    assert "임의 방향 3개" in files["report.html"].decode()
    assert "첫 숫자 표시는 정답 문자열 기준" in files["README.md"].decode()
    assert b"first_output_token_id" in files["conditions.tsv"]
    assert b"nat" not in files["report.html"]
    manifest = json.loads(files["report_manifest.json"])
    assert manifest["files"] == {
        n: report.sha(raw) for n, raw in files.items() if n != "report_manifest.json"
    }


def test_read_actual_invokes_fresh_auditor_and_full_before_presentation(tmp_path, monkeypatch):
    proof, asset, rows, attempts = fixture()
    run = tmp_path / "results/runs/toy"
    (run / "artifacts").mkdir(parents=True)
    for path in report.PINS:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(report.ROOT / path, target)
    (run / "config.toml").write_text(
        f'[run]\nname="toy"\njob="{report.JOB}"\n[remote]\noutput_root="/x"\n'
    )
    (run / "source.zip").write_bytes(b"CPU_mock_source_not_actual_evidence")
    (run / "artifacts/job.log").write_text("DONE fixed-bank native transfer L63: 48/48 generated\n")
    hashes = {"CPU_fixture": "not_a_real_hash"}
    proof["artifact_file_sha256"] = hashes
    values = {
        "original_cohort.json": asset,
        "response_ledger.json": rows,
        "attempt_ledger.json": attempts,
        "artifact_manifest.json": dict(
            job=report.JOB, run_name="toy", remote_run_dir="/x/toy", job_returncode=0
        ),
    }
    calls = []

    def audit(*args, **kwargs):
        calls.append("fresh_science")
        return copy.deepcopy(proof)

    def full(*args, **kwargs):
        calls.append("FULL")
        return values, hashes, {"archive_sha256": "fixture_archive"}

    mock = SimpleNamespace(
        audit_run=audit,
        REQUIRED=["CPU_fixture"],
        frozen=SimpleNamespace(
            verify_full_bundle=full, planner=SimpleNamespace(repository_run=lambda p, r: run)
        ),
    )
    monkeypatch.setitem(
        sys.modules, "scripts.prepare_targeted_numeral45_fixed_bank_causal_20261007", mock
    )
    import scripts

    monkeypatch.setattr(
        scripts, "prepare_targeted_numeral45_fixed_bank_causal_20261007", mock, raising=False
    )
    item = report.read_actual(run, root=tmp_path)
    assert calls == ["fresh_science", "FULL"]
    assert item["fresh_tensor_recompute"] is True
    proof["causal_protocol_gate"] = False
    with pytest.raises(ValueError):
        report.read_actual(run, root=tmp_path)
    proof["causal_protocol_gate"] = True
    values["artifact_manifest.json"]["job_returncode"] = False
    with pytest.raises(ValueError):
        report.read_actual(run, root=tmp_path)
