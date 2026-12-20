"""Presentation keeps immutable negative reference and fresh temporal proof separate."""

import copy
import json
import shutil

import pytest

from scripts import export_targeted_route_temporal_20261007 as export


@pytest.fixture(scope="module")
def recorded():
    run = export.ROOT / export.SOURCE_RUN
    proof = json.loads((run / "analysis.json").read_bytes())
    asset = json.loads((run / "artifacts/original_cohort.json").read_bytes())
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    attempts = json.loads((run / "artifacts/attempt_ledger.json").read_bytes())
    return proof, asset, rows, attempts


def test_actual_full_reference_has_21_slots_19_actual_two_alias_no_new_sae_load():
    item = export.read_actual(export.SOURCE_RUN)
    assert item["planned_conditions"] == 21 and item["actual_generations"] == 19
    assert item["alias_conditions"] == 2 and item["unavailable_conditions"] == 0
    assert item["authority_scope"] == (
        "pinned_previously_completed_FULL_science_proof_not_new_SAE_recalculation")
    assert item["recorded_scientific_proof_file_sha256"] == export.SOURCE_ANALYSIS_SHA
    assert item["transfer_authority_granted"] is False
    assert item["feature_or_strength_selected_from_temporal_results"] is False
    main = [r for r in item["conditions"] if r["arm"] in ("K8", "K24")]
    assert len(main) == 6 and sum(r["wrong_to_correct"] for r in main) == 0
    assert {r["after_answer"] for r in main if r["condition"] == "trap"} == {"13"}
    assert {r["after_answer"] for r in main if r["condition"] == "clean"} == {"10"}
    assert {r["after_answer"] for r in main if r["condition"] == "counterfactual"} == {"3"}


@pytest.mark.parametrize("key,value", [
    ("technical_completed", False), ("identity_passed", 1),
    ("restoration_passed", None), ("causal_protocol_gate", False),
    ("source_weight_identity_passed", False), ("FULL_all_member_hashes_verified", False),
    ("layer", 55.0), ("status", "compute_only_unvalidated"),
])
def test_failed_untyped_or_wrong_science_proof_cannot_enter_table(recorded, key, value):
    proof, asset, rows, attempts = copy.deepcopy(recorded)
    proof[key] = value
    with pytest.raises(ValueError, match="Verified_own"):
        export.presentation_data(proof, asset, rows, attempts)


@pytest.mark.parametrize("change", [
    lambda r, a: r.append(copy.deepcopy(r[0])),
    lambda r, a: a.append(copy.deepcopy(a[0])),
    lambda r, a: r[0].update(generation_calls=True),
    lambda r, a: r[0].update(valid_complete_answer=1),
    lambda r, a: a[0].update(status="unavailable"),
    lambda r, a: a.pop(),
])
def test_missing_duplicate_unavailable_or_untyped_slots_fail_closed(recorded, change):
    proof, asset, rows, attempts = copy.deepcopy(recorded)
    change(rows, attempts)
    with pytest.raises(ValueError):
        export.presentation_data(proof, asset, rows, attempts)


def test_complete_numeric_invalid_truncation_is_preserved_not_dropped(recorded):
    proof, asset, rows, attempts = copy.deepcopy(recorded)
    row = next(r for r in rows if r["arm"] == "K24" and r["condition"] == "clean")
    row.update(answer="", answer_label="other", valid_complete_answer=False, hit_max_tokens=True)
    item = export.presentation_data(proof, asset, rows, attempts)
    changed = next(r for r in item["conditions"] if r["arm"] == "K24"
                   and r["condition"] == "clean")
    assert item["planned_conditions"] == 21 and item["actual_generations"] == 19
    assert changed["correct_to_noncorrect"] is True and changed["correct_preserved"] is False
    assert changed["hit_max_tokens"] is True and "잘림" in export.answer(changed)


def simulated_temporal(recorded):
    proof, asset, old_rows, _ = copy.deepcopy(recorded)
    proof.update(status=export.TEMPORAL_STATUS, run_name="fresh_temporal_toy")
    rows, attempts = [], []
    for case in asset["cases"]:
        baseline = next(r for r in old_rows if r["case_id"] == case["case_id"]
                        and r["arm"] == "baseline")
        for arm in ("baseline", "identity", *(phase + ":" + control
                    for phase in ("decode_only", "prefill_and_decode")
                    for control in ("K24", "RD_19101", "RD_19102", "RD_19103"))):
            row = {**baseline, "arm": arm, "generation_calls": 1, "nonzero_edit_steps": 2}
            if case["condition"] == "trap" and arm == "decode_only:K24":
                row.update(answer="10", answer_label="correct")
            if case["condition"] == "clean" and arm == "decode_only:RD_19101":
                row.update(answer="13", answer_label="other")
            rows.append(row)
            attempts.append({"case_id": case["case_id"], "arm": arm, "status": "completed"})
    return export.presentation_data(proof, asset, rows, attempts, temporal=True)


def test_temporal_keeps_two_timing_conditions_random_harm_and_negative_reference(recorded):
    old = export.presentation_data(*recorded)
    temporal = simulated_temporal(recorded)
    assert temporal["actual_generations"] == temporal["planned_conditions"] == 30
    assert temporal["alias_conditions"] == 0
    assert sum(r["wrong_to_correct"] for r in temporal["conditions"]) == 1
    assert sum(r["correct_to_noncorrect"] for r in temporal["conditions"]) == 1
    old["export_name"], temporal["export_name"] = "old.json", "temporal.json"
    document, markdown = export.landing([old, temporal])
    assert "原" not in document
    assert "원 오답13 교정 없음" in document
    assert "1/2조건" in document and "계획30 · 실제30" in document
    assert "같은 함정 1개" in document and "독립 문항 2개가 아님" in document
    assert "13 → 10" in document and "10 → 13" in document
    assert "전체 성능 개선은 미확인" in markdown
    assert "K24 경로와 동일 토큰" in document


def test_html_escapes_questions_and_raw_answers(recorded):
    item = export.presentation_data(*recorded)
    item["examples"][0]["question_verbatim"] = "<script>bad</script>"
    next(r for r in item["conditions"] if r["arm"] == "K8")["after_answer"] = "<img>"
    item["export_name"] = "source.json"
    document, _ = export.landing([item])
    assert "<script>" not in document and "<img>" not in document
    assert "&lt;script&gt;bad&lt;/script&gt;" in document


def test_new_exports_immutable_landing_refresh_has_no_original_writes(tmp_path, recorded):
    item = export.presentation_data(*recorded)
    output = export.save([item], root=tmp_path)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert (output / "report.html").is_file() and (output / "README.md").is_file()
    export.save([export.presentation_data(*recorded)], root=tmp_path)
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}
    changed = export.presentation_data(*recorded)
    changed["conditions"][0]["raw_text"] += "tampered"
    with pytest.raises(ValueError, match="immutable"):
        export.save([changed], root=tmp_path)


@pytest.mark.parametrize("change", [
    lambda r: r.update(scope="critical"),
    lambda r: r.update(archive_bytes=float(r["archive_bytes"])),
    lambda r: r.update(archive_sha256="0" * 64),
])
def test_collection_scope_type_or_archive_hash_tamper_rejected(tmp_path, recorded, change):
    run = tmp_path / "run"
    shutil.copytree(export.ROOT / export.SOURCE_RUN, run)
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    change(receipt)
    (run / "collection_receipt.json").write_bytes(export.encoded(receipt))
    with pytest.raises(ValueError, match="Genuine_complete"):
        export.full_bytes(run, recorded[0])


def test_every_local_unpacked_artifact_matches_recorded_full_zip(tmp_path, recorded):
    run = tmp_path / "run"
    shutil.copytree(export.ROOT / export.SOURCE_RUN, run)
    ledger = run / "artifacts/response_ledger.json"
    ledger.write_bytes(ledger.read_bytes() + b" ")
    with pytest.raises(ValueError, match="unpacked_bytes"):
        export.full_bytes(run, recorded[0])
