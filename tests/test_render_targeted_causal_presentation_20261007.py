"""Landing-page rendering and real archived-export guards; no SAE/model calls."""

import copy
import json
import re
from pathlib import Path

import pytest

from scripts import render_targeted_causal_presentation_20261007 as landing


def actual_file(kind):
    directory = landing.DEFAULT / ("j_guided" if kind == "j_guided" else "layer_causal")
    matches = sorted(directory.glob(kind + "_*.json"))
    if not matches:
        pytest.skip("Actual immutable export not collected in this checkout")
    return matches[0]


def data_fixture(kind="j_guided"):
    return json.loads(actual_file(kind).read_bytes())


@pytest.mark.parametrize("kind", ["layer_causal", "old_l55_reference", "j_guided"])
def test_actual_FULL_and_preserved_audit_exports_recheck_without_SAE(kind):
    data, proof = landing.checked_export(actual_file(kind))
    assert data["FULL_verified"] is True
    assert data["counts"]["unique_inputs"] == 4
    assert len(proof["export_file_sha256"]) == 4
    assert proof["SAE_loads"] == proof["model_generation_calls"] == 0
    assert proof["previous_scientific_receipt_rechecked_not_new_scientific_reaudit"] is True
    if kind == "old_l55_reference":
        assert data["evidence"]["original_controller"]["original_controller_status"] == "failed"


def test_unknown_is_not_numeric_zero():
    assert "사용 불가" in landing.display_answer(None)
    assert "사용 불가" in landing.display_answer({"available": False, "after_answer": None})
    assert landing.number(None) == "—"
    assert landing.number(0.0) == "0.00"
    assert ">0<" in landing.display_answer(
        {"available": True, "after_answer": "0", "after_label": "correct"}
    )


def test_J_endpoint_is_actual_wrong_first1_not_designatedfoil3():
    data = data_fixture()
    caption = landing.endpoint_caption(data)
    assert "첫 토큰 ‘1’" in caption and "정답 ‘7’" in caption
    assert "지정 오답 ‘3’과의 비교가 아님" in caption
    assert "재학습한 J-Lens 아님" in caption
    assert "1.25" in caption
    trap = next(
        r for r in data["condition_rows"] if r["condition"] == "trap" and r["arm"] == "baseline"
    )
    trap["first_head_logits"]["global_argmax_token_id"] = 18
    assert "동일성이 확인되지 않음" in landing.endpoint_caption(data)


@pytest.mark.parametrize("missing", ["global_argmax_tie_count", "global_argmax_token_id"])
def test_missing_or_tied_global_endpoint_never_becomes_observedwrong_gap(missing):
    data = data_fixture()
    trap = next(
        r for r in data["condition_rows"] if r["condition"] == "trap" and r["arm"] == "baseline"
    )
    trap["first_head_logits"][missing] = None
    assert "동일성이 확인되지 않음" in landing.endpoint_caption(data)


def test_trap_and_answer_changed_CF_stay_distinct_and_rawlogits_not_main():
    data = data_fixture()
    markup = landing.render_page([(data, {}, actual_file("j_guided"))], directory="j_guided")
    assert "원 함정 10→10" in markup and "전제 변경 1의 10→3" in markup
    assert "미분 기준 후보 15개" in markup and "반대 부호 후보 9개" in markup
    assert "사용 불가" in markup and "미확보 1" in markup
    assert "한국어 요약 · 원문 아님" in markup and "실제 영어 문항" in markup
    assert data["examples"][0]["question_verbatim"] in markup
    assert "global_max_logit" not in markup and "lure_minus_correct_first_logit" not in markup
    assert re.search(r"\bnats?\b", markup) is None
    assert "독립 반복 성공 횟수가 아님" in markup
    assert markup.count("<article") == 4


def test_old55_failed_history_visible_not_promoted_to_controller_success():
    data = data_fixture("old_l55_reference")
    markup = landing.render_run(data, actual_file("old_l55_reference").stem)
    assert "원 실행 상태: 실패" in markup and "analysis returned 1" in markup
    assert "복구 참조" in markup
    assert data["evidence"]["original_controller"]["controller_success_inferred"] is False


def test_export_JSON_tamper_rejected_before_source_access(monkeypatch):
    path = actual_file("j_guided")
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"{}" if p == path else original(p))
    with pytest.raises((ValueError, KeyError)):
        landing.checked_export(path)


def test_TSV_tamper_rejected_even_if_JSON_and_FULL_remain_valid(monkeypatch):
    path = actual_file("layer_causal")
    tsv = path.with_name(path.stem + "_answers.tsv")
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"tampered" if p == tsv else original(p))
    with pytest.raises(ValueError, match="TSV_differs"):
        landing.checked_export(path)


def test_underlying_actual_head_tensor_tamper_rejected_by_FULL_member_proof(monkeypatch):
    path = actual_file("layer_causal")
    data = json.loads(path.read_bytes())
    run = landing.frozen.old55.resolve_run(data["evidence"]["run_directory"])
    tensor = run / "artifacts/head_inputs.pt"
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"tampered" if p == tensor else original(p))
    with pytest.raises(ValueError):
        landing.checked_export(path)


def test_partial_execution_and_missing_saved_scientific_status_are_not_results(monkeypatch):
    path = actual_file("layer_causal")
    data = json.loads(path.read_bytes())
    run = landing.frozen.old55.resolve_run(data["evidence"]["run_directory"])
    execution = run / "exec_status.json"
    raw = json.loads(execution.read_bytes())
    raw["done_marker_seen"] = False
    original = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda p: json.dumps(raw).encode() if p == execution else original(p)
    )
    with pytest.raises(ValueError):
        landing.checked_export(path)


def test_export_scientific_count_change_cannot_render_through_verified_path(monkeypatch):
    path = actual_file("layer_causal")
    raw = json.loads(path.read_bytes())
    raw["counts"]["unique_inputs"] = 400
    changed = landing.frozen.old55.encoded(raw)
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: changed if p == path else original(p))
    with pytest.raises(ValueError, match="content_hash"):
        landing.checked_export(path)


def test_input_text_is_HTML_escaped_in_bubble():
    data = copy.deepcopy(data_fixture())
    data["examples"][0]["question_verbatim"] = "<script>not executable</script>"
    markup = landing.render_page([(data, {}, actual_file("j_guided"))], directory="j_guided")
    assert "&lt;script&gt;not executable&lt;/script&gt;" in markup
    assert "<script>not executable</script>" not in markup


def test_no_other_directory_or_partial_filename_can_be_verified(tmp_path):
    with pytest.raises(ValueError, match="Scoped"):
        landing.checked_export(tmp_path / "partial.json")
    with pytest.raises(ValueError, match="Scoped"):
        landing.build(tmp_path / "misc")
