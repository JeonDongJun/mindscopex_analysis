"""Tiny native cached FULL export; original-source proofs are explicit fixture doubles."""

import copy
import json
import shutil

import pytest
import test_targeted_route_p02_first_decode as fixtures
import torch

from scripts import export_targeted_route_p02_first_decode_20261007 as exporter

root = fixtures.root
full_run = fixtures.full_run


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def components(full_run, root):
    proof = exporter.authority.audit_run(full_run, root=root, checkpoint="tiny_SAE")
    values, _, _ = exporter.authority.frozen.verify_full_bundle(
        full_run, exporter.authority.REQUIRED
    )
    return (
        proof,
        values["original_cohort.json"],
        values["response_ledger.json"],
        values["attempt_ledger.json"],
        values["trajectory_ledger.json"],
    )


def test_actual_tiny_native18_FULL_fresh_own_auditor_and_no_refit(full_run, root):
    for path in (exporter.SCRIPT_PATH, exporter.previous.SCRIPT_PATH):
        shutil.copyfile(exporter.ROOT / path, root / path)
    data = exporter.read_actual(full_run, root=root, checkpoint="tiny_SAE")
    assert data["counts"]["unique_inputs"] == 3
    assert data["counts"]["actual_current_generations"] == 18
    assert data["counts"]["source_reference_new_generations"] == 0
    assert data["independent_final_validation"] is False
    assert data["new_feature_fit"] is False
    assert data["selection_used_recipient_outcomes"] is False
    assert data["source_attestation"]["actual_fresh_own_p02_FULL_auditor_called"] is True
    assert len(data["case_summaries"]) == 3
    for condition in data["conditions"]:
        assert set(condition["edited_step_ordinals"]) <= {1}
        assert condition["numeric_prefix_used_to_trigger"] is False
        assert condition["unmodified_first_generated_token_matches_current_baseline"] is True
        assert condition["evaluation_role_preserved"] == exporter.authority.science.ROLE
    paths = exporter.save(data, root=root)
    assert len(paths) == 5 and all("route_p02_first_decode" in p for p in paths)
    html_path = next(p for p in paths if p.endswith(".html"))
    html = exporter.Path(html_path).read_text(encoding="utf8")
    assert "독립 문항 18개가 아님" in html and "정답 유지·손상 점검" in html
    assert all(c["gold"] in html for c in data["case_summaries"])
    assert sum(bool(s["K24_rescue_from_wrong_baseline"]) for s in data["case_summaries"]) <= 3


@pytest.mark.parametrize(
    "key,value",
    [
        ("status", "wrong"),
        ("causal_protocol_gate", False),
        ("technical_completed", False),
        ("FULL_all_member_hashes_verified", False),
        ("known_DISC_same_family_not_generalization", False),
        ("source_p02_outcomes_used_for_selection", True),
        ("n_completed_generations", 18.0),
        ("n_aliased_conditions", 1),
        ("n_unavailable_conditions", 1),
    ],
)
def test_no_sidecar_or_wrong_native_proof_can_be_presented(full_run, root, key, value):
    proof, *rest = copy.deepcopy(components(full_run, root))
    proof[key] = value
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, *rest)


@pytest.mark.parametrize("change", ["role", "row_order", "attempt", "trace_extra", "late"])
def test_native_matrix_ROLE_and_ordinal_boundaries(full_run, root, change):
    proof, asset, rows, attempts, traces = copy.deepcopy(components(full_run, root))
    if change == "role":
        rows[0]["evaluation_role"] = "other_model_or_condition"
    elif change == "row_order":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "attempt":
        attempts[0]["status"] = "failed"
    elif change == "trace_extra":
        traces["not_actual_condition"] = []
    else:
        events = traces[rows[2]["condition_key"]]
        applied = next(e for e in events if e["control_geometry"]["applied"])
        applied["step"] = 2
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, asset, rows, attempts, traces)


def test_actual_correct_baseline_not_relabelled_as_rescue(full_run, root):
    proof, asset, rows, attempts, traces = components(full_run, root)
    data = exporter.presentation_data(proof, asset, rows, attempts, traces)
    for summary in data["case_summaries"]:
        if summary["baseline_whole_answer_correct"]:
            assert summary["K24_rescue_from_wrong_baseline"] is False
    # The report reads observed IDs and EOS metadata, not the question's gold string.
    for condition in data["conditions"]:
        source = next(r for r in rows if r["case_id"] == condition["case_id"]
                      and r["arm"] == condition["arm"])
        assert condition["generated_token_ids"] == source["generated_token_ids"]
    counts = json.loads(exporter.authority.encoded(data))["counts"]
    assert counts["actual_current_generations"] == 18
