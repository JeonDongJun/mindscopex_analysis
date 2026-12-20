import json

from scripts import append_greedy_precision_bridge_20261006 as precision
from scripts import append_greedy_sae_domain_preflight_20261006 as preflight


def test_precision_analyzer_preserves_renderer_metadata_and_unvalidated_status(
    tmp_path, monkeypatch,
):
    rows = [{"arm": "baseline", "hit_max_tokens": False, "valid_complete_answer": True},
            {"arm": "fixed_alpha1", "hit_max_tokens": True, "valid_complete_answer": False}]
    status = "completed_unvalidated_precision_diagnostic"
    monkeypatch.setattr(precision, "audit_run", lambda *args, **kwargs: {
        "precision_causal_gate": False, "status": status})
    monkeypatch.setattr(precision, "verified_payloads", lambda *args: ({
        "summary.json": {"precision_causal_gate": False}, "response_ledger.json": rows,
    }, {}, {}))
    precision.analyze_run(tmp_path)
    result = json.loads((tmp_path / "analysis.json").read_bytes())
    assert result["run_name"] == precision.NAME
    assert result["run_dir"] == str(tmp_path.resolve()) and result["layer"] == 55
    assert result["job"] == "sae_precision_bridge" and result["status"] == status
    assert result["counts"] == {"baselines": 1, "interventions": 1,
                                "truncated": 1, "invalid_numeric": 1}
    assert result["signals"]["precision_causal_gate"] == 0


def test_domain_analyzer_exposes_descriptive_summary_not_steering_success(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    valid = {"elapsed_seconds": 0.1, "hit_max_tokens": False, "valid_complete_answer": True}
    baselines = [valid.copy() for _ in range(66)]
    rows = [valid.copy() for _ in range(528)]
    rows[0].update(hit_max_tokens=True, valid_complete_answer=False)
    rows[1].update(valid_complete_answer=False)
    for name, value in (("baselines.json", baselines), ("responses.json", rows),
                        ("progress.json", {"elapsed_seconds": 123.0})):
        (artifacts / name).write_text(json.dumps(value), encoding="utf8")
    summary = {"n_cases": 66, "identity_exact": True, "planned_generations": 594}
    monkeypatch.setattr(preflight, "audit_run", lambda *args, **kwargs: {
        "descriptive_summary": summary, "scientific_sae_trust_established": False})
    preflight.analyze_run(tmp_path)
    result = json.loads((tmp_path / "analysis.json").read_bytes())
    assert result["run_name"] == preflight.NAME and result["run_dir"] == str(tmp_path.resolve())
    assert result["layer"] is None and result["summary"] == summary
    assert result["counts"]["baselines"] == 66 and result["counts"]["interventions"] == 528
    assert result["counts"]["truncated"] == 1 and result["counts"]["invalid_numeric"] == 2
    assert result["signals"]["development_lure_rescue_case_arms"] == 0
    assert result["signals"]["scientific_sae_trust_established"] == 0
