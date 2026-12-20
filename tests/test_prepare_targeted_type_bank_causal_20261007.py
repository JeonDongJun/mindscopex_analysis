"""Pure proposal partitioning, immutable scanner receipts, conditional gates."""

import json
import tomllib

import pytest

from scripts import prepare_targeted_type_bank_causal_20261007 as builder


def pair(pid="a", split="discovery"):
    return [
        {
            "case_id": pid + condition,
            "pair_id": pid,
            "condition": condition,
            "split": split if condition in {"trap", "clean"} else "safety_only",
        }
        for condition in ("trap", "clean", "counterfactual_1", "counterfactual_2")
    ]


def test_selected_pair_and_its_counterfactuals_stay_together_max_eight():
    cases = {c["case_id"]: c for pid in ("a", "b", "c") for c in pair(pid)}
    units = builder.pair_units(cases, ["c", "b", "a"], split="discovery")
    chunks = builder.chunk_units(units)
    assert [len(chunk) for chunk in chunks] == [8, 4]
    assert chunks[0][:4] == pair("a")
    assert {c["pair_id"] for c in chunks[0]} == {"a", "b"}
    assert {c["pair_id"] for c in chunks[1]} == {"c"}


def test_missing_pair_cf_is_not_silently_removed():
    cases = {c["case_id"]: c for c in pair()[:2]}
    with pytest.raises(ValueError, match="paired_CF"):
        builder.pair_units(cases, ["a"], split="discovery")


def test_heldout_cannot_be_used_as_disc_pair():
    cases = {c["case_id"]: c for c in pair(split="internal_heldout_development")}
    with pytest.raises(ValueError, match="FULL_trap_clean"):
        builder.pair_units(cases, ["a"], split="discovery")


def test_six_new_arithmetic_controls_varied_gold_not_hardcoded_zero():
    cases = builder.arithmetic_cases()
    assert len(cases) == len({c["case_id"] for c in cases}) == 6
    assert {c["correct_answer"] for c in cases} == {"0", "2", "3", "7", "12", "50"}
    assert all(c["source_kind"] == "new_preregistered_arithmetic_control" for c in cases)


def test_missing_scanner_directory_yields_zero_jobs_without_writes(tmp_path):
    directory = tmp_path / "results/analysis/targeted_20261007/missing"
    files, jobs, status = builder.build_inputs(directory, root=tmp_path)
    assert files == {} and jobs == [] and status["proposals"] == 0
    assert not directory.exists()


def test_scanner_manifest_tamper_rejected(tmp_path):
    directory = tmp_path / "results/analysis/targeted_20261007/fixture"
    directory.mkdir(parents=True)
    (directory / "scan.json").write_text("{}")
    (directory / "bundle_manifest.json").write_text(
        json.dumps({"files": {"scan.json": {"size_bytes": 2, "sha256": "0" * 64}}})
    )
    with pytest.raises(ValueError, match="member_SHA_changed"):
        builder.read_scanner_bundle(directory, root=tmp_path)


def passed_audit(**changes):
    audit = {
        "stage": "discovery_causal",
        "causal_protocol_gate": True,
        "run_directory": "source",
        "DISC_pair_ids_tested": ["a"],
        "case_ids_tested": ["a_trap", "a_clean", "a_cf1", "a_cf2"],
        "strata": [
            {
                "arm": "K24",
                "condition": "trap",
                "foil_to_correct": 0,
                "OTHER_to_correct": 1,
                "correct_to_noncorrect": 0,
                "available_cases": 1,
                "planned_cases": 1,
            }
        ],
    }
    audit.update(changes)
    return audit


def test_effect_and_all_disc_pairs_required_before_heldout_validation():
    assert builder.validation_gate([passed_audit()], ["a"])
    assert not builder.validation_gate([passed_audit()], ["a", "b"])
    assert not builder.validation_gate([passed_audit(causal_protocol_gate=False)], ["a"])
    assert not builder.validation_gate(
        [passed_audit(stage="conditional_whole_family_validation")], ["a"]
    )
    assert not builder.validation_gate([], ["a"])


@pytest.mark.parametrize(
    "field,value", [("OTHER_to_correct", 0), ("correct_to_noncorrect", 1), ("available_cases", 0)]
)
def test_no_rescue_harm_or_missing_controls_do_not_unlock_followups(field, value):
    audit = passed_audit()
    audit["strata"][0][field] = value
    assert not builder.validation_gate([audit], ["a"])


def test_duplicate_or_overlapping_reruns_cannot_select_a_bank():
    with pytest.raises(ValueError, match="Duplicate_validation_run"):
        builder.validation_gate([passed_audit(), passed_audit()], ["a"])
    with pytest.raises(ValueError, match="Overlapping_DISC"):
        builder.validation_gate([passed_audit(), passed_audit(run_directory="another")], ["a"])


def test_unknown_old_hf_metadata_not_filled_in_from_current_pin():
    manifest = {"revision": "1" * 40, "config_sha256": "2" * 64, "shards": []}
    proof = {
        "model_id": builder.scanner.MODEL,
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": [],
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
    }
    asset = {
        "model_manifest": manifest,
        "source_named_weight_snapshot": {"head_dtype": "torch.bfloat16"},
        "source_model_regime": {"model_proof": {"raw_config_commit_hash": None}},
    }
    builder.verify_source_model(proof, asset)
    assert asset["source_model_regime"]["model_proof"]["raw_config_commit_hash"] is None


def test_pinned_snapshot_byte_proof_is_required():
    manifest = {"revision": "1" * 40, "config_sha256": "2" * 64, "shards": []}
    asset = {"model_manifest": manifest}
    with pytest.raises(ValueError, match="full_pinned_model"):
        builder.verify_source_model({"model_id": "other"}, asset)


def test_config_render_roundtrip_has_flat_remote_table_and_native_cache_policy():
    asset = {
        "run_name": "fixture",
        "model_manifest": {"revision": "1" * 40},
        "cases": [{"case_id": "a"}],
        "stage": "discovery_causal",
        "source_code_sha256": {path: "0" * 64 for path in builder.SOURCE_CLOSURE},
    }
    config = builder.config_for(
        asset, "experiments/assets/a.json", b"fixture", "experiments/assets/a.pt", b"tensor"
    )
    assert config["remote"]["source"] == "archive"
    assert config["generation"]["use_cache"] is True
    assert tomllib.loads(builder.render_toml(config)) == config
