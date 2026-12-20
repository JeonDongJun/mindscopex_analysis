"""Lightweight helper tests; source science and full SAE are never loaded."""

import copy
import io
import json
import tomllib
from types import SimpleNamespace

import pytest
import torch

from scripts import prepare_layer_data_sae_intervention_20261007 as h


def pair(pid="p", family="f", split="DISC", label="other"):
    return {
        "pair_id": pid,
        "trap_case_id": pid + "_trap",
        "clean_case_id": pid + "_clean",
        "semantic_group": family,
        "source_split": split,
        "primary_type": "premise",
        "trap_OFF_label": label,
        "gate": h.GATE,
        "reasoning_solvability_verified": False,
    }


def encoding(values, layer=55):
    return {"indices": list(values), "values": list(values.values()), "layer_zero_based": layer}


def fit(pairs, trap, clean=None, layer=55):
    result = {}
    for p in pairs:
        result[p["trap_case_id"]] = encoding(trap, layer)
        result[p["clean_case_id"]] = encoding(clean or {0: 0.0}, layer)
    return result


@pytest.fixture
def frozen100(tmp_path, monkeypatch):
    """Real 100-case literal inventory, mocked science authority and tiny SAE."""
    original = json.loads((h.ROOT / h.ASSET_PATH).read_bytes())
    cases_list = h.source.native.cases_from_asset(original)
    cases = {c["case_id"]: c for c in cases_list}
    source_run = h.ROOT / h.SOURCE_RUN
    rows = {
        r["case_id"]: r for r in json.loads((source_run / "artifacts/baselines.json").read_bytes())
    }
    manifest = json.loads((source_run / "artifacts/model_manifest.json").read_bytes())
    official = json.loads((h.ROOT / h.own.MANIFEST_PATH).read_bytes())
    snapshot = {"head_dtype": "torch.bfloat16", "non_head_sha256": "a" * 64}
    proof = {"model_id": h.core.MODEL, "native_consumed_files_attested": False}
    vector = torch.zeros(5120, dtype=torch.bfloat16)
    cache, by_scalar = {}, {}
    for index, (cid, case) in enumerate(cases.items(), 1):
        state = vector.clone()
        state[0] = index
        by_scalar[index] = case
        head = vector.clone()
        rows[cid]["first_head_input_sha256"] = h.tensor_digest(head)
        rows[cid]["residual_sha256"] = {str(layer): h.tensor_digest(state) for layer in h.LAYERS}
        cache[cid] = {"head_input": head, "residuals": {layer: state for layer in range(64)}}
    record = {
        "run_directory": h.SOURCE_RUN,
        "archive_sha256": h.SOURCE_ARCHIVE_SHA,
        "source_named_snapshot_available": True,
    }
    reads, calls, loads = [], [], []

    def read_source(*, root):
        reads.append(str(root))
        return record, cases, rows, cache, proof, snapshot, manifest

    class Decoder:
        def __getitem__(self, key):
            _, ids = key
            ids = torch.as_tensor(ids).tolist()
            out = torch.zeros(5120, len(ids), dtype=torch.float32)
            for col, fid in enumerate(ids):
                out[fid, col] = 1
            return out

    def load_sae(path, layer, official_manifest):
        loads.append(layer)
        entry = next(e for e in official_manifest["layers"] if e["layer"] == layer)
        pin = {
            "repo_id": official_manifest["repo_id"],
            "revision": official_manifest["revision"],
            "filename": entry["filename"],
            "file_sha256": entry["lfs_sha256"],
            "layer_zero_based": layer,
        }
        return SimpleNamespace(layer=layer, W_dec=Decoder(), b_dec=vector.float()), pin

    def encode(state, sae):
        case = by_scalar[int(state[0])]
        calls.append((sae.layer, case["case_id"]))
        value = 2.0 if case["condition"] == "trap" else 0.5
        return encoding({fid: value for fid in range(50)}, sae.layer)

    def protocol(layer, *, root):
        return {"algorithm": f"tiny_own_L{layer}", "layer_zero_based": layer, "topk": 50}

    closure = tuple(
        dict.fromkeys(
            [
                h.JOB_PATH,
                h.SCRIPT_PATH,
                h.AUDIT_PATH,
                h.base_builder.SCANNER_PATH,
                h.base_builder.JOB_PATH,
                h.base_builder.SCRIPT_PATH,
            ]
        )
    )
    for path in closure:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test-only sealed source")
    target = tmp_path / h.ASSET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((h.ROOT / h.ASSET_PATH).read_bytes())
    monkeypatch.setattr(h, "SOURCE_CLOSURE", closure)
    monkeypatch.setattr(h, "read_source", read_source)
    monkeypatch.setattr(h, "verify_frozen_support", lambda root: True)
    monkeypatch.setattr(h.own, "load_manifest", lambda root: official)
    monkeypatch.setattr(h.own, "load_local_layer_sae", load_sae)
    monkeypatch.setattr(h.own, "canonical_layer_encode", encode)
    monkeypatch.setattr(h.own, "encoder_protocol", protocol)
    return SimpleNamespace(
        root=tmp_path,
        cases=cases,
        rows=rows,
        cache=cache,
        reads=reads,
        calls=calls,
        loads=loads,
        snapshot=snapshot,
        record=record,
    )


def test_real_literal_eligible_groups_have_no_HELD_CF_numeric_or_other_type(frozen100):
    groups = h.group_pairs(frozen100.cases, frozen100.rows)
    assert len(groups["fresh_route"]) == len(groups["fresh_warranty"]) == 1
    assert len(groups["known_premise_pooled"]) == 6
    assert len({p["semantic_group"] for p in groups["known_premise_pooled"]}) == 5
    for values in groups.values():
        for p in values:
            assert p["primary_type"] == "premise"
            assert p["source_split"] in {"DISC", "exploratory_probe"}
            for key in ("trap_case_id", "clean_case_id"):
                assert frozen100.cases[p[key]]["condition"] in {"trap", "clean"}


@pytest.mark.parametrize("label,valid", [("correct", True), ("other", False), ("lure", False)])
def test_wrong_opportunity_requires_valid_wrong_trap(frozen100, label, valid):
    pid = "layerdata1007_route_v02"
    p = h.group_pairs(frozen100.cases, frozen100.rows)["fresh_route"][0]
    frozen100.rows[p["trap_case_id"]].update(answer_label=label, valid_complete_answer=valid)
    assert not any(x["pair_id"] == pid for x in h.eligible_pairs(frozen100.cases, frozen100.rows))


@pytest.mark.parametrize("label,valid", [("other", True), ("lure", True), ("correct", False)])
def test_clean_name_does_not_imply_correct(frozen100, label, valid):
    p = h.group_pairs(frozen100.cases, frozen100.rows)["fresh_route"][0]
    frozen100.rows[p["clean_case_id"]].update(answer_label=label, valid_complete_answer=valid)
    assert not h.group_pairs(frozen100.cases, frozen100.rows)["fresh_route"]


def test_small_width_dedup_signed_values_and_no_padding():
    pairs = [pair()]
    e = fit(pairs, {0: 2.0, 1: -2.0, 2: 1.0, 3: 1.0}, {0: -1.0, 2: 4.0})
    result = h.select_banks(pairs, e, 55, "fresh_route")
    assert len(result["banks"]) == 1
    assert result["banks"][0]["requested_widths"] == [8, 24]
    assert result["banks"][0]["feature_ids"] == [0, 3]
    assert result["banks"][0]["actual_width"] == 2
    assert result["scope"] == "family_exploratory"
    assert 1 not in [r["feature_id"] for r in result["ranked_features"]]


def test_fixed_two_widths_not_best_width_selection():
    pairs = [pair()]
    result = h.select_banks(
        pairs, fit(pairs, {i: 2.0 for i in range(30)}, layer=47), 47, "fresh_route"
    )
    assert [b["actual_width"] for b in result["banks"]] == [8, 24]
    assert result["banks"][0]["feature_ids"] == list(range(8))
    assert result["banks"][1]["feature_ids"] == list(range(24))


def test_equal_family_not_equal_case_mean_and_support_minimum():
    pairs = [pair("a1", "a"), pair("a2", "a"), pair("b", "b")]
    e = fit(pairs, {0: 2.0, 1: 3.0})
    e["b_trap"] = encoding({0: 10.0, 1: 0.0})
    result = h.select_banks(pairs, e, 55, "known_premise_pooled")
    assert result["banks"][0]["feature_ids"] == [0]
    row = next(r for r in result["ranked_features"] if r["feature_id"] == 0)
    assert row["equal_family_mean_difference"] == 6.0
    assert row["positive_family_support"] == 2


def test_deterministic_fallback_first_lexical_not_largest_contrast():
    pairs = [pair("b", "b", label="lure"), pair("a", "a")]
    e = fit(pairs, {0: 1.0}, layer=63)
    e["a_trap"] = encoding({2: 1.0}, layer=63)
    e["b_trap"] = encoding({3: 999.0}, layer=63)
    result = h.select_banks(pairs, e, 63, "known_premise_pooled")
    assert result["nominal_pooled_group_fallback_to_single_family"] is True
    assert result["used_fit_semantic_groups"] == ["a"]
    assert result["used_fit_pair_ids"] == ["a"]
    assert result["banks"][0]["feature_ids"] == [2]
    assert result["trap_OFF_designated_foil_pairs"] == result["trap_OFF_OTHER_pairs"] == 1


def test_no_positive_candidates_no_fabricated_bank():
    pairs = [pair()]
    result = h.select_banks(pairs, fit(pairs, {0: -2.0}), 55, "fresh_route")
    assert result["banks"] == []
    assert result["positive_supported_candidates"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_layer",
        "float_layer",
        "unknown_ID",
        "bool_ID",
        "NaN",
        "held",
        "extra_case",
        "duplicate_pair",
    ],
)
def test_invalid_selection_evidence_fail_closed(mutation):
    pairs = [pair()]
    e = fit(pairs, {0: 2.0})
    if mutation == "wrong_layer":
        e["p_trap"]["layer_zero_based"] = 47
    elif mutation == "float_layer":
        e["p_trap"]["layer_zero_based"] = 55.0
    elif mutation == "unknown_ID":
        e["p_trap"] = encoding({81920: 1.0})
    elif mutation == "bool_ID":
        e["p_trap"] = encoding({True: 1.0})
    elif mutation == "NaN":
        e["p_trap"] = encoding({0: float("nan")})
    elif mutation == "held":
        pairs[0]["source_split"] = "HELD"
    elif mutation == "extra_case":
        e["held_case"] = encoding({0: 1.0})
    else:
        pairs.append(copy.deepcopy(pairs[0]))
    with pytest.raises(ValueError):
        h.select_banks(pairs, e, 55, "fresh_route")


def test_build_once_per_layer_pure_exact_9jobs_order_and_matrix(frozen100):
    before = sorted(str(p.relative_to(frozen100.root)) for p in frozen100.root.rglob("*"))
    files, jobs, info = h.build_inputs(
        root=frozen100.root, checkpoint_paths={layer: "fake" for layer in h.LAYERS}
    )
    assert len(files) == 27 and len(jobs) == 9
    assert len(frozen100.reads) == 1 and len(frozen100.calls) == 300
    assert len(set(frozen100.calls)) == 300
    assert [(j["layer_zero_based"], j["bank_group"]) for j in jobs] == list(h.JOB_ORDER)
    assert info["planned_conditions"] == 6300
    for job in jobs:
        assert job["expected_baselines"] == job["expected_unique_inputs"] == 100
        assert job["expected_condition_slots"] == 700
        assert job["max_attempts"] == 1 and job["max_collection_attempts"] == 3
        assert job["collection_timeout_seconds"] == 600
        assert job["analysis"][0]["argv"] == [
            h.CPU_PYTHON,
            h.AUDIT_PATH,
            "--analyze-run",
            "{run_dir}",
        ]
        config = tomllib.loads(files[job["config"]].decode())
        assert config["run"]["job"] == h.science.JOB
        assert config["generation"]["max_new_tokens"] == 64
        assert config["generation"]["enable_thinking"] is False
        assert config["causal"]["source_named_weight_snapshot_matched"] is False
    assert before == sorted(str(p.relative_to(frozen100.root)) for p in frozen100.root.rglob("*"))


@pytest.fixture
def sealed100(frozen100):
    files, jobs, _ = h.build_inputs(
        root=frozen100.root, layers=(55,), checkpoint_paths={55: "fake"}
    )
    for path, raw in files.items():
        target = frozen100.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    config = tomllib.loads(files[jobs[0]["config"]].decode())
    return frozen100, config


def test_actual_config_sealed_remote100_load_without_history_or_preimport(sealed100, monkeypatch):
    f, config = sealed100
    monkeypatch.setattr(
        h, "read_source", lambda **kwargs: pytest.fail("Runtime read historical FULL")
    )
    asset, anchors = h.load_inputs(config, root=f.root)
    assert len(asset["cases"]) == len(anchors["h0_by_case"]) == 100
    assert not (f.root / h.SOURCE_RUN).exists()
    assert asset["HELD_CF_numeric_encodings_used_for_fit"] is False
    assert asset["source_named_weight_snapshot"] == f.snapshot


@pytest.mark.parametrize(
    "mutation",
    [
        "config_layer",
        "config_ON",
        "missing_snapshot",
        "case_gold",
        "run_name",
        "missing_head",
        "wrong_h0",
        "wrong_decoder",
        "source_archive",
        "code_closure",
    ],
)
def test_sealed100_source_pin_and_recipient_mutations_fail(sealed100, mutation):
    f, config = sealed100
    ap, pp = (config["provenance"][k] for k in ("cohort_path", "anchor_path"))
    asset = json.loads((f.root / ap).read_bytes())
    anchors = torch.load(f.root / pp, weights_only=True)
    if mutation == "config_layer":
        config["probe"]["layer_zero_based"] = 63
    elif mutation == "config_ON":
        config["generation"]["enable_thinking"] = True
    elif mutation == "missing_snapshot":
        asset["source_named_weight_snapshot"] = None
    elif mutation == "case_gold":
        asset["cases"][0]["correct_answer"] = "999"
    elif mutation == "run_name":
        asset["run_name"] = "foreign_run"
    elif mutation == "missing_head":
        anchors["head_input_by_case"].pop(next(iter(f.cases)))
    elif mutation == "wrong_h0":
        anchors["h0_by_case"][next(iter(f.cases))][1] = 1
    elif mutation == "wrong_decoder":
        anchors["decoder_vectors"][0, 0] = 2
    elif mutation == "source_archive":
        asset["source_evidence"]["archive_sha256"] = "f" * 64
    else:
        path = next(iter(asset["source_code_sha256"]))
        (f.root / path).write_bytes(b"changed frozen module")
    if mutation not in {"config_layer", "config_ON", "code_closure"}:
        if mutation != "run_name":
            asset["run_name"] = h.run_name_for(asset)
        raw, buffer = h.encoded(asset), io.BytesIO()
        torch.save(anchors, buffer)
        pt = buffer.getvalue()
        (f.root / ap).write_bytes(raw)
        (f.root / pp).write_bytes(pt)
        config = h.config_for(asset, ap, raw, pp, pt)
    with pytest.raises((ValueError, KeyError)):
        h.load_inputs(config, root=f.root)


def test_actual_single_source_interface_pins_remain_exact():
    assert h.ASSET_SHA == "b3e915d79d66bd8ca78dff4f776aa3191a2d763d16318117714e7290c8977d37"
    assert h.science.JOB == "layer_data_sae_intervention_20261007"
    assert h.SOURCE_RUN.endswith("research_20261007_layer_data_27b_00f6f7a7240d")
    assert h.core.file_sha(h.ROOT / h.ASSET_PATH) == h.ASSET_SHA
    h.verify_frozen_support(h.ROOT)
