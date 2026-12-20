"""CPU-only protocol checks, never substitutes for native model evidence."""

import hashlib
import inspect

import pytest
import torch

from experiments.jobs import lure_mechanism_factorial_v3_20261031 as worker
from experiments.jobs import lure_mechanism_search_v2_20261024 as historical
from scripts import prepare_factorial_mechanism_dataset_20261031 as dataset


class SAE:
    W_enc = torch.eye(80)
    W_dec = torch.eye(80)
    b_enc = torch.zeros(80)
    b_dec = torch.zeros(80)


def test_private_native_worker_does_not_mutate_historical_protocol():
    assert historical.JOB == "lure_mechanism_search_v2_20261024"
    assert worker.private.JOB == "lure_mechanism_factorial_v3_20261031"
    assert worker.MechanismSearch is not historical.MechanismSearch
    assert hashlib.sha256(worker.FROZEN.read_bytes()).hexdigest() == worker.FROZEN_SHA256


def test_conflict_pairs_preserve_calculation_and_expand_fit_support():
    asset = dataset.build_cycle(0)
    cases = worker.prepare_cases(asset)
    baseline = {
        c["case_id"]: dict(
            c,
            valid_complete_answer=True,
            answer_label="lure" if c["condition"] == "trap" else "correct",
        )
        for c in cases
    }
    pairs = worker.behavior_pairs(cases, baseline, limit=81)
    assert len(pairs) == 54
    lookup = {c["case_id"]: c for c in cases}
    assert len({p["world_id"] for p in pairs}) >= 2
    assert {lookup[p["trap"]]["factorial_cue_relation"] for p in pairs} == {"conflict"}
    assert all(
        lookup[p["trap"]]["correct_answer"] == lookup[p["clean"]]["correct_answer"] for p in pairs
    )
    assert all(lookup[p["clean"]]["factorial_cue_relation"] == "neutral" for p in pairs)
    assert worker.behavior_pairs(list(reversed(cases)), baseline, limit=81) == pairs


@pytest.mark.parametrize("limit", [0, 82, True, 1.0])
def test_fit_pair_bound_is_typed_and_finite(limit):
    with pytest.raises(ValueError, match="At_most_81"):
        worker.behavior_pairs([], {}, limit)


def test_features_need_repeated_world_support_not_one_large_activation():
    trap = torch.ones(80, dtype=torch.bfloat16)
    clean = torch.zeros_like(trap)
    pairs = [
        {"trap": "t1", "clean": "c1", "pair_id": "p1", "world_id": "world"},
        {"trap": "t2", "clean": "c2", "pair_id": "p2", "world_id": "world"},
    ]
    states = {
        key: {1: {"last_prefill": value}}
        for key, value in [("t1", trap), ("t2", trap), ("c1", clean), ("c2", clean)]
    }
    assert worker.signed_feature_pool(SAE(), pairs, states, 1, "last_prefill") == []
    pairs[1]["world_id"] = "independent-world"
    pool = worker.signed_feature_pool(SAE(), pairs, states, 1, "last_prefill")
    assert len(pool) == 24
    assert all(p["positive_world_support"] == 2 for p in pool)


def test_aligned_diagnostic_repair_is_not_a_trap_repair_or_selection_gain():
    from scripts import report_factorial_mechanism_20261031 as report
    from tests.test_lure_mechanism_search_v2_20261024 import candidate, case, result

    item = {**case("aligned"), "factorial_cue_relation": "aligned"}
    baseline = {"aligned": result(item, "lure")}
    after = result(item, "correct")
    after.update(repair=True, harm=False)
    policy = candidate()
    score = worker.mechanism_screen_score(policy, [after], baseline)
    assert score["DISC_raw_net_gain"] == 1
    assert score["DISC_designated_lure_repairs"] == score["DISC_net_gain"] == 0
    assert not score["eligible"]
    independent = report.candidate_score(policy, [after], baseline)
    assert all(score[key] == value for key, value in independent.items())


def test_DISC_selection_prioritizes_real_trap_repairs_not_generic_repairs():
    first = dict(
        candidate_id="a",
        eligible=True,
        DISC_designated_lure_repairs=1,
        DISC_net_gain=1,
        DISC_harms=0,
        contrast_score=1000,
    )
    second = dict(
        candidate_id="b",
        eligible=True,
        DISC_designated_lure_repairs=2,
        DISC_net_gain=1,
        DISC_harms=1,
        contrast_score=0.1,
    )
    assert worker.choose_screened_policy([first, second])["candidate_id"] == "b"


def test_real_positive_path_localizes_fits_54_pairs_screens_freezes_and_confirms(tmp_path):
    # Reuse the audited CPU toy boundary, changing only the declared cohort and
    # DISC cardinality. All real discovery/pool/physical-policy math runs in v3.
    from tests import test_lure_mechanism_search_v2_20261024 as previous_tests

    original = previous_tests.__dict__[
        "test_positive_discovery_route_runs_real_gate_localization_pool_promotion_freeze_and_CONFIRM"
    ]
    source = (
        inspect.getsource(original)
        .replace(
            "prepare_weekend_mechanism_dataset_20261024",
            "prepare_factorial_mechanism_dataset_20261031",
        )
        .replace('s["DISC_cases"] == 54', 's["DISC_cases"] == 162')
        .replace("len(confirm) == 81 * 6", "len(confirm) == 162 * 6")
    )
    namespace = {**original.__globals__, "worker": worker}
    exec(compile(source, "CPU_only_factorial_positive_path", "exec"), namespace)
    namespace[original.__name__](tmp_path)
    import json

    diagnostic = json.loads((tmp_path / "diagnostic_patching.json").read_bytes())
    assert diagnostic["feature_fit_pair_count"] == 54
    assert len(diagnostic["selected_behavior_pairs"]) == 6
