"""CPU-only endpoint, provenance, split and actual BF16 control tests."""

from copy import deepcopy

import pytest
import torch

from experiments.jobs import lure_features_20261018 as worker


def case(cid, split="DISC", condition="trap", family="rank"):
    text = "Known rule. What number?"
    return {
        "case_id": cid,
        "pair_id": cid.split("_")[0],
        "split": split,
        "condition": condition,
        "semantic_lineage": family,
        "primary_type": "role",
        "question": text,
        "correct_answer": "11",
        "lure_answer": "12",
        "semantic_regions": {
            "decisive_premise": {"text": "Known rule.", "char_start": 0, "char_end": 11}
        },
    }


def bank():
    return {
        "model_id": "model",
        "model_revision": "rev",
        "source_provenance": {"archive_sha256": "a" * 64},
        "expected_initial_weight_snapshot": {"weights": "b" * 64},
        "directions": [
            {
                "layer": 1,
                "direction": torch.tensor([1.0, 2.0, 3.0]),
                "families": ["rule_A", "rule_B"],
                "fit_pair_ids": ["a", "b"],
                "fit_scope": "historical",
            }
        ],
    }


def test_prepare_preserves_questions_and_separates_rules():
    rows = [case("a"), case("b", "CONFIRM", family="swap")]
    before = deepcopy(rows)
    got = worker.prepare_cases({"cases": rows})
    assert rows == before
    assert got[0]["prompt"] == rows[0]["question"] + worker.science.behavior.SUFFIX
    assert got[1]["split"] == "CONFIRM"


@pytest.mark.parametrize("kind", ["leak", "duplicate", "span", "equal_gold", "FINAL"])
def test_bad_cases_fail_closed(kind):
    rows = [case("a"), case("b", "CONFIRM", family="swap")]
    if kind == "leak":
        rows[-1]["semantic_lineage"] = "rank"
    elif kind == "duplicate":
        rows[-1]["case_id"] = "a"
    elif kind == "span":
        rows[0]["semantic_regions"]["decisive_premise"]["text"] = "changed"
    elif kind == "equal_gold":
        rows[0]["lure_answer"] = "11"
    else:
        rows[0]["split"] = "FINAL_TEST"
    with pytest.raises(ValueError):
        worker.prepare_cases(rows)


def test_bank_requires_exact_model_dimensions_and_actual_provenance():
    value = bank()
    manifest = {"id": "model", "revision": "rev", "hidden_size": 3}
    assert worker.validate_bank(value, manifest, [1]) == value["directions"]
    for key in ("source_provenance", "expected_initial_weight_snapshot"):
        changed = deepcopy(value)
        changed[key] = {}
        with pytest.raises(ValueError):
            worker.validate_bank(changed, manifest, [1])
    with pytest.raises(ValueError):
        worker.validate_bank(value, {**manifest, "revision": "other"}, [1])
    with pytest.raises(ValueError):
        worker.validate_bank(value, {**manifest, "hidden_size": 4}, [1])


def test_fixed_direction_control_physically_matches_realized_BF16_norm():
    h = torch.linspace(-2, 3, 128).to(torch.bfloat16)
    d = torch.arange(1, 129).float()
    target = float(((h.float() + 0.01).to(torch.bfloat16).float() - h.float()).norm())
    post, receipt = worker.match_fixed_physical_edit(h, d, target)
    assert post is not None and post.dtype == torch.bfloat16
    actual = float((post.float() - h.float()).norm())
    assert actual > 0 and abs(actual - target) / target <= 0.02
    assert receipt["method"] == "fixed_direction_BF16_scalar_search"
    assert torch.equal(h, torch.linspace(-2, 3, 128).to(torch.bfloat16))


def test_zero_and_unmatchable_controls_are_unavailable_not_success_or_zero():
    h = torch.zeros(10, dtype=torch.bfloat16)
    assert worker.match_fixed_physical_edit(h, torch.ones(10), 0)[0] is None
    assert worker.match_fixed_physical_edit(h, torch.zeros(10), 1)[0] is None
    post, receipt = worker.match_fixed_physical_edit(h, torch.ones(10), 1, max_steps=0)
    assert post is None and "unavailable" in receipt["reason"]


def test_structural_pairs_are_outcome_independent_and_DISC_only():
    rows = [case("a_trap"), case("a_clean", condition="clean"), case("b", "CONFIRM", family="swap")]
    pairs = worker.structural_pairs(rows)
    assert len(pairs) == 1 and pairs[0]["trap"] == "a_trap"
    assert "completed_ON_solvability_verified" not in pairs[0]
    assert pairs[0]["family"] == "rank"
    with pytest.raises(ValueError, match="Whole_structural"):
        worker.structural_pairs(rows[:1])


def test_digit_control_uses_fixed_head_rows_not_recipient_gold():
    class Tokens:
        def encode(self, text, **kwargs):
            return [int(text)]

        def decode(self, ids, **kwargs):
            return str(ids[0])

    class Head:
        weight = torch.arange(30).reshape(10, 3).to(torch.bfloat16)

    class Model:
        def get_output_embeddings(self):
            return Head()

    direction, ids = worker.digit_one_direction(Model(), Tokens())
    assert ids == list(range(1, 10))
    assert torch.equal(direction, Head.weight[1].float() - Head.weight[2:10].float().mean(0))


def test_known_rule_control_requires_explicit_not_unseen_labels():
    rows = [case("a"), case("b", "CONFIRM")]
    rows[-1]["known_rule_confirmation"] = True
    rows[-1]["new_rule_relative_to_this_fit_dataset"] = False
    assert len(worker.prepare_cases(rows)) == 2
    rows[-1]["new_rule_relative_to_this_fit_dataset"] = True
    with pytest.raises(ValueError, match="explicit_known_rule"):
        worker.prepare_cases(rows)


def test_actual_bank_tensor_must_match_metadata_hash_not_only_claimed_source():
    value = bank()
    entry = value["directions"][0]
    metadata = {
        "model_id": value["model_id"],
        "model_revision": value["model_revision"],
        "bank_sha256": "a" * 64,
        "source_provenance": value["source_provenance"],
        "expected_initial_weight_snapshot": value["expected_initial_weight_snapshot"],
        "directions": [
            {k: v for k, v in entry.items() if k != "direction"}
            | {
                "shape": [3],
                "dtype": "torch.float32",
                "direction_l2": float(entry["direction"].norm()),
                "direction_sha256": worker.tensor_digest(entry["direction"]),
            }
        ],
    }
    worker.verify_bank_manifest(metadata, value, "a" * 64)
    changed = deepcopy(value)
    changed["directions"][0]["direction"][0] += 1
    with pytest.raises(ValueError, match="actual_pinned_manifest_tensor"):
        worker.verify_bank_manifest(metadata, changed, "a" * 64)


def test_SAE_fit_requires_two_genuine_rules_not_two_numeric_twins():
    class SAE:
        W_enc = torch.eye(3)
        W_dec = torch.eye(3)
        b_enc = torch.zeros(3)
        b_dec = torch.zeros(3)

    pairs = [
        {"pair_id": f"p{i}", "trap": f"t{i}", "clean": f"c{i}", "family": f"rule{i}"}
        for i in range(3)
    ]
    states = {
        cid: {
            1: {
                "last_prefill": torch.tensor(
                    [2 if cid[0] == "t" else 0, 0, 0], dtype=torch.bfloat16
                )
            }
        }
        for pair in pairs
        for cid in (pair["trap"], pair["clean"])
    }
    candidates = worker.rank_sae_features(SAE(), pairs, states, 1, "last_prefill")
    assert len(candidates) == 1 and candidates[0]["feature_id"] == 0
    assert candidates[0]["support_rule_count"] == 3
    same_rule = [{**pair, "family": "one_rule"} for pair in pairs]
    assert worker.rank_sae_features(SAE(), same_rule, states, 1, "last_prefill") == []
    for value in states.values():
        value[1]["decisive_premise"] = torch.ones(3, dtype=torch.bfloat16)
    assert worker.rank_sae_features(SAE(), pairs, states, 1, "decisive_premise") == []


def test_FROZEN_phase_routes_every_confirmation_including_counterfactuals(tmp_path):
    from types import MethodType

    job = worker.LureFeatures.__new__(worker.LureFeatures)
    job.destination = tmp_path
    job.model = job.processor = object()
    job.cases = [
        case("a", "CONFIRM", family="swap"),
        case("b", "CONFIRM", condition="counterfactual", family="swap"),
        case("c", "CONFIRM", condition="ordinary", family="neutral"),
    ]
    job.directions = [{"layer": 1, "direction": torch.ones(128)}]
    job.captures = {
        c["case_id"]: {1: {"last_prefill": torch.zeros(128, dtype=torch.bfloat16)}}
        for c in job.cases
    }
    job.interventions, job.seen_identities = [], []
    job.inventory = {"physical_intervention_keys": []}
    job.publish = lambda *args, **kwargs: None
    job.identity = lambda cid, layer, region: job.seen_identities.append(cid)

    def edit(self, cid, layer, region, post, arm, **kwargs):
        h = self.captures[cid][layer][region]
        row = {
            "case_id": cid,
            "arm": arm,
            "actual_BF16_edit_l2": float((post.float() - h.float()).norm()),
            "generation_calls": 1,
        }
        self.interventions.append(row)
        return row

    job.edit = MethodType(edit, job)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            worker, "digit_one_direction", lambda *args: (torch.ones(128), list(range(1, 10)))
        )
        job.frozen_confirmation()
    assert len(job.interventions) == 3 * 6
    assert sorted(job.seen_identities) == ["a", "b", "c"]
    assert {row["arm"] for row in job.interventions} == {
        "fixed_candidate",
        "reverse_candidate",
        "random_direction",
        "digit1_head_bias",
    }
    assert job.phase_details["vector_addition_not_projection_ablation"] is True
