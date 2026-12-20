"""CPU-only causal DISC selection and no-refit fixed-policy contracts."""

from copy import deepcopy
from types import MethodType

import pytest
import torch

from experiments.jobs import lure_feature_iteration_v1 as worker


def row(cid, condition="trap", label="lure", split="DISC"):
    return {
        "case_id": cid,
        "split": split,
        "condition": condition,
        "answer_label": label,
        "valid_complete_answer": True,
        "actual_BF16_edit_l2": 1.0,
        "edit_noop": False,
        "prompt_token_ids": [1],
        "generated_token_ids": [2],
        "raw_text": "2",
        "first_head_logits": [0.1, 0.2],
    }


def candidate(name="a", score=2):
    return {
        "candidate_id": name,
        "layer": 1,
        "region": "last_prefill",
        "feature_id": 0,
        "score": score,
        "families": ["A", "B", "C"],
        "fit_pair_ids": ["p0", "p1", "p2"],
        "support_rule_count": 3,
    }


def test_screen_needs_actual_trap_repair_and_no_clean_harm():
    before = {"t": row("t"), "c": row("c", "clean", "correct")}
    good = [row("t", label="correct"), row("c", "clean", "correct")]
    score = worker.screen_score(candidate(), good, before)
    assert score["eligible"] and score["DISC_net_gain"] == 1
    assert score["DISC_designated_lure_repairs"] == 1
    assert score["DISC_OTHER_repairs"] == 0
    bad = [row("t", label="correct"), row("c", "clean", "other")]
    assert worker.screen_score(candidate(), bad, before)["eligible"] is False
    unchanged = [row("t"), row("c", "clean", "correct")]
    assert worker.screen_score(candidate(), unchanged, before)["eligible"] is False


def test_clean_only_repairs_cannot_select_a_trap_policy():
    before = {"t": row("t"), "c": row("c", "clean", "other")}
    after = [row("t"), row("c", "clean", "correct")]
    score = worker.screen_score(candidate(), after, before)
    assert score["DISC_net_gain"] == 1 and score["eligible"] is False


def test_OTHER_is_not_relabelled_as_designated_lure():
    before = {"t": row("t", label="other")}
    score = worker.screen_score(candidate(), [row("t", label="correct")], before)
    assert score["eligible"]
    assert score["DISC_OTHER_repairs"] == 1
    assert score["DISC_designated_lure_repairs"] == 0


def test_CONFIRM_never_enters_DISC_selection_or_duplicates():
    before = {"t": row("t")}
    with pytest.raises(ValueError, match="Only_actual_DISC"):
        worker.screen_score(candidate(), [row("t", split="CONFIRM")], before)
    with pytest.raises(ValueError, match="One_DISC"):
        worker.screen_score(candidate(), [row("t"), row("t")], before)


def test_fixed_selection_ranks_net_then_harm_then_contrast():
    def scored(cid, net, harms, contrast, eligible=True):
        return {
            "candidate_id": cid,
            "DISC_net_gain": net,
            "DISC_harms": harms,
            "contrast_score": contrast,
            "eligible": eligible,
        }

    pool = [
        scored("a", 1, 0, 100),
        scored("b", 2, 1, 100),
        scored("c", 2, 0, 1),
        scored("d", 2, 0, 2),
        scored("e", 99, 0, 99, False),
    ]
    assert worker.choose_screened_policy(pool)["candidate_id"] == "d"
    assert worker.choose_screened_policy([scored("e", 0, 0, 9, False)]) is None
    assert worker.choose_screened_policy([]) is None


def test_frequency_control_is_positive_distinct_and_deterministic():
    counts = torch.tensor([4, 4, 4, 0, 3])
    fid, receipt = worker.frequency_matched_control(counts, 0)
    assert fid == 1 and receipt["control_positive_DISC_count"] == 4
    assert receipt["control_is_deterministically_frequency_matched_not_randomly_sampled"]
    assert worker.frequency_matched_control(torch.tensor([2, 0]), 0)[0] is None


class SAE:
    W_enc = torch.eye(128)
    W_dec = torch.eye(128)
    b_enc = torch.zeros(128)
    b_dec = torch.zeros(128)


def mocked_job(tmp_path):
    job = worker.LureFeatures.__new__(worker.LureFeatures)
    job.destination = tmp_path
    job.phase = "causal_sae_discovery"
    job.model_id = "model"
    job.manifest = {"revision": "pinned"}
    job.config = {"run": {"name": "fixture"}, "provenance": {"job_source_sha256": "a" * 64}}
    job.probe = {}
    job.proof = {"initial_weight_snapshot": {"weight": "b" * 64}}
    job.dataset_sha = "c" * 64
    job.layers = job.sae_layers = [1]
    job.cases = []
    for i in range(3):
        for cond in ("trap", "clean"):
            job.cases.append(
                {
                    **row(f"p{i}_{cond}", cond),
                    "pair_id": f"p{i}",
                    "semantic_lineage": f"rule{i}",
                    "primary_type": "role",
                    "correct_answer": "11",
                    "lure_answer": "12",
                }
            )
    job.cases += [
        {
            **row("confirm", label="correct", split="CONFIRM"),
            "feature_evaluation": True,
            "primary_type": "role",
            "semantic_lineage": "fresh_rule",
        }
    ]
    job.lookup = {c["case_id"]: c for c in job.cases}
    job.baselines = {
        c["case_id"]: {
            **c,
            "answer_label": "lure"
            if c["condition"] == "trap" and c["split"] == "DISC"
            else "correct",
        }
        for c in job.cases
    }
    job.captures = {}
    for c in job.cases:
        h = torch.zeros(128, dtype=torch.bfloat16)
        if c["condition"] == "trap":
            h[0] = 2
            h[1] = 1
        job.captures[c["case_id"]] = {1: {"last_prefill": h}}
    job.candidate_metadata, job.candidates, job.screening, job.interventions = [], [], [], []
    job.inventory = {
        "confirmation_case_ids": ["confirm"],
        "candidate_screening_keys": [],
        "physical_intervention_keys": [],
    }
    job.publish = lambda *args, **kwargs: None
    job.identity = lambda *args: None
    receipt = {"layer": 1, "checkpoint_sha256": "d" * 64}
    job.load_sae = lambda layer: (SAE(), receipt)

    def edit(self, cid, layer, region, post, arm, **kwargs):
        case = self.lookup[cid]
        h = self.captures[cid][layer][region]
        answer = "correct" if post[0] < 1 else self.baselines[cid]["answer_label"]
        value = {
            **case,
            "answer_label": answer,
            "arm": arm,
            "layer": layer,
            "context": kwargs.get("context"),
            "candidate_id": kwargs.get("candidate_id"),
            "slot_id": str(len(self.interventions)),
            "generation_calls": 1,
            "actual_BF16_edit_l2": float((post.float() - h.float()).norm()),
            "edit_noop": torch.equal(post, h),
            "repair": answer == "correct" and self.baselines[cid]["answer_label"] != "correct",
            "harm": answer != "correct" and self.baselines[cid]["answer_label"] == "correct",
        }
        self.interventions.append(value)
        return value

    job.edit = MethodType(edit, job)
    return job, receipt


def test_discovery_causally_selects_before_CONFIRM_and_freezes_policy(tmp_path):
    job, _ = mocked_job(tmp_path)
    actual_confirm = []
    job.measure_policy = lambda c, sae: actual_confirm.append(deepcopy(c))
    job.causal_sae_discovery()
    assert job.phase_details["selected_candidate_count"] == 1
    assert job.selected_policy["candidates"][0]["feature_id"] == 0
    assert job.selected_policy["candidates"][0]["DISC_selection"]["DISC_trap_repairs"] == 3
    assert len(actual_confirm) == 1
    assert all(r["split"] == "DISC" for r in job.interventions)
    assert all(c["region"] == "last_prefill" for c in job.candidate_metadata)
    assert (tmp_path / "selected_policy.json").is_file()
    assert (tmp_path / "candidate_freeze.json").is_file()


def test_no_supported_causal_policy_does_not_measure_CONFIRM(tmp_path):
    job, _ = mocked_job(tmp_path)
    original = job.edit

    def unchanged(*args, **kwargs):
        result = original(*args, **kwargs)
        result.update(
            answer_label=job.baselines[result["case_id"]]["answer_label"], repair=False, harm=False
        )
        return result

    job.edit = unchanged
    job.measure_policy = lambda *args: pytest.fail("Unsupported policy must not touch CONFIRM")
    job.causal_sae_discovery()
    assert job.phase_details["status"] == "NO_SUPPORTED_CAUSAL_CANDIDATE"
    assert job.selected_policy["candidates"] == []


def test_confirmation_uses_fixed_ID_and_checkpoint_without_refitting(tmp_path, monkeypatch):
    job, receipt = mocked_job(tmp_path)
    job.phase = "sae_confirmation"
    chosen = {**candidate(), "checkpoint": receipt, "control_feature_id": 1}
    job.fixed_policy = {"candidates": [chosen], "source_provenance": {"FULL": "source"}}
    job.probe = {"fixed_policy_path": "frozen.json", "fixed_policy_sha256": "e" * 64}
    monkeypatch.setattr(worker, "rank_sae_features", lambda *args: pytest.fail("No refit"))
    seen = []
    job.measure_policy = lambda c, sae: seen.append(c)
    job.sae_confirmation()
    assert seen[0]["feature_id"] == chosen["feature_id"]
    assert seen[0]["candidate_id"] == chosen["candidate_id"]
    assert job.phase_details["DISC_selection_performed"] is False
    assert job.screening == []


def test_bad_fixed_checkpoint_does_not_generate_CONFIRM(tmp_path):
    job, receipt = mocked_job(tmp_path)
    job.fixed_policy = {"candidates": [{**candidate(), "checkpoint": {**receipt, "layer": 9}}]}
    with pytest.raises(ValueError, match="exact_bytes"):
        job.sae_confirmation()


def test_CONFIRM_has_six_slots_with_norm_matched_active_SAE_control(tmp_path):
    job, _ = mocked_job(tmp_path)
    chosen = {
        **candidate(),
        "control_feature_id": 1,
        "control_frequency_receipt": {"selected_positive_DISC_count": 3},
    }
    job.measure_policy(chosen, SAE())
    rows = [r for r in job.interventions if r.get("context") == "CONFIRM"]
    assert len(rows) == 6
    assert sorted(r["arm"] for r in rows) == [
        "SAE_amplification",
        "SAE_suppression",
        "random_SAE_feature",
        "random_direction",
        "random_direction",
        "random_direction",
    ]
    specific = next(r for r in rows if r["arm"] == "SAE_suppression")
    control = next(r for r in rows if r["arm"] == "random_SAE_feature")
    assert control["control_feature_id"] == 1
    assert abs(control["actual_BF16_edit_l2"] - specific["actual_BF16_edit_l2"]) <= 0.02


def test_inactive_frequency_control_is_unavailable_not_forced(tmp_path):
    job, _ = mocked_job(tmp_path)
    chosen = {**candidate(), "control_feature_id": 2}
    job.measure_policy(chosen, SAE())
    control = next(r for r in job.interventions if r["arm"] == "random_SAE_feature")
    assert control["status"] == "unavailable" and control["generation_calls"] == 0
    assert control["control_feature_positive_coefficient"] == 0


def test_noop_DISC_cannot_be_promoted_to_causal_feature_repair():
    before = {"t": row("t")}
    edited = {**row("t", label="correct"), "actual_BF16_edit_l2": 0.0, "edit_noop": True}
    with pytest.raises(ValueError, match="Noop_DISC"):
        worker.screen_score(candidate(), [edited], before)
    unchanged = {**before["t"], "actual_BF16_edit_l2": 0.0, "edit_noop": True}
    assert worker.screen_score(candidate(), [unchanged], before)["eligible"] is False
    invalid = {**row("t"), "actual_BF16_edit_l2": 1.0, "edit_noop": True}
    with pytest.raises(ValueError, match="noop_flag"):
        worker.screen_score(candidate(), [invalid], before)
