"""CPU-only curriculum and signed-intervention contracts, never GPU evidence."""

from copy import deepcopy
from pathlib import Path
from types import MethodType

import pytest
import torch

from experiments.jobs import lure_mechanism_search_v2_20261024 as worker


class SAE:
    W_enc = torch.eye(80)
    W_dec = torch.eye(80)
    b_enc = torch.zeros(80)
    b_dec = torch.zeros(80)


def case(cid, family="rule", condition="trap", gold="1", split="DISC", pair=None):
    return {
        "case_id": cid,
        "pair_id": pair or cid,
        "semantic_lineage": family,
        "primary_type": "role",
        "condition": condition,
        "split": split,
        "correct_answer": gold,
        "lure_answer": "9",
    }


def result(item, label="lure", norm=1.0):
    return {
        **item,
        "answer_label": label,
        "valid_complete_answer": True,
        "actual_BF16_edit_l2": norm,
        "edit_noop": norm == 0,
        "prompt_token_ids": [1],
        "generated_token_ids": [2],
        "raw_text": "2",
        "first_head_logits": [0.1, 0.2],
        "generation_calls": 1,
    }


def paired_fixture():
    cases, baselines = [], {}
    for family in ("A", "B", "C"):
        for gold in ("1", "2", "3"):
            for condition in ("trap", "clean"):
                pair = family + gold
                item = case(pair + condition, family, condition, gold, pair=pair)
                cases.append(item)
                baselines[item["case_id"]] = result(
                    item,
                    "lure" if condition == "trap" else "correct",
                )
    return cases, baselines


def candidate(kind="sae_group", ids=None, alpha=1.0):
    row = {
        "candidate_id": "fixed",
        "kind": kind,
        "feature_ids": [0] if ids is None else ids,
        "alpha": alpha,
        "layer": 1,
        "region": "last_prefill",
        "score": 1.0,
        "control_algorithm": worker.CONTROL_ALGORITHM,
    }
    if kind == "dense_direction":
        row.update(feature_ids=[], direction=[1.0] + [0.0] * 79)
    return row


def test_behavior_gate_is_designated_lure_clean_correct_and_DISC_only():
    cases, baseline = paired_fixture()
    baseline["A1trap"]["answer_label"] = "other"
    baseline["A2clean"]["answer_label"] = "lure"
    cases += [case("hidden", "new", split="CONFIRM")]
    selected = worker.behavior_pairs(cases, baseline, limit=6)
    assert len(selected) == 6
    assert {p["pair_id"] for p in selected}.isdisjoint({"A1", "A2"})
    assert all(baseline[p["trap"]]["answer_label"] == "lure" for p in selected)


def test_balancing_and_bound_are_deterministic():
    cases, baseline = paired_fixture()
    a = worker.behavior_pairs(cases, baseline, limit=3)
    b = worker.behavior_pairs(list(reversed(cases)), baseline, limit=3)
    assert a == b
    assert len({p["family"] for p in a}) == 3
    by_id = {c["case_id"]: c for c in cases}
    assert len({by_id[p["trap"]]["correct_answer"] for p in a}) == 3
    with pytest.raises(ValueError, match="At_most_six"):
        worker.behavior_pairs(cases, baseline, limit=7)


def test_no_behavior_eligible_pair_is_normal_empty_not_general_feature_absence():
    cases, baseline = paired_fixture()
    for row in baseline.values():
        row["answer_label"] = "correct"
    assert worker.behavior_pairs(cases, baseline) == []


def test_signed_negative_feature_is_ranked_and_removed_not_clamped():
    h = torch.zeros(80, dtype=torch.bfloat16)
    h[0], h[1] = -10, 3
    clean = h.clone()
    clean[0] = 0
    states = {"trap": {1: {"last_prefill": h}}, "clean": {1: {"last_prefill": clean}}}
    pool = worker.signed_feature_pool(
        SAE(), [{"trap": "trap", "clean": "clean"}], states, 1, "last_prefill"
    )
    assert pool[0]["feature_id"] == 0
    out, receipt = worker.policy_post(h, candidate(), SAE())
    assert out[0] == 0 and out[1] == 3
    assert receipt["signed_coefficients"] == [-10.0]
    assert receipt["actual_feature_ids"] == [0]


@pytest.mark.parametrize("alpha,expected", [(0.25, -7.5), (0.5, -5), (1.0, 0)])
def test_fractional_signed_suppression_and_reverse(alpha, expected):
    h = torch.zeros(80, dtype=torch.bfloat16)
    h[0] = -10
    policy = candidate(alpha=alpha)
    out, _ = worker.policy_post(h, policy, SAE())
    reverse, _ = worker.policy_post(h, policy, SAE(), reverse=True)
    assert out[0] == expected and reverse[0] == -20 - expected


def test_inactive_feature_is_actual_noop():
    h = torch.zeros(80, dtype=torch.bfloat16)
    out, receipt = worker.policy_post(h, candidate(), SAE())
    assert torch.equal(h, out) and receipt["actual_feature_ids"] == []


def test_dense_reference_is_explicitly_not_SAE():
    h = torch.zeros(80, dtype=torch.bfloat16)
    dense = candidate("dense_direction", alpha=0.5)
    out, receipt = worker.policy_post(h, dense, None)
    assert out[0] == 0.5 and receipt["actual_feature_ids"] == []
    bad = deepcopy(dense)
    bad["direction"] = [float("nan")] * 80
    with pytest.raises(ValueError, match="Frozen_dense_shape"):
        worker.policy_post(h, bad, None)


def test_candidate_curriculum_preserves_groups_doses_and_dense_boundary():
    pool = [{"feature_id": i, "score": float(24 - i)} for i in range(24)]
    variants = worker.candidate_variants(
        pool,
        layer=1,
        region="question_target",
        pairs=[
            {"pair_id": "p", "family": "one"},
        ],
        direction=torch.ones(80),
    )
    assert len(variants) == 36
    assert len({c["candidate_id"] for c in variants}) == 36
    assert {c["alpha"] for c in variants} == {0.25, 0.5, 1.0}
    assert {len(c["feature_ids"]) for c in variants if c["kind"] == "sae_group"} == {1, 4, 8, 16}
    assert all(c["families"] == ["one"] for c in variants)
    assert all(
        c["feature_ids"] == [] and "feature_id" not in c
        for c in variants
        if c["kind"] == "dense_direction"
    )


def test_sham_is_signed_active_outside_selected_deterministic_and_norm_matched():
    h = torch.zeros(80, dtype=torch.bfloat16)
    h[0], h[1], h[2] = -10, -9, 7
    a, receipt = worker.active_other_control(h, SAE(), [0], 5.0, width=1)
    b, again = worker.active_other_control(h, SAE(), [0], 5.0, width=1)
    assert a is not None and torch.equal(a, b) and receipt == again
    assert receipt["actual_feature_ids"] == [1]
    assert receipt["signed_coefficients"] == [-9.0]
    assert receipt["chosen_without_recipient_output_or_gold"]
    assert abs(float((a.float() - h.float()).norm()) - 5) / 5 <= 0.02


def test_sham_unavailable_is_not_fake_zero_control():
    h = torch.zeros(80, dtype=torch.bfloat16)
    h[0] = -10
    out, receipt = worker.active_other_control(h, SAE(), [0], 2.0, width=1)
    assert out is None and receipt["reason"] == "no_other_active_recipient_SAE_features"


def test_screen_requires_designated_lure_repair_not_generic_OTHER():
    item = case("t")
    after = [result(item, "correct")]
    assert worker.mechanism_screen_score(candidate(), after, {"t": result(item)})["eligible"]
    assert not worker.mechanism_screen_score(
        candidate(),
        after,
        {"t": result(item, "other")},
    )["eligible"]
    with pytest.raises(ValueError, match="Only_actual_DISC"):
        worker.mechanism_screen_score(candidate(), [result(case("x", split="CONFIRM"))], {})


def test_screen_promotion_reuses_actual_rows_not_fabricated_new_generations():
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    job.cases = [case(str(i)) for i in range(54)]
    job.lookup = {c["case_id"]: c for c in job.cases}
    job.baselines = {c["case_id"]: result(c) for c in job.cases}
    job.captures = {
        c["case_id"]: {1: {"last_prefill": torch.zeros(80, dtype=torch.bfloat16)}}
        for c in job.cases
    }
    job.screen_rows, job.screening, job.interventions = {}, [], []
    job.inventory = {"candidate_screening_keys": [], "screen_stages": {}}
    job.identity = lambda *a: None
    job.publish = lambda *a, **k: None

    def edit(self, key, layer, region, post, arm, **kwargs):
        row = result(self.lookup[key], "correct")
        row.update(slot_id=str(len(self.interventions)), context=kwargs["context"])
        self.interventions.append(row)
        return row

    job.edit = MethodType(edit, job)
    policy = candidate("dense_direction")
    first = job.screen_policy(policy, job.cases[:8], None, stage="SCREEN")
    promoted = job.screen_policy(policy, job.cases, None, stage="PROMOTED")
    assert first["DISC_cases"] == 8 and promoted["DISC_cases"] == 54
    assert len(job.interventions) == len(job.inventory["candidate_screening_keys"]) == 54
    assert [r["context"] for r in job.interventions].count("DISC_screen") == 8
    assert [r["context"] for r in job.interventions].count("DISC_promoted") == 46


def test_freeze_binds_diagnostic_pool_policy_and_training_rule_before_CONFIRM(tmp_path):
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    job.destination, job.phase = tmp_path, "mechanism_discovery"
    job.model_id, job.manifest = "model", {"revision": "pinned"}
    job.config = {"run": {"name": "fixture"}, "provenance": {"job_source_sha256": "a" * 64}}
    job.probe, job.proof = {}, {"initial_weight_snapshot": {"weight": "b" * 64}}
    job.dataset_sha, job.training_rule = "c" * 64, "alias_identity_resolution"
    job.diagnostics, job.feature_pool = {"selected_site": None}, []
    job.candidate_metadata, job.screening = [], []
    job.freeze_policy(None, fit_scope="DISC_only_no_behavior_pair")
    import json

    receipt = json.loads((tmp_path / "candidate_freeze.json").read_bytes())
    policy = json.loads((tmp_path / "selected_policy.json").read_bytes())
    assert policy["training_rule"] == "alias_identity_resolution"
    assert policy["candidates"] == []
    assert receipt["frozen_before_confirmation_intervention_generation"]
    for field, name in (
        ("selected_policy_sha256", "selected_policy.json"),
        ("diagnostic_patching_sha256", "diagnostic_patching.json"),
        ("feature_pool_sha256", "feature_pool.json"),
    ):
        assert receipt[field] == worker.science.sha(tmp_path / name)


def test_native_frozen_helpers_and_v1_are_unchanged():
    assert worker.science.sha(Path(worker.prior.__file__)) == worker.PRIOR_SHA
    assert (
        worker.science.sha(worker.ROOT / "experiments/jobs/lure_feature_iteration_v1.py")
        == worker.FROZEN_V1_SHA
    )
    assert worker.MechanismSearch.edit is worker.prior.Followup.edit
    assert worker.MechanismSearch.identity is worker.prior.Followup.identity
    assert worker.PHASES == {"mechanism_discovery", "mechanism_confirmation"}


def diagnostic_job(*, identical_prefix=False):
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    trap, clean = case("trap", pair="p"), case("clean", condition="clean", pair="p")
    job.lookup = {"trap": trap, "clean": clean}
    job.baselines = {"trap": result(trap), "clean": result(clean, "correct")}
    job.baselines["trap"]["prompt_token_ids"] = [1, 2, 3]
    job.baselines["clean"]["prompt_token_ids"] = [1, 2, 3 if identical_prefix else 4]
    job.sae_layers = [1, 2, 3]
    job.captures = {
        "trap": {
            layer: {r: torch.zeros(80, dtype=torch.bfloat16) for r in worker.REGIONS}
            for layer in job.sae_layers
        },
        "clean": {
            layer: {r: torch.ones(80, dtype=torch.bfloat16) for r in worker.REGIONS}
            for layer in job.sae_layers
        },
    }
    job.positions = {cid: dict.fromkeys(worker.REGIONS, 2) for cid in job.lookup}
    job.diagnostics = {"rows": [], "sites": [], "selected_behavior_pairs": []}
    job.inventory = {"diagnostic_intervention_keys": []}
    job.interventions, job.identities = [], []
    job.publish = lambda *a, **k: None
    job.identity = lambda *a: job.identities.append(a)

    def edit(self, key, layer, region, post, arm, **kwargs):
        h = self.captures[key][layer][region]
        row = result(
            self.lookup[key],
            "correct" if arm == "diagnostic_paired_clean" else "lure",
            float((post.float() - h.float()).norm()),
        )
        row.update(
            slot_id=str(len(self.interventions)),
            layer=layer,
            region=region,
            arm=arm,
            repair=arm == "diagnostic_paired_clean",
            harm=False,
            context=kwargs["context"],
        )
        self.interventions.append(row)
        return row

    job.edit = MethodType(edit, job)
    return job


def test_same_causal_prefix_numerical_state_difference_is_not_diagnostic_evidence():
    job = diagnostic_job(identical_prefix=True)
    site = job.diagnose([{"pair_id": "p", "trap": "trap", "clean": "clean", "family": "A"}])
    assert len(job.diagnostics["rows"]) == 9
    assert all(
        r["status"] == "uninformative_identical_causal_token_prefix"
        and r["observed_BF16_state_difference_l2"] > 0
        for r in job.diagnostics["rows"]
    )
    assert not job.interventions and not job.identities
    assert not site["localization_has_actual_repair"]


def test_localization_is_actual_patching_separate_from_steering_and_norm_controlled():
    job = diagnostic_job()
    site = job.diagnose([{"pair_id": "p", "trap": "trap", "clean": "clean", "family": "A"}])
    assert len(job.interventions) == 18 and len(job.identities) == 9
    assert len(job.inventory["diagnostic_intervention_keys"]) == 18
    assert site["layer"] == 1 and site["region"] == "last_prefill"
    assert site["localization_has_actual_repair"]
    assert job.diagnostics["answer_aware_diagnostic_not_final_policy"]
    assert all(r["diagnostic_only"] for r in job.interventions)
    assert job.diagnostics["selected_behavior_pairs"][0]["trap_id"] == "trap"


def test_confirmation_never_refits_features_site_dose_or_direction(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("confirmation must not refit")

    monkeypatch.setattr(worker, "signed_feature_pool", forbidden)
    monkeypatch.setattr(worker, "behavior_pairs", forbidden)
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    source = candidate("dense_direction", alpha=0.25)
    source["checkpoint"] = {"exact": "pinned"}
    job.fixed_policy = {"candidates": [source], "source_provenance": {"verified": True}}
    job.probe = {"fixed_policy_path": "fixed.json", "fixed_policy_sha256": "a" * 64}
    job.sae_at = lambda layer: (SAE(), {"exact": "pinned"})
    job.sae_cache = {}
    frozen, measured = [], []
    job.freeze_policy = lambda c, **kwargs: frozen.append(deepcopy(c))
    job.measure_policy = lambda c, sae: measured.append(deepcopy(c))
    job.mechanism_confirmation()
    assert frozen == measured == [source]
    assert job.candidate_metadata[0] is not source
    assert job.phase_details["confirmation_outputs_used_for_selection"] is False


@pytest.mark.parametrize("kind", ["sae_group", "dense_direction"])
def test_CONFIRM_has_primary_reverse_RD3_and_actual_active_sham_for_every_case(kind):
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    cases = [
        case("t", split="CONFIRM"),
        case("cf", condition="counterfactual", split="CONFIRM"),
        case("o", condition="ordinary", split="CONFIRM"),
    ]
    job.lookup = {c["case_id"]: c for c in cases}
    job.baselines = {c["case_id"]: result(c) for c in cases}
    h = torch.zeros(80, dtype=torch.bfloat16)
    h[0], h[1] = -10, -9
    job.captures = {c["case_id"]: {1: {"last_prefill": h.clone()}} for c in cases}
    job.inventory = {"confirmation_case_ids": list(job.lookup), "physical_intervention_keys": []}
    job.interventions, job.candidates = [], []
    job.identity = lambda *a: None
    job.publish = lambda *a, **k: None

    def edit(self, key, layer, region, post, arm, **kwargs):
        row = result(self.lookup[key], "correct", float((post.float() - h.float()).norm()))
        row.update(
            slot_id=str(len(self.interventions)),
            arm=arm,
            layer=layer,
            region=region,
            context=kwargs["context"],
            alpha=kwargs.get("alpha"),
            repair=True,
            harm=False,
        )
        self.interventions.append(row)
        self.inventory["physical_intervention_keys"].append(row["slot_id"])
        return row

    job.edit = MethodType(edit, job)
    policy = candidate(kind, alpha=0.5)
    job.measure_policy(policy, SAE())
    assert len(job.interventions) == 18
    primary = "SAE_suppression" if kind == "sae_group" else "dense_suppression"
    reverse = "SAE_amplification" if kind == "sae_group" else "dense_reverse"
    for item in cases:
        rows = [r for r in job.interventions if r["case_id"] == item["case_id"]]
        assert sum(r["arm"] == "random_direction" for r in rows) == 3
        assert next(r for r in rows if r["arm"] == primary)["alpha"] == 0.5
        assert next(r for r in rows if r["arm"] == reverse)["alpha"] == -0.5
        sham = next(r for r in rows if r["arm"] == "random_SAE_feature")
        assert sham["control_feature_ids"]
        assert set(sham["control_feature_ids"]).isdisjoint(policy["feature_ids"])


def test_positive_discovery_route_runs_real_gate_localization_pool_promotion_freeze_and_CONFIRM(
    tmp_path,
):
    """Full CPU toy-model route; none of its outputs constitute native GPU evidence.

    Only the native generation/identity boundary, checkpoint loading and periodic
    persistence are substituted. All discovery, policy math, causal scoring,
    promotion, immutable freezing and six-arm CONFIRM methods run unchanged.
    """
    import json

    from scripts import prepare_weekend_mechanism_dataset_20261024 as dataset

    asset = dataset.build_cycle(0)
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    job.cases = worker.prepare_cases(asset)
    job.lookup = {c["case_id"]: c for c in job.cases}
    job.baselines = {
        c["case_id"]: result(c, "lure" if c["condition"] == "trap" else "correct")
        for c in job.cases
    }
    job.destination, job.phase = tmp_path, "mechanism_discovery"
    job.model_id, job.manifest = "CPU_toy_not_real_model", {"revision": "test_only"}
    job.config = {
        "run": {"name": "CPU_toy_discovery_test_fixture"},
        "provenance": {"job_source_sha256": "a" * 64},
    }
    job.probe = {
        "max_diagnostic_pairs": 6,
        "screen_pair_limit": 4,
        "max_pool_features": 24,
        "full_screen_limit": 3,
    }
    job.dataset_sha, job.training_rule = "c" * 64, asset["training_rule"]
    job.proof = {"initial_weight_snapshot": {"CPU_fixture": True}}
    job.layers = job.sae_layers = [1, 2, 3]
    job.diagnostics = {"rows": [], "sites": [], "selected_behavior_pairs": []}
    job.feature_pool, job.candidate_metadata, job.screening = [], [], []
    job.screen_rows, job.sae_cache = {}, {}
    job.interventions, job.identities, job.candidates = [], [], []
    job.identity_cache = {}
    job.inventory = {
        "confirmation_case_ids": [
            c["case_id"]
            for c in job.cases
            if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
        ],
        "physical_intervention_keys": [],
        "unconditional_identity_keys": [],
        "diagnostic_intervention_keys": [],
        "candidate_screening_keys": [],
        "screen_stages": {},
    }
    trap_state = torch.zeros(80, dtype=torch.bfloat16)
    trap_state[:24] = torch.arange(24, 0, -1)
    trap_state[24:48] = -0.5
    clean_state = trap_state.clone()
    clean_state[:24] = 0
    job.captures, job.positions = {}, {}
    for item in job.cases:
        cid = item["case_id"]
        is_trap = item["condition"] == "trap"
        state = trap_state if is_trap else clean_state
        job.captures[cid] = {
            layer: {region: state.clone() for region in worker.REGIONS} for layer in job.layers
        }
        job.positions[cid] = dict.fromkeys(worker.REGIONS, 2)
        job.baselines[cid]["prompt_token_ids"] = [1, 2, 3 if is_trap else 4]
    job.publish = lambda *args, **kwargs: None
    job.load_sae = lambda layer: (
        SAE(),
        {"layer": layer, "repo_id": "CPU_test_fixture", "checkpoint_sha256": "b" * 64},
    )

    def identity(self, key, layer, region="last_prefill"):
        cache_key = (key, layer, region)
        if cache_key not in self.identity_cache:
            slot = f"identity::{key}::L{layer}::{region}"
            value = {
                **self.baselines[key],
                "slot_id": slot,
                "passed": True,
                "CPU_test_fixture": True,
            }
            self.identity_cache[cache_key] = value
            self.identities.append(value)
            self.inventory["unconditional_identity_keys"].append(slot)
        return self.identity_cache[cache_key]

    def edit(self, key, layer, region, post, arm, **kwargs):
        before = self.baselines[key]
        state = self.captures[key][layer][region]
        # A deliberately simple deterministic toy model: its first coordinate
        # controls the answer. It has no access to the intervention arm label.
        label = "correct" if float(post[0]) == 0 else "lure"
        norm = float((post.float() - state.float()).norm())
        measured = result(self.lookup[key], label, norm)
        measured["prompt_token_ids"] = before["prompt_token_ids"]
        slot = "::".join(
            map(
                str,
                (
                    kwargs["context"],
                    key,
                    arm,
                    layer,
                    region,
                    kwargs["candidate_id"],
                    kwargs.get("alpha", 0),
                    kwargs.get("seed", 0),
                ),
            )
        )
        measured.update(
            slot_id=slot,
            layer=layer,
            region=region,
            arm=arm,
            context=kwargs["context"],
            candidate_id=kwargs["candidate_id"],
            alpha=kwargs.get("alpha", 0),
            random_direction_seed=kwargs.get("seed", 0),
            status="available",
            CPU_test_fixture=True,
            repair=not worker.science.correct(before) and worker.science.correct(measured),
            harm=worker.science.correct(before) and not worker.science.correct(measured),
        )
        self.interventions.append(measured)
        self.inventory["physical_intervention_keys"].append(slot)
        return measured

    job.identity = MethodType(identity, job)
    job.edit = MethodType(edit, job)
    job.mechanism_discovery()

    assert job.phase_details["status"] == "DISC_selected_policy_CONFIRM_measured"
    assert job.phase_details["confirmation_outputs_used_for_selection"] is False
    assert job.diagnostics["selected_site"]["localization_has_actual_repair"]
    assert len(job.feature_pool) == 24 and len(job.candidate_metadata) == 36
    assert len(job.inventory["screen_stages"]["SCREEN"]) == 36
    assert len(job.inventory["screen_stages"]["PROMOTED"]) == 3
    assert all(s["DISC_cases"] == 54 for s in job.screening if s["screen_stage"] == "PROMOTED")
    assert len(job.inventory["physical_intervention_keys"]) == len(
        set(job.inventory["physical_intervention_keys"])
    )
    assert job.selected_policy["training_rule"] == asset["training_rule"]
    chosen = job.selected_policy["candidates"][0]
    assert chosen["kind"] == "sae_group" and chosen["selected"] is True
    assert chosen["alpha"] == 1.0 and len(chosen["feature_ids"]) == 16
    assert chosen["DISC_selection"]["DISC_designated_lure_repairs"] > 0
    assert chosen["DISC_selection"]["DISC_clean_harms"] == 0
    assert set(chosen["selection_rule_families"]) == {
        c["semantic_lineage"] for c in job.cases if c["split"] == "DISC"
    }
    freeze = json.loads((tmp_path / "candidate_freeze.json").read_bytes())
    assert freeze["selected_policy_sha256"] == worker.science.sha(tmp_path / "selected_policy.json")
    assert freeze["diagnostic_patching_sha256"] == worker.science.sha(
        tmp_path / "diagnostic_patching.json"
    )
    assert freeze["frozen_before_confirmation_intervention_generation"]
    confirm = [r for r in job.interventions if r["context"] == "CONFIRM"]
    assert len(confirm) == 81 * 6
    assert all(r["split"] == "CONFIRM" for r in confirm)
    assert all(r["split"] == "DISC" for r in job.interventions if r["context"].startswith("DISC"))
    assert job.candidates[-1]["scope"] == "CONFIRM_fixed_policy"
