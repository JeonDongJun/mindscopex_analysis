from __future__ import annotations

import copy
import hashlib
import json

import pytest
import torch
from test_sae_strength_precision_curve import ToyModel, ToyTokenizer, fake_generation

from experiments.jobs import greedy_cat_component_precision as component
from experiments.jobs import sae_precision_bridge as precision
from experiments.jobs.sae_type_intervention import adaptive_feature_edit
from scripts import append_greedy_cat_component_precision_20261006 as builder


def fixture_inputs():
    model = ToyModel()
    ids = list(component.CASE_IDS) + [f"math_{i}" for i in range(5)]
    states = {cid: torch.zeros(5120, dtype=torch.bfloat16) for cid in ids}
    extra = list(range(90000, 90027))
    sparse = {
        cid: {f: 1.0 for f in list(component.FEATURES) if f != 10174} | {f: 1.0 for f in extra}
        for cid in ids
    }
    directions = {
        f: torch.zeros(5120, dtype=torch.float32)
        for f in sorted(set(component.FEATURES) | set(extra))
    }
    banks = [
        "full24",
        *[f"single_{f}" for f in component.FEATURES],
        *[f"loo_{f}" for f in component.FEATURES],
    ]
    cases = [
        {
            "case_id": cid,
            "condition": "trap" if i == 0 else "clean" if i == 1 else "numeric_control",
            "prompt": "Example\nAnswer:",
            "correct_answer": "0",
            "lure_answer": "50",
            "source_raw_text": "0<|im_end|>",
            "source_prompt_token_ids": [1],
            "source_h0_sha256": component.tensor_digest(states[cid]),
            "known_development": True,
        }
        for i, cid in enumerate(ids)
    ]
    basis = {
        "states": states,
        "sparse": sparse,
        "directions": directions,
        "bank_deltas": {
            cid: {bank: torch.zeros(5120, dtype=torch.float32) for bank in banks} for cid in ids
        },
        "RD_directions": {s: torch.zeros(5120, dtype=torch.float32) for s in component.SEEDS},
        "RA_basis": {
            cid: {
                bank: {
                    seed: {
                        "ids": extra[
                            : sum(sparse[cid].get(f, 0) > 0 for f in component.bank_ids(bank))
                        ],
                        "delta": torch.zeros(5120, dtype=torch.float32),
                        "available": True,
                    }
                    for seed in component.SEEDS
                }
                for bank in banks
            }
            for cid in ids
        },
    }
    component.freeze_controls(cases, basis)
    control = precision.PrecisionController(model)
    snapshots = [
        {"phase": component.PHASES[0], **control.original},
        {"phase": component.PHASES[1], **control.fp32()},
        {"phase": component.PHASES[2], **control.restore()},
    ]
    references = []
    restoration = []
    for phase in component.PHASES[:2]:
        if phase == component.PHASES[1]:
            control.fp32()
        for cid in component.CASE_IDS:
            for alpha in component.ALPHAS:
                with precision.first_head_logits(model.lm_head, 0, 1) as logits:
                    model.lm_head(states[cid].view(1, 1, -1))
                references.append(
                    {
                        "phase": phase,
                        "case_id": cid,
                        "fraction": alpha,
                        "raw_text": "0<|im_end|>",
                        "first_token_logits": dict(logits),
                    }
                )
    control.restore()
    for cid in component.CASE_IDS:
        with precision.first_head_logits(model.lm_head, 0, 1) as logits:
            model.lm_head(states[cid].view(1, 1, -1))
        restoration.append(
            {
                "case_id": cid,
                "arm": "fixed_alpha1",
                "raw_text": "0<|im_end|>",
                "first_token_logits": dict(logits),
            }
        )
    asset = {
        "evaluation_role": component.ROLE,
        "cases": cases,
        "pairs": [],
        "ordered_feature_ids": list(component.FEATURES),
        "amplitudes": list(component.ALPHAS),
        "norm_control_search": component.SEARCH,
        "norm_rtol": component.NORM_RTOL,
        "automatic_amplitude_selection": False,
        "feature_selection_allowed": False,
        "independent_generalization": False,
        "source_weight_snapshots": snapshots,
        "source_curve_full_references": references,
        "source_restoration_references": restoration,
        "source_job_sha256": hashlib.sha256(
            (builder.ROOT / builder.JOB_PATH).read_bytes()
        ).hexdigest(),
        "interpretation_limit": component.LIMIT,
    }
    model.curve_states = states
    return asset, basis, model


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_exact_matrix_all24_not27_independent(chunk):
    ids = list(component.CASE_IDS) + [f"math_{i}" for i in range(5)]
    rows = component.planned_attempts([{"case_id": v} for v in ids], chunk)
    assert len(rows) == len({component.key(r) for r in rows}) == 4630
    assert [sum(r["phase"] == p for r in rows) for p in component.PHASES] == [2304, 2304, 22]
    assert sum(r["scope"] == "component_diagnostic" for r in rows) == 4572
    assert sum(r["control_kind"] == "norm_scaled_full" for r in rows) == 288
    assert sum(r["control_kind"] == "RD" for r in rows) == 1836
    assert sum(r["control_kind"] == "RA" for r in rows) == 1836
    assert sum(r["arm"] == "baseline" for r in rows) == 27
    assert sum(r["arm"] == "identity" for r in rows) == 27
    assert sum(r["arm"] == "full_alpha1" for r in rows) == 4
    assert len(component.banks_for_chunk(chunk)) == 17
    assert all(r["control_kind"] in {"baseline", "identity"} for r in rows[:18])
    singles = [v for v in component.banks_for_chunk(chunk) if v.startswith("single")]
    assert [int(v.split("_")[1]) for v in singles] == list(
        component.FEATURES[(chunk - 1) * 8 : chunk * 8]
    )


@pytest.mark.parametrize("chunk", [0, 4, True, 1.0, None])
def test_other_or_untyped_chunk_refused(chunk):
    with pytest.raises(ValueError):
        component.banks_for_chunk(chunk)


@pytest.mark.parametrize("bank", ["single_80014", "loo_10174", "full24"])
def test_nominal_bank_membership_no_ranking(bank):
    ids = component.bank_ids(bank)
    assert len(ids) == {"single_80014": 1, "loo_10174": 23, "full24": 24}[bank]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("alpha", [1.25, 1.5])
def test_alpha1_realized_then_scaled_not_raw_coefficient_scale(alpha):
    h0 = torch.zeros(5120, dtype=torch.bfloat16)
    h0[0] = 1.0
    decoder = torch.zeros(5120, dtype=torch.float32)
    decoder[0] = 0.0017
    alpha1, _ = adaptive_feature_edit(h0, {80014: 1.0}, {80014: decoder}, [80014], 1.0)
    realized = alpha1.float() - h0.float()
    actual = component.scaled_post(h0, realized, alpha)
    assert torch.equal(actual, (h0.float() + alpha * realized).bfloat16())
    assert not torch.equal(actual, (h0.float() - alpha * decoder).bfloat16())


@pytest.mark.parametrize("value", [True, 1, -1.0, float("nan"), float("inf")])
def test_invalid_scale_refused(value):
    with pytest.raises(ValueError):
        component.scaled_post(torch.zeros(5120, dtype=torch.bfloat16), torch.zeros(5120), value)


def test_norm_controls_match_physical_state_not_requested_float_norm():
    h0, delta = torch.zeros(5120, dtype=torch.bfloat16), torch.zeros(5120)
    h0[0] = 1.0
    delta[0] = -0.003
    post, proof = component.match_norm(h0, delta, 0.00390625, max_scale=2.0)
    assert proof["available"] is True
    assert component.physical_norm(post.float() - h0.float()) == proof["actual_l2"]
    assert proof["relative_gap"] <= 0.03
    assert proof["evaluations"] <= 162


def test_norm_control_unreachable_is_explicit_no_redraw():
    h0, delta = torch.zeros(5120, dtype=torch.bfloat16), torch.zeros(5120)
    delta[0] = 0.001
    _, proof = component.match_norm(h0, delta, 10.0, max_scale=1.5)
    assert proof["available"] is False and proof["evaluations"] == 2
    assert proof["scale"] == 1.5 and proof["relative_gap"] > 0.03


def test_zero_requested_noop_and_zero_direction_unavailable():
    h0, delta = torch.zeros(5120, dtype=torch.bfloat16), torch.zeros(5120)
    post, proof = component.match_norm(h0, delta, 0.0, max_scale=1.5)
    assert torch.equal(post, h0) and proof["available"] is True
    _, impossible = component.match_norm(h0, delta, 1.0, max_scale=1.5)
    assert impossible["available"] is False


@pytest.mark.parametrize(
    "dtype,shape",
    [(torch.float32, (5120,)), (torch.bfloat16, (5121,)), (torch.bfloat16, (1, 5120))],
)
def test_source_h0_shape_dtype_strict(dtype, shape):
    with pytest.raises(ValueError):
        component.checked_vector(torch.zeros(shape, dtype=dtype), torch.bfloat16)


def test_source_h0_nonfinite_and_noncontiguous_refused():
    v = torch.zeros(5120, dtype=torch.bfloat16)
    v[0] = float("nan")
    with pytest.raises(ValueError):
        component.checked_vector(v, torch.bfloat16)
    with pytest.raises(ValueError):
        component.checked_vector(torch.zeros(10240, dtype=torch.bfloat16)[::2], torch.bfloat16)


def test_inactive_single_is_noop_and_loo_has_same_full_delta():
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    directions = {f: torch.zeros(5120) for f in component.FEATURES}
    directions[80014][0] = 1.0
    sparse = {80014: 1.0}
    full, _ = adaptive_feature_edit(h0, sparse, directions, component.FEATURES, 1.0)
    loo, _ = adaptive_feature_edit(h0, sparse, directions, component.bank_ids("loo_10174"), 1.0)
    single, active = adaptive_feature_edit(h0, sparse, directions, [10174], 1.0)
    assert torch.equal(full, loo) and torch.equal(single, h0) and not active


def install_tiny_run(tmp_path, monkeypatch):
    asset, basis, model = fixture_inputs()
    jobfile = tmp_path / builder.JOB_PATH
    jobfile.parent.mkdir(parents=True)
    jobfile.write_bytes((builder.ROOT / builder.JOB_PATH).read_bytes())
    monkeypatch.setattr(
        builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), copy.deepcopy(basis))
    )
    files, _ = builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    for name, raw in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    plan = component.planned_attempts(asset["cases"], 1)
    tiny = plan[:2] + [
        next(r for r in plan if r["bank"] == "full24" and r["control_kind"] == "main")
    ]
    tiny += [
        r
        for r in plan
        if r["phase"] == component.PHASES[2] and r["case_id"] == component.CASE_IDS[0]
    ]
    monkeypatch.setattr(component, "planned_attempts", lambda *_a: copy.deepcopy(tiny))
    monkeypatch.setattr(component, "EXPECTED", len(tiny))
    monkeypatch.setattr(component, "ROOT", tmp_path)
    monkeypatch.setattr(
        component, "load_qwen_text_generation_model", lambda *_a, **_k: (model, ToyTokenizer())
    )
    monkeypatch.setattr(component, "runtime_backend", lambda *_a: {"CPU_mock": True})
    monkeypatch.setattr(
        component, "prepare_qwen_inputs", lambda *_a, **_k: {"input_ids": torch.tensor([[1]])}
    )
    monkeypatch.setattr(component, "generate_qwen_text_response", fake_generation)
    monkeypatch.setattr(component, "clear_device_cache", lambda: None)
    return tmp_path / builder.config_path(1), asset, basis, model


def test_toy_real_hooks_head_cast_restore_and_source_h0(tmp_path, monkeypatch):
    path, asset, basis, model = install_tiny_run(tmp_path, monkeypatch)
    old = precision.tensor_digest(model.lm_head.weight)
    bootstrap = tmp_path / "results/runs" / (component.PREFIX + "01")
    bootstrap.mkdir(parents=True)
    (bootstrap / "job.log").write_text("Bootstrap started\n", encoding="utf8")
    run = component.run(path, tmp_path / "results/runs")
    summary = json.loads((run / "summary.json").read_bytes())
    rows = json.loads((run / "response_ledger.json").read_bytes())
    assert len(rows) == 6 and summary["component_precision_gate"] is True
    assert summary["total_generated_responses"] == 6
    assert old == precision.tensor_digest(model.lm_head.weight)
    assert not model.lm_head._forward_pre_hooks and not model.lm_head._forward_hooks
    observed = torch.load(run / "applied_states.pt", weights_only=True)
    assert all(
        torch.equal(value, basis["states"][component.CASE_IDS[0]]) for value in observed.values()
    )
    assert [r["head_dtype"] for r in rows] == ["torch.bfloat16"] * 6
    with pytest.raises(ValueError, match="overwrite"):
        component.run(path, tmp_path / "results/runs")


@pytest.mark.parametrize(
    "name,directory",
    [
        ("summary.json", False),
        ("baselines.json", False),
        ("captured_states.pt", False),
        ("unknown.txt", False),
        ("job.log", True),
    ],
)
def test_bootstrap_only_regular_joblog_not_prior_science_cache(
    tmp_path, monkeypatch, name, directory
):
    path, _, _, _ = install_tiny_run(tmp_path, monkeypatch)
    destination = tmp_path / "results/runs" / (component.PREFIX + "01")
    destination.mkdir(parents=True)
    if directory:
        (destination / name).mkdir()
    else:
        (destination / name).write_bytes(b"old scientific evidence")
    monkeypatch.setattr(
        component, "load_qwen_text_generation_model", lambda *_a, **_k: pytest.fail("must not load")
    )
    with pytest.raises(ValueError, match="overwrite"):
        component.run(path, tmp_path / "results/runs")


def test_toy_partial_generation_failure_preserved_not_model_wrong(tmp_path, monkeypatch):
    path, asset, basis, model = install_tiny_run(tmp_path, monkeypatch)
    calls = 0

    def failing(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("technical CPU test")
        return fake_generation(*args, **kwargs)

    monkeypatch.setattr(component, "generate_qwen_text_response", failing)
    run = component.run(path, tmp_path / "results/runs")
    summary = json.loads((run / "summary.json").read_bytes())
    progress = json.loads((run / "progress.json").read_bytes())
    assert summary["technical_completed"] is False and summary["component_precision_gate"] is False
    assert summary["total_generated_responses"] == 2 and progress["completed"] == 2
    assert progress["stage"] == "technical_failure"
    block = json.loads((run / "checkpoint_0000.json").read_bytes())
    assert block["end_condition_index_exclusive"] == 2 and len(block["responses"]) == 2
    durable = torch.load(run / "checkpoint_post_0000.pt", weights_only=True)
    assert len(durable) == 2
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert not model.lm_head._forward_hooks


def test_no_inference_if_actual_loaded_weights_differ(tmp_path, monkeypatch):
    path, asset, basis, model = install_tiny_run(tmp_path, monkeypatch)
    with torch.no_grad():
        model.lm_head.weight[0, 5] = 1.0
    monkeypatch.setattr(
        component, "generate_qwen_text_response", lambda *_a, **_k: pytest.fail("must not infer")
    )
    run = component.run(path, tmp_path / "results/runs")
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["technical_completed"] is False and summary["total_generated_responses"] == 0
    assert summary["source_weight_identity_passed"] is False


def test_whole_plan_all_unavailable_stays_denominator():
    asset, basis, _ = fixture_inputs()
    asset = {**asset, "chunk": 1}
    attempts = component.planned_attempts(asset["cases"], 1)
    for a in attempts:
        a["status"] = "unavailable"
    result = component.summarize(
        [],
        attempts,
        asset,
        technical_completed=False,
        source_identity=False,
        source_weights=False,
        restoration={"passed": False},
    )
    assert result["planned_generations_max"] == 4630 and result["n_unavailable"] == 4630
    assert result["total_generated_responses"] == 0 and result["component_precision_gate"] is False
    assert all(g["n_evaluated"] == 0 and g["planned"] == g["unavailable"] for g in result["groups"])
    assert all(
        s["planned"] == s["unavailable"] for g in result["groups"] for s in g["by_condition"]
    )


def test_real_runner_final4630_condition_restoration_without_source_curve_keyerror(
    tmp_path, monkeypatch
):
    asset, basis, model = fixture_inputs()
    file = tmp_path / builder.JOB_PATH
    file.parent.mkdir(parents=True)
    file.write_bytes((builder.ROOT / builder.JOB_PATH).read_bytes())
    monkeypatch.setattr(
        builder, "source_inputs", lambda *_a: (copy.deepcopy(asset), copy.deepcopy(basis))
    )
    files, _ = builder.build_inputs(tmp_path, {"jobs": []}, {"jobs": {}})
    for name, raw in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    monkeypatch.setattr(component, "ROOT", tmp_path)
    monkeypatch.setattr(
        component, "load_qwen_text_generation_model", lambda *_a, **_k: (model, ToyTokenizer())
    )
    monkeypatch.setattr(component, "runtime_backend", lambda *_a: {"CPU_mock": True})
    monkeypatch.setattr(
        component, "prepare_qwen_inputs", lambda *_a, **_k: {"input_ids": torch.tensor([[1]])}
    )
    calls = 0

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return fake_generation(*args, **kwargs)

    monkeypatch.setattr(component, "generate_qwen_text_response", counting)
    monkeypatch.setattr(component, "clear_device_cache", lambda: None)
    recorded, observed = {}, {}
    # Only checkpoint I/O is replaced: the complete runtime matrix, actual hooks,
    # head casts/restore, output comparisons and equivalent-state cache all run.
    monkeypatch.setattr(
        component, "atomic_json", lambda path, value: recorded.__setitem__(path.name, value)
    )
    monkeypatch.setattr(
        component, "save_tensor", lambda value, path: observed.__setitem__(path.name, dict(value))
    )
    component.run(tmp_path / builder.config_path(1), tmp_path / "results/runs")
    assert recorded["summary.json"]["component_precision_gate"] is True
    assert recorded["progress.json"]["completed"] == recorded["progress.json"]["total"] == 4630
    assert len(recorded["response_ledger.json"]) == 4630 and calls == 74
    assert recorded["summary.json"]["n_zero_edit_reused"] == 4556
    assert recorded["summary.json"]["n_equivalent_nonzero_reused"] == 0
    assert recorded["response_ledger.json"][-1]["phase"] == component.PHASES[2]
    assert recorded["checkpoint_0144.json"]["end_condition_index_exclusive"] == 4630
    assert len(observed["applied_states.pt"]) == 4630
    assert model.lm_head.weight.dtype == torch.bfloat16 and not model.lm_head._forward_hooks
