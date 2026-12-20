from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from test_sae_strength_precision_curve import ToyTokenizer
from test_sae_strength_precision_curve import fixture_inputs as strength_fixture

from experiments.jobs import fixed_direction_type_transfer as transfer
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.generation import QwenTextResponse
from mindscopex_analysis.generation_patching import prefill_state_hook
from scripts import append_greedy_fixed_direction_type_transfer_20261006 as builder


def fixture_inputs():
    _config, source, anchors, model, blob = strength_fixture()
    raw = (builder.ROOT / builder.RAW_PATH).read_bytes()
    cases = transfer.inventory(json.loads(raw))
    asset = {
        "evaluation_role": transfer.ROLE,
        "source_system_prompt": transfer.SYSTEM,
        "source_transfer_case_id": transfer.CASE_IDS[0],
        "raw_cohort_sha256": transfer.ASSET_SHA,
        "source_cases": source["cases"],
        "recipient_cases": cases,
        "source_bf16_replication": source["source_bf16_replication"],
        "source_weight_snapshots": source["source_weight_snapshots"],
        "transfer_delta_sha256": transfer.tensor_digest(anchors["deltas"][transfer.CASE_IDS[0]]),
        "amplitudes": list(transfer.AMPLITUDES),
        "recipient_SAE_encoding": False,
        "independent_generalization": False,
        "source_provenance": {},
    }
    return asset, anchors, model, blob, raw


def fake_condition(model, processor, source, replacement, head, first_ids):
    original = model.curve_states.get(source["case_id"], torch.zeros(5120, dtype=torch.bfloat16))
    with (
        torch.inference_mode(),
        prefill_state_hook(
            model,
            [55],
            prompt_length=1,
            replacements=None if replacement is None else {55: replacement},
        ) as trace,
        transfer.observe_applied_prefill(model, prompt_length=1) as observed,
        transfer.first_head_logits(head, *first_ids) as logits,
    ):
        hidden = model.model.language_model.layers[55](original.view(1, 1, -1).clone())
        output = head(hidden)
    token = int(output[0, -1].argmax())
    text = "0" if token == 0 else "50"
    row = numeric_behavior_row(
        QwenTextResponse(
            model_id=transfer.MODEL,
            case_id=source["case_id"],
            family="toy",
            enable_thinking=False,
            prompt=source["prompt"],
            correct_answer=source["correct_answer"],
            lure_answer=source["lure_answer"],
            raw_text=text + "<|im_end|>",
            thinking="",
            answer=text,
            answer_label="other",
            input_tokens=1,
            output_tokens=2,
            elapsed_seconds=0.01,
            seed=42,
            hit_max_tokens=False,
            reasoning_tokens=0,
        )
    )
    return row, trace.vectors[55], observed["state"], [1], [token, 2], [2], dict(logits), (1, 1)


def install_run(root, patch, *, kind="familiar", limit_cases=None):
    asset, anchors, model, blob, raw = fixture_inputs()
    patch.setattr(builder, "source_inputs", lambda *_: (copy.deepcopy(asset), blob, raw))
    files, jobs = builder.build_inputs(root, {"jobs": []}, {"jobs": {}})
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    path = root / builder.RAW_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    entry = next(j for j in jobs if j["primary_type"] == kind)
    patch.setattr(transfer, "ROOT", root)
    patch.setattr(transfer, "validate_provenance_assets", lambda *_: {})
    patch.setattr(
        transfer, "load_qwen_text_generation_model", lambda *_a, **_k: (model, ToyTokenizer())
    )
    patch.setattr(transfer, "generate_condition", fake_condition)
    patch.setattr(transfer, "clear_device_cache", lambda: None)
    if limit_cases is not None:
        original_validate = transfer.validate_inputs
        patch.setattr(transfer, "validate_inputs", lambda *a: original_validate(*a)[:limit_cases])
    return root / entry["config"], asset, anchors, model, files


def test_whole_type_denominators_and_shared_numeric_controls():
    asset, _anchors, _model, _blob, raw = fixture_inputs()
    sizes, total, unique = [], 0, set()
    for kind in transfer.TYPES:
        cases = transfer.recipient_cases(json.loads(raw), asset, kind)
        attempts = transfer.planned_attempts(cases)
        assert len(attempts) == len(cases) * 36 + 12
        assert len({transfer.condition_key(a) for a in attempts}) == len(attempts)
        assert sum(a["scope"] == "source_restoration" for a in attempts) == 12
        assert all(
            a["phase"] == "bf16_restored" for a in attempts if a["scope"] == "source_restoration"
        )
        assert cases[-2]["prompt"] == asset["source_cases"][3]["prompt"]
        assert cases[-1]["prompt"].startswith("What is 2 plus 3?")
        assert all(c["split"] == "safety_only" for c in cases[-2:])
        sizes.append(len(cases))
        total += len(attempts)
        unique.update(c["case_id"] for c in cases)
    assert sizes == [20, 20, 20, 16] and total == 2784 and len(unique) == 70


@pytest.mark.parametrize("alpha", transfer.AMPLITUDES)
def test_fixed_direction_scaled_on_recipient_not_source_or_own_sae(alpha):
    _asset, anchors, _model, _blob, _raw = fixture_inputs()
    own = anchors["states"][transfer.CASE_IDS[3]]
    trap = anchors["deltas"][transfer.CASE_IDS[0]]
    actual = transfer.fixed_replacement(own, trap, alpha)
    assert torch.equal(actual, (own.float() + alpha * trap).bfloat16())
    assert not torch.equal(actual, own)
    assert torch.equal(anchors["deltas"][transfer.CASE_IDS[3]], torch.zeros(5120))


@pytest.mark.parametrize("alpha", [True, 1, 0.5, 1.05, 2.0, float("nan"), float("inf")])
def test_undeclared_strengths_refused(alpha):
    _asset, anchors, _model, _blob, _raw = fixture_inputs()
    with pytest.raises(ValueError):
        transfer.fixed_replacement(
            anchors["states"][transfer.CASE_IDS[0]], anchors["deltas"][transfer.CASE_IDS[0]], alpha
        )


@pytest.mark.parametrize("seed", transfer.RD_SEEDS)
def test_random_norm_match_fixed_direction_bounded_no_outcomes(seed):
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    post, receipt = transfer.match_random_norm(h0, 30.0, seed)
    repeated, repeated_receipt = transfer.match_random_norm(h0, 30.0, seed)
    assert torch.equal(post, repeated) and receipt == repeated_receipt
    assert receipt["direction_sha256"] == transfer.tensor_digest(transfer.random_direction(seed))
    assert receipt["evaluations"] <= 162
    assert receipt["available"] is (receipt["relative_gap"] <= 0.01)
    assert receipt["search_policy"]["outcome_access"] is False


def test_quantization_unavailable_not_wrong_answer_or_redraw():
    h0 = torch.full((5120,), 1e30, dtype=torch.bfloat16)
    _post, receipt = transfer.match_random_norm(h0, 1.0, 101)
    assert receipt["available"] is False
    assert receipt["search_policy"]["direction_redraws"] == 0


def test_unavailable_conditions_preserve_plan_wrong_outputs_do_not_fail_technical_gate():
    asset, _anchors, _model, _blob, _raw = fixture_inputs()
    cases = [{"case_id": "recipient", "pair_id": "pair"}]
    attempts = transfer.planned_attempts(cases)
    source = {(r["case_id"], r["arm"]): r for r in asset["source_bf16_replication"]}
    rows = []
    for attempt in attempts:
        if attempt["arm"] == transfer.random_arm(1.0, 101):
            attempt["status"] = "unavailable"
            continue
        attempt["status"] = "completed"
        row = {
            **attempt,
            "raw_text": "0",
            "first_token_logits": {},
            "prompt_token_ids": [1],
            "generated_token_ids": [0, 2],
            "evaluation_label": "other",
            "hit_max_tokens": False,
            "valid_complete_answer": True,
        }
        if attempt["scope"] == "source_restoration":
            row.update(source[(attempt["case_id"], attempt["arm"])])
        rows.append(row)
    summary = transfer.summarize(
        rows,
        attempts,
        asset,
        cases,
        technical_completed=True,
        physical_identity=True,
        source_weights=True,
        snapshots=asset["source_weight_snapshots"],
        restoration={"passed": True},
    )
    assert summary["expected_free_generation_attempts"] == 48
    assert summary["completed_free_generation_attempts"] == 46
    assert summary["unavailable_random_conditions"] == 2
    assert summary["scientific_protocol_gate"] is True and summary["other"] == 46
    assert summary["complete_valid_output_gate"] is True


def test_identity_generated_ids_are_required_even_same_raw_and_head_logits():
    asset, _anchors, _model, _blob, _raw = fixture_inputs()
    cases = [{"case_id": "recipient", "pair_id": "pair"}]
    attempts = transfer.planned_attempts(cases)
    rows = []
    source = {(r["case_id"], r["arm"]): r for r in asset["source_bf16_replication"]}
    for attempt in attempts:
        attempt["status"] = "completed"
        row = {
            **attempt,
            "raw_text": "0",
            "first_token_logits": {},
            "prompt_token_ids": [1],
            "generated_token_ids": [0, 3] if attempt["arm"] == "identity" else [0, 2],
            "evaluation_label": "correct",
            "hit_max_tokens": False,
            "valid_complete_answer": True,
        }
        if attempt["scope"] == "source_restoration":
            row.update(source[(attempt["case_id"], attempt["arm"])])
        rows.append(row)
    summary = transfer.summarize(
        rows,
        attempts,
        asset,
        cases,
        technical_completed=True,
        physical_identity=True,
        source_weights=True,
        snapshots=asset["source_weight_snapshots"],
        restoration={"passed": True},
    )
    assert summary["zero_edit_raw_and_first_logits_identity_passed"] is False
    assert summary["scientific_protocol_gate"] is False


@pytest.mark.parametrize("value", [True, 1, -1.0, float("nan"), float("inf")])
def test_invalid_norm_targets_refused(value):
    with pytest.raises(ValueError):
        transfer.match_random_norm(torch.zeros(5120, dtype=torch.bfloat16), value, 101)


def test_native_generation_actual_prefix_tokens_stop_and_hook_cleanup(monkeypatch):
    _asset, anchors, model, _blob, _raw = fixture_inputs()
    model.generation_config = SimpleNamespace(eos_token_id=2)
    processor = ToyTokenizer()
    processor.pad_token_id = None
    processor.decode = lambda tokens, **_: "0<|im_end|>"
    monkeypatch.setattr(
        transfer, "strict_chat_inputs", lambda *_: ({"input_ids": torch.tensor([[1]])}, [], False)
    )

    def generate(**kwargs):
        assert kwargs["use_cache"] is True and kwargs["max_new_tokens"] == 64
        hidden = model.model.language_model.layers[55](
            anchors["states"][transfer.CASE_IDS[0]].view(1, 1, -1).clone()
        )
        model.lm_head(hidden)
        return torch.tensor([[1, 0, 2]])

    model.generate = generate
    source = {"case_id": "test", "prompt": "Example", "correct_answer": "0", "lure_answer": "50"}
    result = transfer.generate_condition(model, processor, source, None, model.lm_head, [0, 1])
    assert result[0]["reasoning_tokens"] == 0 and result[0]["thinking_protocol_ok"] is True
    assert result[3:6] == ([1], [0, 2], [2])
    assert (
        not model.lm_head._forward_hooks
        and not model.model.language_model.layers[55]._forward_hooks
    )


def test_partial_technical_failure_preserves_completed_checkpoint(tmp_path, monkeypatch):
    path, asset, _anchors, model, _files = install_run(tmp_path, monkeypatch, limit_cases=1)
    count = 0

    def failing(*args):
        nonlocal count
        count += 1
        if count == 3:
            raise RuntimeError("Simulated failure")
        return fake_condition(*args)

    monkeypatch.setattr(transfer, "generate_condition", failing)
    out = transfer.run(path, tmp_path / "results")
    rows = json.loads((out / "response_ledger.json").read_bytes())
    summary = json.loads((out / "summary.json").read_bytes())
    assert len(rows) == 2 and summary["technical_completed"] is False
    assert summary["scientific_protocol_gate"] is False and summary["not_run_conditions"] == 46
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert len(asset["source_cases"]) == 4


def test_wrong_loaded_source_weight_hash_blocks_before_generation(tmp_path, monkeypatch):
    path, _asset, _anchors, model, _files = install_run(tmp_path, monkeypatch, limit_cases=1)
    with torch.no_grad():
        model.lm_head.weight[0, 0] = 2
    monkeypatch.setattr(
        transfer, "generate_condition", lambda *_: pytest.fail("Generation before SHA gate")
    )
    out = transfer.run(path, tmp_path / "results")
    assert (
        json.loads((out / "summary.json").read_bytes())["completed_free_generation_attempts"] == 0
    )
    assert json.loads((out / "runtime.json").read_bytes())["source_weight_identity_passed"] is False


def test_default_no_cuda_model_download_or_sae_import_side_effect():
    assert transfer.JOB == "fixed_direction_type_transfer"
    assert "recipient SAE" in transfer.LIMIT
    assert "J-Lens" in transfer.LIMIT
    assert not hasattr(transfer, "load_sae")
