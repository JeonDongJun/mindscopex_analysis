"""Independent CPU-only checks of the true-output sensitivity primitives.

No model download, experiment run, queue access, or GPU is needed. The toy's
remaining block is causal, so a prefix edit affects later teacher-forced tokens
without allowing those answer tokens to change the original prefix state.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.jobs import sae_output_sensitivity as sensitivity


class ToyTokenizer:
    """One-character numeric vocabulary, sufficient for exact round-trip checks."""

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(character) for character in text]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(chr(token) for token in ids)


class ToyBlock(nn.Module):
    def __init__(self, *, causal=False, packaging="tensor"):
        super().__init__()
        self.causal = causal
        self.packaging = packaging
        self.length_drift = 0.0
        self.scale = nn.Parameter(torch.tensor([0.7, 1.1, 0.9], dtype=torch.float64))

    def forward(self, hidden):
        if self.causal:
            hidden = hidden + 0.3 * hidden.cumsum(dim=1)
        result = torch.tanh(hidden * self.scale) + self.length_drift * hidden.shape[1]
        if self.packaging == "tuple":
            return result, "unchanged_metadata"
        if self.packaging == "list":
            return [result, "unchanged_metadata"]
        return result


class CausalToy(nn.Module):
    def __init__(self, *, packaging="tensor", dtype=torch.float64):
        super().__init__()
        self.embedding = nn.Embedding(8, 3, dtype=torch.float64)
        self.layers = nn.ModuleList(
            [
                ToyBlock(packaging=packaging),
                ToyBlock(causal=True),
            ]
        )
        self.head = nn.Linear(3, 8, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.tensor(
                    [
                        [0.1, 0.2, -0.1],
                        [0.2, -0.3, 0.4],
                        [-0.4, 0.3, 0.2],
                        [0.5, -0.2, -0.1],
                        [0.3, 0.1, 0.6],
                        [-0.2, -0.4, 0.3],
                        [0.4, 0.5, -0.3],
                        [-0.1, 0.6, 0.2],
                    ],
                    dtype=torch.float64,
                )
            )
            self.head.weight.copy_(
                torch.tensor(
                    [
                        [0.3, -0.2, 0.1],
                        [-0.6, 0.4, 0.2],
                        [0.5, 0.2, -0.4],
                        [-0.2, -0.5, 0.6],
                        [0.1, 0.7, 0.2],
                        [0.4, -0.1, -0.5],
                        [-0.3, 0.2, 0.8],
                        [0.6, -0.4, 0.3],
                    ],
                    dtype=torch.float64,
                )
            )
        self.to(dtype=dtype)
        self.requires_grad_(False)
        self.eval()
        self.forward_records = []
        self.output_packages = []
        self.raise_after_source = False

    def forward(
        self,
        input_ids,
        *,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        use_cache,
        past_key_values,
        logits_to_keep,
    ):
        assert use_cache is False
        assert past_key_values is None
        hidden = self.embedding(input_ids)
        for index, layer in enumerate(self.layers):
            output = layer(hidden)
            self.output_packages.append(output)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if index == 0 and self.raise_after_source:
                raise RuntimeError("synthetic downstream failure")
        logits = self.head(hidden)
        self.forward_records.append(
            {
                "input_ids": input_ids.detach().clone(),
                "positions": logits_to_keep.detach().clone(),
            }
        )
        return SimpleNamespace(logits=logits[:, logits_to_keep])


@pytest.fixture
def toy():
    return CausalToy()


@pytest.fixture
def prefix():
    return {
        "input_ids": torch.tensor([[1, 4, 2]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "token_type_ids": torch.tensor([[0, 0, 0]]),
        "position_ids": torch.tensor([[0, 1, 2]]),
    }


def branch(toy, prefix, answer, **kwargs):
    return sensitivity.branch_score(
        toy,
        prefix,
        answer,
        layer=0,
        block_path_template="layers.{layer}",
        **kwargs,
    )


def contrast(toy, prefix, **kwargs):
    return sensitivity.contrast_score(
        toy,
        prefix,
        [1, 2, 6],
        [3, 6],
        layer=0,
        block_path_template="layers.{layer}",
        **kwargs,
    )


@pytest.mark.parametrize("answer", ["0", "50", "0.05", "-2", "+3", ".5", "2."])
def test_answer_tokens_preserve_native_numeric_string_and_append_one_stop(answer):
    tokenizer = ToyTokenizer()
    tokens = sensitivity.answer_token_ids(tokenizer, answer, 999)
    assert tokens == [*map(ord, answer), 999]
    wrapper = SimpleNamespace(tokenizer=tokenizer)
    assert sensitivity.answer_token_ids(wrapper, answer, 999) == tokens


@pytest.mark.parametrize("answer", ["", " 50", "50 ", "$0.05", "5 cents", "1e2", "NaN", 50])
def test_answer_tokens_do_not_normalize_units_or_malformed_answers(answer):
    with pytest.raises(ValueError, match="canonical whole numeric"):
        sensitivity.answer_token_ids(ToyTokenizer(), answer, 999)


@pytest.mark.parametrize("stop", [True, -1, "999", ord("5")])
def test_answer_stop_token_is_an_integer_distinct_from_numeric_tokens(stop):
    with pytest.raises(ValueError, match="tokenization"):
        sensitivity.answer_token_ids(ToyTokenizer(), "50", stop)


def test_answer_token_round_trip_must_be_exact():
    class BrokenTokenizer(ToyTokenizer):
        def decode(self, ids, *, skip_special_tokens):
            return "5"

    with pytest.raises(ValueError, match="tokenization"):
        sensitivity.answer_token_ids(BrokenTokenizer(), "50", 999)


def test_teacher_forcing_edits_original_prefix_not_final_teacher_token(prefix):
    untouched = {key: value.clone() for key, value in prefix.items()}
    inputs, positions = sensitivity.teacher_inputs(prefix, [1, 2, 6])
    assert inputs["input_ids"].tolist() == [[1, 4, 2, 1, 2]]
    assert positions.tolist() == [2, 3, 4]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]
    assert inputs["token_type_ids"].tolist() == [[0, 0, 0, 0, 0]]
    assert inputs["position_ids"].tolist() == [[0, 1, 2, 3, 4]]
    for key in prefix:
        assert torch.equal(prefix[key], untouched[key])


def test_teacher_forcing_single_target_does_not_append_final_stop(prefix):
    inputs, positions = sensitivity.teacher_inputs(prefix, [6])
    assert torch.equal(inputs["input_ids"], prefix["input_ids"])
    assert positions.tolist() == [2]


def test_teacher_forcing_rejects_unknown_metadata_instead_of_dropping_it(prefix):
    with pytest.raises(ValueError, match="Unsupported text prefix metadata"):
        sensitivity.teacher_inputs({**prefix, "unknown_key": torch.zeros(1)}, [1, 6])
    with pytest.raises(ValueError, match="metadata shape"):
        sensitivity.teacher_inputs({**prefix, "attention_mask": torch.ones(1, 2)}, [1, 6])


def test_sequence_logprob_sums_all_numeric_and_stop_predictions():
    logits = torch.tensor([[[0.1, 0.5, -0.2], [0.4, -0.3, 0.9]]], requires_grad=True)
    actual = sensitivity.sequence_logprob(logits, [1, 2])
    expected = logits.log_softmax(-1)[0, 0, 1] + logits.log_softmax(-1)[0, 1, 2]
    assert torch.equal(actual, expected)
    actual.backward()
    assert torch.count_nonzero(logits.grad[0, 1]) > 0
    with pytest.raises(ValueError, match="exactly once"):
        sensitivity.sequence_logprob(logits[:, :1], [1, 2])


@pytest.mark.parametrize("packaging", ["tensor", "tuple", "list"])
def test_residual_hook_preserves_packaging_and_creates_only_one_leaf(prefix, packaging):
    model = CausalToy(packaging=packaging)
    result = branch(model, prefix, [1, 2, 6], gradient=True)
    trace = result["trace"]
    assert trace["calls"] == 1
    assert trace["position"] == 2
    assert trace["leaf"].is_leaf and trace["leaf"].requires_grad
    assert trace["leaf"].shape == (3,)
    assert result["gradient"].shape == (3,)
    assert sensitivity.parameter_gradients_absent(model)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert not model.layers[0]._forward_hooks
    if packaging != "tensor":
        assert isinstance(model.output_packages[0], tuple if packaging == "tuple" else list)
        assert model.output_packages[0][1] == "unchanged_metadata"


def test_zero_edit_hook_is_identical_to_unhooked_score(toy, prefix):
    plain = branch(toy, prefix, [1, 2, 6], hook=False)
    edited = branch(toy, prefix, [1, 2, 6], delta=torch.zeros(3))
    assert plain["score"] == edited["score"]
    assert torch.equal(edited["trace"]["original"], edited["trace"]["actual"])


def test_two_answer_branches_share_prefix_state_and_sum_branch_derivatives(toy, prefix):
    result = contrast(toy, prefix, gradient=True)
    correct = branch(toy, prefix, [1, 2, 6], gradient=True)
    lure = branch(toy, prefix, [3, 6], gradient=True)
    assert result["margin"] == lure["score"] - correct["score"]
    assert torch.equal(result["gradient"], lure["gradient"] - correct["gradient"])
    assert torch.equal(correct["trace"]["original"], lure["trace"]["original"])
    assert toy.forward_records[0]["positions"].tolist() == [2, 3, 4]
    assert toy.forward_records[1]["positions"].tolist() == [2, 3]
    assert sensitivity.parameter_gradients_absent(toy)


def test_teacher_forced_future_tokens_do_not_change_original_prefix_residual(toy, prefix):
    a = branch(toy, prefix, [1, 2, 6], gradient=True)
    b = branch(toy, prefix, [7, 5, 3, 6], gradient=True)
    assert torch.equal(a["trace"]["original"], b["trace"]["original"])
    # A causal downstream block carries the prefix perturbation to later predictions.
    inputs, positions = sensitivity.teacher_inputs(prefix, [1, 2, 6])
    with sensitivity.residual_leaf_hook(
        toy,
        layer=0,
        position=2,
        sequence_length=5,
        block_path_template="layers.{layer}",
    ) as trace:
        logits = toy(
            **inputs,
            use_cache=False,
            past_key_values=None,
            logits_to_keep=positions,
        ).logits
        stop_only = logits[0, -1].float().log_softmax(-1)[6]
        gradient = torch.autograd.grad(stop_only, trace["leaf"])[0]
        assert gradient.norm() > 0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_true_margin_gradient_agrees_with_central_difference_in_both_directions(toy, prefix, sign):
    base = contrast(toy, prefix, gradient=True)
    direction = sign * base["gradient"] / base["gradient"].norm()
    epsilon = 0.01
    plus = contrast(toy, prefix, delta=epsilon * direction)
    minus = contrast(toy, prefix, delta=-epsilon * direction)
    record = sensitivity.finite_difference_record(
        base["gradient"],
        direction,
        epsilon,
        plus,
        minus,
        name="signed_gradient",
    )
    assert record["passed"] and record["informative"] and record["sign_agrees"]
    assert record["observed_half_margin_difference"] * sign > 0
    assert record["cast_realized_prediction"] * sign > 0
    assert record["rounding_relative_l2"] < 1e-4


def test_zero_finite_difference_is_unvalidated_not_an_automatic_pass(toy, prefix):
    base = contrast(toy, prefix, gradient=True)
    record = sensitivity.finite_difference_record(
        base["gradient"],
        torch.zeros(3),
        0.01,
        base,
        base,
        name="zero",
    )
    assert record["realized_half_difference_l2"] == 0
    assert not record["passed"] and not record["informative"]
    assert record["sign_agrees"] is None


def test_orthogonal_finite_difference_is_retained_as_uninformative_not_fake_sign_support():
    gradient = torch.tensor([1.0, 0.0])
    direction = torch.tensor([0.0, 1.0])
    plus = {"actual": torch.tensor([0.0, 0.01]), "margin": 2.0}
    minus = {"actual": torch.tensor([0.0, -0.01]), "margin": 2.0}
    record = sensitivity.finite_difference_record(
        gradient,
        direction,
        0.01,
        plus,
        minus,
        name="orthogonal",
    )
    assert record["passed"]
    assert not record["informative"] and record["sign_agrees"] is None


def test_opposite_observed_sign_fails_even_with_small_absolute_difference():
    plus = {"actual": torch.tensor([0.0002]), "margin": -0.0002}
    minus = {"actual": torch.tensor([-0.0002]), "margin": 0.0002}
    record = sensitivity.finite_difference_record(
        torch.ones(1),
        torch.ones(1),
        0.0002,
        plus,
        minus,
        name="wrong_sign",
    )
    assert record["informative"] and record["sign_agrees"] is False
    assert not record["passed"]


def test_bfloat16_rounding_cannot_validate_a_nonrealized_requested_edit():
    origin = torch.ones(2, dtype=torch.bfloat16)
    direction = torch.tensor([1.0, -1.0])
    epsilon = 0.0001
    plus = {"actual": (origin.float() + epsilon * direction).to(torch.bfloat16), "margin": 0.0}
    minus = {"actual": (origin.float() - epsilon * direction).to(torch.bfloat16), "margin": 0.0}
    record = sensitivity.finite_difference_record(
        torch.tensor([1.0, 2.0]),
        direction,
        epsilon,
        plus,
        minus,
        name="quantized",
    )
    assert record["requested_half_difference_l2"] > 0
    assert record["realized_half_difference_l2"] == 0
    assert record["rounding_relative_l2"] == pytest.approx(1.0)
    assert not record["passed"]


def test_probe_directions_use_only_recipient_positive_coefficients_and_frozen_ids():
    directions = {
        80014: torch.tensor([1.0, 0.0, 0.0]),
        74064: torch.tensor([0.0, 2.0, 0.0]),
        638: torch.tensor([0.0, 0.0, 3.0]),
        4: torch.tensor([1.0, 1.0, 1.0]),
    }
    own = {80014: 2.0, 74064: -5.0, 638: 0.0, 99999: 100.0}
    probes, full = sensitivity.probe_directions(directions, own, random_seeds=(7, 8))
    assert torch.equal(full, torch.tensor([-2.0, 0.0, 0.0]))
    assert set(probes) == {
        "feature_80014",
        "feature_74064",
        "feature_638",
        "full24_suppression",
        "random_7",
        "random_8",
    }
    for name, direction in probes.items():
        assert direction.norm().item() == pytest.approx(2.0), name
    repeated, _ = sensitivity.probe_directions(directions, own, random_seeds=(7, 8))
    assert all(torch.equal(probes[key], repeated[key]) for key in probes)


def test_hook_is_removed_on_downstream_model_failure(toy, prefix):
    toy.raise_after_source = True
    with pytest.raises(RuntimeError, match="synthetic downstream"):
        branch(toy, prefix, [1, 6], gradient=True)
    assert not toy.layers[0]._forward_hooks
    assert sensitivity.parameter_gradients_absent(toy)
    toy.raise_after_source = False
    assert torch.isfinite(torch.tensor(branch(toy, prefix, [1, 6])["score"]))


def test_hook_is_removed_when_not_called_or_called_twice(toy, prefix):
    with pytest.raises(ValueError, match="never fired"):
        with sensitivity.residual_leaf_hook(
            toy,
            layer=0,
            position=2,
            sequence_length=3,
            block_path_template="layers.{layer}",
        ):
            pass
    assert not toy.layers[0]._forward_hooks
    with pytest.raises(ValueError, match="only once"):
        with sensitivity.residual_leaf_hook(
            toy,
            layer=0,
            position=2,
            sequence_length=3,
            block_path_template="layers.{layer}",
        ):
            hidden = toy.embedding(prefix["input_ids"])
            toy.layers[0](hidden)
            toy.layers[0](hidden)
    assert not toy.layers[0]._forward_hooks


@pytest.mark.parametrize("delta", [torch.zeros(2), torch.tensor([0.0, float("nan"), 0.0])])
def test_invalid_perturbations_fail_and_do_not_leave_a_hook(toy, prefix, delta):
    with pytest.raises(ValueError, match="Invalid residual perturbation"):
        branch(toy, prefix, [1, 6], delta=delta)
    assert not toy.layers[0]._forward_hooks


def test_parameter_gradient_guard_reports_existing_gradient_without_clearing_it(toy):
    parameter = next(toy.parameters())
    parameter.grad = torch.ones_like(parameter)
    assert not sensitivity.parameter_gradients_absent(toy)
    assert torch.equal(parameter.grad, torch.ones_like(parameter))


def test_anchor_replaces_only_original_prefix_position_and_detaches_anchor(toy, prefix):
    hidden = toy.embedding(prefix["input_ids"])
    with torch.no_grad():
        original = toy.layers[0](hidden).detach().clone()
    anchor = torch.tensor([0.3, 0.2, 0.1], dtype=torch.float32, requires_grad=True)
    with sensitivity.residual_leaf_hook(
        toy,
        layer=0,
        position=2,
        sequence_length=3,
        block_path_template="layers.{layer}",
        anchor=anchor,
    ) as trace:
        patched = toy.layers[0](hidden)
        assert torch.equal(patched[0, :2], original[0, :2])
        assert torch.equal(patched[0, 2], anchor.detach().to(original.dtype))
        assert torch.equal(trace["original"], original[0, 2])
        assert trace["leaf"].is_leaf and trace["leaf"].dtype == torch.float64
        gradient = torch.autograd.grad(patched.sum(), trace["leaf"])[0]
        assert torch.equal(gradient, torch.ones(3, dtype=torch.float64))
    assert anchor.grad is None
    assert not toy.layers[0]._forward_hooks


def test_anchor_and_delta_share_exact_fixed_reference_across_answer_lengths(toy, prefix):
    anchor = torch.tensor([0.2, -0.1, 0.5], dtype=torch.float64)
    delta = torch.tensor([0.01, 0.02, -0.01], dtype=torch.float64)
    short = branch(toy, prefix, [3, 6], anchor=anchor, delta=delta, gradient=True)
    long = branch(toy, prefix, [1, 2, 6], anchor=anchor, delta=delta, gradient=True)
    assert torch.equal(short["trace"]["actual"], anchor + delta)
    assert torch.equal(short["trace"]["actual"], long["trace"]["actual"])
    assert short["trace"]["position"] == long["trace"]["position"] == 2
    assert sensitivity.parameter_gradients_absent(toy)


def test_anchor_preserves_prepatch_length_drift_evidence_not_fake_state_equality(toy, prefix):
    toy.layers[0].length_drift = 0.002
    with pytest.raises(ValueError, match="changed the causal prefix residual"):
        contrast(toy, prefix)
    assert not toy.layers[0]._forward_hooks
    anchor = torch.tensor([0.2, 0.3, -0.1], dtype=torch.float64)
    result = contrast(toy, prefix, anchor=anchor, gradient=True)
    assert not torch.equal(result["prepatch_states"][0], result["prepatch_states"][1])
    assert torch.equal(result["actual"], anchor)
    assert torch.equal(result["state"], result["prepatch_states"][0])
    assert result["gradient"].norm() > 0
    assert sensitivity.parameter_gradients_absent(toy)


@pytest.mark.parametrize(
    "anchor",
    [
        torch.zeros(2),
        torch.tensor([0.0, float("nan"), 0.0]),
        torch.tensor([0.0, float("inf"), 0.0]),
    ],
)
def test_invalid_fixed_anchor_is_rejected_without_leaving_hook(toy, prefix, anchor):
    with pytest.raises(ValueError, match="Invalid fixed original-prefill residual anchor"):
        branch(toy, prefix, [1, 6], anchor=anchor)
    assert not toy.layers[0]._forward_hooks


def test_anchored_gradient_agrees_with_fd_at_same_fixed_h0(toy, prefix):
    toy.layers[0].length_drift = 0.002
    anchor = torch.tensor([0.2, 0.3, -0.1], dtype=torch.float64)
    base = contrast(toy, prefix, anchor=anchor, gradient=True)
    direction = -base["gradient"] / base["gradient"].norm()
    plus = contrast(toy, prefix, anchor=anchor, delta=0.01 * direction)
    minus = contrast(toy, prefix, anchor=anchor, delta=-0.01 * direction)
    record = sensitivity.finite_difference_record(
        base["gradient"],
        direction,
        0.01,
        plus,
        minus,
        name="anchored_negative",
    )
    assert record["passed"] and record["informative"] and record["sign_agrees"]
    assert record["observed_half_margin_difference"] < 0


def test_backward_callback_counts_branches_but_no_gradient_run_does_not_call(toy, prefix):
    calls = []
    contrast(toy, prefix, gradient=True, on_backward=lambda: calls.append("backward"))
    assert calls == ["backward", "backward"]
    contrast(toy, prefix, gradient=False, on_backward=lambda: calls.append("unexpected"))
    assert calls == ["backward", "backward"]


class InstanceChunkBackend:
    def __init__(self):
        self.norm = nn.Identity()
        self.chunk_gated_delta_rule = self.instance_chunk

    def instance_chunk(self):
        raise AssertionError("metadata collection must not execute a kernel")


class GlobalChunkBackend:
    def __init__(self):
        self.norm = nn.Identity()


def runtime_model(backend):
    return SimpleNamespace(
        config=SimpleNamespace(layer_types=["linear_attention"]),
        model=SimpleNamespace(
            language_model=SimpleNamespace(layers=[SimpleNamespace(linear_attn=backend)])
        ),
    )


def test_backend_metadata_supports_old_instance_callable_without_mutation(monkeypatch):
    monkeypatch.delattr(sys.modules[__name__], "chunk_gated_delta_rule", raising=False)
    backend = InstanceChunkBackend()
    original = dict(vars(backend))
    result = sensitivity.runtime_backend(runtime_model(backend))
    detail = result["linear_backend_details"][0]
    assert result["linear_chunk_functions"] == ["instance_chunk"]
    assert detail["chunk_callable_origin"] == "instance_attribute"
    assert detail["class_name"] == "InstanceChunkBackend"
    assert detail["class_module"] == __name__
    assert detail["class_source_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert vars(backend) == original


def test_backend_metadata_supports_new_global_callable_without_call_or_install(monkeypatch):
    def global_chunk():
        raise AssertionError("metadata collection must not execute a kernel")

    monkeypatch.setattr(
        sys.modules[__name__], "chunk_gated_delta_rule", global_chunk, raising=False
    )
    backend = GlobalChunkBackend()
    result = sensitivity.runtime_backend(runtime_model(backend))
    assert result["linear_chunk_functions"] == ["global_chunk"]
    assert result["linear_backend_details"][0]["chunk_callable_origin"] == "modeling_module_global"
    assert not hasattr(backend, "chunk_gated_delta_rule")


def test_absent_optional_backend_metadata_is_explicit_not_fatal(monkeypatch):
    monkeypatch.delattr(sys.modules[__name__], "chunk_gated_delta_rule", raising=False)
    result = sensitivity.runtime_backend(runtime_model(GlobalChunkBackend()))
    assert result["linear_chunk_functions"] == []
    assert result["linear_backend_details"][0]["chunk_callable_origin"] == "unavailable"
    assert "linear_layer_0_chunk_callable_unavailable" in result["missing_optional_metadata"]


def test_unavailable_optional_source_hash_is_explicit(monkeypatch):
    def unavailable(cls):
        raise TypeError("synthetic source unavailable")

    monkeypatch.setattr(sensitivity.inspect, "getfile", unavailable)
    result = sensitivity.runtime_backend(runtime_model(GlobalChunkBackend()))
    assert result["modeling_source_sha256"] is None
    assert "model_class_source_unavailable" in result["missing_optional_metadata"]
    assert result["linear_backend_details"][0]["class_source_sha256"] is None


@pytest.mark.parametrize(
    "error,expected",
    [
        (
            AttributeError(
                "'Qwen3_5GatedDeltaNet' object has no attribute 'chunk_gated_delta_rule'"
            ),
            {
                "reason_code": "attribute_missing",
                "object_class": "Qwen3_5GatedDeltaNet",
                "attribute_name": "chunk_gated_delta_rule",
            },
        ),
        (
            AttributeError(
                "module 'transformers.models.qwen3_5' has no attribute 'chunk_gated_delta_rule'"
            ),
            {
                "reason_code": "module_attribute_missing",
                "module_name": "transformers.models.qwen3_5",
                "attribute_name": "chunk_gated_delta_rule",
            },
        ),
        (
            AttributeError("secret bearer https://credential.invalid"),
            {"reason_code": "attribute_error_message_redacted"},
        ),
        (
            AttributeError("'Valid' object has no attribute 'secret' extra credential"),
            {"reason_code": "attribute_error_message_redacted"},
        ),
        (
            AttributeError("'Invalid-Class' object has no attribute 'field'"),
            {"reason_code": "attribute_error_message_redacted"},
        ),
        (RuntimeError("secret credential"), {"reason_code": "runtime_error_message_redacted"}),
    ],
)
def test_failure_details_never_record_arbitrary_exception_text(error, expected):
    assert sensitivity.safe_failure_details(error) == expected


@pytest.mark.parametrize(
    "failure_stage",
    [
        "model_load",
        "freezing",
        "fp32_head",
        "backend_metadata",
        "terminal_validation",
    ],
)
def test_setup_failures_record_exact_stage_and_keep_all_scientific_gates_false(
    tmp_path,
    monkeypatch,
    failure_stage,
):
    config = {
        "run": {"name": "cpu_setup_failure"},
        "model": {"id": "Qwen/Qwen3.5-27B", "layer": 55},
        "generation": {"do_sample": False, "seeds": [42], "max_new_tokens": 64},
        "probe": {"cohort_path": "cases.json", "evaluation_role": sensitivity.ROLE},
        "sae": {"feature_bank_path": "bank.json"},
        "sensitivity": {
            "fd_steps": list(sensitivity.FD_STEPS),
            "fd_feature_ids": list(sensitivity.FD_FEATURE_IDS),
            "random_seeds": list(sensitivity.RANDOM_SEEDS),
        },
    }
    asset = {
        "evaluation_role": sensitivity.ROLE,
        "cases": [{"case_id": f"cpu_case_{index}"} for index in range(4)],
        "tolerances": sensitivity.TOLERANCES,
    }
    feature_ids = [*sensitivity.FD_FEATURE_IDS, *range(21)]
    bank = {"selections": {"cat24": {"members": [{"feature_id": fid} for fid in feature_ids]}}}
    (tmp_path / "cases.json").write_text(json.dumps(asset))
    (tmp_path / "bank.json").write_text(json.dumps(bank))
    monkeypatch.setattr(sensitivity, "ROOT", tmp_path)
    monkeypatch.setattr(sensitivity, "load_toml", lambda _: config)
    monkeypatch.setattr(sensitivity, "validate_provenance_assets", lambda *args: {})
    monkeypatch.setattr(sensitivity.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sensitivity, "clear_device_cache", lambda: None)

    def fail():
        raise AttributeError("'SafeBackend' object has no attribute 'chunk_function'")

    class SetupModel:
        generation_config = SimpleNamespace(eos_token_id=99)

        def eval(self):
            if failure_stage == "freezing":
                fail()

        def requires_grad_(self, value):
            assert value is False

        def parameters(self):
            return []

    def loader(*args, **kwargs):
        if failure_stage == "model_load":
            fail()
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 98)
        return SetupModel(), tokenizer

    def head(model):
        if failure_stage == "fp32_head":
            fail()
        return {"applied": True}

    def backend(model):
        if failure_stage == "backend_metadata":
            fail()
        return {}

    monkeypatch.setattr(sensitivity, "load_qwen_text_generation_model", loader)
    monkeypatch.setattr(sensitivity, "use_fp32_output_head", head)
    monkeypatch.setattr(sensitivity, "runtime_backend", backend)
    destination = sensitivity.run(tmp_path / "unused_config.toml", tmp_path / "outputs")
    status = json.loads((destination / "gradient_status.json").read_bytes())
    summary = json.loads((destination / "summary.json").read_bytes())
    assert status["status"] == "technical_failure"
    assert status["failed_stage"] == failure_stage
    assert status["backward_calls"] == 0
    assert summary["technical_gate"] is False
    assert summary["path_gate"] is False
    assert summary["identity_gate"] is False
    assert summary["finite_difference_gate"] is False
    assert summary["n_baselines"] == summary["n_interventions"] == 0
    if failure_stage != "terminal_validation":
        assert status["safe_exception"] == {
            "reason_code": "attribute_missing",
            "object_class": "SafeBackend",
            "attribute_name": "chunk_function",
        }


@pytest.mark.parametrize("message,reason", [
    ("mat1 and mat2 must have the same dtype, but got Float and BFloat16", "dtype_mismatch"),
    ("expected scalar type Half but found Float", "dtype_mismatch"),
    ("Inplace update to inference tensor outside InferenceMode is not allowed."
     "You can make a clone to get a normal tensor before doing inplace update."
     "See https://github.com/pytorch/rfcs/pull/17 for more details.", "inference_tensor_inplace"),
    ("Inference tensors cannot be saved for backward. To work around you can make a clone "
     "to get a normal tensor and use it in autograd.", "inference_tensor_backward"),
    ("mat1 and mat2 must have the same dtype, but got Float and BFloat16 secret",
     "runtime_error_message_redacted"),
    ("expected scalar type token but found secret", "runtime_error_message_redacted"),
    ("cache contains secret https://credential.invalid", "runtime_error_message_redacted"),
])
def test_runtime_classification_only_accepts_exact_known_fixed_grammar(message, reason):
    assert sensitivity.safe_failure_details(RuntimeError(message)) == {"reason_code": reason}


def test_source_traceback_keeps_only_last20_safe_python_frames_without_paths_or_locals():
    previous = None
    # Fake traceback objects avoid dynamic compilation or reading any real locals.
    for index in reversed(range(25)):
        previous = SimpleNamespace(
            tb_next=previous, tb_lineno=index + 10,
            tb_frame=SimpleNamespace(
                f_code=SimpleNamespace(co_filename=f"C:\\private\\frame_{index}.py",
                                       co_name="safe_function"),
                f_locals={"credential": "NEVER_OUTPUT"}),
        )
    frames = sensitivity.safe_source_traceback(SimpleNamespace(__traceback__=previous))
    assert len(frames) == 20
    assert frames[0] == {"filename": "frame_5.py", "function": "safe_function", "lineno": 15}
    assert frames[-1]["filename"] == "frame_24.py"
    assert all(set(frame) == {"filename", "function", "lineno"} for frame in frames)
    assert "private" not in json.dumps(frames) and "NEVER_OUTPUT" not in json.dumps(frames)


@pytest.mark.parametrize("filename,function,line", [
    ("/secret/path/<string>", "safe", 1), ("/secret/unsafe-name.py", "safe", 1),
    ("/secret/file.txt", "safe", 1), ("/secret/비밀.py", "safe", 1),
    ("/secret/file.py", "<module>", 1), ("/secret/file.py", "unsafe-name", 1),
    ("/secret/file.py", "safe", True), ("/secret/file.py", "safe", 0),
])
def test_source_traceback_rejects_unsafe_metadata(filename, function, line):
    traceback = SimpleNamespace(tb_next=None, tb_lineno=line,
                                tb_frame=SimpleNamespace(f_code=SimpleNamespace(
                                    co_filename=filename, co_name=function)))
    assert sensitivity.safe_source_traceback(SimpleNamespace(__traceback__=traceback)) == []


def test_real_toy_exception_traceback_has_no_exception_message_or_absolute_path(toy, prefix):
    toy.raise_after_source = True
    try:
        branch(toy, prefix, [1, 6], gradient=True)
    except RuntimeError as error:
        frames = sensitivity.safe_source_traceback(error)
    assert frames
    assert any(row["function"] == "forward" for row in frames)
    assert "synthetic downstream" not in json.dumps(frames)
    assert all("/" not in row["filename"] and "\\" not in row["filename"] for row in frames)
    assert not toy.layers[0]._forward_hooks


@pytest.mark.parametrize("failure_stage", [
    "true_output_gradient", "direct_no_hook", "zero_identity", "sequential_cache",
    "uncached_prefill", "path_validation",
])
def test_cpu_micro_model_reports_exact_post_gradient_failure_stage_without_relaxing_gates(
        tmp_path, monkeypatch, failure_stage):
    from experiments.jobs import free_generation_sae_falsification as numeric
    from mindscopex_analysis import generation_patching

    model = CausalToy(dtype=torch.float32)
    model.generation_config = SimpleNamespace(eos_token_id=[7])
    model.get_input_embeddings = lambda: model.embedding
    original_forward = model.forward
    original_branch = sensitivity.branch_score
    prefix = {"input_ids": torch.tensor([[1, 4, 2]]), "attention_mask": torch.ones(1, 3)}
    with torch.no_grad():
        state = model.layers[0](model.embedding(prefix["input_ids"]))[0, -1].clone()
    member_ids = [*sensitivity.FD_FEATURE_IDS, *range(21)]
    direction = torch.tensor([1.0, 0.0, 0.0])
    cases = [{"case_id": f"cpu_known_case_{index}", "condition": "trap", "prompt": "frozen",
              "correct_answer": "0", "lure_answer": "50", "source_raw_text": "0",
              "source_prompt_token_ids": [1, 4, 2], "source_residual": state.tolist()}
             for index in range(4)]
    config = {
        "run": {"name": "cpu_stage_diagnostic"},
        "model": {"id": "Qwen/Qwen3.5-27B", "layer": 55},
        "generation": {"do_sample": False, "seeds": [42], "max_new_tokens": 64,
                       "system_prompt": "frozen"},
        "probe": {"cohort_path": "cases.json", "evaluation_role": sensitivity.ROLE},
        "sae": {"repo_id": "cpu_fake_sae", "feature_bank_path": "bank.json"},
        "sensitivity": {"fd_steps": list(sensitivity.FD_STEPS),
                        "fd_feature_ids": list(sensitivity.FD_FEATURE_IDS),
                        "random_seeds": list(sensitivity.RANDOM_SEEDS)},
    }
    asset = {"evaluation_role": sensitivity.ROLE, "cases": cases,
             "tolerances": sensitivity.TOLERANCES,
             "decoder_sha256": {str(fid): sensitivity.tensor_sha256(direction)
                                for fid in member_ids}}
    bank = {"selections": {"cat24": {"members": [{"feature_id": fid} for fid in member_ids]}}}
    (tmp_path / "cases.json").write_text(json.dumps(asset))
    (tmp_path / "bank.json").write_text(json.dumps(bank))
    monkeypatch.setattr(sensitivity, "ROOT", tmp_path)
    monkeypatch.setattr(sensitivity, "load_toml", lambda _: config)
    monkeypatch.setattr(sensitivity, "validate_provenance_assets", lambda *args: {})
    monkeypatch.setattr(sensitivity.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sensitivity, "clear_device_cache", lambda: None)
    monkeypatch.setattr(sensitivity, "load_qwen_text_generation_model", lambda *a, **k: (
        model, SimpleNamespace(convert_tokens_to_ids=lambda _: 7,
                               encode=lambda text, **k: [1] if text == "0" else [3, 1])))
    monkeypatch.setattr(sensitivity, "use_fp32_output_head", lambda _: {"applied": True})
    monkeypatch.setattr(sensitivity, "find_output_head", lambda _: ("head", model.head))
    monkeypatch.setattr(sensitivity, "runtime_backend", lambda _: {})
    monkeypatch.setattr(sensitivity, "prepare_qwen_inputs", lambda *a, **k: prefix)
    monkeypatch.setattr(sensitivity, "answer_token_ids", lambda _, answer, stop: (
        [1, stop] if answer == "0" else [3, 1, stop]))
    monkeypatch.setattr(sensitivity, "get_module", lambda m, _: m.layers[0])
    monkeypatch.setattr(generation_patching, "get_module", lambda m, _: m.layers[0])

    class ToyDecoder:
        def __getitem__(self, key):
            return direction.clone()

    monkeypatch.setattr(sensitivity, "load_qwen_scope_sae", lambda *a, **k: (
        SimpleNamespace(W_dec=ToyDecoder())))
    monkeypatch.setattr(sensitivity, "encode_qwen_scope_topk", lambda states, _: (
        torch.ones(4, 24), torch.tensor([member_ids] * 4)))
    monkeypatch.setattr(numeric, "numeric_response_row", lambda response: response)

    def generate(_model, _tokenizer, case, **kwargs):
        assert kwargs["do_sample"] is False and kwargs["seed"] == 42
        with torch.inference_mode():
            original_forward(**prefix, use_cache=False, past_key_values=None,
                             logits_to_keep=torch.tensor([2]))
        return {"case_id": case.case_id, "raw_text": "0", "answer_label": "correct",
                "hit_max_tokens": False, "reasoning_tokens": 0}

    monkeypatch.setattr(sensitivity, "generate_qwen_text_response", generate)

    def fail():
        raise RuntimeError("opaque failure containing private credential")

    def branch_with_failure(*args, **kwargs):
        if ((failure_stage == "true_output_gradient" and kwargs.get("gradient"))
                or (failure_stage == "direct_no_hook" and kwargs.get("hook") is False)
                or (failure_stage == "zero_identity" and not kwargs.get("gradient")
                    and kwargs.get("hook", True))):
            fail()
        return original_branch(*args, **kwargs)

    def cached(_model, inputs, answer):
        if failure_stage == "sequential_cache":
            fail()
        # This test exercises diagnostic control flow, not cache numerical validity.
        score = original_branch(_model, inputs, answer, layer=55, hook=False)["score"]
        first = original_forward(**inputs, use_cache=False, past_key_values=None,
                                 logits_to_keep=torch.tensor([2])).logits[0, -1]
        if failure_stage == "path_validation":
            monkeypatch.setattr(sensitivity, "max", lambda *a, **k: fail(), raising=False)
        return score, first

    def forward_with_failure(**kwargs):
        if type(kwargs["logits_to_keep"]) is int:
            if failure_stage == "uncached_prefill":
                fail()
            kwargs["logits_to_keep"] = torch.tensor([2])
        return original_forward(**kwargs)

    monkeypatch.setattr(sensitivity, "branch_score", branch_with_failure)
    monkeypatch.setattr(sensitivity, "cached_sequence_score", cached)
    monkeypatch.setattr(model, "forward", forward_with_failure)
    destination = sensitivity.run(tmp_path / "unused.toml", tmp_path / "outputs")
    status = json.loads((destination / "gradient_status.json").read_bytes())
    summary = json.loads((destination / "summary.json").read_bytes())
    assert status["failed_stage"] == failure_stage
    assert status["exception_type"] == "RuntimeError"
    assert status["safe_exception"] == {"reason_code": "runtime_error_message_redacted"}
    assert status["exception_message_sha256"] == hashlib.sha256(
        b"opaque failure containing private credential").hexdigest()
    assert status["source_traceback"]
    assert "private credential" not in json.dumps(status)
    assert summary["n_baselines"] == 4 and summary["n_interventions"] == 0
    assert summary["backward_calls"] == (0 if failure_stage == "true_output_gradient" else 2)
    for name in ("technical_gate", "attribution_validated", "finite_difference_gate",
                 "path_gate", "identity_gate"):
        assert summary[name] is False
    assert sensitivity.parameter_gradients_absent(model)
    assert not model.layers[0]._forward_hooks


class SequentialCacheToy(CausalToy):
    """Tiny causal model exposing the verified 5.18 generation helper protocol."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(is_encoder_decoder=False)
        self.cache_events = []
        self.prepared_records = []
        self.cached_forward_ids = []

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        self.cache_events.append("initial_positions")
        mask = model_kwargs["attention_mask"]
        positions = mask.long().cumsum(-1) - 1
        positions.masked_fill_(mask == 0, 0)
        return positions.unsqueeze(0).expand(4, -1, -1).clone()

    def prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=None, past_key_values=None,
        attention_mask=None, is_first_iteration=False, **kwargs,
    ):
        self.cache_events.append("prepare_prefill" if is_first_iteration else "prepare_decode")
        current = (input_ids if next_sequence_length is None else
                   input_ids[:, -next_sequence_length:])
        positions = kwargs["position_ids"][..., -current.shape[1]:].clone()
        result = {"input_ids": current.clone(), "attention_mask": attention_mask,
                  "past_key_values": past_key_values, "position_ids": positions,
                  "use_cache": kwargs["use_cache"], "logits_to_keep": kwargs["logits_to_keep"]}
        for key in ("token_type_ids", "mm_token_type_ids"):
            if key in kwargs:
                result[key] = kwargs[key][..., -current.shape[1]:].clone()
        self.prepared_records.append({
            "full_history_length": input_ids.shape[1], "current_tokens": current.shape[1],
            "mask": attention_mask.clone(), "position_ids": positions.clone(),
            "past": past_key_values, "prefill": is_first_iteration,
        })
        return result

    def _update_model_kwargs_for_generation(
        self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1,
    ):
        assert is_encoder_decoder is False and num_new_tokens == 1
        self.cache_events.append("update_kwargs")
        model_kwargs["past_key_values"] = outputs.past_key_values
        mask, positions = model_kwargs["attention_mask"], model_kwargs["position_ids"]
        model_kwargs["attention_mask"] = torch.cat((mask, mask.new_ones((1, 1))), dim=-1)
        model_kwargs["position_ids"] = torch.cat((positions, positions[..., -1:] + 1), dim=-1)
        for key in ("token_type_ids", "mm_token_type_ids"):
            if key in model_kwargs:
                values = model_kwargs[key]
                extra = values[..., -1:] if key == "token_type_ids" else values.new_zeros((1, 1))
                model_kwargs[key] = torch.cat((values, extra), dim=-1)
        return model_kwargs

    def forward(
        self, input_ids, *, attention_mask, position_ids, use_cache,
        past_key_values, logits_to_keep, token_type_ids=None, mm_token_type_ids=None,
    ):
        assert torch.is_grad_enabled() is False and use_cache is True and logits_to_keep == 1
        self.cache_events.append("forward")
        self.cached_forward_ids.append(input_ids.clone())
        complete = (input_ids if past_key_values is None else
                    torch.cat((past_key_values.token_ids, input_ids), dim=-1))
        assert attention_mask.shape == complete.shape
        assert position_ids.shape[-1] == input_ids.shape[-1]
        actual = CausalToy.forward(
            self, complete, use_cache=False, past_key_values=None,
            logits_to_keep=torch.tensor([complete.shape[-1] - 1]),
        )
        actual.past_key_values = SimpleNamespace(token_ids=complete.clone())
        return actual


@pytest.mark.parametrize("answer", [[6], [3, 6], [3, 1, 6]])
def test_sequential_cache_teacher_forcing_matches_full_causal_score_and_scores_stop(prefix, answer):
    model = SequentialCacheToy()
    unmodified = {key: value.clone() for key, value in prefix.items()}
    expected = branch(CausalToy(), prefix, answer, hook=False)["score"]
    score, first = sensitivity.cached_sequence_score(model, prefix, answer)
    # Float32 vector reduction versus a sum of individual float32 token scores.
    assert score == pytest.approx(expected, abs=1e-6)
    assert first.shape == (8,) and first.dtype == torch.float32 and first.device.type == "cpu"
    assert len(model.cached_forward_ids) == len(answer)
    assert torch.equal(model.cached_forward_ids[0], prefix["input_ids"])
    assert [tensor.tolist() for tensor in model.cached_forward_ids[1:]] == [
        [[token]] for token in answer[:-1]
    ]
    for key in prefix:
        assert torch.equal(prefix[key], unmodified[key])
    assert sensitivity.parameter_gradients_absent(model)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert not model.layers[0]._forward_hooks
    if len(answer) > 1:
        without_stop = sensitivity.cached_sequence_score(
            SequentialCacheToy(), prefix, answer[:-1]
        )[0]
        assert score < without_stop


def test_sequential_cache_initial_positions_and_127_full_mask_are_correctly_sliced():
    model = SequentialCacheToy()
    prefix = {"input_ids": torch.ones((1, 126), dtype=torch.long),
              "attention_mask": torch.ones((1, 126), dtype=torch.long)}
    sensitivity.cached_sequence_score(model, prefix, [3, 1, 6])
    assert model.cache_events == [
        "initial_positions", "prepare_prefill", "forward", "update_kwargs", "prepare_decode",
        "forward", "update_kwargs", "prepare_decode", "forward",
    ]
    initial, second, third = model.prepared_records
    assert initial["position_ids"].shape == (4, 1, 126)
    assert second["mask"].shape == (1, 127) and second["position_ids"].shape == (4, 1, 1)
    assert third["mask"].shape == (1, 128) and third["position_ids"].shape == (4, 1, 1)
    assert second["position_ids"].flatten().tolist() == [126] * 4
    assert third["position_ids"].flatten().tolist() == [127] * 4
    assert second["past"] is not None and third["past"] is not None


def test_official_partial_rotary_shape_failure_matches_actual_127_token_error_hash():
    # The audited v5.18.0 source bytes have SHA d0c8561d...; this reproduces only
    # its partial-rotation/broadcast/cat mechanism, without HF imports or a model.
    query = torch.zeros((1, 2, 1, 256))
    cosine, sine = torch.ones((1, 127, 64)), torch.zeros((1, 127, 64))
    rotary, untouched = query[..., :64], query[..., 64:]
    rotated = torch.cat((-rotary[..., 32:], rotary[..., :32]), dim=-1)
    broadcast = rotary * cosine.unsqueeze(1) + rotated * sine.unsqueeze(1)
    assert broadcast.shape == (1, 2, 127, 64) and untouched.shape == (1, 2, 1, 192)
    with pytest.raises(RuntimeError) as captured:
        torch.cat((broadcast, untouched), dim=-1)
    assert hashlib.sha256(str(captured.value).encode()).hexdigest() == (
        "0227dc0dd897d33514340acd5b6f9bbc38068d0c8b70352868b94ac391f715f5"
    )
    corrected = rotary * cosine[:, -1:].unsqueeze(1) + rotated * sine[:, -1:].unsqueeze(1)
    assert torch.cat((corrected, untouched), dim=-1).shape == query.shape


def test_sequential_cache_preserves_caller_tensors_even_when_helper_mutates_its_kwargs(prefix):
    model = SequentialCacheToy()
    frozen = {key: value.clone() for key, value in prefix.items()}
    original = model.prepare_inputs_for_generation

    def mutating(input_ids, next_sequence_length=None, past_key_values=None,
                 attention_mask=None, is_first_iteration=False, **kwargs):
        attention_mask.zero_()
        kwargs["position_ids"].zero_()
        return original(input_ids, next_sequence_length, past_key_values, attention_mask,
                        is_first_iteration, **kwargs)

    model.prepare_inputs_for_generation = mutating
    with pytest.raises(ValueError, match="token/position/mask identity"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])
    assert not model.cached_forward_ids
    for key in prefix:
        assert torch.equal(prefix[key], frozen[key])


@pytest.mark.parametrize("answer", [[], [True], [-1], ["6"], None])
def test_sequential_cache_rejects_empty_or_malformed_answer_before_scoring(prefix, answer):
    model = SequentialCacheToy()
    with pytest.raises(ValueError, match="nonempty text prefix"):
        sensitivity.cached_sequence_score(model, prefix, answer)
    assert not model.cache_events


@pytest.mark.parametrize("name", ["prepare_inputs_for_generation",
                                 "_prepare_position_ids_for_generation",
                                 "_update_model_kwargs_for_generation"])
def test_sequential_cache_missing_generation_helper_is_not_an_unsafe_fallback(prefix, name):
    model = SequentialCacheToy()
    setattr(model, name, None)
    with pytest.raises(ValueError, match="Unsupported sequential-cache"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])
    assert not model.cache_events


def test_sequential_cache_legacy_preparation_signature_fails_closed(prefix):
    model = SequentialCacheToy()

    def legacy(input_ids, past_key_values=None, attention_mask=None, **kwargs):
        pytest.fail("Unsupported legacy preparation must not be invoked")

    model.prepare_inputs_for_generation = legacy
    with pytest.raises(ValueError, match="preparation signature"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])


@pytest.mark.parametrize("version", ["5.17.0", "5.19.0", "5.18.0.dev0", None])
def test_sequential_cache_real_transformers_versions_are_explicitly_supported_only(
    monkeypatch, prefix, version,
):
    class TransformerLikeToy(SequentialCacheToy):
        __module__ = "transformers.synthetic_cpu_test"

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__=version))
    model = TransformerLikeToy()
    with pytest.raises(ValueError, match="Transformers version"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])
    assert not model.cache_events


def test_sequential_cache_returned_cache_is_mandatory_for_continuation(prefix):
    model = SequentialCacheToy()
    original = model._update_model_kwargs_for_generation

    def lose_cache(*args, **kwargs):
        updated = original(*args, **kwargs)
        updated["past_key_values"] = None
        return updated

    model._update_model_kwargs_for_generation = lose_cache
    with pytest.raises(ValueError, match="actual cache"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])
    assert len(model.cached_forward_ids) == 1


@pytest.mark.parametrize("breakage", ["unsliced_positions", "shortened_mask", "none_inputs"])
def test_sequential_cache_invalid_preparation_fails_before_decode(prefix, breakage):
    model = SequentialCacheToy()
    original = model.prepare_inputs_for_generation

    def broken(input_ids, next_sequence_length=None, past_key_values=None,
               attention_mask=None, is_first_iteration=False, **kwargs):
        result = original(input_ids, next_sequence_length, past_key_values, attention_mask,
                          is_first_iteration, **kwargs)
        if not is_first_iteration:
            if breakage == "unsliced_positions":
                result["position_ids"] = kwargs["position_ids"]
            elif breakage == "shortened_mask":
                result["attention_mask"] = attention_mask[:, -1:]
            else:
                return None
        return result

    model.prepare_inputs_for_generation = broken
    with pytest.raises(ValueError, match="Prepared sequential-cache"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])
    assert len(model.cached_forward_ids) == 1


def test_sequential_cache_nonfinite_logits_do_not_produce_a_passing_score(prefix):
    model = SequentialCacheToy()
    original = model.forward

    def broken(**kwargs):
        output = original(**kwargs)
        output.logits.fill_(float("nan"))
        return output

    model.forward = broken
    with pytest.raises(ValueError, match="nonfinite answer logits"):
        sensitivity.cached_sequence_score(model, prefix, [3, 6])


def test_sequential_cache_no_chat_templating_and_preserves_multimodal_text_metadata(prefix):
    model = SequentialCacheToy()
    inputs = {**prefix, "mm_token_type_ids": torch.zeros_like(prefix["input_ids"])}
    before = {key: value.clone() for key, value in inputs.items()}
    score, _ = sensitivity.cached_sequence_score(model, inputs, [3, 1, 6])
    assert torch.isfinite(torch.tensor(score))
    assert torch.equal(model.cached_forward_ids[0], inputs["input_ids"])
    for key in inputs:
        assert torch.equal(inputs[key], before[key])
