"""Policy boundary and provenance checks, without a language model download."""

from __future__ import annotations

import copy

import pytest

from experiments.jobs import cognitive_traps_budget_close_20261103 as worker


def run(first, final=(8, 0), **overrides):
    calls = []

    def generate(prefix, budget, stop):
        calls.append((copy.deepcopy(prefix), budget, copy.deepcopy(stop)))
        return list(first if len(calls) == 1 else final)

    kwargs = dict(prompt_ids=[100, 101], reasoning_budget=3, final_budget=4,
                  close_ids=[7], insertion_ids=[5, 7, 6], eos_ids=[0, 9], generate=generate)
    kwargs.update(overrides)
    result = worker.budget_close_generate(**kwargs)
    return result, calls


def test_cap_inserts_close_preserves_ids_and_gives_separate_final_budget():
    result, calls = run([1, 2, 3])
    assert calls == [([100, 101], 3, [7]), ([100, 101, 1, 2, 3, 5, 7, 6], 4, None)]
    assert result["forced_close"] and result["close_origin"] == "budget_forced"
    assert result["model_generated_ids"] == [1, 2, 3, 8, 0]
    assert result["continuation_ids"] == [1, 2, 3, 5, 7, 6, 8, 0]
    assert result["model_generated_tokens"] == 5 and result["injected_tokens"] == 3
    assert result["eos_terminated"] and not result["final_budget_exhausted"]
    assert [(s["start"], s["end_exclusive"], s["source"]) for s in
            result["continuation_segments"]] == [(2, 5, "model"), (5, 8, "injected"),
                                                (8, 10, "model")]


@pytest.mark.parametrize("first", [[1, 7], [1, 2, 7]])
def test_natural_close_before_or_at_cap_is_not_duplicated(first):
    result, calls = run(first)
    assert result["close_origin"] == "natural" and not result["forced_close"]
    assert result["injected_ids"] == []
    assert calls[1][0] == [100, 101] + first
    assert result["reasoning_budget_hit"] == (len(first) == 3)


@pytest.mark.parametrize("first", [[1, 0], [1, 2, 9]])
def test_native_eos_in_reasoning_does_not_trigger_insertion_or_final(first):
    result, calls = run(first)
    assert result["close_origin"] == "missing_close_at_eos"
    assert not result["forced_close"] and len(calls) == 1
    assert result["phase2_prompt_ids_sha256"] is None


def test_final_cap_is_distinct_from_successful_reasoning_budget_closure():
    result, _ = run([1, 2, 3], [4, 4, 4, 8])
    assert result["forced_close"] and result["final_budget_exhausted"]
    assert result["finish_reason"] == "final_length" and not result["eos_terminated"]


def test_eos_at_final_cap_is_a_completed_response():
    result, _ = run([1, 7], [4, 4, 8, 9])
    assert result["eos_terminated"] and not result["final_budget_exhausted"]


def test_multi_id_close_is_supported_and_prefix_input_not_mutated():
    prefix = [100, 101]
    result, _ = run([1, 7, 8], prompt_ids=prefix, close_ids=[7, 8],
                    insertion_ids=[5, 7, 8, 6])
    assert result["close_origin"] == "natural" and prefix == [100, 101]


@pytest.mark.parametrize("first", [[], [1, 2, 3, 4], [1], [7, 1], [7, 7], [0, 1]])
def test_backend_boundary_contract_fails_closed(first):
    with pytest.raises(ValueError):
        run(first)


@pytest.mark.parametrize("kwargs", [
    {"reasoning_budget": True}, {"reasoning_budget": 0}, {"final_budget": -1},
    {"close_ids": []}, {"eos_ids": []}, {"close_ids": [0]},
    {"insertion_ids": [5, 7, 7]}, {"insertion_ids": [0, 7]},
])
def test_bad_budget_or_marker_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        run([1, 2, 3], **kwargs)


def test_native_incomplete_reasoning_cannot_be_scored_as_a_visible_answer():
    parent = worker.load_parent()
    case = {"correct_answer": "A", "lure_answer": "B"}
    assert parent.score_completion(case, "A", initial_thinking=True,
                                   truncated=False) == ("format_error", None)
    assert parent.score_completion(case, "A\n</think>\n\nB", initial_thinking=True,
                                   truncated=False) == ("lure", "B")
    assert parent.score_completion(case, "B\n</think>\n\nA", initial_thinking=True,
                                   truncated=True) == ("truncated", "A")


def test_adapter_requires_explicit_policy_and_exact_existing_model_pin():
    good = {"generation_policy": worker.POLICY_ID, "model_id": worker.MODEL_ID,
            "model_revision": worker.MODEL_REVISION, "reasoning_budget": 2048,
            "final_budget": 64}
    worker.validate_config(good)
    for change in ({"generation_policy": "native"}, {"model_id": "Qwen/Qwen3.5-9B"},
                   {"reasoning_budget": False}, {"insertion_text": "</think>A"}):
        with pytest.raises(ValueError):
            worker.validate_config(good | change)


def test_torch_adapter_stops_at_generated_close_and_returns_only_new_ids():
    from types import SimpleNamespace

    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            prefix = kwargs["input_ids"]
            criteria = kwargs.get("stopping_criteria")
            if criteria:
                assert not criteria(prefix, None).item()
                one = torch.cat((prefix, torch.tensor([[7]])), dim=1)
                assert criteria(one, None).item()
                return one
            return torch.cat((prefix, torch.tensor([[8, 0]])), dim=1)

    model = Model()
    generate = worker.model_generator(
        model, SimpleNamespace(pad_token_id=0, eos_token_id=9), [0, 9]
    )
    result = worker.budget_close_generate(
        [100, 7], reasoning_budget=3, final_budget=4, close_ids=[7],
        insertion_ids=[5, 7, 6], eos_ids=[0, 9], generate=generate,
    )
    assert result["close_origin"] == "natural"
    assert model.calls[1]["input_ids"].tolist() == [[100, 7, 7]]
    assert all(c["do_sample"] is False and c["pad_token_id"] == 0 for c in model.calls)
