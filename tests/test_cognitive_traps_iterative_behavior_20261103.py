from __future__ import annotations

import pytest
import torch

from experiments.jobs import cognitive_traps_iterative_behavior_20261103 as worker


def valid_config():
    return {"generation_policy": worker.POLICY_ID, "model_id": worker.MODEL_ID,
            "model_revision": worker.MODEL_REVISION, "modes": [False],
            "max_new_tokens_off": 64, "model_dtype": "float16", "attn_implementation": "sdpa"}


def test_config_requires_independent_native_off_and_exact_model():
    worker.validate_config(valid_config())


@pytest.mark.parametrize("change", [
    {"modes": [True]}, {"modes": [0]}, {"max_new_tokens_off": 64.0},
    {"generation_policy": "different"}, {"model_id": "Qwen/Qwen3.5-9B"},
    {"model_dtype": "bfloat16"}, {"attn_implementation": "eager"},
])
def test_foreign_policy_or_ambiguous_types_are_rejected(change):
    with pytest.raises(ValueError):
        worker.validate_config(valid_config() | change)


def test_records_all_four_scores_without_renormalizing_over_only_the_choices():
    scores = torch.full((1, 40), -5.0)
    scores[0, 32:36] = torch.tensor([4.0, 3.0, 2.0, 1.0])
    result = worker.first_step_scores((scores,), [32, 0], worker.LABEL_IDS)
    assert result["choice_scores"] == {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    assert result["full_vocab_argmax_id"] == result["first_generated_token_id"] == 32
    assert result["full_vocab_logsumexp"] == float(torch.logsumexp(scores[0], 0))
    assert result["choice_logprobs"]["A"] - result["choice_logprobs"]["B"] == 1
    assert result["full_vocabulary_vector_saved"] is False


def test_generated_argmax_must_agree_with_saved_scores():
    scores = torch.zeros((1, 40))
    scores[0, 32] = 1
    with pytest.raises(ValueError, match="disagrees"):
        worker.first_step_scores((scores,), [33], worker.LABEL_IDS)


@pytest.mark.parametrize("bad", ["empty", "batch_two", "nonfinite_label", "infinite_other"])
def test_unusable_score_tensors_are_not_silently_used_for_parent_selection(bad):
    scores = torch.zeros((1, 40))
    scores[0, 32] = 1
    if bad == "empty":
        supplied = ()
    elif bad == "batch_two":
        supplied = (scores.expand(2, -1),)
    elif bad == "nonfinite_label":
        scores[0, 35] = -torch.inf
        supplied = (scores,)
    else:
        scores[0, 1] = torch.inf
        supplied = (scores,)
    with pytest.raises(ValueError):
        worker.first_step_scores(supplied, [32], worker.LABEL_IDS)


def test_frozen_parent_source_is_preserved():
    parent = worker.load_parent()
    assert parent.MODEL_ID == worker.MODEL_ID
    assert parent.SCORING_PROTOCOL == "strict_visible_final_non_think_special_ids_removed_v2"
