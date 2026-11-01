"""Small local CPU fixtures only: no download, GPU, model or real-result claims."""

import json

import pytest
import torch

from scripts import audit_qwen_scope_encoder_20261101 as audit


def tensors():
    return {
        "W_enc": torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]),
        "W_dec": torch.tensor([[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]]),
        "b_enc": torch.zeros(4),
        "b_dec": torch.tensor([3.0, 0.0]),
    }


def test_three_algorithms_really_differ_and_do_not_mutate_inputs():
    t = tensors()
    sae = audit.checkpoint_sae(t, 2)
    h = torch.tensor([[1.0, 2.0]])
    before = {k: v.clone() for k, v in t.items()}
    official_v, official_i = audit.encode_variant(h, sae, "official_app")
    legacy_v, legacy_i = audit.encode_variant(h, sae, "legacy_centered_absolute")
    assert official_i.tolist() == [[1, 0]]
    assert official_v.tolist() == [[2.0, 1.0]]
    assert legacy_i.tolist() == [[0, 1]]
    assert legacy_v.tolist() == [[-2.0, 2.0]]
    assert torch.equal(h, torch.tensor([[1.0, 2.0]]))
    assert all(torch.equal(before[k], t[k]) for k in t)


def test_published_transposed_encoder_stride_needs_no_full_weight_copy():
    t = tensors()
    t["W_enc"] = t["W_enc"].T.contiguous().T
    assert t["W_enc"].stride() == (1, 4)
    assert not t["W_enc"].is_contiguous()
    sae = audit.checkpoint_sae(t, 2)
    assert sae.W_enc.data_ptr() == t["W_enc"].data_ptr()
    report = audit.audit_states([torch.tensor([1.0, 2.0])], sae)
    assert report["states"] == 1
    t["W_enc"][3, 1] = float("nan")
    with pytest.raises(ValueError, match="finite_checkpoint"):
        audit.checkpoint_sae(t, 2)


def test_zero_fillers_and_negative_modelcard_coefficients_are_not_pooled():
    t = tensors()
    t["b_dec"].zero_()
    t["b_enc"].fill_(-10.0)
    sae = audit.checkpoint_sae(t, 2)
    r = audit.audit_states([torch.zeros(2)], sae, chunk_size=1)
    official = r["metrics"]["official_app"]
    assert official["active_nonzero_count_mean"] == 0
    assert official["negative_fraction_of_nonzero_coefficients"] is None
    assert official["normalized_MSE_original_energy"] is None
    assert official["explained_original_energy"] is None
    assert official["dataset_centered_FVU"] is None
    assert official["mean_row_cosine"] is None
    assert r["metrics"]["model_card_value_topk"]["negative_fraction_of_nonzero_coefficients"] == 1
    overlap = r["active_feature_overlap_against_official"]["model_card_value_topk"]
    assert overlap["micro_active_set_Jaccard"] == 0
    assert overlap["micro_official_active_recall"] is None
    json.dumps(r, allow_nan=False)


def test_original_energy_and_dataset_centered_fvu_have_different_denominators():
    t = tensors()
    t["b_dec"].zero_()
    sae = audit.checkpoint_sae(t, 1)
    rows = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    r = audit.audit_states(rows, sae, chunk_size=1)
    m = r["metrics"]["official_app"]
    assert r["original_energy_sum"] == 30
    assert r["dataset_centered_energy_sum"] == 4
    assert m["squared_error_sum"] == 10
    assert m["normalized_MSE_original_energy"] == pytest.approx(10 / 30)
    assert m["explained_original_energy"] == pytest.approx(1 - 10 / 30)
    assert m["dataset_centered_FVU"] == 2.5
    assert r["causal_effect_verified"] is False
    assert r["semantic_identity_verified"] is False


def test_nested_saved_states_are_explicit_and_missing_rows_are_rejected():
    payload = {"a": {20: {"last_prefill": torch.tensor([1.0, 2.0])}}}
    assert len(audit.state_rows(payload, layer=20)) == 1
    with pytest.raises(ValueError, match="require_layer"):
        audit.state_rows(payload)
    with pytest.raises(ValueError, match="region_missing"):
        audit.state_rows(payload, layer=19)
    with pytest.raises(ValueError, match="ambiguous"):
        audit.state_rows({"a": {20: {}, "20": {}}}, layer=20)


@pytest.mark.parametrize("chunk", [0, 33, True, 1.5])
def test_chunk_cap_is_strict(chunk):
    with pytest.raises(ValueError, match="chunk_size"):
        audit.audit_states([torch.ones(2)], audit.checkpoint_sae(tensors(), 2), chunk_size=chunk)


def test_actual_chunks_never_exceed_32_and_metrics_are_chunk_invariant(monkeypatch):
    sae = audit.checkpoint_sae(tensors(), 2)
    rows = [torch.tensor([float(i), 1.0]) for i in range(67)]
    real = audit.encode_qwen_scope_official_topk
    batches = []

    def tracked(hidden, checkpoint):
        batches.append(len(hidden))
        return real(hidden, checkpoint)

    monkeypatch.setattr(audit, "encode_qwen_scope_official_topk", tracked)
    a = audit.audit_states(rows, sae, chunk_size=32)
    b = audit.audit_states(rows, sae, chunk_size=1)
    assert batches[:3] == [32, 32, 3]
    assert max(batches) <= 32
    assert a["metrics"] == b["metrics"]
    assert (
        a["active_feature_overlap_against_official"] == b["active_feature_overlap_against_official"]
    )


def test_checkpoint_and_states_load_once_and_cli_never_overwrites(tmp_path, monkeypatch):
    checkpoint, states, output = (tmp_path / name for name in ("sae.pt", "states.pt", "audit.json"))
    torch.save(tensors(), checkpoint)
    torch.save(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), states)
    real = torch.load
    calls = []

    def tracked(path, **kwargs):
        calls.append((path, kwargs))
        return real(path, **kwargs)

    monkeypatch.setattr(audit.torch, "load", tracked)
    args = [
        "--states",
        str(states),
        "--checkpoint",
        str(checkpoint),
        "--top-k",
        "2",
        "--output",
        str(output),
    ]
    assert audit.main(args) == 0
    assert len(calls) == 2
    assert all(k == {"map_location": "cpu", "weights_only": True} for _, k in calls)
    r = json.loads(output.read_text())
    assert r["GPU_used"] is r["model_inference_performed"] is r["checkpoint_downloaded"] is False
    assert r["inputs"]["checkpoint"]["sha256"]
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        audit.main(args)
    assert output.read_bytes() == before


def test_default_output_uses_new_folder_each_time(tmp_path, monkeypatch):
    checkpoint, states = (tmp_path / name for name in ("sae.pt", "states.pt"))
    torch.save(tensors(), checkpoint)
    torch.save(torch.ones(1, 2), states)
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    args = ["--states", str(states), "--checkpoint", str(checkpoint), "--top-k", "2"]
    audit.main(args)
    audit.main(args)
    outputs = list((tmp_path / "results/analysis").glob("*/*/audit.json"))
    assert len(outputs) == 2
    assert outputs[0].parent != outputs[1].parent


def test_nonfinite_and_malformed_checkpoint_inputs_are_rejected():
    t = tensors()
    t["W_enc"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite_checkpoint"):
        audit.checkpoint_sae(t, 2)
    t = tensors()
    t["W_dec"] = torch.ones(2, 3)
    with pytest.raises(ValueError, match="shapes"):
        audit.checkpoint_sae(t, 2)
    with pytest.raises(ValueError, match="finite_residuals"):
        audit.state_rows(torch.tensor([float("inf"), 1.0]))
