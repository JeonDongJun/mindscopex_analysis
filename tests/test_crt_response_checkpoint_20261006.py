"""CPU-only completed-response durability; checkpointing never means success."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.jobs import crt_text_responses as job


def response(index):
    return SimpleNamespace(
        model_id="Qwen/fake", case_id=f"case_{index}", mode="thinking", enable_thinking=True,
        answer_label="correct", evaluation_label="correct", raw_text=f"{index}<|im_end|>",
        answer=str(index), output_tokens=2, reasoning_tokens=0, seed=42,
        hit_max_tokens=False, elapsed_seconds=0.5)


def fake_save(responses, path):
    path = Path(path)
    path.write_text(json.dumps([vars(item) for item in responses]), encoding="utf8")
    return path


def test_checkpoint_uses_sibling_temporary_and_keeps_old_json_during_write(tmp_path, monkeypatch):
    destination = tmp_path / "responses.json"
    destination.write_text('[{"case_id":"old"}]', encoding="utf8")
    old = destination.read_bytes()
    expected = [response(1)]
    calls = []

    def save(rows, path):
        calls.append((rows, path))
        assert rows is expected
        assert path == destination.with_name("responses.json.checkpoint.tmp")
        assert destination.read_bytes() == old
        path.write_text('[{"case_id":', encoding="utf8")
        assert destination.read_bytes() == old
        fake_save(rows, path)
        assert destination.read_bytes() == old

    monkeypatch.setattr(job, "save_qwen_text_responses", save)
    job._save_response_checkpoint(expected, destination)
    assert len(calls) == 1
    assert json.loads(destination.read_bytes()) == [vars(expected[0])]
    assert not destination.with_name("responses.json.checkpoint.tmp").exists()


def test_failed_checkpoint_serialization_does_not_erase_previous_answers(tmp_path, monkeypatch):
    destination = tmp_path / "responses.json"
    fake_save([response(1)], destination)
    old = destination.read_bytes()

    def fail(_rows, path):
        path.write_bytes(b"partial incomplete JSON")
        raise RuntimeError("simulated serialization interruption")

    monkeypatch.setattr(job, "save_qwen_text_responses", fail)
    with pytest.raises(RuntimeError, match="serialization interruption"):
        job._save_response_checkpoint([response(1), response(2)], destination)
    assert destination.read_bytes() == old
    assert len(json.loads(destination.read_bytes())) == 1


def test_atomic_replace_failure_never_claims_new_checkpoint(tmp_path, monkeypatch):
    destination = tmp_path / "responses.json"
    fake_save([response(1)], destination)
    old = destination.read_bytes()
    monkeypatch.setattr(job, "save_qwen_text_responses", fake_save)

    def locked(_temporary, _target):
        raise PermissionError("fixture lock")

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(PermissionError):
        job._save_response_checkpoint([response(1), response(2)], destination)
    assert destination.read_bytes() == old


@pytest.mark.parametrize("n", [0, 1, 2, 9, 10, 11])
def test_checkpoint_publishes_exact_completed_ledger_without_dedup_or_reordering(
    tmp_path, monkeypatch, n,
):
    destination = tmp_path / "responses.json"
    rows = [response(index) for index in range(n)]
    monkeypatch.setattr(job, "save_qwen_text_responses", fake_save)
    job._save_response_checkpoint(rows, destination)
    assert json.loads(destination.read_bytes()) == [vars(row) for row in rows]


@pytest.fixture
def mocked_run(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text(
        '[run]\nname="checkpoint_fixture"\njob="crt_text_responses"\n'
        '[model]\nids=["Qwen/fake"]\ndtype="bfloat16"\ndevice_map="auto"\n'
        '[generation]\nprotocol="qwen_native"\ndo_sample=false\nnum_beams=1\n'
        'seeds=[42]\nthinking_modes=[true]\nmax_new_tokens=8192\nmax_retries=0\n',
        encoding="utf8")
    cases = [SimpleNamespace(case_id=f"case_{index}") for index in range(1, 4)]
    monkeypatch.setattr(job, "_load_cases", lambda _config: (cases, "fixture", "fixture", "none"))
    load_calls = []
    model, tokenizer = object(), object()

    def load(model_id, **kwargs):
        load_calls.append((model_id, kwargs))
        return model, tokenizer

    monkeypatch.setattr(job, "load_qwen_text_generation_model", load)
    monkeypatch.setattr(job, "save_qwen_text_responses", fake_save)
    monkeypatch.setattr(job, "_git_value", lambda _args: "fixture")
    monkeypatch.setattr(job.torch.cuda, "is_available", lambda: False)
    calls = {"figures": 0, "clear": 0, "markdown": 0}

    def figures(*_args, **_kwargs):
        calls["figures"] += 1
        return []

    def clear():
        calls["clear"] += 1

    def markdown(*_args, **_kwargs):
        calls["markdown"] += 1

    monkeypatch.setattr(job, "_save_figures", figures)
    monkeypatch.setattr(job, "clear_device_cache", clear)
    monkeypatch.setattr(job, "save_crt_markdown_report", markdown)
    monkeypatch.setattr(job, "summarize_crt_accuracy", lambda rows: {"n": len(rows)})
    monkeypatch.setattr(job, "summarize_crt_accuracy_by_family", lambda rows: {"n": len(rows)})
    return config, tmp_path / "output", model, tokenizer, cases, load_calls, calls


def test_two_completed_callbacks_survive_failure_without_finished_manifest(
    mocked_run, monkeypatch, capsys,
):
    config, output, model, tokenizer, cases, load_calls, calls = mocked_run
    seen_policy = {}

    def fail_suite(actual_model, actual_tokenizer, actual_cases, **kwargs):
        assert actual_model is model and actual_tokenizer is tokenizer
        assert actual_cases is cases
        seen_policy.update(kwargs)
        destination = output / "checkpoint_fixture" / "responses.json"
        for index in (1, 2):
            kwargs["progress_callback"](index, 3, response(index))
            persisted = json.loads(destination.read_bytes())
            expected_ids = [f"case_{i}" for i in range(1, index + 1)]
            assert [row["case_id"] for row in persisted] == expected_ids
        raise RuntimeError("forced third-case failure")

    monkeypatch.setattr(job, "generate_crt_response_suite", fail_suite)
    with pytest.raises(RuntimeError, match="forced third-case failure"):
        job.run(config, output)
    destination = output / "checkpoint_fixture"
    assert json.loads((destination / "responses.json").read_bytes()) == [
        vars(response(1)), vars(response(2))]
    manifest = json.loads((destination / "manifest.json").read_bytes())
    assert manifest["response_checkpoint_interval"] == 1
    assert manifest["response_checkpoint_format"] == "atomic_replace_completed_responses"
    assert manifest.get("finished_at") is None and manifest.get("n_responses") is None
    assert not (destination / "summary.json").exists()
    assert not (destination / "responses.json.checkpoint.tmp").exists()
    assert load_calls == [("Qwen/fake", {"device_map": "auto", "dtype": "bfloat16"})]
    assert calls == {"figures": 0, "clear": 1, "markdown": 0}
    assert seen_policy["max_new_tokens"] == 8192
    assert seen_policy["do_sample"] is False and seen_policy["seed"] == 42
    assert seen_policy["generation_kwargs"] == {"num_beams": 1}
    assert seen_policy["max_retries"] == 0 and seen_policy["thinking_modes"] == (True,)
    assert "DONE" not in capsys.readouterr().out


def test_each_callback_and_final_save_keep_identical_completed_outputs(mocked_run, monkeypatch):
    config, output, _model, _tokenizer, _cases, _load_calls, calls = mocked_run
    checkpoint_sizes = []

    def observe(rows, path):
        checkpoint_sizes.append(len(rows))
        fake_save(rows, path)

    def complete_suite(*_args, **kwargs):
        for index in (1, 2, 3):
            kwargs["progress_callback"](index, 3, response(index))
        return []

    monkeypatch.setattr(job, "save_qwen_text_responses", observe)
    monkeypatch.setattr(job, "generate_crt_response_suite", complete_suite)
    destination = job.run(config, output)
    assert checkpoint_sizes == [1, 2, 3, 3]
    assert json.loads((destination / "responses.json").read_bytes()) == [
        vars(response(i)) for i in (1, 2, 3)]
    manifest = json.loads((destination / "manifest.json").read_bytes())
    assert manifest["n_responses"] == 3 and manifest["finished_at"] is not None
    assert calls == {"figures": 1, "clear": 1, "markdown": 1}
