"""CPU-only tests: fake loaders must never perform inference or cast weights."""

from __future__ import annotations

import copy
import json
import types

import pytest
import torch

from experiments.jobs import pinned_model_loader_diagnostic as diagnostic


def fixed_config():
    return {
        "run": {"name": diagnostic.NAME, "job": diagnostic.JOB},
        "model": {
            "id": diagnostic.MODEL,
            "revision": diagnostic.MODEL_REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "probe": {"case_selection_path": "evidence.json"},
        "diagnostic": {
            "evaluation_role": diagnostic.ROLE,
            "forward_allowed": False,
            "generation_allowed": False,
            "sae_load_allowed": False,
            "weight_cast_allowed": False,
            "weights_revision_established": False,
            "feature_selection_allowed": False,
            "causal_interpretation_allowed": False,
            "scientific_pass": False,
        },
        "provenance": {
            "model_revision": diagnostic.MODEL_REVISION,
            "model_config_sha256": diagnostic.MODEL_CONFIG_SHA256,
        },
    }


class NeverForwardModel(torch.nn.Module):
    def __init__(self, config, *, dtype=torch.bfloat16):
        super().__init__()
        self.head = torch.nn.Linear(2, 3, bias=False, dtype=dtype)
        self.config = config
        self.model = types.SimpleNamespace(
            language_model=types.SimpleNamespace(layers=[object() for _ in range(32)])
        )
        self.generation_config = types.SimpleNamespace(
            renormalize_logits=False, watermarking_config=None
        )

    def forward(self, *_args, **_kwargs):
        raise AssertionError("forward_forbidden")

    def generate(self, *_args, **_kwargs):
        raise AssertionError("generation_forbidden")

    def get_output_embeddings(self):
        return self.head

    def to(self, *_args, **_kwargs):
        raise AssertionError("weight_cast_forbidden")


def fake_package_proof():
    return {
        "transformers_version": "5.18.0",
        "distribution_direct_url_present": False,
        "distribution_vcs_commit_id": None,
        "distribution_vcs_commit_known": False,
        "source_files": {
            name: {"available": True, "sha256": "a" * 64, "module_name": "public.module"}
            for name in (
                "model_class_module",
                "configuration_utils",
                "auto_factory",
                "modeling_utils",
            )
        },
        "original_failed_runtime_package_revision_unknown": True,
    }


def observed_model(monkeypatch, *, after_commit=None, head_dtype=torch.bfloat16):
    config = types.SimpleNamespace(
        model_type="qwen3_5",
        _commit_hash=diagnostic.MODEL_REVISION,
        text_config=types.SimpleNamespace(
            _commit_hash=diagnostic.MODEL_REVISION,
            _attn_implementation="sdpa",
            hidden_size=4096,
            num_hidden_layers=32,
            model_type="qwen3_5_text",
        ),
    )
    raw = {
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "use_cache": True,
            "layer_types": ["full_attention"] * 32,
        },
    }
    proof = {
        "repo_id": diagnostic.MODEL,
        "revision": diagnostic.MODEL_REVISION,
        "config_sha256": diagnostic.MODEL_CONFIG_SHA256,
    }
    calls = []
    monkeypatch.setattr(diagnostic, "pinned_config", lambda *args: (copy.deepcopy(raw), proof))
    monkeypatch.setattr(diagnostic, "package_provenance", lambda _model: fake_package_proof())

    class AutoConfig:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            calls.append(("config", repo, kwargs))
            return config

    class AutoProcessor:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            calls.append(("processor", repo, kwargs))
            return object()

    class AutoModel:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            assert kwargs["config"] is config
            calls.append(("model", repo, kwargs))
            config._commit_hash = after_commit
            return NeverForwardModel(config, dtype=head_dtype)

    return diagnostic.load_and_observe(
        fixed_config(), auto_config=AutoConfig, auto_processor=AutoProcessor, auto_model=AutoModel
    ), calls


@pytest.mark.parametrize(
    "commit,dtype,status,head,legacy",
    [
        (None, torch.bfloat16, "missing", True, False),
        (diagnostic.MODEL_REVISION, torch.bfloat16, "matched", True, True),
        ("b" * 40, torch.bfloat16, "nonmatching", True, False),
        (diagnostic.MODEL_REVISION, torch.float32, "matched", False, False),
        (None, torch.float32, "missing", False, False),
    ],
)
def test_load_kwargs_unchanged_and_causes_separate(
    monkeypatch, commit, dtype, status, head, legacy
):
    (model, metadata), calls = observed_model(monkeypatch, after_commit=commit, head_dtype=dtype)
    assert metadata["cause_flags"]["outer_commit_status"] == status
    assert metadata["cause_flags"]["head_is_bfloat16"] is head
    assert metadata["cause_flags"]["legacy_combined_guard_would_match"] is legacy
    assert metadata["cause_flags"]["weights_revision_established"] is False
    assert metadata["hf_config_before_model_load"]["outer_commit"]["status"] == "matched"
    assert metadata["hf_config_after_model_load"]["outer_commit"]["status"] == status
    assert model.head.weight.dtype == dtype  # No coercion to make the old check pass.
    assert model.training is False and all(not p.requires_grad for p in model.parameters())
    assert calls[:2] == [
        (name, diagnostic.MODEL, {"revision": diagnostic.MODEL_REVISION, "trust_remote_code": True})
        for name in ("config", "processor")
    ]
    kwargs = calls[2][2]
    assert set(kwargs) == {
        "revision",
        "config",
        "torch_dtype",
        "attn_implementation",
        "device_map",
        "trust_remote_code",
    }
    assert kwargs["torch_dtype"] is torch.bfloat16 and kwargs["device_map"] == "auto"
    assert kwargs["attn_implementation"] == "sdpa"
    assert all(
        metadata[key] == 0
        for key in ("forward_calls", "generation_calls", "sae_load_calls", "weight_cast_calls")
    )
    assert metadata["topology"]["actual_language_model_layers"] == 32


@pytest.mark.parametrize(
    "value,status",
    [
        (None, "missing"),
        (True, "invalid_metadata_type_or_format"),
        (42, "invalid_metadata_type_or_format"),
        ("secret_not_a_commit", "invalid_metadata_type_or_format"),
        ("b" * 40, "nonmatching"),
        (diagnostic.MODEL_REVISION.upper(), "matched"),
    ],
)
def test_commit_metadata_is_safe_and_missing_not_success(value, status):
    observation = diagnostic.commit_observation(types.SimpleNamespace(_commit_hash=value))
    assert observation["status"] == status
    assert "secret" not in json.dumps(observation)
    assert diagnostic.commit_observation(None) == {
        "attribute_present": False,
        "value": None,
        "status": "missing",
    }


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c["model"].update(dtype="float32"),
        lambda c: c["model"].update(device_map="cpu"),
        lambda c: c["model"].update(revision="b" * 40),
        lambda c: c.update(generation={"max_new_tokens": 1}),
        lambda c: c.update(sae={"repo_id": "must_not_load"}),
        lambda c: c["diagnostic"].update(forward_allowed=True),
        lambda c: c["diagnostic"].update(generation_allowed=0),
        lambda c: c["diagnostic"].update(weights_revision_established=True),
        lambda c: c["provenance"].update(model_config_sha256="b" * 64),
    ],
)
def test_fixed_protocol_cannot_authorize_inference_or_change_pin(mutation):
    config = fixed_config()
    mutation(config)
    with pytest.raises(ValueError):
        diagnostic.validate_config(config)


def test_configuration_sha_failure_is_not_swallowed(monkeypatch):
    def fail(*_args):
        raise ValueError("Pinned_HF_config_SHA_mismatch")

    monkeypatch.setattr(diagnostic, "pinned_config", fail)
    with pytest.raises(ValueError, match="Pinned_HF_config_SHA_mismatch"):
        diagnostic.load_and_observe(
            fixed_config(), auto_config=object(), auto_processor=object(), auto_model=object()
        )


def test_package_proof_emits_public_commit_not_credential_url(monkeypatch, tmp_path):
    module = types.ModuleType("transformers")
    module.__version__ = "5.18.0"
    monkeypatch.setitem(__import__("sys").modules, "transformers", module)
    private_url = "https://private-token@example.test/repo"
    record = types.SimpleNamespace(
        read_text=lambda _name: json.dumps(
            {"url": private_url, "vcs_info": {"commit_id": "d" * 40}}
        )
    )
    monkeypatch.setattr(diagnostic.importlib.metadata, "distribution", lambda _name: record)
    path = tmp_path / "public_source.py"
    path.write_text("# only source bytes\n", encoding="utf-8")
    source_module = types.ModuleType("transformers.public")
    source_module.__file__ = str(path)
    monkeypatch.setattr(diagnostic.importlib, "import_module", lambda _name: source_module)
    config = types.SimpleNamespace(text_config=None)
    proof = diagnostic.package_provenance(NeverForwardModel(config))
    assert proof["distribution_vcs_commit_id"] == "d" * 40
    assert private_url not in json.dumps(proof) and "private-token" not in json.dumps(proof)
    assert proof["source_files"]["configuration_utils"]["available"] is True


def prepare_run_fixture(monkeypatch, tmp_path):
    config = fixed_config()
    evidence = {
        "loader_model_recipe": diagnostic.loader_recipe(),
        "generated_responses": 0,
        "weights_revision_established": False,
    }
    (tmp_path / "evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
    monkeypatch.setattr(diagnostic, "ROOT", tmp_path)
    monkeypatch.setattr(diagnostic, "load_toml", lambda _path: copy.deepcopy(config))
    monkeypatch.setattr(diagnostic, "validate_provenance_assets", lambda *_args: {})
    (model, metadata), _calls = observed_model(monkeypatch)
    monkeypatch.setattr(diagnostic, "load_and_observe", lambda _config: (model, metadata))
    return model, metadata


def test_completed_metadata_mismatch_does_not_become_weight_or_sae_pass(monkeypatch, tmp_path):
    prepare_run_fixture(monkeypatch, tmp_path)
    destination = diagnostic.run("mock.toml", tmp_path / "outputs")
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["status"] == diagnostic.STATUS
    assert summary["cause_flags"]["outer_commit_status"] == "missing"
    assert summary["weights_revision_established"] is False
    assert summary["scientific_sae_trust_established"] is False
    assert summary["total_generated_responses"] == 0
    assert json.loads((destination / "baselines.json").read_bytes()) == []
    assert json.loads((destination / "responses.json").read_bytes()) == []
    assert json.loads((destination / "progress.json").read_bytes())["completed"] == 1


def test_actual_load_failure_preserves_zero_denominator_and_safe_reason(monkeypatch, tmp_path):
    prepare_run_fixture(monkeypatch, tmp_path)

    def fail(_config):
        raise RuntimeError("arbitrary-secret-network-error")

    monkeypatch.setattr(diagnostic, "load_and_observe", fail)
    with pytest.raises(RuntimeError, match="Loader_metadata_diagnostic_failed_RuntimeError"):
        diagnostic.run("mock.toml", tmp_path / "outputs")
    destination = tmp_path / "outputs" / diagnostic.NAME
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["total_generated_responses"] == 0
    assert summary["metadata_collection_complete"] is False
    assert "arbitrary-secret" not in json.dumps(summary)
    assert json.loads((destination / "progress.json").read_bytes())["failed"] is True


def test_prior_progress_is_never_overwritten(monkeypatch, tmp_path):
    prepare_run_fixture(monkeypatch, tmp_path)
    destination = tmp_path / "outputs" / diagnostic.NAME
    destination.mkdir(parents=True)
    (destination / "progress.json").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite_forbidden"):
        diagnostic.run("mock.toml", tmp_path / "outputs")
    assert (destination / "progress.json").read_text() == "keep"


def test_bootstrap_job_log_is_allowed(monkeypatch, tmp_path):
    prepare_run_fixture(monkeypatch, tmp_path)
    destination = tmp_path / "outputs" / diagnostic.NAME
    destination.mkdir(parents=True)
    (destination / "job.log").write_text("bootstrap", encoding="utf-8")
    diagnostic.run("mock.toml", tmp_path / "outputs")
    assert (destination / "job.log").read_text() == "bootstrap"
