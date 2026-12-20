"""CPU native generation, common input sharding, pinned loader and FULL audit."""

import copy
import inspect
import json
import shutil
import sys
import tomllib
import types
import zipfile

import pytest
import torch

from experiments.jobs import targeted_multimodel_behavior_v2 as probe
from scripts import append_targeted_multimodel_behavior_v2_20261007 as builder


class Processor:
    pad_token_id = 7

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 9 if kwargs["enable_thinking"] else 3]])}

    def decode(self, ids, **kwargs):
        return ("calculation</think>\n" if 8 in list(ids) else "") + "2<|im_end|>"

    def encode(self, text, **kwargs):
        return [4 if text == "2" else 5]


class Toy(torch.nn.Module):
    def __init__(self, width=2048, layers=False):
        super().__init__()
        self.embed = torch.nn.Embedding(16, width, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(width, 16, bias=False, dtype=torch.bfloat16)
        self.generation_config = types.SimpleNamespace(eos_token_id=7)
        self.config = types.SimpleNamespace(_commit_hash=None, model_type="qwen3_5")
        self.calls = 0
        self.kwargs = []
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(64)] if layers else []
        )
        with torch.no_grad():
            self.embed.weight.fill_(1)
            self.lm_head.weight.zero_()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, *args, **kwargs):
        raise AssertionError("No extra model forward allowed")

    def generate(self, *, input_ids, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        hidden = self.embed(input_ids)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        self.lm_head(hidden)
        suffix = [8, 4, 7] if input_ids[0, -1] == 9 else [4, 7]
        return torch.cat([input_ids, torch.tensor([suffix])], dim=1)


def minimal_asset():
    cases = []
    for condition in ("trap", "clean"):
        cases.append(
            {
                "case_id": "demo_" + condition,
                "pair_id": "demo",
                "template_id": "demo",
                "semantic_group": "demo",
                "primary_type": "relation",
                "condition": condition,
                "split": "discovery",
                "question": "What is one plus one?",
                "prompt": "What is one plus one?",
                "correct_answer": "2",
                "lure_answer": "1",
            }
        )
    return {"n_cases": 2, "cases": cases}


def test_same96_once_shards_and_suffix_without_mutation():
    asset = json.loads((builder.ROOT / builder.STRUCTURAL_ASSET).read_bytes())
    before = copy.deepcopy(asset)
    rows = [r for c in (1, 2, 3) for r in probe.chunk_cases(asset, c)]
    assert len(rows) == len({r["case_id"] for r in rows}) == 96
    assert asset == before
    assert all(r["prompt"] == r["question"] + probe.SUFFIX for r in rows)
    assert probe.cases_from_asset(minimal_asset())[0]["prompt"].count(probe.SUFFIX) == 1


def test_numeric_control_admitted_without_relabeling_the_frozen_v1():
    from experiments.jobs import targeted_multimodel_behavior as frozen

    asset = minimal_asset()
    asset["cases"][0]["primary_type"] = "numeric_control"
    asset["cases"][0]["condition"] = "numeric_control"
    rows = probe.cases_from_asset(asset)
    assert rows[0]["primary_type"] == rows[0]["condition"] == "numeric_control"
    with pytest.raises(ValueError, match="Known_primary_type"):
        frozen.cases_from_asset(asset)


def test_v2_science_matches_v1_except_job_name_and_control_type():
    from experiments.jobs import targeted_multimodel_behavior as frozen

    assert probe.MODELS == frozen.MODELS
    assert probe.SYSTEM == frozen.SYSTEM and probe.SUFFIX == frozen.SUFFIX
    assert probe.LIMIT == frozen.LIMIT
    assert probe.cases_from_asset(minimal_asset()) == frozen.cases_from_asset(minimal_asset())
    for name in ("generate_case", "load_model", "first_head_input", "behavior_summary"):
        assert inspect.getsource(getattr(probe, name)) == inspect.getsource(getattr(frozen, name))


def test_numeric_control_can_preserve_only_its_original_short_suffix():
    asset = minimal_asset()
    control = asset["cases"][0]
    control.update(
        primary_type="numeric_control", condition="numeric_control", case_runtime_suffix="\nAnswer:"
    )
    original_prompt = control["question"] + "\nAnswer:"
    control["prompt"] = original_prompt
    assert probe.cases_from_asset(asset)[0]["prompt"] == original_prompt
    control["case_runtime_suffix"] = " hidden new instruction"
    with pytest.raises(ValueError, match="short_suffix_override"):
        probe.cases_from_asset(asset)
    control.update(primary_type="premise", case_runtime_suffix="\nAnswer:")
    with pytest.raises(ValueError, match="short_suffix_override"):
        probe.cases_from_asset(asset)


@pytest.mark.parametrize("mutation", ["duplicate", "NaN", "missing_type", "double_suffix"])
def test_bad_dataset_rejected(mutation):
    asset = minimal_asset()
    if mutation == "duplicate":
        asset["cases"][1]["case_id"] = asset["cases"][0]["case_id"]
    elif mutation == "NaN":
        asset["cases"][0]["correct_answer"] = "NaN"
    elif mutation == "missing_type":
        del asset["cases"][0]["primary_type"]
    else:
        asset["cases"][0]["question"] += probe.SUFFIX
    with pytest.raises(ValueError):
        probe.cases_from_asset(asset)


@pytest.mark.parametrize("mode", [False, True])
def test_one_native_generation_has_actual_tokens_logits_prefill_and_score(mode, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, processor = Toy().eval(), Processor()
    case = probe.cases_from_asset(minimal_asset())[0]
    row, state = probe.generate_case(model, processor, case, mode, probe.MODELS["2B"])
    assert model.calls == row["generation_calls"] == 1
    assert row["model_id"] == "Qwen/Qwen3.5-2B"
    assert row["ended_with_eos"] is True and row["answer_label"] == "correct"
    assert row["first_head_logits"]["capture_count"] == 1
    assert state["head_input"].shape == (2048,) and state["residuals"] == {}
    assert row["first_head_input_sha256"] == builder.tensor_digest(state["head_input"])
    assert model.kwargs[0]["max_new_tokens"] == (4096 if mode else 64)
    assert model.kwargs[0]["do_sample"] is False and model.kwargs[0]["num_beams"] == 1
    assert len(model.lm_head._forward_hooks) == len(model.lm_head._forward_pre_hooks) == 0


def test_27b_residuals_captured_inside_only_native_OFF_forward(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Toy(5120, True).eval()
    case = probe.cases_from_asset(minimal_asset())[0]
    row, captured = probe.generate_case(
        model, Processor(), case, False, probe.MODELS["27B"], (47, 55, 63)
    )
    assert model.calls == 1 and set(captured["residuals"]) == {47, 55, 63}
    assert row["captured_residual_layers"] == [47, 55, 63]
    assert all(v.shape == (5120,) for v in captured["residuals"].values())


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "repo"
    for relative in (builder.JOB_PATH, builder.BUILDER_PATH, builder.MANIFEST_PATH):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / relative, target)
    target = root / builder.STRUCTURAL_ASSET
    target.write_text(json.dumps(minimal_asset()), encoding="utf8")
    return root


def test_proposal_all_four_models_same_dataset_and_balanced_order(root):
    files, jobs = builder.build_inputs(root=root, model_keys=tuple(probe.MODELS))
    assert len(files) == len(jobs) == 4
    assert [j["model_id"] for j in jobs] == list(probe.MODELS.values())
    configs = [tomllib.loads(raw.decode()) for raw in files.values()]
    assert len({c["provenance"]["cohort_sha256"] for c in configs}) == 1
    assert all(c["generation"]["seeds"] == [42] for c in configs)
    assert [c["probe"]["capture_residual_layers"] for c in configs] == [[], [], [47, 55, 63], []]
    assert all(j["expected_generations"] == 4 for j in jobs)
    assert not any((root / p).exists() for p in files)


def collection(run, config, root):
    artifact = run / "artifacts"
    contents = {
        p.name: p.read_bytes() for p in artifact.iterdir() if p.name != "artifact_manifest.json"
    }
    manifest = {
        "run_name": config["run"]["name"],
        "job": probe.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + config["run"]["name"],
        "files": [
            {"name": k, "size": len(v), "sha256": probe.digest(v)} for k, v in contents.items()
        ],
    }
    (artifact / "artifact_manifest.json").write_bytes(builder.encoded(manifest))
    contents["artifact_manifest.json"] = builder.encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, raw in contents.items():
            archive.writestr(name, raw)
    raw = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": probe.digest(raw),
        "archive_bytes": len(raw),
        "json_files": {
            k: {"size": len(v), "sha256": probe.digest(v)}
            for k, v in contents.items()
            if k.endswith(".json")
        },
        "baseline_rows": len(json.loads(contents["baselines.json"])),
        "intervention_rows": 0,
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
    }
    (run / "collection_receipt.json").write_bytes(builder.encoded(receipt))
    (run / "collection_status.json").write_bytes(
        builder.encoded({"status": "collected", "compute_status": "validated_complete"})
    )
    (run / "exec_status.json").write_bytes(
        builder.encoded(
            {
                "returncode": 0,
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": probe.digest(raw),
            }
        )
    )


@pytest.fixture
def complete(root, monkeypatch):
    files, _ = builder.build_inputs(root=root, model_keys=("2B",))
    config_path, raw = next(iter(files.items()))
    config = tomllib.loads(raw.decode())
    path = root / config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    manifest = json.loads((root / builder.MANIFEST_PATH).read_bytes())["models"][probe.MODELS["2B"]]
    proof = {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "quantization_applied": False,
        "model_eval": True,
        "parameters_frozen": True,
        "SAE_loaded": False,
    }
    monkeypatch.setattr(probe, "ROOT", root)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(probe, "load_model", lambda *args: (Toy().eval(), Processor(), proof))
    output = root / "outputs"
    probe.run(path, output)
    run = root / "results/runs/fixture"
    run.mkdir(parents=True)
    shutil.copytree(output / config["run"]["name"], run / "artifacts")
    (run / "config.toml").write_bytes(raw)
    (run / "artifacts/job.log").write_text(
        "DONE targeted multimodel behavior: 4 actual generations\n"
    )
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative in (
            builder.JOB_PATH,
            builder.BUILDER_PATH,
            builder.MANIFEST_PATH,
            builder.STRUCTURAL_ASSET,
            config_path,
        ):
            archive.writestr(relative, (root / relative).read_bytes())
    collection(run, config, root)
    return root, run, config


def test_complete_real_native_cpu_generation_FULL_audit(complete):
    root, run, _ = complete
    result = builder.audit_run(run, root)
    assert result["status"] == "verified_complete_multimodel_behavior"
    assert result["summary"]["n_baselines"] == 4
    assert result["summary"]["all_conditions_complete"] is True


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "missing",
        "prompt",
        "budget",
        "raw",
        "head_state",
        "runtime",
        "manifest",
        "truncated",
    ],
)
def test_FULL_audit_rejects_changed_or_missing_actual_evidence(complete, mutation):
    root, run, config = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    if mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif mutation == "missing":
        rows.pop()
    elif mutation == "prompt":
        rows[0]["prompt_token_ids"][0] += 1
    elif mutation == "budget":
        rows[0]["effective_generation_policy"]["max_new_tokens"] = 8192
    elif mutation == "raw":
        rows[0]["raw_text"] = "999"
    elif mutation == "truncated":
        rows[0]["hit_max_tokens"] = True
    elif mutation == "head_state":
        tensor_path = run / "artifacts/prefill_states.pt"
        states = torch.load(tensor_path, weights_only=True)
        next(iter(states.values()))["head_input"][0] += 1
        torch.save(states, tensor_path)
    elif mutation == "runtime":
        target = run / "artifacts/runtime.json"
        value = json.loads(target.read_bytes())
        value["generation"]["thinking_max_new_tokens"] = 8192
        target.write_bytes(builder.encoded(value))
    else:
        target = run / "artifacts/model_proof.json"
        value = json.loads(target.read_bytes())
        value["quantization_applied"] = True
        target.write_bytes(builder.encoded(value))
    path.write_bytes(builder.encoded(rows))
    collection(run, config, root)
    with pytest.raises(ValueError):
        builder.audit_run(run, root)


def test_launcher_requires_full_bundle_and_summary():
    from experiments.runners.launch_colab import (
        FULL_ARCHIVE_REQUIRED_JOBS,
        JOB_PATHS,
        SUMMARY_REQUIRED_JOBS,
    )

    assert JOB_PATHS[probe.JOB] == builder.JOB_PATH
    assert probe.JOB in FULL_ARCHIVE_REQUIRED_JOBS & SUMMARY_REQUIRED_JOBS


@pytest.mark.parametrize("changed_weight", [False, True])
def test_loader_pins_config_processor_weights_and_byte_checks_snapshot(
    tmp_path, monkeypatch, changed_weight
):
    config_file, weight_file = tmp_path / "config.json", tmp_path / "weights.safetensors"
    config_file.write_bytes(b'{"model_type":"qwen3_5"}')
    weight_file.write_bytes(b"native-weight-fixture")
    revision = "1" * 40
    model_id = probe.MODELS["2B"]
    manifest = {
        "id": model_id,
        "revision": revision,
        "config_sha256": probe.file_digest(config_file),
        "model_type": "qwen3_5",
        "hidden_size": 2048,
        "shards": [
            {
                "path": "weights.safetensors",
                "size": weight_file.stat().st_size,
                "sha256": probe.file_digest(weight_file),
            }
        ],
    }
    calls = []

    def download(repo_id, filename, **kwargs):
        calls.append(("download", repo_id, filename, kwargs))
        return str(config_file if filename == "config.json" else weight_file)

    def pretrained(kind):
        def call(repo_id, **kwargs):
            calls.append((kind, repo_id, kwargs))
            if kind == "config":
                return types.SimpleNamespace(model_type="qwen3_5")
            if kind == "processor":
                return Processor()
            model = Toy()
            model.config._commit_hash = revision
            return model

        return types.SimpleNamespace(from_pretrained=call)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoConfig=pretrained("config"),
            AutoProcessor=pretrained("processor"),
            AutoModelForMultimodalLM=pretrained("model"),
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(probe.importlib.metadata, "version", lambda name: "test-package")
    if changed_weight:
        weight_file.write_bytes(b"different-weight-file")
        with pytest.raises(ValueError, match="safetensors_SHA"):
            probe.load_model({"model": {"id": model_id, "revision": revision}}, manifest)
    else:
        model, _, proof = probe.load_model(
            {"model": {"id": model_id, "revision": revision}}, manifest
        )
        assert model.training is False and all(not p.requires_grad for p in model.parameters())
        assert proof["verified_snapshot_shards"] == manifest["shards"]
        assert proof["native_consumed_files_attested"] is False
        assert proof["quantization_applied"] is False and proof["CPU_or_disk_offload"] is True
    for call in calls:
        assert call[-1]["revision"] == revision
    assert [call[0] for call in calls].count("model") == 1
