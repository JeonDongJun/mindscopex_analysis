"""Native once-only ON8192, strict old-prefix continuity and eligible-only planning."""

import copy
import json
import shutil
import tomllib
import types
import zipfile

import pytest
import torch

from experiments.jobs import greedy_counterfactual_behavior as native
from experiments.jobs import targeted_reasoning_budget_followup as probe
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
from mindscopex_analysis.generation import QwenTextResponse
from scripts import append_targeted_reasoning_budget_followup_20261007 as builder


class Processor:
    pad_token_id = 7

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 9]])}

    def encode(self, text, **kwargs):
        return {"2": [4], "1": [5], "</think>": [9], "<think>": [10]}.get(text, [11])

    def decode(self, ids, **kwargs):
        if 9 not in ids:
            return "calculation"
        answer = "1" if 5 in ids else "2"
        return "calculation</think>\n" + answer + "<|im_end|>"


class Toy(torch.nn.Module):
    def __init__(self, outcome="correct"):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 2048, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(2048, 16, bias=False, dtype=torch.bfloat16)
        self.generation_config = types.SimpleNamespace(eos_token_id=7)
        self.calls, self.outcome = 0, outcome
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
        assert kwargs["max_new_tokens"] == 8192
        assert kwargs["do_sample"] is False and kwargs["num_beams"] == 1
        self.lm_head(self.embed(input_ids))
        tokens = [8] * 4096 + [9, 5 if self.outcome == "wrong" else 4, 7]
        if self.outcome == "truncated":
            tokens = [8] * 8192
        elif self.outcome == "prefix_mismatch":
            tokens[100] = 6
        return torch.cat([input_ids, torch.tensor([tokens])], dim=1)


def source_fixture(count=1):
    manifest = json.loads((builder.ROOT / builder.MANIFEST_PATH).read_bytes())["models"][
        "Qwen/Qwen3.5-2B"
    ]
    cases, rows = [], []
    for index in range(count):
        pid = "pair" + str(index)
        pair = []
        for condition in ("trap", "clean"):
            case = {
                "case_id": pid + "_" + condition,
                "pair_id": pid,
                "template_id": pid,
                "semantic_group": "semantic",
                "primary_type": "relation",
                "split": "discovery",
                "condition": condition,
                "prompt": "A numeric question" + native.RUNTIME_SUFFIX,
                "correct_answer": "2",
                "lure_answer": "1",
            }
            pair.append(case)
            response = QwenTextResponse(
                model_id=manifest["id"],
                case_id=case["case_id"],
                family="relation",
                enable_thinking=False,
                prompt=case["prompt"],
                correct_answer="2",
                lure_answer="1",
                raw_text="1" if condition == "trap" else "2",
                thinking="",
                answer="1" if condition == "trap" else "2",
                answer_label="lure" if condition == "trap" else "correct",
                input_tokens=3,
                output_tokens=2,
                elapsed_seconds=0.1,
                seed=42,
                hit_max_tokens=False,
                reasoning_tokens=0,
            )
            rows.append(
                {
                    **case,
                    **numeric_behavior_row(response),
                    "generated_token_ids": [5, 7],
                    "generation_reused_noop": False,
                    "effective_generation_policy": native.policy(False),
                }
            )
        trap = pair[0]
        response = QwenTextResponse(
            model_id=manifest["id"],
            case_id=trap["case_id"],
            family="relation",
            enable_thinking=True,
            prompt=trap["prompt"],
            correct_answer="2",
            lure_answer="1",
            raw_text="<think>\ncalculation",
            thinking="calculation",
            answer="",
            answer_label="other",
            input_tokens=3,
            output_tokens=4096,
            elapsed_seconds=1.0,
            seed=42,
            hit_max_tokens=True,
            reasoning_tokens=4096,
        )
        _, messages, multi = native.strict_chat_inputs(Processor(), trap["prompt"], True)
        rows.append(
            {
                **trap,
                **numeric_behavior_row(response),
                "prompt_token_ids": [1, 2, 9],
                "generated_token_ids": [8] * 4096,
                "eos_token_ids": [7],
                "chat_template_messages": messages,
                "multimodal_text_content": multi,
                "generation_reused_noop": False,
                "effective_generation_policy": native.policy(True),
            }
        )
        cases.extend(pair)
    return json.loads(
        json.dumps(
            {
                "status": "verified_FULL_source",
                "cases": cases,
                "rows": rows,
                "source_evidence": {"run_dir": "source_fixture", "archive_sha256": "a" * 64},
                "model_manifest": manifest,
                "source_model_revision": manifest["revision"],
                "source_loading_protocol": "targeted_common_immutable_snapshot",
                "source_transformers_version": "fixture-version",
                "source_torch_version": None,
            }
        )
    )


def cohort_fixture(count=1):
    source = source_fixture(count)
    cases = builder.qualified_cases(source)
    return {
        "model_manifest": source["model_manifest"],
        "source_model_revision": source["source_model_revision"],
        "cases": cases,
        "source_loading_protocol": source["source_loading_protocol"],
        "source_transformers_version": source["source_transformers_version"],
        "source_torch_version": None,
    }


@pytest.mark.parametrize(
    "outcome,expected",
    [
        ("correct", "recovered_correct"),
        ("wrong", "completed_wrong"),
        ("truncated", "still_truncated"),
        ("prefix_mismatch", "prefix_mismatch_not_comparable"),
    ],
)
def test_only_actual_same4096_prefix_can_be_counted_as_recovery(outcome, expected, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Toy(outcome).eval()
    case = cohort_fixture()["cases"][0]
    original = copy.deepcopy(case)
    row, state = probe.generate_case(model, Processor(), case, "Qwen/Qwen3.5-2B")
    assert model.calls == row["generation_calls"] == 1
    assert row["followup_outcome"] == expected
    assert case == original
    assert state.shape == (2048,)
    assert row["prefix_comparison"]["prefix_bit_exact"] is (outcome != "prefix_mismatch")
    assert probe.summary([row], [case], True)["source_results_modified"] is False
    assert probe.summary([row], [case], True)["combine_with_full96_accuracy_allowed"] is False


def test_original_prompt_token_change_fails_before_model_generate(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = cohort_fixture()["cases"][0]
    case["source_trap_ON4096"]["prompt_token_ids"][0] = 99
    model = Toy().eval()
    with pytest.raises(ValueError, match="before_generate"):
        probe.generate_case(model, Processor(), case, "Qwen/Qwen3.5-2B")
    assert model.calls == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "off_correct",
        "clean_wrong",
        "on_complete",
        "heldout",
        "numeric_control",
        "8192_source",
        "wrong_model",
    ],
)
def test_unqualified_cases_never_produce_followup(mutation):
    cohort = cohort_fixture()
    case = cohort["cases"][0]
    if mutation == "off_correct":
        case["source_trap_OFF64"]["answer_label"] = "correct"
    elif mutation == "clean_wrong":
        case["source_clean_OFF64"]["answer_label"] = "other"
    elif mutation == "on_complete":
        case["source_trap_ON4096"]["hit_max_tokens"] = False
    elif mutation == "heldout":
        case["split"] = "internal_heldout_development"
    elif mutation == "numeric_control":
        case["primary_type"] = "numeric_control"
    elif mutation == "8192_source":
        case["source_trap_ON4096"]["generated_token_ids"] *= 2
    else:
        case["source_trap_ON4096"]["model_id"] = "Qwen/Qwen3.5-35B-A3B"
    with pytest.raises(ValueError):
        probe.validate_asset(cohort)


def test_planner_deduplicates_exact_input_and_shards_at_most_eight():
    source = source_fixture(9)
    files, jobs, reports = builder.build_inputs(
        ["same1", "same2"], source_reader=lambda *args, **kwargs: source
    )
    assert [j["expected_generations"] for j in jobs] == [8, 1]
    assert len(files) == 4 and len(reports) == 2
    for path, raw in files.items():
        if path.endswith(".json"):
            asset = json.loads(raw)
            assert len(probe.validate_asset(asset)) <= 8
        else:
            config = tomllib.loads(raw.decode())
            assert config["generation"]["max_new_tokens"] == 8192
            assert config["model"]["revision"] == source["source_model_revision"]


def test_OTHER_numeric_wrong_is_allowed_separately_from_designated_foil():
    source = source_fixture()
    source["rows"][0]["answer_label"] = "other"
    source["rows"][0]["answer"] = "3"
    assert len(builder.qualified_cases(source)) == 1


def test_original_package_mismatch_blocks_loading_before_generation(monkeypatch):
    monkeypatch.setattr(probe.importlib.metadata, "version", lambda name: "different")
    with pytest.raises(ValueError, match="Transformers_version"):
        probe.load_same_model({}, cohort_fixture())


def test_legacy_unpinned27b_is_explicitly_deferred_without_new_revision_guess(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.toml").write_text(
        '[run]\njob="greedy_structural_numeric_screen_27b"\n[model]\nid="Qwen/Qwen3.5-27B"\n',
        encoding="utf8",
    )
    result = builder.audited_source(run, root=tmp_path)
    assert result["status"] == "deferred_unpinned_27B_without_actual_same_checkpoint_bridge"
    assert result["eligible_cases"] == []


def test_real_legacy9b_FULL_source_has_no_eligible_discovery_truncation():
    run = builder.ROOT / (
        "results/runs/20261006-172531_research_20261006_greedy_9b_structural_numeric_screen_v2_c01"
    )
    before = (run / "artifacts/baselines.json").read_bytes()
    source = builder.audited_source(run)
    assert source["status"] == "verified_FULL_source"
    assert source["source_evidence"]["run_dir"].startswith("results/runs/")
    assert "\\" not in source["source_evidence"]["run_dir"]
    assert builder.qualified_cases(source) == []
    assert (run / "artifacts/baselines.json").read_bytes() == before


def test_launcher_requires_full_collection_and_summary():
    from experiments.runners.launch_colab import (
        FULL_ARCHIVE_REQUIRED_JOBS,
        JOB_PATHS,
        SUMMARY_REQUIRED_JOBS,
    )

    assert JOB_PATHS[probe.JOB] == builder.JOB_PATH
    assert probe.JOB in FULL_ARCHIVE_REQUIRED_JOBS & SUMMARY_REQUIRED_JOBS


def write_collection(run, config):
    artifacts = run / "artifacts"
    contents = {
        p.name: p.read_bytes() for p in artifacts.iterdir() if p.name != "artifact_manifest.json"
    }
    manifest = {
        "run_name": config["run"]["name"],
        "job": probe.JOB,
        "job_returncode": 0,
        "remote_run_dir": "/content/mindscopex_artifacts/" + config["run"]["name"],
        "files": [
            {"name": k, "size": len(v), "sha256": builder.common.digest(v)}
            for k, v in contents.items()
        ],
    }
    (artifacts / "artifact_manifest.json").write_bytes(builder.encoded(manifest))
    contents["artifact_manifest.json"] = builder.encoded(manifest)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        for name, raw in contents.items():
            archive.writestr(name, raw)
    raw = (run / "artifacts.zip").read_bytes()
    digest = builder.common.digest(raw)
    receipt = {
        "scope": "full",
        "archive_sha256": digest,
        "archive_bytes": len(raw),
        "json_files": {
            k: {"size": len(v), "sha256": builder.common.digest(v)}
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
                "archive_sha256": digest,
            }
        )
    )


@pytest.fixture
def complete(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    for relative in (builder.JOB_PATH, builder.BUILDER_PATH, builder.COMMON_PATH):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / relative, target)
    source = source_fixture()
    files, jobs, _ = builder.build_inputs(
        ["source_fixture"], root=root, source_reader=lambda *args, **kwargs: source
    )
    for relative, raw in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    config_path = jobs[0]["config"]
    config = tomllib.loads((root / config_path).read_text())
    manifest = source["model_manifest"]
    proof = {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "quantization_applied": False,
        "parameters_frozen": True,
        "model_eval": True,
        "SAE_loaded": False,
        "transformers_version": source["source_transformers_version"],
    }
    monkeypatch.setattr(probe, "ROOT", root)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(probe, "load_same_model", lambda *args: (Toy().eval(), Processor(), proof))
    probe.run(root / config_path, root / "outputs")
    run = root / "results/runs/fixture"
    run.mkdir(parents=True)
    shutil.copytree(root / "outputs" / config["run"]["name"], run / "artifacts")
    (run / "config.toml").write_bytes((root / config_path).read_bytes())
    (run / "artifacts/job.log").write_text(
        "DONE targeted reasoning budget followup: 1 separate ON8192 generations\n"
    )
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for relative in (*files, builder.JOB_PATH, builder.BUILDER_PATH, builder.COMMON_PATH):
            archive.writestr(relative, (root / relative).read_bytes())
    write_collection(run, config)
    monkeypatch.setattr(builder, "audited_source", lambda *args, **kwargs: source)
    return root, run, config


def test_complete_native4099_token_followup_FULL_audits_original_source_and_prefix(complete):
    root, run, _ = complete
    result = builder.audit_run(run, root)
    assert result["summary"]["outcomes"] == {"recovered_correct": 1}
    assert result["summary"]["prefix_bit_exact_cases"] == 1
    assert result["combine_with_full96_accuracy_allowed"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "prefix_flag",
        "token_prefix",
        "answer",
        "source_sha",
        "budget",
        "duplicate",
        "state",
        "package",
        "runtime",
    ],
)
def test_followup_FULL_cannot_promote_changed_source_or_comparison(complete, mutation):
    root, run, config = complete
    path = run / "artifacts/baselines.json"
    rows = json.loads(path.read_bytes())
    if mutation == "prefix_flag":
        rows[0]["prefix_comparison"]["prefix_bit_exact"] = False
    elif mutation == "token_prefix":
        rows[0]["generated_token_ids"][100] = 6
    elif mutation == "answer":
        rows[0]["answer"] = "999"
    elif mutation == "source_sha":
        rows[0]["source_archive_sha256"] = "b" * 64
    elif mutation == "budget":
        rows[0]["effective_generation_policy"]["max_new_tokens"] = 16384
    elif mutation == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "state":
        tensor_path = run / "artifacts/prefill_states.pt"
        states = torch.load(tensor_path, weights_only=True)
        next(iter(states.values()))[0] += 1
        torch.save(states, tensor_path)
    elif mutation == "package":
        target = run / "artifacts/model_proof.json"
        value = json.loads(target.read_bytes())
        value["transformers_version"] = "new-version"
        target.write_bytes(builder.encoded(value))
    else:
        target = run / "artifacts/runtime.json"
        value = json.loads(target.read_bytes())
        value["policy"]["max_new_tokens"] = 16384
        target.write_bytes(builder.encoded(value))
    path.write_bytes(builder.encoded(rows))
    write_collection(run, config)
    with pytest.raises(ValueError):
        builder.audit_run(run, root)
