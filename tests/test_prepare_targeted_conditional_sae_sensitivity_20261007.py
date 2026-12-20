"""Actual CPU cached FULL, unavailable-gradient fallback, and strict evidence mutations.

Only the upstream real-checkpoint/FULL authority and loader are mocked. Native
generate, caches, BF16 leaves/heads, token scoring, restoration and the new FULL
auditor execute. This fixture does not attest the downloaded 27B model itself.
"""

import copy
import json
import shutil
import tomllib
import zipfile
from types import SimpleNamespace

import pytest
import torch
from test_native_conditional_jacobian import Block, Cache

from experiments.jobs import targeted_conditional_sae_sensitivity as science
from experiments.jobs.sae_precision_bridge import tensor_digest
from mindscopex_analysis.generation_patching import prefill_state_hook
from scripts import prepare_targeted_conditional_sae_sensitivity_20261007 as builder


class Head(torch.nn.Linear):
    """Small CPU weight matrix with a measured full native-sized vocabulary head."""

    def __init__(self):
        super().__init__(5120, 1, bias=False, dtype=torch.bfloat16)
        self.stage = 0
        with torch.no_grad():
            self.weight.zero_()
            self.weight[0, 0] = 0.125

    def forward(self, hidden):
        value = super().forward(hidden)
        logits = torch.full((*value.shape[:-1], 248320), -50.0, dtype=torch.bfloat16)
        if self.stage == 0:
            logits[..., 16] = value[..., 0] + 30
            logits[..., 18] = value[..., 0] + 1
        elif self.stage == 3:
            logits[..., 18] = value[..., 0] + 20
            logits[..., 15] = -value[..., 0] + 10
        else:
            logits[..., 248046] = value[..., 0] + 30
        return logits


class Model(torch.nn.Module):
    def __init__(self, inplace_failure=False):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([Block() for _ in range(64)])
        self.embedding = torch.nn.Embedding(32, 5120, dtype=torch.bfloat16)
        self.lm_head = Head()
        with torch.no_grad():
            self.embedding.weight.fill_(1)
        self.generation_config = SimpleNamespace(eos_token_id=248046)
        self.actual_generations = 0
        self.inplace_failure = inplace_failure
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self, input_ids, *, past_key_values, use_cache, attention_mask, position_ids, logits_to_keep
    ):
        assert use_cache is True and logits_to_keep == 1
        hidden = self.embedding(input_ids)
        self.lm_head.stage = past_key_values.length
        if past_key_values.length:
            cached = past_key_values.hidden
            hidden = hidden + (cached.square() if self.inplace_failure else cached) * 0.125
            if self.inplace_failure and torch.is_grad_enabled():
                cached.add_(0.25)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        past_key_values.length += input_ids.shape[1]
        past_key_values.hidden = hidden[:, -1:].clone()
        return SimpleNamespace(logits=self.lm_head(hidden[:, -1:]), past_key_values=past_key_values)

    def generate(self, **kwargs):
        assert kwargs["do_sample"] is False and kwargs["use_cache"] is True
        assert kwargs["num_beams"] == 1 and kwargs["max_new_tokens"] == 64
        self.actual_generations += 1
        cache, output, current, start = Cache(), kwargs["input_ids"].clone(), kwargs["input_ids"], 0
        for _ in range(3):
            values = self(
                input_ids=current,
                past_key_values=cache,
                use_cache=True,
                attention_mask=torch.ones(1, start + current.shape[1], dtype=torch.long),
                position_ids=torch.arange(start, start + current.shape[1]).unsqueeze(0),
                logits_to_keep=1,
            )
            token = values.logits[:, -1].argmax(-1).unsqueeze(-1)
            output = torch.cat([output, token], -1)
            start += current.shape[1]
            current = token
        assert output[0, -3:].tolist() == [16, 18, 248046]
        return output


class Processor:
    pad_token_id = eos_token_id = 248046

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return {"input_ids": torch.tensor([[2, 4, 6]])}

    def encode(self, text, **kwargs):
        return [15 + int(ch) for ch in text] if text.isdigit() else [17]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join("<|im_end|>" if i == 248046 else str(i - 15) for i in ids)


def repack(run):
    artifacts = run / "artifacts"
    raw = {
        p.name: p.read_bytes()
        for p in artifacts.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json"
    }
    config = tomllib.loads((run / "config.toml").read_text())
    manifest = {
        "run_name": config["run"]["name"],
        "job": science.JOB,
        "job_returncode": 0,
        "remote_run_dir": config["remote"]["output_root"] + "/" + config["run"]["name"],
        "files": [{"name": n, "size": len(v), "sha256": builder.digest(v)} for n, v in raw.items()],
    }
    raw["artifact_manifest.json"] = builder.encoded(manifest)
    (artifacts / "artifact_manifest.json").write_bytes(raw["artifact_manifest.json"])
    with zipfile.ZipFile(run / "artifacts.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in raw.items():
            archive.writestr(name, payload)
    zipped = (run / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": builder.digest(zipped),
        "archive_bytes": len(zipped),
        "baseline_rows": 1,
        "intervention_rows": 0,
        "json_files": {
            n: {"size": len(v), "sha256": builder.digest(v)}
            for n, v in raw.items()
            if n.endswith(".json")
        },
    }
    for name, value in (
        ("collection_receipt.json", receipt),
        ("collection_status.json", {"status": "collected", "compute_status": "validated_complete"}),
        (
            "exec_status.json",
            {
                "returncode": 0,
                "failure_codes": [],
                "done_marker_seen": True,
                "archive_sha256": receipt["archive_sha256"],
            },
        ),
    ):
        (run / name).write_bytes(builder.encoded(value))


@pytest.fixture(
    scope="module", params=[False, True], ids=["native-gradient", "inplace-unavailable"]
)
def actual_full(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("conditional")
    reference_config, ref, old, receipt = builder.reference(fresh=False)
    ref, old = copy.deepcopy(ref), copy.deepcopy(old)
    for path in (*builder.SOURCE_CLOSURE, builder.budget.own.MANIFEST_PATH):
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder.ROOT / path, destination)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model, processor = Model(request.param), Processor()
    case = next(c for c in ref["cases"] if c["case_id"] == science.CASE_ID)
    native = science.support.base.native
    with prefill_state_hook(
        model, [55], prompt_length=3, block_path_template=native.native.BLOCK
    ) as trace:
        row, captured = native.generate_case(
            model, processor, case, False, science.support.base.MODEL
        )
    ref["source_OFF_rows"][science.CASE_ID] = row
    ref["source_h0_sha256"][science.CASE_ID] = tensor_digest(trace.vectors[55])
    old["h0_by_case"][science.CASE_ID] = trace.vectors[55]
    old["head_input_by_case"][science.CASE_ID] = captured["head_input"]
    patch = pytest.MonkeyPatch()
    patch.setattr(builder, "reference", lambda **kwargs: (reference_config, ref, old, receipt))
    files, jobs, _ = builder.build_inputs(root=root)
    for path, raw in files.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    cp = root / jobs[0]["config"]
    manifest = ref["model_manifest"]
    proof = {
        **copy.deepcopy(ref["source_model_regime"]["model_proof"]),
        "model_id": science.support.base.MODEL,
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "native_consumed_files_attested": False,
        "head_dtype": "torch.bfloat16",
    }
    patch.setattr(science, "ROOT", root)
    patch.setattr(native, "load_model", lambda *args: (model, processor, proof))
    # Do not fabricate the three original 27B FULLs or the ON8192 authority.
    # Only this upstream boundary is mocked; this run's FULL checks remain real.
    patch.setattr(builder, "verify_sources", lambda *args, **kwargs: True)
    output = science.run(cp, root / "cpu_output")
    run = root / "results/runs" / output.name
    run.mkdir(parents=True)
    shutil.move(output, run / "artifacts")
    (run / "config.toml").write_bytes(cp.read_bytes())
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        for path in (*builder.SOURCE_CLOSURE, *files):
            archive.write(root / path, path)
    summary = json.loads((run / "artifacts/summary.json").read_bytes())
    (run / "artifacts/job.log").write_text(
        f"DONE native conditional sensitivity: gradient={summary['gradient_available']}; "
        f"96 finite slots; {summary['aliased_finite_probe_slots']} aliases\n"
    )
    repack(run)
    yield root, run, model, request.param, files
    patch.undo()
    torch.set_num_threads(previous_threads)


def test_actual_native_CPU_FULL_gradient_or_honest_finite_fallback(actual_full):
    root, run, model, unavailable, _ = actual_full
    before = {p: builder.digest(p.read_bytes()) for p in run.rglob("*") if p.is_file()}
    proof = builder.audit_run(run, root=root)
    assert proof["status"] == builder.STATUS
    assert proof["diagnostic_protocol_gate"] is True
    assert proof["gradient_available"] is (not unavailable)
    assert proof["finite_difference_available"] is True
    assert proof["available_finite_probe_slots"] == 96
    assert proof["native_baseline_generation_calls"] == 1
    assert model.actual_generations == 2  # Upstream toy1 + this run1, not97 generations.
    assert proof["free_generation_steering_tested"] is False
    assert proof["historical_named_snapshot_claimed"] is False
    assert {p: builder.digest(p.read_bytes()) for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "mutation",
    ["counter", "availability", "prefix", "identity_head", "native_head", "source_byte", "DONE"],
)
def test_fresh_FULL_native_conditional_evidence_mutation_fails(actual_full, tmp_path, mutation):
    source_root, source_run, _, _, files = actual_full
    for path in (*builder.SOURCE_CLOSURE, builder.budget.own.MANIFEST_PATH, *files):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / path, destination)
    run = tmp_path / "results/runs" / source_run.name
    shutil.copytree(source_run, run)
    if mutation in {"counter", "availability", "prefix"}:
        path = run / "artifacts/diagnostic.json"
        value = json.loads(path.read_bytes())
        if mutation == "counter":
            value["native_forward_invocations"] += 1
        elif mutation == "availability":
            value["finite_difference_available"] = False
        else:
            value["endpoint"]["prefix"] = [18]
        path.write_bytes(builder.encoded(value))
    elif mutation in {"identity_head", "native_head"}:
        path = run / "artifacts/probe_tensors.pt"
        probes = torch.load(path, weights_only=True)
        key = "identity_three_step" if mutation == "identity_head" else "native_baseline_bridge"
        probes[key]["heads"] = copy.deepcopy(probes[key]["heads"])
        probes[key]["heads"][0]["logits"][16] += 1
        torch.save(probes, path)
    elif mutation == "source_byte":
        (tmp_path / builder.CORE_PATH).write_text("different code")
    else:
        (run / "artifacts/job.log").write_text("DONE native conditional sensitivity: forged\n")
    repack(run)
    with pytest.raises((ValueError, KeyError)):
        builder.audit_run(run, root=tmp_path)


def test_frozen_support_model_id_is27_not_unrelated_native_helper_default9():
    assert science.support.base.MODEL == "Qwen/Qwen3.5-27B"
    assert science.support.base.native.native.MODEL == "Qwen/Qwen3.5-9B"
    assert science.support.base.MODEL != science.support.base.native.native.MODEL


def test_summary_does_not_pass_only_because_native_gradient_exists():
    result = {
        "identity_passed": True,
        "source_replay_passed": True,
        "gradient_available": True,
        "finite_difference_available": False,
        "attempts": [],
    }
    summary = science.evaluate(
        result, {"restoration": {"passed": True}, "failure": None}, complete=True
    )
    assert summary["technical_completed"] is True
    assert summary["diagnostic_protocol_gate"] is False


def test_source_archive_closure_pins_cached_kernel_and_auditor_dependencies():
    assert builder.CORE_PATH in builder.SOURCE_CLOSURE
    assert "src/mindscopex_analysis/native_local_jacobian.py" in builder.SOURCE_CLOSURE
    assert (
        "scripts/prepare_targeted_whole_clean_residual_patch_20261007.py" in builder.SOURCE_CLOSURE
    )
    assert builder.budget.JOB_PATH in builder.PINNED
    assert builder.budget.SCRIPT_PATH in builder.PINNED
