"""CPU-only integration smoke of the actual new dispatch, no GPU or remote calls."""

import json
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from experiments.jobs import layer_data_causal_screen_20261007 as job  # noqa: E402
from scripts import build_layer_data_expansion_20261007 as data  # noqa: E402


def test_actual_cohort_inventory_and_primary_type_control_contract():
    asset = data.build_asset()
    cases = job.native.cases_from_asset(asset)
    assert len(cases) == 100
    assert len(job.grid_units(cases)) == 14
    assert len(job.planned_attempts(cases, job.native.MODELS["27B"])) == 2890
    assert [c["correct_answer"] for c in job.control_cases(cases)] == ["5", "10"]
    assert all(c["primary_type"] == "relation" for c in job.control_cases(cases))
    for size in ("2B", "9B", "35B-A3B"):
        assert len(job.planned_attempts(cases, job.native.MODELS[size])) == 100


def test_exact_layer_bounds_and_donor_cf_policy():
    for bad in (True, -1, 1, 64, "55"):
        with pytest.raises(ValueError):
            job.checked_layer(bad)
    trap, clean, cf = ({"case_id": c, "condition": c} for c in ("trap", "clean", "counterfactual"))
    unit = {"trap": trap, "clean": clean, "counterfactual": cf}
    states = {
        c: {"residuals": {0: torch.full((5120,), v, dtype=torch.bfloat16)}}
        for c, v in (("trap", 1), ("clean", 2), ("counterfactual", 3))
    }
    for case, desired, kind in (
        (trap, 2, "exact_clean_state"),
        (clean, 1, "reverse_exact_trap_state"),
        (cf, 4, "paired_delta_transfer"),
    ):
        post, observed_kind = job.desired_post(case, unit, 0, states)
        assert torch.equal(post, torch.full((5120,), desired, dtype=torch.bfloat16))
        assert observed_kind == kind


@pytest.mark.parametrize("size", ("27B", "2B"))
def test_run_publishes_complete_artifacts_through_actual_builder_interface(
    tmp_path, monkeypatch, size, capsys
):
    # Two units share two controls: identity must execute once per recipient/site,
    # rather than rerun deterministic outputs once for every unit's control slot.
    cases = []
    for pair in ("pair_a", "pair_b"):
        for condition in ("trap", "clean"):
            cases.append(
                {
                    "case_id": pair + "_" + condition,
                    "pair_id": pair,
                    "condition": condition,
                    "primary_type": "premise",
                    "coarse_grid_member": True,
                    "correct_answer": "10",
                    "lure_answer": "5",
                    "prompt": condition,
                }
            )
    for gold in ("5", "10"):
        cases.append(
            {
                "case_id": "control_" + gold,
                "pair_id": "control_" + gold,
                "condition": "numeric_control",
                "primary_type": "relation",
                "coarse_grid_member": False,
                "correct_answer": gold,
                "lure_answer": "99",
                "prompt": gold,
            }
        )
    config = {"run": {"name": "smoke_" + size}, "model": {"id": job.native.MODELS[size]}}
    manifest = {"hidden_size": 5120}
    fake_builder = SimpleNamespace(
        load_inputs=lambda config, root: ({"cases": cases}, cases, manifest),
        random_directions=lambda width: {
            seed: torch.nn.functional.normalize(
                torch.randn(width, generator=torch.Generator().manual_seed(seed)), dim=0
            )
            for seed in job.support.frozen.SEEDS
        },
    )
    monkeypatch.setitem(
        sys.modules, "scripts.prepare_layer_data_causal_screen_20261007", fake_builder
    )
    import scripts

    monkeypatch.setattr(
        scripts, "prepare_layer_data_causal_screen_20261007", fake_builder, raising=False
    )
    monkeypatch.setattr(job, "load_toml", lambda path: config)
    monkeypatch.setattr(job, "LAYERS", (0,))
    monkeypatch.setattr(job, "CAPTURE", (0,))
    head = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    monkeypatch.setattr(job.native, "load_model", lambda *args: (head, None, {"mock": True}))
    monkeypatch.setattr(job, "find_output_head", lambda model: ("head", model))
    vectors = {
        c["case_id"]: torch.full((5120,), i + 1, dtype=torch.bfloat16) for i, c in enumerate(cases)
    }
    site_calls = []

    def fake_row(case, post):
        return {
            **case,
            "generation_calls": 1,
            "raw_text": str(float(post[0])),
            "generated_token_ids": [int(float(post[0]))],
            "prompt_token_ids": [cases.index(case) + 1],
            "first_head_logits": {"value": float(post[0])},
        }

    def baseline(model, processor, case, thinking, model_id, layers):
        assert thinking is False
        value = vectors[case["case_id"]]
        return fake_row(case, value), {
            "head_input": value.clone(),
            "residuals": {layer: value.clone() for layer in layers},
        }

    def site(model, processor, case, *, layer, arm, replacement):
        site_calls.append((case["case_id"], layer, arm))
        return fake_row(case, replacement), {
            "h0": vectors[case["case_id"]].clone(),
            "actual": replacement.clone(),
            "head_input": replacement.clone(),
        }

    monkeypatch.setattr(job.native, "generate_case", baseline)
    monkeypatch.setattr(job, "generate_site", site)
    destination = job.run(tmp_path / "unused.toml", tmp_path / "outputs")
    summary = json.loads((destination / "summary.json").read_text())
    runtime = json.loads((destination / "runtime.json").read_text())
    attempts = json.loads((destination / "attempt_ledger.json").read_text())
    rows = json.loads((destination / "response_ledger.json").read_text())
    assert summary["technical_completed"] and summary["causal_protocol_gate"]
    assert summary["n_planned_conditions"] == len(attempts)
    assert summary["n_actual_generations"] == sum(r["generation_calls"] for r in rows)
    assert runtime["restoration"]["passed"] is True
    assert runtime["restoration"]["weight_modification_performed"] is False
    assert runtime["head_dtype_modified"] is False
    assert (destination / "startup_validation.json").is_file()
    assert (destination / "prefill_states.pt").is_file()
    assert (destination / "edited_states.pt").is_file()
    assert "DONE layer data screen:" in capsys.readouterr().out
    if size == "27B":
        assert len([s for s in site_calls if s[2] == "identity"]) == len(cases)
        aliases = [r for r in rows if r["generation_calls"] == 0]
        assert len(aliases) >= 2
        parents = {r["condition_key"]: r for r in rows if r["generation_calls"] == 1}
        for alias in aliases:
            parent = parents[alias["alias_of_condition_key"]]
            assert alias["case_id"] == parent["case_id"]
            assert alias["layer_zero_based"] == parent["layer_zero_based"]
            assert alias["generated_token_ids"] == parent["generated_token_ids"]
    else:
        assert not site_calls
        assert summary["n_actual_generations"] == len(cases)


def test_incomplete_or_restoration_failure_cannot_pass_done_gate():
    attempts = [{"status": "not_run"}]
    for complete, identity, restoration in (
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ):
        assert not job.evaluate(
            [], attempts, complete=complete, identity=identity, restoration=restoration
        )["causal_protocol_gate"]


@pytest.mark.parametrize("failure_stage", ("model_load", "final_audit"))
def test_failures_keep_full_checkpoint_without_success_marker(
    tmp_path, monkeypatch, failure_stage, capsys
):
    case = {"case_id": "failure_probe", "coarse_grid_member": False, "condition": "trap"}
    config = {"run": {"name": "failure_probe"}, "model": {"id": job.native.MODELS["2B"]}}
    fake_builder = SimpleNamespace(
        load_inputs=lambda config, root: ({"cases": [case]}, [case], {"hidden_size": 5120}),
        random_directions=lambda width: {},
    )
    monkeypatch.setitem(
        sys.modules, "scripts.prepare_layer_data_causal_screen_20261007", fake_builder
    )
    import scripts

    monkeypatch.setattr(
        scripts, "prepare_layer_data_causal_screen_20261007", fake_builder, raising=False
    )
    monkeypatch.setattr(job, "load_toml", lambda path: config)
    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)

    def load_model(*args):
        if failure_stage == "model_load":
            raise RuntimeError("synthetic_model_load_failure")
        return model, None, {"mock": True}

    monkeypatch.setattr(job.native, "load_model", load_model)
    monkeypatch.setattr(job, "find_output_head", lambda model: ("head", model))
    checks = []

    def snapshot(*args):
        checks.append(True)
        if len(checks) == 2:
            raise RuntimeError("synthetic_final_device_failure")
        return {"test_only": True}

    monkeypatch.setattr(job, "weight_snapshot", snapshot)
    monkeypatch.setattr(
        job.native,
        "generate_case",
        lambda *args: (
            {**case, "generation_calls": 1},
            {"head_input": torch.zeros(5120, dtype=torch.bfloat16), "residuals": {}},
        ),
    )
    with pytest.raises((RuntimeError, ValueError)):
        job.run(tmp_path / "unused.toml", tmp_path / "out")
    destination = tmp_path / "out/failure_probe"
    runtime = json.loads((destination / "runtime.json").read_text())
    summary = json.loads((destination / "summary.json").read_text())
    assert not summary["causal_protocol_gate"]
    assert not runtime["restoration"]["passed"]
    assert (destination / "response_ledger.json").is_file()
    assert (destination / "prefill_states.pt").is_file()
    assert (destination / "edited_states.pt").is_file()
    assert "DONE layer data screen:" not in capsys.readouterr().out
    if failure_stage == "final_audit":
        assert runtime["continuity_audit_failure"]["type"] == "RuntimeError"
        assert summary["n_actual_generations"] == 1
    else:
        assert runtime["failure"]["type"] == "RuntimeError"
        assert summary["n_actual_generations"] == 0


@pytest.mark.parametrize("layer", (0, 23, 63))
def test_actual_native_generator_and_isolated_hooks_at_new_sites(layer):
    # Exercise the real native generate_case and the private observer bindings,
    # with only model weights/tokenizer replaced by a tiny deterministic CPU fake.
    class Processor:
        pad_token_id = None

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return {"input_ids": torch.tensor([[11, 12, 13]])}

        def encode(self, text, **kwargs):
            return [int(text)]

        def decode(self, ids, **kwargs):
            return "".join("<|im_end|>" if i == 64 else str(i) for i in ids)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList(
                torch.nn.Identity() for _ in range(64)
            )
            self.head = torch.nn.Linear(5120, 65, bias=False, dtype=torch.bfloat16)
            self.head.weight.data.zero_()
            self.generation_config = SimpleNamespace(eos_token_id=64)

        def get_output_embeddings(self):
            return self.head

        def generate(self, input_ids, **kwargs):
            value = torch.ones((1, input_ids.shape[1], 5120), dtype=torch.bfloat16)
            for block in self.model.language_model.layers:
                value = block(value)
            self.head(value[:, -1:])
            return torch.cat((input_ids, torch.tensor([[0, 64]])), dim=1)

    model, processor = Model(), Processor()
    case = {
        "case_id": "actual_hook_smoke",
        "primary_type": "premise",
        "family": "premise",
        "prompt": "CPU-only hook smoke, not research evidence",
        "correct_answer": "0",
        "lure_answer": "1",
    }
    original_hooks = job.support.base.hook_inventory(model)
    baseline, baseline_state = job.native.generate_case(
        model, processor, case, False, job.native.MODELS["27B"], job.CAPTURE
    )
    assert set(baseline_state["residuals"]) == set(range(64))
    own = baseline_state["residuals"][layer]
    identity, unchanged = job.generate_site(
        model, processor, case, layer=layer, arm="identity", replacement=own.clone()
    )
    edited, changed = job.generate_site(
        model, processor, case, layer=layer, arm="paired_state", replacement=own + 1
    )
    for field in ("raw_text", "prompt_token_ids", "generated_token_ids", "first_head_logits"):
        assert identity[field] == baseline[field]
    assert torch.equal(unchanged["h0"], own)
    assert torch.equal(unchanged["head_input"], baseline_state["head_input"])
    assert torch.equal(changed["h0"], own)
    assert torch.equal(changed["actual"], own + 1)
    assert torch.equal(changed["head_input"], baseline_state["head_input"] + 1)
    assert edited["prefill_capture_count"] == edited["applied_prefill_capture_count"] == 1
    assert edited["module_path"] == f"model.language_model.layers.{layer}"
    assert original_hooks == job.support.base.hook_inventory(model)
    assert not job.support.frozen.own.checked_layer.__globals__["own"].LAYERS == job.LAYERS
