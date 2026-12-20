"""Pure two-phase proposal; --apply is the ONLY queue/input mutation entrypoint.

Every encoded layer uses the same 186 cached OFF inputs. Only the explicit
DISC32 compiler permission authorizes fitting; source False flags remain intact.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_clean_clarification as clean  # noqa: E402
from experiments.jobs import greedy_counterfactual_behavior as behavior  # noqa: E402
from experiments.jobs import greedy_structural_sae_pipeline as pipeline  # noqa: E402
from experiments.jobs import sae_cached_type_causal as old_causal  # noqa: E402
from experiments.jobs import sae_cached_type_preflight as old_preflight  # noqa: E402
from experiments.jobs import sae_domain_transfer_preflight as original  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_cached_type_causal_20261006 as causal_source  # noqa: E402
from scripts import append_greedy_cached_type_preflight_20261006 as preflight_source  # noqa: E402
from scripts import append_greedy_clean_clarification_20261006 as clean_source  # noqa: E402
from scripts import append_greedy_counterfactual_behavior_20261006 as behavior_source  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_hagendorff_transfer_20261006 import run_directory  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import verified_files  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

QUEUE_PATH = "experiments/queues/greedy_20261006.json"
STATE_PATH = "results/analysis/greedy_20261006/state.json"
JOB_PATH = "experiments/jobs/greedy_structural_sae_pipeline.py"
BUILDER_PATH = "scripts/append_greedy_structural_sae_pipeline_20261006.py"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
STRUCTURAL_BUILDER = "scripts.append_greedy_structural_numeric_screen_v2_20261006"
HELPERS = (
    "experiments/jobs/greedy_counterfactual_behavior.py",
    "experiments/jobs/sae_cached_type_preflight.py",
    "experiments/jobs/sae_cached_type_causal.py",
    "experiments/jobs/sae_domain_transfer_preflight.py",
    "src/mindscopex_analysis/pinned_qwen35_9b.py",
    "src/mindscopex_analysis/pinned_weight_provenance.py",
    "src/mindscopex_analysis/generation_patching.py",
    "src/mindscopex_analysis/qwen_scope.py",
    "experiments/jobs/greedy_structural_numeric_screen.py",
    "experiments/jobs/greedy_structural_numeric_screen_v2.py",
    "scripts/append_greedy_structural_numeric_screen_v2_20261006.py",
)
JSON_FILES = (
    "startup_validation.json",
    "config_snapshot.json",
    "frozen_source.json",
    "baselines.json",
    "responses.json",
    "identity.json",
    "fidelity_checks.json",
    "reconstruction_metrics.json",
    "retained_topk_activations.json",
    "summary.json",
    "progress.json",
    "provenance_validation.json",
    "model_proof.json",
    "runtime.json",
    "artifact_manifest.json",
)
COMMON_TENSORS = ("cached_states.pt", "cached_data.pt", "captured_states.pt", "applied_states.pt")
ENCODE_TENSORS = (
    "decoder_bank.pt",
    "reconstruction_states_fp32.pt",
    "reconstruction_error_fp32.pt",
    "replacement_states_bf16.pt",
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def sha(raw):
    return old_preflight.digest(raw)


def equal_payload(first, second):
    if torch.is_tensor(first) or torch.is_tensor(second):
        return old_preflight.same_tensor(first, second)
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(equal_payload(first[k], second[k]) for k in first)
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(
            equal_payload(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def tensor_bytes(value, existing=None):
    """Existing immutable bytes win ONLY after exact typed tensor/payload verification."""
    if existing is not None and Path(existing).exists():
        raw = Path(existing).read_bytes()
        prior = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if not equal_payload(prior, value):
            raise ValueError("Existing_frozen_tensor_payload_changed")
        return raw
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def paths(phase, layer, chunk=0):
    name = pipeline.name_for(phase, layer, chunk)
    prefix = f"experiments/assets/{name}"
    return {
        "cohort": prefix + "_cohort.json",
        "anchor": prefix + "_anchors.pt",
        "data": prefix + "_data.pt",
        "config": f"experiments/configs/{name}.toml",
    }


def completed(root, plan, state, identifier, auditor):
    entries = [e for e in plan["jobs"] if e["id"] == identifier]
    prior = state.get("jobs", {}).get(identifier, {})
    if (
        len(entries) != 1
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entries[0])
        or prior.get("config") != entries[0]["config"]
    ):
        raise ValueError("Exact_verified_completed_source_required_" + identifier)
    run = run_directory(Path(root), prior.get("run_dir"))
    if (
        not run.is_relative_to(Path(root) / "results/runs")
        or (run / "config.toml").read_bytes() != (Path(root) / entries[0]["config"]).read_bytes()
    ):
        raise ValueError("Source_submitted_config_or_directory_changed")
    proof = auditor(run, root=root)
    closure = {
        "job_id": identifier,
        "run_directory": run.relative_to(root).as_posix(),
        "fingerprint": prior["fingerprint"],
        "config": prior["config"],
        "config_sha256": sha((run / "config.toml").read_bytes()),
        "archive_sha256": proof["archive_sha256"],
        "source_zip_sha256": sha((run / "source.zip").read_bytes()),
        "collection_receipt_sha256": sha((run / "collection_receipt.json").read_bytes()),
        "file_sha256": proof["file_sha256"],
    }
    return run, proof, closure


def values(run, *names):
    return {name: json.loads((run / "artifacts" / name).read_bytes()) for name in names}


def validate_response(row, case, baseline, layer, phase):
    role = pipeline.ENCODE_ROLE if phase == "encode" else pipeline.CAUSAL_ROLE
    if row.get("evaluation_role") != role:
        raise ValueError("Actual_new_protocol_role_changed")
    # Reuse the unchanged numeric/EOS/prefill codec, not the old study's role.
    adapted = {**row, "evaluation_role": old_preflight.ROLE}
    preflight_source.validate_response(adapted, case, baseline, layer)


def verified_parent_recipe(root, asset, phase):
    """Reaudit immutable source closure; unrelated live job status is not consulted."""
    plan = json.loads((root / QUEUE_PATH).read_bytes())
    closure = asset["source_closure"] + ([asset["encode_source"]] if phase == "causal" else [])
    virtual_state = {"jobs": {}}
    for source in closure:
        matches = [entry for entry in plan["jobs"] if entry["id"] == source["job_id"]]
        if len(matches) != 1 or fingerprint(matches[0]) != source["fingerprint"]:
            raise ValueError("Immutable_source_queue_recipe_changed")
        virtual_state["jobs"][source["job_id"]] = {
            "status": "succeeded",
            "fingerprint": source["fingerprint"],
            "config": source["config"],
            "run_dir": source["run_directory"],
        }
    if phase == "encode":
        return pooled_source(root, plan, virtual_state, asset["layer"])
    source = asset["encode_source"]
    run = (root / source["run_directory"]).resolve()
    proof = audit_run(run, root=root)
    if proof["source_fidelity_gate"] is not True:
        raise ValueError("Ancestral_encode_identity_fidelity_false")
    expected = values(run, "frozen_source.json")["frozen_source.json"]
    sparse = values(run, "retained_topk_activations.json")["retained_topk_activations.json"]
    decoder = tensor(run, "decoder_bank.pt")
    parent = pipeline.fit_banks(expected, sparse, decoder["decoder_norms"])
    chunk = asset["bank_chunk"]
    expected.update(
        retained_topk=sparse,
        selection_parent=parent,
        selection={**parent, "banks": parent["banks"][chunk * 4 : (chunk + 1) * 4]},
        encode_source_fidelity_gate=True,
        encode_source=source,
        bank_chunk=chunk,
        bank_chunks=math.ceil(len(parent["banks"]) / 4),
        bank_partition_recipe="all_frozen_banks_in_contiguous_chunks_of_at_most_four",
    )
    return expected, tensor(run, "cached_states.pt"), decoder


def tensor(run, name):
    return torch.load(run / "artifacts" / name, map_location="cpu", weights_only=True)


def pooled_source(root, plan, state, layer):
    """All five behavior jobs and both per-layer cache jobs must be actual FULL success."""
    root = Path(root).resolve()
    structural_source = importlib.import_module(STRUCTURAL_BUILDER)
    base_run, base_proof, base_closure = completed(
        root,
        plan,
        state,
        behavior.NAME,
        behavior_source.audit_run,
    )
    base = values(base_run, "case_metadata.json", "baselines.json", "model_proof.json")
    base_states = tensor(base_run, "off_prefill_states.pt")
    clean_run, _, clean_closure = completed(
        root,
        plan,
        state,
        clean.NAME,
        lambda run, root: clean_source.audit_run(run, root=root, plan=plan, state=state),
    )
    clar = values(clean_run, "case_metadata.json", "baselines.json", "model_proof.json")
    clar_states = tensor(clean_run, "off_prefill_states.pt")
    fresh_cases, fresh_rows, fresh_states, closure = [], [], {}, [base_closure, clean_closure]
    proofs = [base_proof["model_proof"], clar["model_proof.json"]]
    for chunk in (1, 2, 3):
        run, proof, evidence = completed(
            root,
            plan,
            state,
            structural_source.name_for(chunk),
            structural_source.audit_run,
        )
        data = values(run, "case_metadata.json", "baselines.json")
        fresh_cases.extend(data["case_metadata.json"])
        fresh_rows.extend(data["baselines.json"])
        own_states = tensor(run, "off_prefill_states.pt")
        if set(own_states) & set(fresh_states):
            raise ValueError("Duplicate_structural_source_case")
        fresh_states.update(own_states)
        proofs.append(proof["model_proof"])
        closure.append(evidence)
    pf_run, pf_proof, pf_closure = completed(
        root,
        plan,
        state,
        old_preflight.name_for_layer(layer),
        preflight_source.audit_run,
    )
    if pf_proof["source_fidelity_gate"] is not True:
        raise ValueError("Original_cached_layer_fidelity_false")
    causal_run, causal_proof, causal_closure = completed(
        root,
        plan,
        state,
        old_causal.name_for_layer(layer),
        causal_source.audit_run,
    )
    proofs.extend((pf_proof["model_proof"], causal_proof["model_proof"]))
    closure.extend((pf_closure, causal_closure))
    if any(
        any(not behavior.typed_equal(p[k], proofs[0][k]) for k in pipeline.PROOF_FIELDS)
        for p in proofs[1:]
    ):
        raise ValueError("All_source_model_proofs_must_match")
    old_cases = base["case_metadata.json"]
    clar_cases = [c for c in clar["case_metadata.json"] if c.get("source_case_id")]
    if len(old_cases) != 68 or len(clar_cases) != 16 or len(fresh_cases) != 96:
        raise ValueError("Exact_68_plus_16_plus_96_source_inventory_required")
    old_off = {r["case_id"]: r for r in base["baselines.json"] if r["enable_thinking"] is False}
    new_off = {r["case_id"]: r for r in clar["baselines.json"] if r["enable_thinking"] is False}
    fresh_off = {r["case_id"]: r for r in fresh_rows if r["enable_thinking"] is False}
    arithmetic = values(
        causal_run, "baselines.json", "frozen_source.json", "sparse_activations.json"
    )
    arithmetic_rows = arithmetic["baselines.json"][68:]
    arithmetic_states = tensor(causal_run, "all_states.pt")
    if len(arithmetic_rows) != 6 or [r["case_id"] for r in arithmetic_rows] != [
        c["case_id"] for c in old_causal.arithmetic_cases()
    ]:
        raise ValueError("Exactly_six_frozen_arithmetic_controls_required")
    for cid, source in old_off.items():
        if not old_preflight.same_tensor(
            base_states[cid][layer], arithmetic_states[cid]
        ) or not behavior.typed_equal(
            arithmetic["baselines.json"][
                [r["case_id"] for r in arithmetic["baselines.json"]].index(cid)
            ],
            source,
        ):
            raise ValueError("Original_68_causal_cache_not_exact_source")
    cases, baselines, states, fit_pairs = [], [], {}, []

    def add(case, row, h0, partition):
        case = {**case, "evaluation_partition": partition}
        cases.append(case)
        baselines.append({**row, "evaluation_partition": partition})
        states[case["case_id"]] = h0

    replacements = {c["source_case_id"]: c for c in clar_cases}
    old_lookup = {c["case_id"]: c for c in old_cases}
    for case in old_cases:
        scope = case["split"]
        partition = (
            "original_clean_auxiliary"
            if scope == "discovery" and case["condition"] == "clean"
            else "discovery"
            if scope == "discovery"
            else "original_parameter_dev"
            if scope == "internal_heldout_development"
            else "counterfactual_safety"
        )
        add(case, old_off[case["case_id"]], base_states[case["case_id"]][layer], partition)
        if partition == "discovery":
            old_clean = case["case_id"].removesuffix("__trap") + "__clean"
            new_clean = replacements[old_clean]
            if any(
                new_clean[k] != old_lookup[old_clean][k]
                for k in (
                    "facts",
                    "correct_answer",
                    "lure_answer",
                    "semantic_group",
                    "primary_type",
                )
            ):
                raise ValueError("Clarified_clean_fact_target_or_gold_changed")
            fit_pairs.append(
                {
                    "pair_id": case["pair_id"],
                    "trap_case_id": case["case_id"],
                    "clean_case_id": new_clean["case_id"],
                    "primary_type": case["primary_type"],
                    "semantic_group": case["semantic_group"],
                    "fit_split": "discovery",
                    "feature_selection_allowed": True,
                    "permission_source": "explicit_ROOT_new_DISC32_compiler_protocol",
                }
            )
    for case in clar_cases:
        add(case, new_off[case["case_id"]], clar_states[case["case_id"]][layer], "discovery")
    fresh_pairs = {}
    for case in fresh_cases:
        scope = case["split"]
        partition = (
            "discovery"
            if scope == "discovery"
            else (
                "new_family_dev"
                if scope == "internal_heldout_development"
                else "counterfactual_safety"
            )
        )
        add(case, fresh_off[case["case_id"]], fresh_states[case["case_id"]][layer], partition)
        if partition == "discovery":
            fresh_pairs.setdefault(case["pair_id"], {})[case["condition"]] = case
    for pair_id, sides in fresh_pairs.items():
        trap, normal = sides["trap"], sides["clean"]
        fit_pairs.append(
            {
                "pair_id": pair_id,
                "trap_case_id": trap["case_id"],
                "clean_case_id": normal["case_id"],
                "primary_type": trap["primary_type"],
                "semantic_group": trap["semantic_group"],
                "fit_split": "discovery",
                "feature_selection_allowed": True,
                "permission_source": "explicit_ROOT_new_DISC32_compiler_protocol",
            }
        )
    for case, row in zip(old_causal.arithmetic_cases(), arithmetic_rows, strict=True):
        add(case, row, arithmetic_states[case["case_id"]], "arithmetic_safety")
    retained = values(pf_run, "retained_topk_activations.json")["retained_topk_activations.json"]
    reused_ids = [c["case_id"] for c in old_cases] + [r["case_id"] for r in arithmetic_rows]
    retained.update(
        {
            r["case_id"]: pipeline.sparse_record(
                arithmetic["sparse_activations.json"][r["case_id"]]
            )
            for r in arithmetic_rows
        }
    )
    decoder = tensor(pf_run, "decoder_bank.pt")
    reuse = {
        "sparse": retained,
        "columns": tensor(causal_run, "decoder_columns.pt")["columns"],
        "decoder_norms": decoder["decoder_norms"],
        "bias": tensor(pf_run, "retained_decoder.pt")["bias"],
        "reconstruction": tensor(pf_run, "reconstruction_states_fp32.pt"),
    }
    asset = {
        "schema_version": 1,
        "layer": layer,
        "cases": cases,
        "cached_baselines": baselines,
        "behavior_rows": base["baselines.json"]
        + [r for r in clar["baselines.json"] if r["case_id"] in {c["case_id"] for c in clar_cases}]
        + fresh_rows,
        "fit_pairs": fit_pairs,
        "reused_case_ids": reused_ids,
        "source_model_proof": proofs[0],
        "sae_provenance": pf_proof["sae_provenance"],
        "source_closure": closure,
        "source_feature_permissions_unchanged": {
            "original_behavior": False,
            "clean_clarification": False,
            "structural_behavior": False,
            "original_preflight": False,
        },
        "automatic_source_feature_gate_reinterpreted": False,
        "explicit_compiler_permission": "exactly_DISC32_fit_pairs_only",
        "independent_final_test": False,
        "scientific_sae_trust_established": False,
        "interpretation_limit": pipeline.LIMITATION,
    }
    pipeline.validate_asset(asset, states)
    return asset, states, reuse


def helper_pins(root):
    return {path: sha((root / path).read_bytes()) for path in (JOB_PATH, BUILDER_PATH, *HELPERS)}


def config_recipe(root, asset_raw, states_raw, data_raw, phase, layer, chunk=0):
    path = paths(phase, layer, chunk)
    return {
        "run": {"name": pipeline.name_for(phase, layer, chunk), "job": pipeline.JOB},
        "model": {
            "id": behavior.MODEL,
            "revision": behavior.REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "sae": {
            "layer": layer,
            "repo_id": original.SAE_REPO,
            "revision": original.SAE_REVISION,
            "training_model_id": original.TRAINING_MODEL,
            "d_model": 4096,
            "d_sae": 65536,
            "top_k": 50,
            "dtype": "float32",
            "device": "cpu",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "max_new_tokens": 64,
            "system_prompt": behavior.MAIN_SYSTEM,
            "enable_thinking": False,
            "use_cache": True,
        },
        "probe": {
            "phase": phase,
            "chunk": chunk,
            "token_site": "last",
            "evaluation_role": pipeline.ENCODE_ROLE if phase == "encode" else pipeline.CAUSAL_ROLE,
            "cohort_path": path["cohort"],
            "cohort_sha256": sha(asset_raw),
            "anchor_path": path["anchor"],
            "anchor_sha256": sha(states_raw),
            "data_path": path["data"],
            "data_sha256": sha(data_raw),
        },
        "diagnostic": {
            "independent_final_test": False,
            "scientific_sae_trust_established": False,
            "original_source_flags_changed": False,
            "fit_only_explicit_DISC32": True,
            "whole_reconstruction_is_feature_ablation": False,
        },
        "provenance": {
            "cohort_path": path["cohort"],
            "cohort_sha256": sha(asset_raw),
            "anchor_path": path["anchor"],
            "anchor_sha256": sha(states_raw),
            "data_path": path["data"],
            "data_sha256": sha(data_raw),
            "job_source_sha256": sha((root / JOB_PATH).read_bytes()),
        },
        "source_pins": helper_pins(root),
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def toml_bytes(config):
    return (
        "# Explicit two-phase DEVELOPMENT study; default prepare writes nothing.\n"
        + "".join(
            f"[{section}]\n"
            + "".join(
                json.dumps(key) + " = " + behavior_source.toml_value(value) + "\n"
                for key, value in content.items()
            )
            + "\n"
            for section, content in config.items()
        )
    ).encode()


def validate_inputs(config, asset, states, data, *, root=ROOT, check_files=True):
    phase, layer, chunk = config["probe"]["phase"], config["sae"]["layer"], config["probe"]["chunk"]
    expected_name = pipeline.name_for(phase, layer, chunk)
    pipeline.validate_asset(asset, states)
    if asset["layer"] != layer or not behavior.typed_equal(
        config["run"],
        {"name": expected_name, "job": pipeline.JOB},
    ):
        raise ValueError("Phase_layer_and_run_identity_mismatch")
    if not behavior.typed_equal(
        config["generation"],
        {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "max_new_tokens": 64,
            "system_prompt": behavior.MAIN_SYSTEM,
            "enable_thinking": False,
            "use_cache": True,
        },
    ):
        raise ValueError("Fixed_MAIN_greedy_OFF64_protocol_required")
    if not behavior.typed_equal(
        config.get("model"),
        {
            "id": behavior.MODEL,
            "revision": behavior.REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
    ) or not behavior.typed_equal(
        config.get("sae"),
        {
            "layer": layer,
            "repo_id": original.SAE_REPO,
            "revision": original.SAE_REVISION,
            "training_model_id": original.TRAINING_MODEL,
            "d_model": 4096,
            "d_sae": 65536,
            "top_k": 50,
            "dtype": "float32",
            "device": "cpu",
        },
    ):
        raise ValueError("Exact_pinned_model_and_layer_SAE_coordinates_required")
    if not behavior.typed_equal(
        config.get("diagnostic"),
        {
            "independent_final_test": False,
            "scientific_sae_trust_established": False,
            "original_source_flags_changed": False,
            "fit_only_explicit_DISC32": True,
            "whole_reconstruction_is_feature_ablation": False,
        },
    ):
        raise ValueError("Scientific_scope_or_permission_changed")
    if phase == "encode":
        if set(data["sparse"]) != set(asset["reused_case_ids"]) or len(data["sparse"]) != 74:
            raise ValueError("74_original_signed_encodings_required")
    else:
        if asset.get("encode_source_fidelity_gate") is not True:
            raise ValueError("Verified_encode_identity_gate_required")
        if not 0 < len(asset["selection"]["banks"]) <= 4:
            raise ValueError("One_to_four_prespecified_frozen_banks_required")
        pipeline.validate_decoder(data, asset["retained_topk"])
        parent = asset["selection_parent"]
        if not behavior.typed_equal(
            asset["selection"],
            {**parent, "banks": parent["banks"][chunk * 4 : (chunk + 1) * 4]},
        ):
            raise ValueError("Immutable_contiguous_full_bank_partition_required")
    if check_files:
        root = Path(root)
        for kind in ("cohort", "anchor", "data"):
            if (
                sha((root / config["probe"][kind + "_path"]).read_bytes())
                != config["probe"][kind + "_sha256"]
            ):
                raise ValueError("Frozen_pipeline_asset_SHA_mismatch")
        if not behavior.typed_equal(config["source_pins"], helper_pins(root)):
            raise ValueError("Frozen_job_or_shared_helper_source_changed")
        recipe = config_recipe(
            root,
            (root / config["probe"]["cohort_path"]).read_bytes(),
            (root / config["probe"]["anchor_path"]).read_bytes(),
            (root / config["probe"]["data_path"]).read_bytes(),
            phase,
            layer,
            chunk,
        )
        if not behavior.typed_equal(config, recipe):
            raise ValueError("Whole_immutable_pipeline_config_recipe_changed")
    return phase, layer


def proposed_job(config_path, config, dependencies):
    phase = config["probe"]["phase"]
    entry = job(
        config["run"]["name"],
        config_path,
        "All186 identity/whole signed reconstruction; descriptive quality only"
        if phase == "encode"
        else "Frozen DISC32 banks across all186 targets; matched random controls",
        timeout=1800 if phase == "encode" else 3600,
        dependencies=dependencies,
    )
    entry.update(
        evaluation_role=pipeline.ENCODE_ROLE if phase == "encode" else pipeline.CAUSAL_ROLE,
        min_remaining_seconds=600 if phase == "encode" else 1800,
        analysis=[
            {
                "argv": [CPU_PYTHON, "{repo_root}/" + BUILDER_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 900,
            }
        ],
    )
    return entry


def build_encode_inputs(root, plan, state):
    root, files, jobs = Path(root).resolve(), {}, []
    for layer in pipeline.LAYERS:
        asset, states, reuse = pooled_source(root, plan, state, layer)
        path = paths("encode", layer)
        asset_raw = encoded(asset)
        states_raw = tensor_bytes(states, root / path["anchor"])
        data_raw = tensor_bytes(reuse, root / path["data"])
        config = config_recipe(root, asset_raw, states_raw, data_raw, "encode", layer)
        files.update(
            {
                path["cohort"]: asset_raw,
                path["anchor"]: states_raw,
                path["data"]: data_raw,
                path["config"]: toml_bytes(config),
            }
        )
        jobs.append(
            proposed_job(path["config"], config, [c["job_id"] for c in asset["source_closure"]])
        )
    return files, jobs


def build_causal_inputs(root, plan, state):
    root, files, jobs, skipped = Path(root).resolve(), {}, [], []
    for layer in pipeline.LAYERS:
        name = pipeline.name_for("encode", layer)
        if state.get("jobs", {}).get(name, {}).get("status") != "succeeded":
            skipped.append({"layer": layer, "reason": "encode_not_verified_complete"})
            continue
        run, proof, closure = completed(root, plan, state, name, audit_run)
        if proof["source_fidelity_gate"] is not True:
            skipped.append({"layer": layer, "reason": "encode_identity_fidelity_false"})
            continue
        asset = values(run, "frozen_source.json")["frozen_source.json"]
        states = tensor(run, "cached_states.pt")
        sparse = values(run, "retained_topk_activations.json")["retained_topk_activations.json"]
        decoder = tensor(run, "decoder_bank.pt")
        selection = pipeline.fit_banks(asset, sparse, decoder["decoder_norms"])
        if not selection["banks"]:
            skipped.append(
                {"layer": layer, "reason": "no_qualified_positive_banks", "selection": selection}
            )
            continue
        for chunk in range(math.ceil(len(selection["banks"]) / 4)):
            path = paths("causal", layer, chunk)
            own = {
                **asset,
                "retained_topk": sparse,
                "selection_parent": selection,
                "selection": {
                    **selection,
                    "banks": selection["banks"][chunk * 4 : (chunk + 1) * 4],
                },
                "encode_source_fidelity_gate": True,
                "encode_source": closure,
                "bank_chunk": chunk,
                "bank_chunks": math.ceil(len(selection["banks"]) / 4),
                "bank_partition_recipe": "all_frozen_banks_in_contiguous_chunks_of_at_most_four",
            }
            raw = encoded(own)
            states_raw = tensor_bytes(states, root / path["anchor"])
            data_raw = tensor_bytes(decoder, root / path["data"])
            config = config_recipe(root, raw, states_raw, data_raw, "causal", layer, chunk)
            files.update(
                {
                    path["cohort"]: raw,
                    path["anchor"]: states_raw,
                    path["data"]: data_raw,
                    path["config"]: toml_bytes(config),
                }
            )
            jobs.append(proposed_job(path["config"], config, [name]))
    return files, jobs, skipped


def prepare(queue_path, state_path, *, phase, root=ROOT, apply=False):
    root, queue_path, state_path = Path(root).resolve(), Path(queue_path), Path(state_path)
    before = queue_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_path.read_bytes())
    if phase == "encode":
        files, additions = build_encode_inputs(root, plan, state)
        skipped = []
    elif phase == "causal":
        files, additions, skipped = build_causal_inputs(root, plan, state)
    else:
        raise ValueError("Encode_or_causal_phase_required")
    merged = append_only(plan, additions)
    validate_plan(merged, root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue_changed_during_pure_prepare")
    validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
    if apply:
        for path, raw in files.items():
            target = root / path
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("Immutable_generated_input_already_exists_" + path)
        for path, raw in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(raw)
        for entry in additions:
            config = tomllib.loads((root / entry["config"]).read_text())
            validate_provenance_assets(config, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_before_append")
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        atomic_json(queue_path, merged)
    return {
        "phase": phase,
        "applied": apply,
        "writes": len(files) + 1 if apply else 0,
        "jobs": additions,
        "skipped": skipped,
        "file_sha256": {path: sha(raw) for path, raw in files.items()},
        "independent_final_test": False,
    }


def audit_run(run_dir, *, root=ROOT):
    """FULL transport + ancestral receipts + actual input/pre/post vectors, never partial."""
    run, root = Path(run_dir).resolve(), Path(root).resolve()
    config = tomllib.loads((run / "config.toml").read_text())
    extra_json = (
        ("sae_provenance.json",) if config["probe"]["phase"] == "encode" else ("selection.json",)
    )
    values_by_file, hashes, receipt = verified_files(run, JSON_FILES + extra_json)
    pipeline.validate_startup_receipt(values_by_file["startup_validation.json"])
    asset = values_by_file["frozen_source.json"]
    phase, layer, chunk = config["probe"]["phase"], config["sae"]["layer"], config["probe"]["chunk"]
    name = pipeline.name_for(phase, layer, chunk)
    manifest = values_by_file["artifact_manifest.json"]
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != pipeline.JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
        or not behavior.typed_equal(config, values_by_file["config_snapshot.json"])
        or not behavior.typed_equal(values_by_file["baselines.json"], asset["cached_baselines"])
    ):
        raise ValueError("Actual_manifest_or_frozen_configuration_changed")
    required_tensors = COMMON_TENSORS + (ENCODE_TENSORS if phase == "encode" else ())
    all_tensors = {filename: tensor(run, filename) for filename in required_tensors}
    states, data = all_tensors["cached_states.pt"], all_tensors["cached_data.pt"]
    validate_inputs(config, asset, states, data, root=root)
    parent_asset, parent_states, parent_data = verified_parent_recipe(root, asset, phase)
    if (
        not behavior.typed_equal(parent_asset, asset)
        or not equal_payload(parent_states, states)
        or not equal_payload(parent_data, data)
    ):
        raise ValueError("Exact_verified_source_cohort_states_or_signed_cache_changed")
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        if uploaded.testzip() is not None or len(uploaded.namelist()) != len(
            set(uploaded.namelist())
        ):
            raise ValueError("Uploaded_source_CRC_or_duplicate_mismatch")
        if (
            uploaded.read(paths(phase, layer, chunk)["config"])
            != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Actually_uploaded_execution_config_changed")
        if uploaded.read(config["probe"]["cohort_path"]) != encoded(asset):
            raise ValueError("Uploaded_frozen_cohort_changed")
        expected_provenance = {
            "cohort": {
                "path": config["remote"]["repo_dir"] + "/" + config["probe"]["cohort_path"],
                "sha256": sha(encoded(asset)),
                "size_bytes": len(encoded(asset)),
            }
        }
        if not behavior.typed_equal(
            values_by_file["provenance_validation.json"], expected_provenance
        ):
            raise ValueError("Actual_pre_model_cohort_provenance_validation_changed")
        for path, fingerprint_value in config["source_pins"].items():
            if sha(uploaded.read(path)) != fingerprint_value:
                raise ValueError("Actually_uploaded_helper_source_changed")
        for kind, filename in (("anchor", "cached_states.pt"), ("data", "cached_data.pt")):
            raw = uploaded.read(config["probe"][kind + "_path"])
            if sha(raw) != config["probe"][kind + "_sha256"] or not equal_payload(
                torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True),
                all_tensors[filename],
            ):
                raise ValueError("Uploaded_and_actual_cached_tensor_payload_changed")
    proof = values_by_file["model_proof.json"]
    behavior.validate_model_proof(proof)
    if any(
        not behavior.typed_equal(proof[k], asset["source_model_proof"][k])
        for k in pipeline.PROOF_FIELDS
    ):
        raise ValueError("Actual_verified_model_proof_changed")
    runtime = values_by_file["runtime.json"]
    for key, value in {
        "phase": phase,
        "layer": layer,
        "model_proof": proof,
        "policy": behavior.policy(False),
        "block_path": original.BLOCK_PATH,
        "source_baselines": 186,
        "model_training": False,
        "signed_topk_preserved": True,
        "reconstruction_error_retained": phase == "causal",
        "head_dtype": "torch.bfloat16",
        "actual_prefill_inside_generate": True,
    }.items():
        if not behavior.typed_equal(runtime.get(key), value):
            raise ValueError("Actual_runtime_policy_or_model_changed")
    if phase == "encode" and not behavior.typed_equal(
        values_by_file["sae_provenance.json"],
        asset["sae_provenance"],
    ):
        raise ValueError("Actual_pinned_SAE_loading_provenance_changed")
    if phase == "causal" and not behavior.typed_equal(
        values_by_file["selection.json"],
        asset["selection"],
    ):
        raise ValueError("Actual_frozen_bank_selection_changed")
    for source in asset["source_closure"] + ([asset["encode_source"]] if phase == "causal" else []):
        source_run = (root / source["run_directory"]).resolve()
        if not source_run.is_relative_to(root / "results/runs"):
            raise ValueError("Ancestor_source_path_outside_runs")
        for filename, field in (
            ("artifacts.zip", "archive_sha256"),
            ("source.zip", "source_zip_sha256"),
            ("config.toml", "config_sha256"),
            ("collection_receipt.json", "collection_receipt_sha256"),
        ):
            if sha((source_run / filename).read_bytes()) != source[field]:
                raise ValueError("Immutable_ancestor_archive_or_receipt_changed")
    rows = values_by_file["responses.json"]
    identities, checks = values_by_file["identity.json"], values_by_file["fidelity_checks.json"]
    baselines = {r["case_id"]: r for r in asset["cached_baselines"]}
    cases = {c["case_id"]: c for c in asset["cases"]}
    captured, applied = all_tensors["captured_states.pt"], all_tensors["applied_states.pt"]
    sparse = values_by_file["retained_topk_activations.json"]
    if set(sparse) != set(cases):
        raise ValueError("Every_186_signed_sparse_record_required")
    selection = asset.get("selection")
    expected = (
        [
            {"case_id": cid, "arm": arm}
            for arm in ("identity", "reconstruction_only")
            for cid in cases
        ]
        if phase == "encode"
        else pipeline.matrix(asset["cases"], selection["banks"])
    )
    if len(rows) != len(expected):
        raise ValueError("Whole_planned_denominator_required")
    if phase == "causal" and len(identities) != 186 or phase == "encode" and identities:
        raise ValueError("Actual_identity_denominator_changed")
    expected_keys = set()
    check_recomputed = []
    decoder = all_tensors["decoder_bank.pt"] if phase == "encode" else data
    directions = pipeline.validate_decoder(decoder, sparse)
    coefficients = {cid: old_causal.sparse_values(value) for cid, value in sparse.items()}
    banks = {} if selection is None else {b["bank_id"]: b for b in selection["banks"]}

    def inspect_row(row, replacement, key, arm):
        cid, case, baseline = row["case_id"], cases[row["case_id"]], baselines[row["case_id"]]
        if key in expected_keys or key not in captured or key not in applied:
            raise ValueError("Missing_or_duplicate_actual_prefill_tensor")
        expected_keys.add(key)
        for name, value in (("pre", captured[key]), ("post", applied[key])):
            if not old_preflight.state_ok(value):
                raise ValueError("Actual_" + name + "_tensor_dtype_shape_finite_mismatch")
        validate_response(row, case, baseline, layer, phase)
        if (
            row.get("layer") != layer
            or row.get("arm") != arm
            or row.get("evaluation_partition") != case["evaluation_partition"]
            or row.get("actual_prefill_state_sha256") != original.tensor_sha256(captured[key])
            or row.get("actual_applied_state_sha256") != original.tensor_sha256(applied[key])
            or not behavior.typed_equal(
                row.get("actual_edit_l2"),
                float((applied[key].float() - captured[key].float()).norm()),
            )
        ):
            raise ValueError("Actual_row_or_physical_state_SHA_changed")
        check_recomputed.append(
            {
                "case_id": cid,
                "arm": arm,
                "key": key,
                **old_preflight.comparisons(
                    baseline,
                    row,
                    states[cid],
                    captured[key],
                    applied[key],
                    replacement,
                ),
            }
        )
        if not old_preflight.same_tensor(applied[key], replacement):
            raise ValueError("Actually_injected_state_changed")

    for row in identities:
        inspect_row(row, states[row["case_id"]], "identity::" + row["case_id"], "identity")
    for row, entry in zip(rows, expected, strict=True):
        role = pipeline.ENCODE_ROLE if phase == "encode" else pipeline.CAUSAL_ROLE
        if row.get("evaluation_role") != role:
            raise ValueError("All_generated_noop_or_unavailable_protocol_roles_required")
        if any(not behavior.typed_equal(row.get(k), v) for k, v in entry.items() if k != "status"):
            raise ValueError("Typed_all_planned_matrix_changed")
        cid, arm = row["case_id"], row["arm"]
        if phase == "encode":
            replacement = (
                states[cid] if arm == "identity" else all_tensors["replacement_states_bf16.pt"][cid]
            )
            inspect_row(row, replacement, arm + "::" + cid, arm)
            continue
        bank = banks[row["bank_id"]]
        main, edit = old_causal.positive_edit(
            states[cid], coefficients[cid], directions, bank["ordered_feature_ids"], row["fraction"]
        )
        replacement, control = main, {"status": "main", "matched": True}
        if arm == "random_direction":
            replacement, control = old_causal.random_direction(
                states[cid], main, seed=row["control_seed"]
            )
        elif arm == "random_active":
            replacement, control = old_causal.random_active(
                states[cid],
                coefficients[cid],
                directions,
                bank["ordered_feature_ids"],
                main,
                seed=row["control_seed"],
            )
        if not behavior.typed_equal(row.get("edit"), edit) or not behavior.typed_equal(
            row.get("control"), control
        ):
            raise ValueError("Actual_positive_edit_or_outcome_free_random_receipt_changed")
        if replacement is None:
            if row.get("status") != "unavailable" or row.get("generation_reused_noop") is not False:
                raise ValueError("Unavailable_control_denominator_changed")
        elif old_preflight.same_tensor(replacement, states[cid]):
            if row.get("status") != "noop_reused" or row.get("generation_reused_noop") is not True:
                raise ValueError("Exact_noop_reuse_required")
            for key in (
                "raw_text",
                "generated_token_ids",
                "prompt_token_ids",
                "answer_label",
                "valid_complete_answer",
                "hit_max_tokens",
            ):
                if not behavior.typed_equal(row.get(key), baselines[cid][key]):
                    raise ValueError("Noop_original_output_changed")
            for key, value in {
                "actual_edit_l2": 0.0,
                "prefill_patch_count": 0,
                "applied_prefill_count": 0,
                "actual_prefill_state_sha256": original.tensor_sha256(states[cid]),
                "actual_applied_state_sha256": original.tensor_sha256(states[cid]),
            }.items():
                if not behavior.typed_equal(row.get(key), value):
                    raise ValueError("Noop_physical_or_generation_receipt_changed")
        else:
            if row.get("status") != "generated" or row.get("generation_reused_noop") is not False:
                raise ValueError("Nonzero_edit_requires_actual_generate")
            inspect_row(row, replacement, old_causal.ledger_key(entry), arm)
    if set(captured) != expected_keys or set(applied) != expected_keys:
        raise ValueError("All_actual_prefill_and_post_tensors_required")
    if not behavior.typed_equal(checks, check_recomputed):
        raise ValueError("Recomputed_actual_fidelity_checks_changed")
    if phase == "encode":
        metrics = values_by_file["reconstruction_metrics.json"]
        if (
            type(metrics) is not list
            or len(metrics) != 186
            or [m["case_id"] for m in metrics] != list(cases)
        ):
            raise ValueError("Whole_186_reconstruction_metrics_required")
        id_columns = {feature: j for j, feature in enumerate(decoder["feature_ids"].tolist())}
        retained_metrics = {}
        for cid in cases:
            y = all_tensors["reconstruction_states_fp32.pt"][cid]
            if not old_preflight.state_ok(y, dtype=torch.float32):
                raise ValueError("Actual_FP32_reconstruction_dtype_shape_or_finite_mismatch")
            expected_y = (
                decoder["decoder_vectors"][
                    :,
                    [id_columns[feature] for feature in sparse[cid]["indices"]],
                ]
                @ torch.tensor(sparse[cid]["values"], dtype=torch.float32)
                + decoder["bias"]
            )
            if not torch.allclose(
                y,
                expected_y,
                rtol=old_preflight.DECODER_RECOMPUTE_RTOL,
                atol=old_preflight.DECODER_RECOMPUTE_ATOL,
            ):
                raise ValueError("Signed_reconstruction_exact_original_protocol_replay_failed")
            if not old_preflight.same_tensor(
                all_tensors["replacement_states_bf16.pt"][cid], y.to(torch.bfloat16)
            ):
                raise ValueError("BF16_whole_reconstruction_changed")
            if not old_preflight.same_tensor(
                all_tensors["reconstruction_error_fp32.pt"][cid], states[cid].float() - y
            ):
                raise ValueError("Original_reconstruction_error_changed")
            retained_metrics[cid] = {
                "case_id": cid,
                **original.reconstruction_metrics(states[cid], y),
                **original.activation_metrics(
                    torch.tensor(sparse[cid]["values"], dtype=torch.float32)
                ),
                "realized_bf16": original.reconstruction_metrics(states[cid], y.to(torch.bfloat16)),
                "state_sha256": original.tensor_sha256(states[cid]),
                "reconstruction_sha256": original.tensor_sha256(y),
                "error_sha256": original.tensor_sha256(states[cid].float() - y),
            }
        if any(
            not preflight_source.numeric_equal(m, retained_metrics[m["case_id"]]) for m in metrics
        ):
            raise ValueError("Recomputed_signed_reconstruction_quality_metrics_changed")
        if any(
            not behavior.typed_equal(sparse[cid], data["sparse"][cid])
            for cid in asset["reused_case_ids"]
        ):
            raise ValueError("Original_74_signed_coefficients_changed")
    summary = pipeline.summarize(
        asset, rows, identities, checks, phase=phase, complete=True, selection=selection
    )
    if not behavior.typed_equal(values_by_file["summary.json"], summary):
        raise ValueError("Whole_denominator_recomputed_summary_changed")
    for key, value in {
        "stage": "complete",
        "complete": True,
        "failed": False,
        "completed": len(rows),
        "total": len(expected),
        "n_cached_baselines": 186,
        "n_identity": summary["n_identity"],
        "actual_generations": summary["total_actual_generations"],
    }.items():
        if not behavior.typed_equal(values_by_file["progress.json"].get(key), value):
            raise ValueError("Typed_complete_progress_required")
    if (
        f"DONE structural SAE pipeline {phase}: {len(rows)} complete slots"
        not in (run / "artifacts/job.log").read_text().splitlines()
    ):
        raise ValueError("Exact_remote_DONE_marker_required")
    return {
        "technical_audit": "passed",
        "job": pipeline.JOB,
        "run_name": name,
        "phase": phase,
        "layer": layer,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "model_proof": proof,
        "summary": summary,
        "source_fidelity_gate": summary["source_fidelity_gate"],
        "independent_final_test": False,
        "scientific_sae_trust_established": False,
    }


def analyze_run(run_dir, *, root=ROOT):
    proof = audit_run(run_dir, root=root)
    groups = proof["summary"]["groups"]
    result = {
        **proof,
        "run_dir": str(Path(run_dir).resolve()),
        "groups": groups,
        "signals": {
            "development_designated_foil_rescue_case_arms": sum(
                g["designated_foil_to_correct"] for g in groups if g["arm"] == "feature_suppress"
            ),
            "development_OTHER_rescue_case_arms": sum(
                g["OTHER_to_correct"] for g in groups if g["arm"] == "feature_suppress"
            ),
            "development_normal_harm_case_arms": sum(
                g["previously_correct_harmed_including_invalid"]
                for g in groups
                if g["arm"] == "feature_suppress"
            ),
        },
        "interpretation_limit": pipeline.LIMITATION,
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default=str(ROOT / QUEUE_PATH))
    parser.add_argument("--state", default=str(ROOT / STATE_PATH))
    parser.add_argument("--apply", action="store_true")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare-encode", action="store_true")
    actions.add_argument("--prepare-causal", action="store_true")
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analyze cannot apply queue/input writes")
    result = (
        audit_run(args.audit_run)
        if args.audit_run
        else analyze_run(args.analyze_run)
        if args.analyze_run
        else prepare(
            args.queue,
            args.state,
            phase="encode" if args.prepare_encode else "causal",
            apply=args.apply,
        )
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
