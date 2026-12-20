"""Freeze/audit all original24 cat components, never select a bank from new outcomes.

Default is a read-only proposal. Analysis runs in the declared native Linux CPU
environment; no changes to older shared science or audit modules are required.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_cat_component_precision as component  # noqa: E402
from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.sae_precision_bridge import CASE_IDS, PHASES, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.jobs.sae_type_intervention import adaptive_feature_edit  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_output_sensitivity_20261006 as sensitivity  # noqa: E402
from scripts import append_greedy_strength_precision_curve_20261006 as curve  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    append_only,
    remote_config,
    render_toml,
)
from scripts.append_greedy_hagendorff_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    STATE_PATH,
    run_directory,
)
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

SOURCE_MAIN = "research_20261006_greedy_l55_matched_main_anchor"
SOURCE_CURVE = "research_20261006_greedy_l55_strength_precision_curve"
MAIN_RUN = "results/runs/20261006-093428_" + SOURCE_MAIN
CURVE_RUN = "results/runs/20261006-151459_" + SOURCE_CURVE
MAIN_ARCHIVE = "d83c773d7c9984a6831a22ce827d742b9df01a5251105a900bb85bfd2d533550"
CURVE_ARCHIVE = "d561c39f22ab1dea8c749ad6ba0027fced0a1ef5a4d4ca32bcb53db684f86e06"
ASSET_PATH = "experiments/assets/greedy_20261006_cat_component_precision_cases.json"
BASIS_PATH = "experiments/assets/greedy_20261006_cat_component_precision_basis.pt"
JOB_PATH = "experiments/jobs/greedy_cat_component_precision.py"
SCRIPT_PATH = "scripts/append_greedy_cat_component_precision_20261006.py"
NATIVE_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
REQUIRED = (
    "config_snapshot.json",
    "original_cohort.json",
    "provenance_validation.json",
    "runtime.json",
    "baselines.json",
    "responses.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "phase_weight_snapshots.json",
    "prompt_token_ids.json",
    "frozen_control_receipts.json",
    "summary.json",
    "progress.json",
    "artifact_manifest.json",
)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def config_path(chunk):
    return "experiments/configs/" + component.PREFIX + str(chunk).zfill(2) + ".toml"


def frozen_completed_source(root, plan, state, name, relative):
    entry = next((j for j in plan["jobs"] if j["id"] == name), None)
    prior = state.get("jobs", {}).get(name, {})
    run = (Path(root) / relative).resolve()
    if (
        entry is None
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entry)
        or prior.get("config") != entry["config"]
        or run_directory(Path(root), prior.get("run_dir")) != run
        or (run / "config.toml").read_bytes() != (Path(root) / entry["config"]).read_bytes()
    ):
        raise ValueError("Exact_completed_source_config_state_fingerprint_required")
    return run, {
        "job_id": name,
        "job_fingerprint": prior["fingerprint"],
        "run_directory": relative,
        "config_sha256": sha256((run / "config.toml").read_bytes()),
        "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
    }


def source_inputs(root, plan, state):
    root = Path(root).resolve()
    main, main_proof = frozen_completed_source(root, plan, state, SOURCE_MAIN, MAIN_RUN)
    source, curve_proof = frozen_completed_source(root, plan, state, SOURCE_CURVE, CURVE_RUN)
    pinned = sensitivity.frozen_source(root)
    if pinned["run"] != main or pinned["archive_sha256"] != MAIN_ARCHIVE:
        raise ValueError("Matched_MAIN_frozen_source_changed")
    result = curve.audit_run(source, root=root, plan=plan, state=state)
    if result.get("strength_precision_gate") is not True:
        raise ValueError("All_original_strength_source_gates_required")
    original, hashes, receipt = curve.verify_full_bundle(source)
    values, main_hashes, main_receipt = curve.verify_full_bundle(
        main,
        (
            "baselines.json",
            "summary.json",
            "artifact_manifest.json",
            "sparse_activations.json",
            "prompt_token_ids.json",
            "selected_features.json",
            "progress.json",
            "runtime.json",
        ),
    )
    if receipt["archive_sha256"] != CURVE_ARCHIVE or main_receipt["archive_sha256"] != MAIN_ARCHIVE:
        raise ValueError("Source_FULL_archive_SHA_changed")
    ids = [m["feature_id"] for m in pinned["bank"]["selections"]["cat24"]["members"]]
    if not typed_equal(ids, list(component.FEATURES)):
        raise ValueError("Original_ordered24_bank_changed")
    states = torch.load(main / "artifacts/states.pt", map_location="cpu", weights_only=True)
    directions = torch.load(
        main / "artifacts/decoder_directions.pt", map_location="cpu", weights_only=True
    )
    sparse_all = values["sparse_activations.json"]
    token_ids = values["prompt_token_ids.json"]
    anchors = torch.load(
        io.BytesIO((root / curve.ANCHOR_PATH).read_bytes()), map_location="cpu", weights_only=True
    )
    baseline_rows = values["baselines.json"]
    cases, sparse = [], {}
    for row in baseline_rows:
        cid = row["case_id"]
        if cid not in CASE_IDS and row["condition"] != "numeric_control":
            continue
        h0 = component.checked_vector(states[cid], torch.bfloat16)
        tokens = token_ids[cid]
        if (
            type(row.get("seed")) is not int
            or row["seed"] != 42
            or row.get("enable_thinking") is not False
            or row.get("reasoning_tokens") != 0
            or type(row["reasoning_tokens"]) is not int
            or row.get("hit_max_tokens") is not False
            or row.get("thinking_protocol_ok") is not True
            or type(row.get("input_tokens")) is not int
            or row["input_tokens"] != len(tokens)
            or not tokens
            or any(type(t) is not int or t < 0 for t in tokens)
            or not strict_numeric_output(row["raw_text"])
        ):
            raise ValueError("Nine_original_OFF_controls_require_valid_frozen_prefixes")
        sparse[cid] = {int(f): a for f, a in sparse_all[cid].items()}
        if (
            len(sparse[cid]) != 50
            or any(
                type(a) is not float or not math.isfinite(a) or a <= 0 for a in sparse[cid].values()
            )
            or any(type(f) is not int or f < 0 or f not in directions for f in sparse[cid])
        ):
            raise ValueError("Frozen_positive_TopK50_coefficients_or_decoder_missing")
        cases.append(
            {
                "case_id": cid,
                "condition": row["condition"],
                "prompt": row["prompt"],
                "correct_answer": row["correct_answer"],
                "lure_answer": row["lure_answer"],
                "source_raw_text": row["raw_text"],
                "source_prompt_token_ids": tokens,
                "source_h0_sha256": tensor_digest(h0),
                "known_development": True,
            }
        )
    if len(cases) != 9 or {c["case_id"] for c in cases} != set(CASE_IDS) | {
        "numeric_control_subtract_zero",
        "numeric_control_add_fifty",
        "numeric_control_add_two",
        "numeric_control_add_three",
        "numeric_control_add_seven",
        "numeric_control_multiply_twelve",
    }:
        raise ValueError("Exact_nine_original_inputs_required")
    needed = sorted(set(component.FEATURES) | {f for row in sparse.values() for f in row})
    directions = {
        f: component.checked_vector(directions[f].contiguous(), torch.float32) for f in needed
    }
    own_states = {
        c["case_id"]: component.checked_vector(states[c["case_id"]].contiguous(), torch.bfloat16)
        for c in cases
    }
    banks = [
        "full24",
        *[f"single_{f}" for f in component.FEATURES],
        *[f"loo_{f}" for f in component.FEATURES],
    ]
    deltas, ra = {}, {}
    for case in cases:
        cid, h0 = case["case_id"], own_states[case["case_id"]]
        deltas[cid], ra[cid] = {}, {}
        for bank in banks:
            members = component.bank_ids(bank)
            replacement, active = adaptive_feature_edit(h0, sparse[cid], directions, members, 1.0)
            deltas[cid][bank] = (replacement.float() - h0.float()).contiguous()
            active_count = len(active)
            pool = sorted(set(sparse[cid]) - set(members))
            ra[cid][bank] = {}
            for seed in component.SEEDS:
                salt = int.from_bytes(
                    hashlib.sha256(f"{cid}:{bank}:{seed}".encode()).digest()[:8], "big"
                ) % (2**63 - 1)
                generator = torch.Generator(device="cpu").manual_seed(salt)
                selected = [
                    pool[i]
                    for i in torch.randperm(len(pool), generator=generator).tolist()[:active_count]
                ]
                available = len(selected) == active_count
                post, _ = adaptive_feature_edit(h0, sparse[cid], directions, selected, 1.0)
                ra[cid][bank][seed] = {
                    "ids": selected,
                    "available": available,
                    "delta": (post.float() - h0.float()).contiguous(),
                }
        if cid in CASE_IDS:
            if not torch.equal(h0, anchors["states"][cid]) or not torch.equal(
                deltas[cid]["full24"], anchors["deltas"][cid]
            ):
                raise ValueError(
                    "Physical_alpha1_MAIN_source_differs_from_precision_strength_anchor"
                )
    trap = CASE_IDS[0]
    active_ids = sorted(f for f in component.FEATURES if sparse[trap].get(f, 0) > 0)
    if len(active_ids) != 23 or sorted(set(component.FEATURES) - set(active_ids)) != [10174]:
        raise ValueError("Original23_positive_and_inactive10174_source_changed")
    rd = {}
    for seed in component.SEEDS:
        direction = torch.randn(
            5120, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32
        )
        direction = (direction / component.physical_norm(direction)).contiguous()
        rd[seed] = direction
    basis = component.freeze_controls(
        cases,
        {
            "states": own_states,
            "sparse": sparse,
            "directions": directions,
            "bank_deltas": deltas,
            "RD_directions": rd,
            "RA_basis": ra,
        },
    )
    for proof, current_hashes, current_receipt in (
        (main_proof, main_hashes, main_receipt),
        (curve_proof, hashes, receipt),
    ):
        proof.update(archive_sha256=current_receipt["archive_sha256"], file_sha256=current_hashes)
    asset = {
        "evaluation_role": component.ROLE,
        "cases": cases,
        "pairs": [],
        "ordered_feature_ids": list(component.FEATURES),
        "chunk_features": [list(component.FEATURES[i : i + 8]) for i in (0, 8, 16)],
        "amplitudes": list(component.ALPHAS),
        "random_seeds": list(component.SEEDS),
        "physical_scale_definition": (
            "BF16(h0 + alpha * frozen(BF16(h0-sum(a*d))-h0)); not raw sum(alpha*a*d)"
        ),
        "source_weight_snapshots": original["phase_weight_snapshots.json"],
        "source_curve_full_references": [
            r
            for r in original["response_ledger.json"]
            if r["phase"] in PHASES[:2] and r["fraction"] in component.ALPHAS
        ],
        "source_restoration_references": [
            r
            for r in json.loads((root / curve.ASSET_PATH).read_bytes())["source_bf16_replication"]
            if r["arm"] == "fixed_alpha1"
        ],
        "source_provenance": {"MAIN": main_proof, "strength": curve_proof},
        "norm_control_search": component.SEARCH,
        "norm_rtol": component.NORM_RTOL,
        "source_nominal_features": 24,
        "source_trap_active_features": 23,
        "source_trap_inactive_ids": [10174],
        "unique_inputs_across_chunks": 9,
        "source_math_unique_inputs": 6,
        "all_24_components_prespecified": True,
        "feature_selection_allowed": False,
        "automatic_amplitude_selection": False,
        "independent_generalization": False,
        "source_job_sha256": sha256((root / JOB_PATH).read_bytes()),
        "interpretation_limit": component.LIMIT,
    }
    if (
        len(asset["source_curve_full_references"]) != 16
        or len(asset["source_restoration_references"]) != 4
    ):
        raise ValueError("Original_curve_bridge_reference_conditions_missing")
    return asset, basis


def tensor_tree_equal(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (
            torch.is_tensor(a)
            and torch.is_tensor(b)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and a.layout == b.layout
            and torch.equal(a, b)
            and tensor_digest(a) == tensor_digest(b)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(
            type(k) is type(next(j for j in b if j == k)) and tensor_tree_equal(a[k], b[k])
            for k in a
        )
    if isinstance(a, (list, tuple)) and isinstance(b, type(a)):
        return len(a) == len(b) and all(tensor_tree_equal(x, y) for x, y in zip(a, b, strict=True))
    return typed_equal(a, b)


def canonical_basis_bytes(root, recomputed):
    path = Path(root) / BASIS_PATH
    if not path.exists() or path.read_bytes() == recomputed:
        return recomputed
    frozen = path.read_bytes()
    if not tensor_tree_equal(
        torch.load(io.BytesIO(frozen), map_location="cpu", weights_only=True),
        torch.load(io.BytesIO(recomputed), map_location="cpu", weights_only=True),
    ):
        raise ValueError("Existing_frozen_basis_exact_coordinates_changed")
    with zipfile.ZipFile(io.BytesIO(frozen)) as old, zipfile.ZipFile(io.BytesIO(recomputed)) as new:
        excluded = "archive/.data/serialization_id"
        if (
            set(old.namelist()) != set(new.namelist())
            or len(old.namelist()) != len(set(old.namelist()))
            or len(new.namelist()) != len(set(new.namelist()))
            or old.testzip()
            or new.testzip()
            or excluded not in old.namelist()
            or any(old.read(n) != new.read(n) for n in old.namelist() if n != excluded)
        ):
            raise ValueError("Only_Torch_serialization_ID_may_differ")
    return frozen


def config_for(asset, raw_asset, raw_basis, chunk):
    name = component.PREFIX + str(chunk).zfill(2)
    return {
        "run": {"name": name, "job": component.JOB},
        "model": {"id": component.MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {
            "system_prompt": component.SYSTEM,
            "seeds": [42],
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 64,
        },
        "probe": {
            "cohort_path": ASSET_PATH,
            "evaluation_role": component.ROLE,
            "feature_selection_allowed": False,
        },
        "component_precision": {
            "chunk": chunk,
            "basis_path": BASIS_PATH,
            "basis_sha256": sha256(raw_basis),
            "amplitudes": list(component.ALPHAS),
            "phases": list(PHASES),
            "norm_rtol": component.NORM_RTOL,
            "source_job_sha256": asset["source_job_sha256"],
            "bank_alpha1_physical_then_scale": True,
            "SAE_reencoding": False,
            "automatic_feature_selection": False,
            "automatic_amplitude_selection": False,
        },
        "provenance": {
            "cohort_path": ASSET_PATH,
            "cohort_sha256": sha256(raw_asset),
            "evaluation_role": component.ROLE,
            "feature_selection_allowed": False,
            "independent_generalization": False,
        },
        **remote_config(),
    }


def validate_inputs(config, asset, basis, raw_basis, *, root=ROOT):
    chunk = config.get("component_precision", {}).get("chunk")
    component.banks_for_chunk(chunk)
    raw_asset = (
        (Path(root) / ASSET_PATH).read_bytes()
        if (Path(root) / ASSET_PATH).exists()
        else encoded(asset)
    )
    if not typed_equal(config, config_for(asset, raw_asset, raw_basis, chunk)):
        raise ValueError("Frozen_component_model_protocol_or_recipe_changed")
    if asset.get("source_job_sha256") != sha256((Path(root) / JOB_PATH).read_bytes()):
        raise ValueError("Frozen_component_job_source_changed")
    cases = asset.get("cases", [])
    component.planned_attempts(cases, chunk)
    if (
        not typed_equal(asset.get("ordered_feature_ids"), list(component.FEATURES))
        or not typed_equal(asset.get("amplitudes"), list(component.ALPHAS))
        or not typed_equal(asset.get("norm_control_search"), component.SEARCH)
        or asset.get("norm_rtol") != component.NORM_RTOL
        or asset.get("evaluation_role") != component.ROLE
        or asset.get("automatic_amplitude_selection") is not False
        or asset.get("feature_selection_allowed") is not False
        or asset.get("independent_generalization") is not False
    ):
        raise ValueError("Frozen_original24_all_doses_DEV_metadata_changed")
    ids = {c["case_id"] for c in cases}
    if (
        set(basis["states"]) != ids
        or set(basis["sparse"]) != ids
        or set(basis["bank_deltas"]) != ids
    ):
        raise ValueError("Frozen_basis_case_inventory_changed")
    for case in cases:
        cid, h0 = case["case_id"], basis["states"][case["case_id"]]
        component.checked_vector(h0, torch.bfloat16)
        if tensor_digest(h0) != case["source_h0_sha256"]:
            raise ValueError("Frozen_h0_digest_changed")
        for bank, delta in basis["bank_deltas"][cid].items():
            component.checked_vector(delta, torch.float32)
            original, _ = adaptive_feature_edit(
                h0, basis["sparse"][cid], basis["directions"], component.bank_ids(bank), 1.0
            )
            if not torch.equal(delta, original.float() - h0.float()):
                raise ValueError("Frozen_bank_alpha1_physical_reconstruction_changed")
    return True


def build_inputs(root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / STATE_PATH).read_bytes())
    asset, basis = source_inputs(root, plan, state)
    raw_asset = encoded(asset)
    path = root / ASSET_PATH
    if path.exists():
        if not typed_equal(json.loads(path.read_bytes()), asset):
            raise ValueError("Existing_frozen_inventory_changed_semantically")
        raw_asset = path.read_bytes()
    buffer = io.BytesIO()
    torch.save(basis, buffer)
    raw_basis = canonical_basis_bytes(root, buffer.getvalue())
    files, additions = {ASSET_PATH: raw_asset, BASIS_PATH: raw_basis}, []
    for chunk in (1, 2, 3):
        config = config_for(asset, raw_asset, raw_basis, chunk)
        validate_inputs(config, asset, basis, raw_basis, root=root)
        path = config_path(chunk)
        files[path] = render_toml(config).encode()
        addition = job(
            config["run"]["name"],
            path,
            component.LIMIT,
            timeout=3600,
            dependencies=[SOURCE_MAIN, SOURCE_CURVE],
        )
        addition.update(
            evaluation_role=component.ROLE,
            min_remaining_seconds=1800,
            expected_cases=9,
            unique_inputs_across_chunks=9,
            expected_free_generation_attempts=component.EXPECTED,
            planned_intervention_slots=4572,
            expected_baselines=27,
            expected_interventions=4603,
            max_attempts=1,
            amplitudes=list(component.ALPHAS),
            all_24_components_prespecified=True,
            feature_selection_allowed=False,
            independent_generalization=False,
            analysis=[
                {
                    "argv": [NATIVE_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                    "timeout_seconds": 900,
                }
            ],
        )
        additions.append(addition)
    return files, additions


def audited_rows(values, tensors, asset, basis):
    attempts, rows = values["attempt_ledger.json"], values["response_ledger.json"]
    planned = component.planned_attempts(asset["cases"], asset["chunk"])
    if (
        not isinstance(attempts, list)
        or not isinstance(rows, list)
        or len(attempts) != component.EXPECTED
        or any(
            not typed_equal(
                {k: r.get(k) for k in p if k != "status"},
                {k: v for k, v in p.items() if k != "status"},
            )
            for r, p in zip(attempts, planned, strict=True)
        )
    ):
        raise ValueError("Exact4630_ordered_planned_ledger_required")
    expected = {component.key(a): a for a in attempts}
    if any(
        a.get("status") not in {"not_run", "completed", "noop_reused", "unavailable"}
        for a in attempts
    ):
        raise ValueError("Explicit_actual_noop_unavailable_notrun_status_required")
    originals = {c["case_id"]: c for c in asset["cases"]}
    captured, applied = tensors["captured_states.pt"], tensors["applied_states.pt"]
    seen, source_exact, actual = set(), True, {}
    digest_cache, geometry_cache = {}, {}

    def digest(tensor):
        identity = id(tensor)
        if identity not in digest_cache:
            digest_cache[identity] = tensor_digest(tensor)
        return digest_cache[identity]

    for row in rows:
        k = row.get("condition_key")
        if k not in expected or k in seen:
            raise ValueError("Unknown_or_duplicate_actual_component_condition")
        seen.add(k)
        attempt, case = expected[k], originals[row["case_id"]]
        pre, post = captured.get(k), applied.get(k)
        component.checked_vector(pre, torch.bfloat16)
        component.checked_vector(post, torch.bfloat16)
        frozen_post, geometry = component.expected_post(attempt, basis)
        h0 = basis["states"][row["case_id"]]
        exact, post_exact = torch.equal(pre, h0), torch.equal(post, frozen_post)
        delta = post.float() - pre.float()
        geometry_key = (id(pre), id(post))
        if geometry_key not in geometry_cache:
            geometry_cache[geometry_key] = (tensor_digest(delta), component.physical_norm(delta))
        delta_digest, delta_norm = geometry_cache[geometry_key]
        valid = bool(
            strict_numeric_output(row.get("raw_text"))
            and row.get("hit_max_tokens") is False
            and row.get("thinking_protocol_ok") is True
            and row.get("reasoning_tokens") == 0
        )
        label = strict_numeric_label(row["raw_text"], case["correct_answer"], case["lure_answer"])
        declared = {
            **{f: attempt[f] for f in planned[0] if f != "status"},
            "condition_key": k,
            "known_development": True,
            "evaluation_role": component.ROLE,
            "model_id": component.MODEL,
            "enable_thinking": False,
            "seed": 42,
            "generation_attempts": 1,
            "prompt": case["prompt"],
            "condition": case["condition"],
            "correct_answer": case["correct_answer"],
            "lure_answer": case["lure_answer"],
            "effective_generation_policy": component.POLICY,
            "valid_complete_answer": valid,
            "answer_label": label,
            "evaluation_label": label
            if valid
            else "truncated"
            if row.get("hit_max_tokens")
            else "invalid",
            "source_h0_bit_exact": exact,
            "applied_state_bit_exact": post_exact,
            "h0_sha256": digest(pre),
            "observed_post_sha256": digest(post),
            "actual_delta_sha256": delta_digest,
            "actual_edit_l2": delta_norm,
            "prefill_capture_count": 1,
            "applied_prefill_capture_count": 1,
            "prompt_token_ids": case["source_prompt_token_ids"],
            "control_geometry": geometry,
            "head_dtype": "torch.float32" if row["phase"] == PHASES[1] else "torch.bfloat16",
        }
        if (
            geometry["available"] is not True
            or any(not typed_equal(row.get(f), v) for f, v in declared.items())
            or type(row.get("thinking_protocol_ok")) is not bool
            or type(row.get("hit_max_tokens")) is not bool
            or type(row.get("reasoning_tokens")) is not int
            or row["reasoning_tokens"] < 0
            or type(row.get("output_tokens")) is not int
            or not 0 <= row["output_tokens"] <= 64
            or type(row.get("input_tokens")) is not int
            or row["input_tokens"] != len(case["source_prompt_token_ids"])
            or type(row.get("elapsed_seconds")) is not float
            or not math.isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] < 0
            or type(row.get("generation_reused_noop")) is not bool
        ):
            raise ValueError("Typed_source_output_hook_geometry_or_generation_metadata_changed")
        source_exact = source_exact and exact and post_exact
        ids = values["runtime.json"]["answer_first_token_ids"][row["case_id"]]
        curve.checked_logits(row.get("first_token_logits"), ids, declared["head_dtype"])
        if row["generation_reused_noop"]:
            old = actual.get(row.get("reused_from_condition_key"))
            if (
                attempt["status"] != "noop_reused"
                or old is None
                or old["phase"] != row["phase"]
                or old["case_id"] != row["case_id"]
                or not torch.equal(applied[old["condition_key"]], post)
                or any(
                    not typed_equal(row[f], old[f])
                    for f in (
                        "raw_text",
                        "first_token_logits",
                        "prompt_token_ids",
                        "output_tokens",
                        "hit_max_tokens",
                        "thinking_protocol_ok",
                    )
                )
            ):
                raise ValueError(
                    "Noop_reuse_requires_prior_actual_bit_exact_replacement_and_output"
                )
            if (
                row.get("capture_evidence_scope") != "prior_actual_identical_replacement"
                or type(row.get("actual_capture_calls_this_condition")) is not int
                or row["actual_capture_calls_this_condition"] != 0
            ):
                raise ValueError("Reused_capture_is_not_a_new_forward_pass")
        elif attempt["status"] != "completed" or row.get("reused_from_condition_key") is not None:
            raise ValueError("Actual_generation_status_changed")
        else:
            if (
                row.get("capture_evidence_scope") != "actual_current_condition"
                or type(row.get("actual_capture_calls_this_condition")) is not int
                or row["actual_capture_calls_this_condition"] != 1
            ):
                raise ValueError("Actual_generation_requires_one_actual_prefill_capture")
            actual[k] = row
    if set(captured) != seen or set(applied) != seen:
        raise ValueError("Tensor_ledgers_must_cover_all_and_only_evaluated_conditions")
    for attempt in attempts:
        post, geometry = component.expected_post(attempt, basis)
        k = component.key(attempt)
        if attempt["status"] == "unavailable":
            if (
                geometry["available"] is not False
                or k in seen
                or not typed_equal(attempt.get("geometry"), geometry)
            ):
                raise ValueError(
                    "Unavailable_control_requires_frozen_failed_geometry_and_no_output"
                )
        elif attempt["status"] in {"completed", "noop_reused"} and k not in seen:
            raise ValueError("Completed_condition_missing_response")
        elif attempt["status"] == "not_run" and k in seen:
            raise ValueError("Notrun_condition_has_output")
    return rows, attempts, source_exact


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Existing_repository_run_required")
    files, _ = build_inputs(root, plan, state)
    submitted = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    chunk = submitted.get("component_precision", {}).get("chunk")
    if (
        config_path(chunk) not in files
        or (run / "config.toml").read_bytes() != files[config_path(chunk)]
    ):
        raise ValueError("Submitted_component_config_differs_from_frozen_source_recipe")
    validate_provenance_assets(submitted, root)
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        for p in (ASSET_PATH, BASIS_PATH, config_path(chunk), JOB_PATH):
            raw = files[p] if p in files else (root / p).read_bytes()
            if (
                uploaded.namelist().count(p) != 1
                or uploaded.read(p) != raw
                or (root / p).read_bytes() != raw
            ):
                raise ValueError("Uploaded_or_local_component_source_input_changed")
    values, hashes, receipt = curve.verify_full_bundle(run, REQUIRED)
    manifest = values["artifact_manifest.json"]
    name = component.PREFIX + str(chunk).zfill(2)
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != component.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
    ):
        raise ValueError("Exact_remote_component_run_return0_required")
    asset = {**json.loads(files[ASSET_PATH]), "chunk": chunk}
    basis = torch.load(io.BytesIO(files[BASIS_PATH]), map_location="cpu", weights_only=True)
    validate_inputs(submitted, json.loads(files[ASSET_PATH]), basis, files[BASIS_PATH], root=root)
    if (
        (run / "artifacts/frozen_basis.pt").read_bytes() != files[BASIS_PATH]
        or not typed_equal(values["config_snapshot.json"], submitted)
        or not typed_equal(values["original_cohort.json"], asset)
        or not typed_equal(values["frozen_control_receipts.json"], basis["control_receipts"])
    ):
        raise ValueError("Actual_input_or_frozen_geometry_receipt_changed")
    tensors = {
        p: torch.load(run / "artifacts" / p, map_location="cpu", weights_only=True)
        for p in ("captured_states.pt", "applied_states.pt")
    }
    rows, attempts, source_exact = audited_rows(values, tensors, asset, basis)
    expected_checkpoint_policy = {
        "atomic_block_conditions": 32,
        "full_ledger_every_conditions": 32,
        "actual_pre_post_preserved_each_condition": True,
    }
    if not typed_equal(values["runtime.json"].get("checkpoint_policy"), expected_checkpoint_policy):
        raise ValueError("Declared_atomic_checkpoint_policy_changed")
    finished = sum(a["status"] != "not_run" for a in attempts)
    if any(a["status"] == "not_run" for a in attempts[:finished]):
        raise ValueError("Partial_conditions_must_be_an_ordered_prefix_not_cherry_selected")
    actual_rows = {r["condition_key"]: r for r in rows}
    expected_checkpoint_files = set()
    for block, first in enumerate(range(0, finished, 32)):
        last = min(first + 32, finished)
        names = [
            f"checkpoint_{block:04d}.json",
            f"checkpoint_pre_{block:04d}.pt",
            f"checkpoint_post_{block:04d}.pt",
        ]
        expected_checkpoint_files.update(names)
        keys = {component.key(a) for a in attempts[first:last]}
        expected_response_rows = [r for r in rows if r["condition_key"] in keys]
        record = json.loads((run / "artifacts" / names[0]).read_bytes())
        if not typed_equal(
            record,
            {
                "first_condition_index": first,
                "end_condition_index_exclusive": last,
                "attempts": attempts[first:last],
                "responses": expected_response_rows,
            },
        ):
            raise ValueError("Durable_response_block_differs_from_actual_final_condition_ledger")
        for name, tensor_name in zip(
            names[1:], ("captured_states.pt", "applied_states.pt"), strict=True
        ):
            recorded = torch.load(run / "artifacts" / name, map_location="cpu", weights_only=True)
            expected_tensors = {k: tensors[tensor_name][k] for k in keys if k in actual_rows}
            if not tensor_tree_equal(recorded, expected_tensors):
                raise ValueError("Durable_actual_pre_post_block_differs_from_final_tensor_ledger")
    if {p.name for p in (run / "artifacts").glob("checkpoint_*")} != expected_checkpoint_files:
        raise ValueError("Atomic_checkpoint_inventory_missing_or_foreign")
    runtime, progress, summary = (
        values["runtime.json"],
        values["progress.json"],
        values["summary.json"],
    )
    by_key = {r["condition_key"]: r for r in rows}
    expected_tokens = {f"{r['phase']}:{r['case_id']}": r["prompt_token_ids"] for r in rows}
    if not typed_equal(values["prompt_token_ids.json"], expected_tokens):
        raise ValueError("Prompt_token_ledger_must_exactly_cover_actual_conditions")
    if rows:
        actual_ids = runtime.get("answer_first_token_ids")
        if not isinstance(actual_ids, dict) or set(actual_ids) != {
            c["case_id"] for c in asset["cases"]
        }:
            raise ValueError("Runtime_answer_token_inventory_changed")
        for ids in actual_ids.values():
            if (
                not isinstance(ids, dict)
                or set(ids) != {"correct_first_token_id", "lure_first_token_id"}
                or any(type(v) is not int or v < 0 for v in ids.values())
            ):
                raise ValueError("Typed_answer_first_token_IDS_required")
        for reference in asset["source_curve_full_references"]:
            source_ids = {
                f: reference["first_token_logits"][f]
                for f in ("correct_first_token_id", "lure_first_token_id")
            }
            if not typed_equal(actual_ids[reference["case_id"]], source_ids):
                raise ValueError("Original_four_answer_token_ids_changed")
    source_curve = {
        (r["phase"], r["case_id"], r["fraction"]): r for r in asset["source_curve_full_references"]
    }
    replication_ok = True
    for row in rows:
        reference = None
        if row["arm"] == "baseline" and row["phase"] == PHASES[0]:
            case = next(c for c in asset["cases"] if c["case_id"] == row["case_id"])
            replication_ok &= row["raw_text"] == case["source_raw_text"]
        if row["arm"] == "identity":
            reference = by_key[f"{row['phase']}:{row['case_id']}:baseline"]
        if row["bank"] == "full24" and row["control_kind"] == "main" and row["case_id"] in CASE_IDS:
            reference = source_curve[(row["phase"], row["case_id"], row["fraction"])]
        if row["phase"] == PHASES[2]:
            reference = (
                next(
                    r
                    for r in asset["source_restoration_references"]
                    if r["case_id"] == row["case_id"]
                )
                if row["arm"] == "full_alpha1"
                else by_key[f"{PHASES[0]}:{row['case_id']}:{row['arm']}"]
            )
        if reference is not None:
            replication_ok &= row["raw_text"] == reference["raw_text"] and typed_equal(
                row["first_token_logits"], reference["first_token_logits"]
            )
    snapshots = values["phase_weight_snapshots.json"]
    weight_ok = (
        isinstance(snapshots, list)
        and len(snapshots) <= 3
        and all(
            typed_equal(s, original)
            for s, original in zip(snapshots, asset["source_weight_snapshots"], strict=False)
        )
        and typed_equal(
            runtime.get("loaded_initial_weight_snapshot"),
            {k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"},
        )
    )
    if any(r["phase"] not in {s.get("phase") for s in snapshots} for r in rows):
        raise ValueError("Every_evaluated_condition_requires_actual_phase_weight_snapshot")
    completed = summary.get("technical_completed")
    if (
        type(completed) is not bool
        or type(runtime.get("source_weight_identity_passed")) is not bool
        or type(runtime.get("restoration", {}).get("passed")) is not bool
        or runtime.get("source_weight_identity_passed") != weight_ok
        or runtime.get("evaluation_role") != component.ROLE
        or not typed_equal(runtime.get("effective_generation_policy"), component.POLICY)
    ):
        raise ValueError("Typed_head_weight_restoration_protocol_flags_changed")
    if rows and (
        runtime.get("model_id") != component.MODEL
        or type(runtime.get("layer_zero_based")) is not int
        or runtime.get("layer_zero_based") != 55
        or runtime.get("model_training") is not False
        or runtime.get("head_path") != "lm_head"
        or runtime.get("frozen_basis_sha256") != sha256(files[BASIS_PATH])
    ):
        raise ValueError("Actual_model_layer_input_provenance_changed")
    if (
        type(progress.get("elapsed_seconds")) is not float
        or not math.isfinite(progress["elapsed_seconds"])
        or progress["elapsed_seconds"] < 0
    ):
        raise ValueError("Actual_progress_elapsed_time_must_be_finite_nonnegative_float")
    if runtime["restoration"]["passed"] is True and not typed_equal(
        runtime["restoration"].get("snapshot"), runtime.get("loaded_initial_weight_snapshot")
    ):
        raise ValueError("Passed_restoration_requires_byte_exact_all_named_parameters")
    result = component.summarize(
        rows,
        attempts,
        asset,
        technical_completed=completed,
        source_identity=source_exact and replication_ok,
        source_weights=weight_ok,
        restoration=runtime["restoration"],
    )
    if (
        any(not typed_equal(summary.get(k), v) for k, v in result.items())
        or type(summary.get("elapsed_seconds")) is not float
        or not math.isfinite(summary["elapsed_seconds"])
        or summary["elapsed_seconds"] < 0
        or not typed_equal(values["baselines.json"], [r for r in rows if r["arm"] == "baseline"])
        or not typed_equal(values["responses.json"], [r for r in rows if r["arm"] != "baseline"])
        or type(progress.get("completed")) is not int
        or progress["completed"] != sum(a["status"] != "not_run" for a in attempts)
        or type(progress.get("total")) is not int
        or progress["total"] != component.EXPECTED
        or progress.get("stage") != ("complete" if completed else "technical_failure")
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != result["n_baselines"]
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != result["n_interventions"]
    ):
        raise ValueError("Summary_counts_and_gates_must_recompute_from_entire_raw_matrix")
    if completed and (
        not result["matrix_complete"] or len(snapshots) != 3 or runtime.get("failure") is not None
    ):
        raise ValueError("Completed_run_requires_entire_matrix_and_all_head_phases")
    log = (run / "artifacts/job.log").read_text(encoding="utf-8")
    if "JOB_FAILED" in log or not re.search(
        r"^DONE cat component precision: "
        + re.escape(result["status"])
        + r"; 4630 planned conditions$",
        log,
        re.MULTILINE,
    ):
        raise ValueError("Genuine_matching_remote_DONE_required")
    return {
        **result,
        "elapsed_seconds": summary["elapsed_seconds"],
        "archive_sha256": receipt["archive_sha256"],
        "audit": {
            "full_all_members_CRC_SHA_unpacked_verified": True,
            "source_full_verified": True,
            "file_sha256": hashes,
            "input_basis_sha256": sha256(files[BASIS_PATH]),
            "own_h0_and_replacement_bit_exact": source_exact,
            "source_replication_passed": replication_ok,
        },
    }


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    asset = json.loads((Path(run_dir) / "artifacts/original_cohort.json").read_bytes())
    result = {
        "run": component.PREFIX + str(asset["chunk"]).zfill(2),
        "job": component.JOB,
        "status": proof["status"],
        "evaluation_role": component.ROLE,
        "model_id": component.MODEL,
        "layer": 55,
        "n_cases": 9,
        "unique_items": 9,
        "unique_families": 1,
        "groups": proof["groups"],
        "summary": proof,
        "signals": {
            "component_precision_technical_gate": int(proof["component_precision_gate"]),
            "development_lure_rescue_case_arms": sum(
                g["lure_to_correct"] for g in proof["groups"] if g["control_kind"] == "main"
            )
            if proof["component_precision_gate"]
            else 0,
        },
        "limitations": component.LIMIT,
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return {"run": result["run"], "status": result["status"], "signals": result["signals"]}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before, old_state = queue_path.read_bytes(), json.loads(state_path.read_bytes())
    plan = json.loads(before)
    if plan.get("deadline") != old_state.get("deadline"):
        raise ValueError("Queue_and_state_deadline_must_match")
    files, additions = build_inputs(root, plan, old_state)
    proposed = append_only(plan, additions)
    if apply:
        for path, raw in files.items():
            save_fixed(root / path, raw)
        for chunk in (1, 2, 3):
            validate_provenance_assets(tomllib.loads(files[config_path(chunk)].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_during_frozen_source_proposal")
        validate_completed_sources_unchanged(
            old_state, json.loads(state_path.read_bytes()), additions
        )
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "planned_max_conditions": 3 * component.EXPECTED,
        "unique_inputs": 9,
        "chunks_not_independent": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit-run", type=Path)
    group.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analysis cannot modify the queue")
    value = (
        audit_run(args.audit_run)
        if args.audit_run
        else analyze_run(args.analyze_run)
        if args.analyze_run
        else prepare(args.queue, state_path=args.state, apply=args.apply)
    )
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
