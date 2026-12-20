"""Pure frozen development causal proposals; only explicit --apply appends ready layers."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=str(ROOT))
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs import greedy_counterfactual_behavior as behavior  # noqa: E402
from experiments.jobs import sae_cached_type_causal as causal  # noqa: E402
from experiments.jobs import sae_cached_type_preflight as preflight  # noqa: E402
from experiments.jobs import sae_domain_transfer_preflight as original  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_cached_type_preflight_20261006 as source_module  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_hagendorff_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    STATE_PATH,
    run_directory,
)
from scripts.append_greedy_prompt_budget_cross_20261006 import verified_files  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

JOB_PATH = "experiments/jobs/sae_cached_type_causal.py"
SOURCE_JOB_PATH = "experiments/jobs/greedy_counterfactual_behavior.py"
SAE_HELPER_PATH = "experiments/jobs/sae_domain_transfer_preflight.py"
PREFLIGHT_HELPER_PATH = "experiments/jobs/sae_cached_type_preflight.py"
LOADER_PATH = "src/mindscopex_analysis/pinned_qwen35_9b.py"
SOURCE_PATHS = {
    "job_source_sha256": JOB_PATH,
    "behavior_source_sha256": SOURCE_JOB_PATH,
    "sae_helper_source_sha256": SAE_HELPER_PATH,
    "preflight_helper_source_sha256": PREFLIGHT_HELPER_PATH,
    "loader_source_sha256": LOADER_PATH,
}
REQUIRED = (
    "config_snapshot.json",
    "frozen_source.json",
    "selection.json",
    "baselines.json",
    "identity.json",
    "responses.json",
    "summary.json",
    "progress.json",
    "runtime.json",
    "model_proof.json",
    "arithmetic_sae_provenance.json",
    "sparse_activations.json",
    "provenance_validation.json",
    "artifact_manifest.json",
)
TENSORS = (
    "source_states.pt",
    "source_decoder_bank.pt",
    "all_states.pt",
    "identity_states.pt",
    "applied_states.pt",
    "decoder_columns.pt",
)


def paths(layer):
    name = causal.name_for_layer(layer)
    prefix = f"experiments/assets/{name}"
    return {
        "asset": prefix + "_source.json",
        "anchor": prefix + "_states.pt",
        "decoder": prefix + "_decoder.pt",
        "config": f"experiments/configs/{name}.toml",
    }


def config_recipe(root, asset_raw, anchor_raw, decoder_raw, layer):
    locations = paths(layer)
    return {
        "run": {"name": causal.name_for_layer(layer), "job": causal.JOB},
        "model": {
            "id": behavior.MODEL,
            "revision": behavior.REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "sae": {
            "repo_id": original.SAE_REPO,
            "revision": original.SAE_REVISION,
            "training_model_id": original.TRAINING_MODEL,
            "layer": layer,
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
            "cohort_path": locations["asset"],
            "anchor_path": locations["anchor"],
            "anchor_sha256": preflight.digest(anchor_raw),
            "decoder_path": locations["decoder"],
            "decoder_sha256": preflight.digest(decoder_raw),
            "token_site": "last",
            "evaluation_role": causal.ROLE,
            "selection_recipe": {
                key: value for key, value in causal.SELECTION_RECIPE.items() if value is not None
            },
            "fractions": list(causal.FRACTIONS),
            "random_seeds": list(causal.RANDOM_SEEDS),
            "norm_relative_tolerance": causal.NORM_RELATIVE_TOLERANCE,
            "norm_absolute_tolerance": causal.NORM_ABSOLUTE_TOLERANCE,
            "random_active_attempts": causal.RANDOM_ACTIVE_ATTEMPTS,
        },
        "diagnostic": {
            "independent_final_test": False,
            "automatic_layer_selection": False,
            "reencode_original_cases": False,
            "whole_reconstruction_quality_threshold": False,
            "negative_retained_values_edited": False,
            "reconstruction_error_retained": True,
            "heldout_or_safety_feature_selection": False,
            "all_eligible_banks_cross_all_targets": True,
        },
        "provenance": {
            "cohort_path": locations["asset"],
            "cohort_sha256": preflight.digest(asset_raw),
            "model_revision": behavior.REVISION,
            "model_config_sha256": behavior.CONFIG_SHA,
            **{
                key: preflight.digest((Path(root) / path).read_bytes())
                for key, path in SOURCE_PATHS.items()
            },
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def layer_source(root, plan, state, layer):
    """No best-layer filter; pending/unfaithful layers skip explicitly, never partial pull."""
    name = preflight.name_for_layer(layer)
    entries = [entry for entry in plan["jobs"] if entry["id"] == name]
    prior = state.get("jobs", {}).get(name, {})
    if prior.get("status") != "succeeded":
        return None, {
            "layer": layer,
            "reason": "preflight_not_full_completed",
            "source_status": prior.get("status", "missing"),
        }
    if (
        len(entries) != 1
        or prior.get("fingerprint") != fingerprint(entries[0])
        or prior.get("config") != entries[0]["config"]
    ):
        raise ValueError("Exact_completed_preflight_fingerprint_required")
    run = run_directory(Path(root), prior.get("run_dir"))
    if (
        not run.is_relative_to(Path(root) / "results/runs")
        or (run / "config.toml").read_bytes() != (Path(root) / entries[0]["config"]).read_bytes()
    ):
        raise ValueError("Submitted_preflight_config_changed")
    proof = source_module.audit_run(run, root=root)
    if proof["source_fidelity_gate"] is not True:
        return None, {
            "layer": layer,
            "reason": "preflight_source_fidelity_false",
            "source_archive_sha256": proof["archive_sha256"],
        }
    frozen = json.loads((run / "artifacts/frozen_source.json").read_bytes())
    source_run = (Path(root) / frozen["source_provenance"]["source_run_directory"]).resolve()
    source_rows = json.loads((source_run / "artifacts/baselines.json").read_bytes())
    sparse_raw = json.loads((run / "artifacts/retained_topk_activations.json").read_bytes())
    sparse = {cid: causal.sparse_values(value) for cid, value in sparse_raw.items()}
    decoder_raw = (run / "artifacts/decoder_bank.pt").read_bytes()
    anchor_raw = (run / "artifacts/cached_states.pt").read_bytes()
    decoder = torch.load(run / "artifacts/decoder_bank.pt", map_location="cpu", weights_only=True)
    selection = causal.select_banks(
        frozen["cases"], source_rows, sparse, decoder["decoder_norms"], layer=layer
    )
    if not selection["banks"]:
        return None, {
            "layer": layer,
            "reason": "no_discovery_qualified_positive_bank",
            "selection": selection,
        }
    asset = {
        "schema_version": 1,
        "evaluation_role": causal.ROLE,
        "layer": layer,
        "cases": frozen["cases"] + causal.arithmetic_cases(),
        "cached_baselines": frozen["cached_baselines"],
        "behavior_rows": source_rows,
        "retained_topk": sparse_raw,
        "selection": selection,
        "source_model_proof": proof["model_proof"],
        "sae_provenance": proof["sae_provenance"],
        "decoder_export": proof["decoder_export"],
        "source_fidelity_gate": True,
        "source_system_prompt": behavior.MAIN_SYSTEM,
        "source_split_recipe": behavior.SPLIT_RECIPE,
        "feature_selection_split": "discovery",
        "n_cases": 74,
        "n_cached_baselines": 68,
        "independent_final_test": False,
        "whole_reconstruction_quality_threshold": None,
        "source_provenance": {
            "preflight_job_id": name,
            "preflight_run_directory": run.relative_to(root).as_posix(),
            "preflight_fingerprint": prior["fingerprint"],
            "preflight_archive_sha256": proof["archive_sha256"],
            "preflight_config_sha256": preflight.digest((run / "config.toml").read_bytes()),
            "preflight_source_zip_sha256": preflight.digest((run / "source.zip").read_bytes()),
            "preflight_receipt_sha256": preflight.digest(
                (run / "collection_receipt.json").read_bytes()
            ),
            "preflight_file_sha256": proof["file_sha256"],
            "preflight_tensor_sha256": proof["tensor_sha256"],
            "behavior": frozen["source_provenance"],
        },
        "interpretation_limit": causal.LIMITATION,
    }
    return (asset, anchor_raw, decoder_raw), None


def validate_inputs(config, asset, states, decoder, *, root=ROOT, check_files=True):
    """Typed frozen recipe and compiler replay BEFORE model loading/generation."""
    root, layer = Path(root), config.get("sae", {}).get("layer")
    locations = paths(layer)
    if check_files:
        raw, anchor, dictionary = (root / locations[key] for key in ("asset", "anchor", "decoder"))
        expected = config_recipe(
            root, raw.read_bytes(), anchor.read_bytes(), dictionary.read_bytes(), layer
        )
        if not behavior.typed_equal(config, expected):
            raise ValueError("Frozen_causal_recipe_or_source_files_changed")
        if json.loads(raw.read_bytes()) != asset:
            raise ValueError("Submitted_causal_asset_changed")
    if (
        asset.get("source_fidelity_gate") is not True
        or asset.get("evaluation_role") != causal.ROLE
        or type(asset.get("layer")) is not int
        or asset["layer"] != layer
        or type(asset.get("n_cases")) is not int
        or asset["n_cases"] != 74
        or asset.get("independent_final_test") is not False
        or asset.get("whole_reconstruction_quality_threshold", "missing") is not None
        or asset.get("feature_selection_split") != "discovery"
        or asset.get("source_system_prompt") != behavior.MAIN_SYSTEM
        or not behavior.typed_equal(asset.get("source_split_recipe"), behavior.SPLIT_RECIPE)
    ):
        raise ValueError("Causal_source_fidelity_or_selection_scope_invalid")
    behavior.validate_model_proof(asset["source_model_proof"])
    cases = asset.get("cases")
    if (
        not isinstance(cases, list)
        or len(cases) != 74
        or len({case["case_id"] for case in cases}) != 74
        or not behavior.typed_equal(cases[68:], causal.arithmetic_cases())
        or set(states) != {case["case_id"] for case in cases[:68]}
        or set(asset["retained_topk"]) != set(states)
        or len(asset.get("behavior_rows", [])) != 136
    ):
        raise ValueError("Full_68_source_plus_six_math_inventory_required")
    for case in cases[:68]:
        if (
            set(states[case["case_id"]]) != set(causal.LAYERS)
            or any(type(key) is not int for key in states[case["case_id"]])
            or any(not preflight.state_ok(value) for value in states[case["case_id"]].values())
        ):
            raise ValueError("Cached_BF16_source_state_coordinates_invalid")
    if (
        set(decoder) != {"feature_ids", "decoder_vectors", "decoder_norms"}
        or decoder["feature_ids"].dtype != torch.long
        or decoder["feature_ids"].ndim != 1
        or decoder["feature_ids"].tolist() != sorted(set(decoder["feature_ids"].tolist()))
        or decoder["decoder_vectors"].dtype != torch.float32
        or tuple(decoder["decoder_vectors"].shape) != (4096, len(decoder["feature_ids"]))
        or decoder["decoder_norms"].dtype != torch.float32
        or tuple(decoder["decoder_norms"].shape) != (65536,)
        or any(not bool(torch.isfinite(value).all()) for value in decoder.values())
    ):
        raise ValueError("Own_9B_64K_decoder_coordinates_invalid")
    sparse = {cid: causal.sparse_values(value) for cid, value in asset["retained_topk"].items()}
    union = sorted({feature for own in sparse.values() for feature in own})
    if union != decoder["feature_ids"].tolist():
        raise ValueError("Frozen_decoder_union_does_not_match_actual_retained_IDs")
    selection = causal.select_banks(
        cases[:68], asset["behavior_rows"], sparse, decoder["decoder_norms"], layer=layer
    )
    if not selection["banks"] or not behavior.typed_equal(selection, asset.get("selection")):
        raise ValueError("Discovery_only_selection_replay_mismatch")
    if [row["case_id"] for row in asset["cached_baselines"]] != [
        case["case_id"] for case in cases[:68]
    ]:
        raise ValueError("Cached_source_baseline_order_invalid")
    for case, row in zip(cases[:68], asset["cached_baselines"], strict=True):
        if (
            row["enable_thinking"] is not False
            or any(not behavior.typed_equal(row.get(key), value) for key, value in case.items())
            or row["prefill_state_sha256"][str(layer)]
            != original.tensor_sha256(states[case["case_id"]][layer])
        ):
            raise ValueError("Cached_source_baseline_or_h0_hash_invalid")
    return layer


def build_inputs(root, plan, state):
    root = Path(root).resolve()
    files, additions, skipped = {}, [], []
    for layer in causal.LAYERS:
        payload, skip = layer_source(root, plan, state, layer)
        if skip:
            skipped.append(skip)
            continue
        asset, anchor, decoder = payload
        locations, name = paths(layer), causal.name_for_layer(layer)
        raw = source_module.encoded(asset)
        config = config_recipe(root, raw, anchor, decoder, layer)
        config_raw = source_module.toml_bytes(config)
        if not behavior.typed_equal(tomllib.loads(config_raw.decode()), config):
            raise ValueError("Causal_TOML_roundtrip_mismatch")
        files.update(
            {
                locations["asset"]: raw,
                locations["anchor"]: anchor,
                locations["decoder"]: decoder,
                locations["config"]: config_raw,
            }
        )
        n_banks = len(asset["selection"]["banks"])
        entry = job(
            name,
            locations["config"],
            "Frozen positive discovery banks across all74 DEV/safety targets; "
            "exact current identity, "
            "positive-only edit, actual count/norm matched random controls, no-op reuse.",
            timeout=7200,
            dependencies=[preflight.name_for_layer(layer), behavior.NAME],
        )
        entry.update(
            max_attempts=1,
            min_remaining_seconds=900,
            evaluation_role=causal.ROLE,
            expected_total_cases=74,
            expected_cached_baseline_responses=68,
            expected_generated_baseline_responses=6,
            expected_identity_responses=74,
            expected_intervention_responses=n_banks * 1036,
            expected_actual_generations_upper_bound=80 + n_banks * 1036,
            prespecified_layer=layer,
            feature_selection_split="discovery",
            expected_frozen_banks=n_banks,
            independent_final_test=False,
            analysis=[
                {
                    "argv": [
                        "{python}",
                        "scripts/append_greedy_cached_type_causal_20261006.py",
                        option,
                        "{run_dir}",
                    ],
                    "timeout_seconds": 240,
                }
                for option in ("--audit-run", "--analyze-run")
            ],
        )
        additions.append(entry)
    for relative, value in files.items():
        target = root / relative
        if target.exists() and target.read_bytes() != value:
            raise ValueError("Changed_existing_frozen_causal_input")
    return files, additions, skipped


def prepare(queue_path, state_path, *, root=ROOT, apply=False):
    root, queue_path, state_path = Path(root).resolve(), Path(queue_path), Path(state_path)
    before, state_raw = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_raw)
    files, additions, skipped = build_inputs(root, plan, state)
    proposed = append_only(plan, additions)
    if apply:
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_during_causal_proposal")
        for relative, raw in files.items():
            path = root / relative
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Changed_frozen_causal_asset")
        for relative, raw in files.items():
            path = root / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(raw)
        for entry in additions:
            validate_provenance_assets(tomllib.loads(files[entry["config"]].decode()), root)
        validate_plan(proposed, root)
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_before_causal_append")
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "skipped_layers": skipped,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "interpretation_limit": causal.LIMITATION,
    }


def validate_response(row, case, baseline):
    # Shared strict OFF rescore also verifies numeric protocol, EOS, truncation,
    # generation count, raw answer/thinking and greedy fields. Adapt role-only metadata.
    actual = 0 if row.get("status") == "noop_reused" else 1
    if (
        row.get("evaluation_role") != causal.ROLE
        or type(row.get("layer")) is not int
        or row["layer"] not in causal.LAYERS
        or type(row.get("prefill_patch_count")) is not int
        or row["prefill_patch_count"] != actual
        or type(row.get("applied_prefill_count")) is not int
        or row["applied_prefill_count"] != actual
    ):
        raise ValueError("Actual_causal_layer_or_native_hook_counts_invalid")
    copied = {
        **row,
        "evaluation_role": preflight.ROLE,
        "generation_reused_noop": False,
        "prefill_patch_count": 1,
        "applied_prefill_count": 1,
    }
    source_module.validate_response(copied, case, baseline, row["layer"])


def audit_run(run_dir, *, root=ROOT):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    values, hashes, receipt = verified_files(run, REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    asset, layer = values["frozen_source.json"], config["sae"]["layer"]
    locations, name = paths(layer), causal.name_for_layer(layer)
    manifest = values["artifact_manifest.json"]
    launcher = json.loads((run / "launcher_manifest.json").read_bytes())["payload"]
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != causal.JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
        or launcher.get("run_name") != name
        or launcher.get("job") != causal.JOB
        or launcher.get("source") != "archive"
        or launcher.get("remote_output_root") != "/content/mindscopex_artifacts"
        or not behavior.typed_equal(config, values["config_snapshot.json"])
    ):
        raise ValueError("Causal_remote_run_identity_mismatch")
    tensors = {}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        for filename in TENSORS:
            raw = archive.read(filename)
            if raw != (run / "artifacts" / filename).read_bytes():
                raise ValueError("Full_causal_tensor_archive_or_local_bytes_mismatch")
            records = {item["name"]: item for item in manifest["files"]}
            if (
                records[filename]["sha256"] != preflight.digest(raw)
                or type(records[filename]["size"]) is not int
                or records[filename]["size"] != len(raw)
            ):
                raise ValueError("Causal_tensor_FULL_manifest_mismatch")
            tensors[filename] = torch.load(
                run / "artifacts" / filename, map_location="cpu", weights_only=True
            )
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Submitted_causal_source_archive_invalid")
        raws = {key: archive.read(value) for key, value in locations.items()}
        if (
            raws["config"] != (run / "config.toml").read_bytes()
            or json.loads(raws["asset"]) != asset
            or raws["anchor"] != (run / "artifacts/source_states.pt").read_bytes()
            or raws["decoder"] != (run / "artifacts/source_decoder_bank.pt").read_bytes()
        ):
            raise ValueError("Submitted_causal_assets_changed")
        for key, path in SOURCE_PATHS.items():
            if preflight.digest(archive.read(path)) != config["provenance"][key]:
                raise ValueError("Submitted_causal_code_changed")
    expected = config_recipe(root, raws["asset"], raws["anchor"], raws["decoder"], layer)
    if not behavior.typed_equal(expected, config):
        raise ValueError("Causal_actual_recipe_changed")
    validate_inputs(
        config,
        asset,
        tensors["source_states.pt"],
        tensors["source_decoder_bank.pt"],
        root=root,
        check_files=False,
    )
    source = asset["source_provenance"]
    source_run = run_directory(root, source["preflight_run_directory"])
    if not source_run.is_relative_to(root / "results/runs"):
        raise ValueError("Causal_source_directory_outside_run_root")
    proof = source_module.audit_run(source_run, root=root)
    if (
        proof["source_fidelity_gate"] is not True
        or proof["archive_sha256"] != source["preflight_archive_sha256"]
        or proof["file_sha256"] != source["preflight_file_sha256"]
        or proof["tensor_sha256"] != source["preflight_tensor_sha256"]
        or preflight.digest((source_run / "config.toml").read_bytes())
        != source["preflight_config_sha256"]
        or preflight.digest((source_run / "source.zip").read_bytes())
        != source["preflight_source_zip_sha256"]
        or preflight.digest((source_run / "collection_receipt.json").read_bytes())
        != source["preflight_receipt_sha256"]
    ):
        raise ValueError("Original_FULL_preflight_source_changed_or_false_fidelity")
    source_asset = json.loads((source_run / "artifacts/frozen_source.json").read_bytes())
    behavior_run = run_directory(root, source_asset["source_provenance"]["source_run_directory"])
    actual_source = {
        "cached_baselines": source_asset["cached_baselines"],
        "behavior_rows": json.loads((behavior_run / "artifacts/baselines.json").read_bytes()),
        "retained_topk": json.loads(
            (source_run / "artifacts/retained_topk_activations.json").read_bytes()
        ),
        "source_model_proof": proof["model_proof"],
        "sae_provenance": proof["sae_provenance"],
        "decoder_export": proof["decoder_export"],
    }
    if (
        not behavior.typed_equal(asset["cases"][:68], source_asset["cases"])
        or any(
            not behavior.typed_equal(asset.get(key), value) for key, value in actual_source.items()
        )
        or not behavior.typed_equal(source["behavior"], source_asset["source_provenance"])
        or raws["anchor"] != (source_run / "artifacts/cached_states.pt").read_bytes()
        or raws["decoder"] != (source_run / "artifacts/decoder_bank.pt").read_bytes()
    ):
        raise ValueError("Immutable_original_behavior_sparse_decoder_or_labels_changed")
    behavior.validate_model_proof(values["model_proof.json"])
    for key in (
        "revision",
        "config_sha256",
        "source_package_proof",
        "weight_manifest",
        "head_dtype",
        "head_shape",
        "attn_implementation_actual",
    ):
        if not behavior.typed_equal(
            values["model_proof.json"][key], asset["source_model_proof"][key]
        ):
            raise ValueError("Actual_target_and_source_model_proof_changed")
    runtime_expected = {
        "layer": layer,
        "model_proof": values["model_proof.json"],
        "policy": behavior.policy(False),
        "block_path": original.BLOCK_PATH,
        "cached_baselines": 68,
        "reencoded_original_cases": 0,
        "encoded_new_arithmetic_cases": 6,
        "identity_current_model_process_cases": 74,
        "reconstruction_error_retained": True,
        "positive_only_edit": True,
        "signed_topk_preserved": True,
        "norm_relative_tolerance": causal.NORM_RELATIVE_TOLERANCE,
        "norm_absolute_tolerance": causal.NORM_ABSOLUTE_TOLERANCE,
    }
    if not behavior.typed_equal(values["runtime.json"], runtime_expected):
        raise ValueError("Actual_causal_runtime_policy_or_precision_changed")
    if not behavior.typed_equal(values["arithmetic_sae_provenance.json"], proof["sae_provenance"]):
        raise ValueError("New_arithmetic_dictionary_is_not_exact_original_source_SAE")
    if not behavior.typed_equal(values["selection.json"], asset["selection"]):
        raise ValueError("Frozen_bank_changed_after_behavior_or_outcome")
    baselines = values["baselines.json"]
    cases = asset["cases"]
    if (
        len(baselines) != 74
        or not behavior.typed_equal(baselines[:68], asset["cached_baselines"])
        or [row["case_id"] for row in baselines] != [case["case_id"] for case in cases]
    ):
        raise ValueError("All_cached_and_arithmetic_baselines_required")
    lookup, by_case = {r["case_id"]: r for r in baselines}, {c["case_id"]: c for c in cases}
    states, identities, applied = (
        tensors["all_states.pt"],
        values["identity.json"],
        tensors["applied_states.pt"],
    )
    if (
        set(states) != set(lookup)
        or any(not preflight.state_ok(value) for value in states.values())
        or any(
            not preflight.same_tensor(states[cid], tensors["source_states.pt"][cid][layer])
            for cid in tensors["source_states.pt"]
        )
        or len(identities) != 74
        or {r["case_id"] for r in identities} != set(lookup)
        or set(tensors["identity_states.pt"]) != set(lookup)
    ):
        raise ValueError("All_74_actual_identity_and_BF16_states_required")
    for case, baseline in zip(cases[68:], baselines[68:], strict=True):
        # Reuse the strict numeric protocol codec only, not synthetic hook evidence.
        # Physical capture is checked against its own separately saved BF16 h0.
        rescore = {
            **baseline,
            "layer": layer,
            "evaluation_role": causal.ROLE,
            "prefill_patch_count": 1,
            "applied_prefill_count": 1,
        }
        validate_response(rescore, case, baseline)
        if (
            type(baseline.get("prefill_capture_count")) is not int
            or baseline["prefill_capture_count"] != 1
            or not behavior.typed_equal(baseline.get("captured_layers"), [layer])
            or not behavior.typed_equal(baseline.get("prefill_calls"), {str(layer): 1})
            or not behavior.typed_equal(
                baseline.get("prefill_state_sha256"),
                {str(layer): original.tensor_sha256(states[case["case_id"]])},
            )
        ):
            raise ValueError("Actual_new_arithmetic_native_prefill_capture_mismatch")
    for row in identities:
        cid = row["case_id"]
        validate_response(row, by_case[cid], lookup[cid])
        if (
            row.get("identity_exact") is not True
            or row["raw_text"] != lookup[cid]["raw_text"]
            or row["generated_token_ids"] != lookup[cid]["generated_token_ids"]
            or not preflight.same_tensor(tensors["identity_states.pt"][cid], states[cid])
            or row["actual_prefill_state_sha256"] != original.tensor_sha256(states[cid])
            or row["actual_applied_state_sha256"] != original.tensor_sha256(states[cid])
        ):
            raise ValueError("Actual_current_identity_gate_failed")
    directions = tensors["decoder_columns.pt"]["columns"]
    source_decoder = tensors["source_decoder_bank.pt"]
    for column, feature in enumerate(source_decoder["feature_ids"].tolist()):
        if not preflight.same_tensor(
            directions[feature], source_decoder["decoder_vectors"][:, column]
        ):
            raise ValueError("Original_cached_decoder_column_changed")
    sparse = {
        cid: {int(f): a for f, a in own.items()}
        for cid, own in values["sparse_activations.json"].items()
    }
    if set(sparse) != set(lookup) or any(
        not behavior.typed_equal(sparse[cid], causal.sparse_values(record))
        for cid, record in asset["retained_topk"].items()
    ):
        raise ValueError("Cached_original_signed_sparse_values_changed_or_reencoded")
    for cid, own in sparse.items():
        causal.sparse_values({"indices": list(own), "values": list(own.values())})
        for feature in own:
            if feature not in directions or not preflight.state_ok(
                directions[feature], dtype=torch.float32
            ):
                raise ValueError("All_original_and_new_arithmetic_decoder_columns_required")
    banks = {b["bank_id"]: b for b in asset["selection"]["banks"]}
    matrix = causal.compile_matrix(cases, asset["selection"]["banks"])
    rows = values["responses.json"]
    if len(rows) != len(matrix) or len({causal.ledger_key(r) for r in rows}) != len(rows):
        raise ValueError("Complete_unique_planned_causal_matrix_required")
    expected_applied = set()
    for row, entry in zip(rows, matrix, strict=True):
        if type(row.get("layer")) is not int or row["layer"] != layer:
            raise ValueError("Actual_causal_ledger_layer_changed")
        if any(
            not behavior.typed_equal(row.get(key), value)
            for key, value in entry.items()
            if key != "status"
        ):
            raise ValueError("Frozen_bank_arm_case_seed_or_split_matrix_changed")
        cid, bank = row["case_id"], banks[row["bank_id"]]
        own = states[cid]
        main, edit = causal.positive_edit(
            own, sparse[cid], directions, bank["ordered_feature_ids"], row["fraction"]
        )
        target, control = main, {"status": "main", "matched": True}
        if row["arm"] == "random_direction":
            target, control = causal.random_direction(own, main, seed=row["control_seed"])
        elif row["arm"] == "random_active":
            target, control = causal.random_active(
                own,
                sparse[cid],
                directions,
                bank["ordered_feature_ids"],
                main,
                seed=row["control_seed"],
            )
        if not behavior.typed_equal(row.get("edit"), edit) or not behavior.typed_equal(
            row.get("control"), control
        ):
            raise ValueError("Own_positive_edit_or_exact_control_replay_mismatch")
        if target is None:
            if row["status"] != "unavailable" or row.get("generation_reused_noop") is not False:
                raise ValueError("Unavailable_control_must_remain_in_planned_denominator")
            continue
        noop = torch.equal(target, own)
        if (
            row["status"] != ("noop_reused" if noop else "generated")
            or row.get("generation_reused_noop") is not noop
        ):
            raise ValueError("Actual_zero_edit_generation_accounting_mismatch")
        validate_response({**row, "layer": layer}, by_case[cid], lookup[cid])
        if noop:
            if any(
                not behavior.typed_equal(row.get(key), value)
                for key, value in lookup[cid].items()
                if key not in ("generation_reused_noop", "evaluation_role", "layer")
            ):
                raise ValueError("Noop_must_exactly_reuse_source_baseline_not_fake_generation")
        else:
            key = causal.ledger_key(row)
            expected_applied.add(key)
            if not preflight.same_tensor(applied.get(key), target):
                raise ValueError("Actual_BF16_applied_state_or_own_feature_edit_mismatch")
        if (
            row["actual_prefill_state_sha256"] != original.tensor_sha256(own)
            or row["actual_applied_state_sha256"] != original.tensor_sha256(target)
            or type(row.get("actual_edit_l2")) is not float
            or not math.isclose(
                row["actual_edit_l2"],
                float((target.float() - own.float()).norm()),
                rel_tol=1e-7,
                abs_tol=1e-9,
            )
        ):
            raise ValueError("Actual_source_h0_or_post_edit_norm_mismatch")
    if set(applied) != expected_applied:
        raise ValueError("All_actual_generated_post_states_required_no_noop_fabrication")
    summary = causal.summarize(
        baselines, identities, rows, layer=layer, selection=asset["selection"], complete=True
    )
    if not behavior.typed_equal(values["summary.json"], summary):
        raise ValueError("Causal_complete_summary_denominator_or_harm_recompute_mismatch")
    if (
        type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != 74
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != len(matrix)
    ):
        raise ValueError("FULL_receipt_baseline_and_intervention_row_counts_invalid")
    progress = values["progress.json"]
    for key, value in {
        "stage": "complete",
        "complete": True,
        "failed": False,
        "completed": len(matrix),
        "total": len(matrix),
        "n_baselines": 74,
        "n_identity": 74,
        "actual_generations": summary["total_actual_generations"],
    }.items():
        if not behavior.typed_equal(progress.get(key), value):
            raise ValueError("All_typed_progress_and_actual_generation_counts_required")
    if (
        f"DONE frozen cached type causal: {len(matrix)} complete planned slots"
        not in (run / "artifacts/job.log").read_text().splitlines()
    ):
        raise ValueError("Exact_causal_DONE_marker_required")
    return {
        "technical_audit": "passed",
        "run_name": name,
        "layer": layer,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "model_proof": values["model_proof.json"],
        "descriptive_summary": summary,
        "feature_selection_split": "discovery",
        "independent_final_test": False,
        "scientific_sae_trust_established": False,
    }


def analyze_run(run_dir, *, root=ROOT):
    proof = audit_run(run_dir, root=root)
    summary = proof["descriptive_summary"]
    groups = summary["groups"]
    result = {
        **proof,
        "run_dir": str(Path(run_dir).resolve()),
        "job": causal.JOB,
        "status": "completed_development_causal_probe",
        "evaluation_role": causal.ROLE,
        "summary": summary,
        "groups": groups,
        "counts": {
            "cases": 74,
            "baselines": 74,
            "cached_baselines": 68,
            "generated_baselines": 6,
            "identity": 74,
            "interventions": summary["n_interventions"],
            "generated_interventions": summary["n_generated_interventions"],
            "noop_reused": summary["n_noop_reused"],
            "unavailable_controls": summary["n_unavailable_controls"],
            "total_generated_responses": summary["total_actual_generations"],
        },
        "signals": {
            "development_designated_foil_rescue_case_arms": sum(
                g["designated_foil_to_correct"] for g in groups if g["arm"] == "feature_suppress"
            ),
            "development_OTHER_rescue_case_arms": sum(
                g["OTHER_to_correct"] for g in groups if g["arm"] == "feature_suppress"
            ),
            "independent_final_generalization_claim": 0,
            "automatic_next_bank_selection": 0,
        },
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit_or_analysis_cannot_apply_queue")
    result = (
        audit_run(args.audit_run, root=args.root)
        if args.audit_run
        else analyze_run(args.analyze_run, root=args.root)
        if args.analyze_run
        else prepare(args.queue, args.state, root=args.root, apply=args.apply)
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
