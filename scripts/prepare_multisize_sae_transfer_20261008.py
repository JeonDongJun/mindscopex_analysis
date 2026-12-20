"""Seal same-100 post-trained Qwen models for explicitly labelled Base-SAE transfer.

Preparation audits completed FULL behavior sources without loading a model or
SAE. Runtime reads sealed inputs only; feature selection waits for the freshly
captured own-model residuals. Metadata fetching is a separate bounded command.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import tomllib
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from mindscopex_analysis.qwen_scope import QwenScopeSAE  # noqa: E402
from scripts import prepare_layer_data_causal_screen_20261007 as source  # noqa: E402
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as frozen  # noqa: E402
from scripts import verify_targeted_27b_sae_layer_manifest_20261007 as metadata  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB = "multisize_sae_transfer_20261008"
PREFIX = "research_20261008_multisize_sae_"
ROLE = "OFF_only_own_Base_SAE_transfer_to_posttrained_same100"
JOB_PATH = "experiments/jobs/multisize_sae_transfer_20261008.py"
SCRIPT_PATH = "scripts/prepare_multisize_sae_transfer_20261008.py"
AUDIT_PATH = "scripts/audit_multisize_sae_transfer_20261008.py"
SAE_MANIFEST_PATH = "experiments/assets/multisize_sae_manifest_20261008.json"
DATASET_PATH, DATASET_SHA = source.DATASET_PATH, source.DATASET_SHA
MODEL_MANIFEST_PATH, MODEL_MANIFEST_SHA = source.MANIFEST_PATH, source.MANIFEST_SHA
CPU_PYTHON = source.CPU_PYTHON
ALPHAS, SEEDS = (0.5, 1.25), (19101, 19102, 19103)
MAX_CONDITION_SLOTS = 3400
MODEL_KEYS = ("2B", "9B", "35B-A3B")
SITES = {"2B": (17, 20, 23), "9B": (23, 27, 31), "35B-A3B": (29, 34, 39)}
SAE_REPOS = {
    "2B": (
        "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50",
        "132ea3697b591df9ee46d738aa1d528e3c6082f7",
        2048,
        32768,
        24,
        537012603,
    ),
    "9B": (
        "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50",
        "7bb2370d360e566b2d8acb8b3d15a0b2b88f52a8",
        4096,
        65536,
        32,
        2147764603,
    ),
    "35B-A3B": (
        "Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W32K-L0_50",
        "6af81a5a1b16ac821e5a9267fb461493ccfe2770",
        2048,
        32768,
        40,
        537012603,
    ),
}
FILE_SHAS = {
    "2B": {
        17: "10f445e3a68606e2017d557ace9d57b1ef5986e57f9a38fccda5aa045a52be70",
        20: "9d38227f20ccb01245faa6e8103d0c074e297f13ec243a0cdd210af9da82cb3b",
        23: "fe5c1d3b0f78e1622c761d7b949804cac6236591adfb541968a53f0e7032d8b8",
    },
    "9B": {
        23: "e76df701b50e897b64d022be1223948b62baf7893ecdccc71e298303c4e8c2b4",
        27: "1704cc58e8457d01bcc8017dc0ada9e54705199e045905fa5604410cd1646fa1",
        31: "c0a76e3b4be583344525acbef6306784b26ecd085d73cc3349d86f7e0a3650a4",
    },
    "35B-A3B": {
        29: "4216ae2c4d4c6d2e2dde537a837e7e305c25f8041a2437649e7e7e778a1e11b8",
        34: "672db55d92dc0cd08cd7e12cdaaccfe31907a894c3043e089d7b3eb66e02e05e",
        39: "a294d26735190912439d8387aec814480cec6a38ffedd2fde1b5bac17d7ea871",
    },
}
SOURCE_RUNS = {
    "2B": "results/runs/20261007-225956_research_20261007_layer_data_2b_6f76b8894309",
    "9B": "results/runs/20261007-225957_research_20261007_layer_data_9b_2496862a104b",
    "35B-A3B": "results/runs/20261007-230345_research_20261007_layer_data_35ba3b_393f315c0e09",
}
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            AUDIT_PATH,
            SAE_MANIFEST_PATH,
            "scripts/verify_targeted_27b_sae_layer_manifest_20261007.py",
            "src/mindscopex_analysis/qwen_scope.py",
            "src/mindscopex_analysis/models.py",
            "src/mindscopex_analysis/activations.py",
            *source.SOURCE_CLOSURE,
            *frozen.SOURCE_CLOSURE,
        )
    )
)
LIMIT = (
    "Exploratory own-size Base-SAE transfer to unchanged post-trained Qwen3.5, "
    "not an exact SAE training-checkpoint match. Same frozen 100 inputs and "
    "OFF64 greedy42. Discovery/known premise trap-clean pairs alone select "
    "features; heldout, CF and numeric cases never fit. All 100 recipients test "
    "each selected bank without answer-aware routing. K24 has independently "
    "norm-matched RD3 controls at each fixed alpha; K8 does not share that "
    "control claim. Last layer is direct-readout diagnostic. Reasoning "
    "solvability and new-semantic-family generalization remain unverified."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def official_config(key):
    repo, _, hidden, width, layers, _ = SAE_REPOS[key]
    return {
        "model_type": "topk_sae",
        "hf_repo_id": repo,
        "base_model": source.native.MODELS[key] + "-Base",
        "d_model": hidden,
        "d_sae": width,
        "k": 50,
        "num_layers": layers,
        "layers": list(range(layers)),
        "hook_point": "resid_post",
        "dtype": "float32",
    }


def parse_prefix(raw, layer, hidden, width):
    """Reuse the safe metadata-only parser without changing its frozen globals."""
    namespace = {
        **metadata.parse_checkpoint_prefix.__globals__,
        "LAYERS": (layer,),
        "SHAPES": {
            "W_enc": [width, hidden],
            "W_dec": [hidden, width],
            "b_enc": [width],
            "b_dec": [hidden],
        },
        "STRIDES": {"W_enc": [1, width], "W_dec": [width, 1], "b_enc": [1], "b_dec": [1]},
    }
    parser = FunctionType(metadata.parse_checkpoint_prefix.__code__, namespace)
    return parser(raw, layer)


def expected_site(key, layer):
    repo, revision, hidden, width, layers, size = SAE_REPOS[key]
    return {
        "layer": layer,
        "layer_zero_based": layer,
        "sae_repo_id": repo,
        "sae_revision": revision,
        "repo_id": repo,
        "revision": revision,
        "sae_training_model_id": source.native.MODELS[key] + "-Base",
        "target_model_id": source.native.MODELS[key],
        "d_model": hidden,
        "d_sae": width,
        "top_k": 50,
        "num_hidden_layers": layers,
        "filename": f"layer{layer}.sae.pt",
        "file_bytes": size,
        "lfs_sha256": FILE_SHAS[key][layer],
        "feature_namespace": f"{repo}@{revision}/layer{layer}",
        "module_path": f"model.language_model.layers.{layer}",
        "hook_point": "block_output_resid_post",
        "sae_training_hook_point": "resid_post",
        "token_position": "last_actual_native_prefill_token",
        "base_to_posttrained_transfer": True,
        "exact_SAE_training_match": False,
        "direct_readout_diagnostic": layer == layers - 1,
        "resolve_url": f"https://huggingface.co/{repo}/resolve/{revision}/layer{layer}.sae.pt",
    }


def fetch_manifest(*, opener=urllib.request.urlopen):
    """Explicit public metadata fetch, exactly nine 4096-byte checkpoint prefixes."""
    result = {
        "schema_version": 1,
        "authority": "HuggingFace_official_Qwen_public_metadata",
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "full_checkpoint_downloaded": False,
        "feature_fit_performed": False,
        "checkpoint_prefix_bytes_each": 4096,
        "checkpoint_prefix_bytes_total": 9 * 4096,
        "models": {},
    }
    for key in MODEL_KEYS:
        repo, revision, hidden, width, _, size = SAE_REPOS[key]
        api_raw = metadata.read_small(
            f"https://huggingface.co/api/models/{repo}?blobs=true", 1_000_000, opener=opener
        )
        config_raw = metadata.read_small(
            f"https://huggingface.co/{repo}/resolve/{revision}/config.json", 65536, opener=opener
        )
        api, config = json.loads(api_raw), json.loads(config_raw)
        if api.get("id") != repo or api.get("sha") != revision or config != official_config(key):
            raise ValueError("Exact_official_own_Base_SAE_repository_metadata_required")
        siblings = {entry["rfilename"]: entry for entry in api["siblings"]}
        sites = []
        for layer in SITES[key]:
            entry = expected_site(key, layer)
            file = siblings[entry["filename"]]
            if file.get("size") != size or file.get("lfs", {}).get("sha256") != entry["lfs_sha256"]:
                raise ValueError("Official_layer_LFS_size_or_SHA_changed")
            request = urllib.request.Request(
                entry["resolve_url"], headers={"Range": "bytes=0-4095"}
            )
            with opener(request, timeout=30) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes 0-4095/{size}"
                ):
                    raise ValueError("Exact_bounded_checkpoint_Range_response_required")
                raw = response.read(4097)
                if len(raw) != 4096:
                    raise ValueError("Exact_4096_prefix_length_required")
            entry.update(parse_prefix(raw, layer, hidden, width))
            entry["checkpoint_full_file_sha256_verified_locally"] = False
            sites.append(entry)
        result["models"][key] = {
            "model_id": source.native.MODELS[key],
            "official_config": config,
            "official_api_sha256": digest(api_raw),
            "official_config_sha256": digest(config_raw),
            "sites": sites,
        }
    validate_manifest(result)
    return result


def validate_manifest(value):
    if (
        value.get("schema_version") != 1
        or value.get("authority") != "HuggingFace_official_Qwen_public_metadata"
        or value.get("full_checkpoint_downloaded") is not False
        or value.get("feature_fit_performed") is not False
        or value.get("checkpoint_prefix_bytes_each") != 4096
        or value.get("checkpoint_prefix_bytes_total") != 9 * 4096
        or set(value.get("models", {})) != set(MODEL_KEYS)
    ):
        raise ValueError("Exact_three_size_transfer_metadata_manifest_required")
    for key in MODEL_KEYS:
        model = value["models"][key]
        if model.get("model_id") != source.native.MODELS[key] or not typed_equal(
            model.get("official_config"), official_config(key)
        ):
            raise ValueError("Official_Base_SAE_and_posttrained_target_must_remain_distinct")
        sites = model.get("sites", [])
        if [e.get("layer_zero_based") for e in sites] != list(SITES[key]):
            raise ValueError("Fixed_model_specific_sites_required")
        for entry in sites:
            layer = entry["layer_zero_based"]
            if any(not typed_equal(entry.get(k), v) for k, v in expected_site(key, layer).items()):
                raise ValueError("Own_size_layer_revision_namespace_or_LFS_pin_changed")
            raw = base64.b64decode(entry["range_prefix_base64"], validate=True)
            parsed = parse_prefix(raw, layer, entry["d_model"], entry["d_sae"])
            if any(not typed_equal(entry.get(k), v) for k, v in parsed.items()):
                raise ValueError("Safe_FP32_checkpoint_metadata_reparse_must_match")
    return value


def load_manifest(*, root=ROOT):
    return validate_manifest(json.loads((Path(root) / SAE_MANIFEST_PATH).read_bytes()))


def load_pinned_sae(path, entry, layer):
    """Verify full local file bytes and finite FP32 coordinates before SAE use."""
    path = Path(path)
    if type(layer) is not int or layer != entry["layer_zero_based"]:
        raise ValueError("Own_SAE_layer_required")
    if (
        not path.is_file()
        or path.stat().st_size != entry["file_bytes"]
        or file_sha(path) != entry["lfs_sha256"]
    ):
        raise ValueError("Pinned_own_Base_SAE_full_size_and_SHA_required")
    state = torch.load(path, map_location="cpu", weights_only=True)
    hidden, width = entry["d_model"], entry["d_sae"]
    shapes = {
        "W_enc": (width, hidden),
        "W_dec": (hidden, width),
        "b_enc": (width,),
        "b_dec": (hidden,),
    }
    if type(state) is not dict or set(state) != set(shapes):
        raise ValueError("Exactly_four_official_SAE_tensors_required")
    for name, shape in shapes.items():
        tensor = state[name]
        if (
            not torch.is_tensor(tensor)
            or tensor.device.type != "cpu"
            or tensor.dtype != torch.float32
            or tuple(tensor.shape) != shape
        ):
            raise ValueError("Own_model_width_FP32_SAE_coordinates_required")
        flat = tensor.reshape(-1)
        for start in range(0, flat.numel(), 1_048_576):
            if not bool(torch.isfinite(flat[start : start + 1_048_576]).all()):
                raise ValueError("Nonfinite_official_SAE_tensor")
    sae = QwenScopeSAE(
        entry["sae_repo_id"], layer, *(state[k].contiguous() for k in shapes), entry["top_k"]
    )
    receipt = {
        **{
            k: entry[k]
            for k in (
                "sae_repo_id",
                "sae_revision",
                "sae_training_model_id",
                "target_model_id",
                "filename",
                "file_bytes",
                "layer_zero_based",
                "d_model",
                "d_sae",
                "top_k",
                "feature_namespace",
                "module_path",
                "hook_point",
                "token_position",
                "base_to_posttrained_transfer",
                "exact_SAE_training_match",
            )
        },
        "repo_id": entry["sae_repo_id"],
        "revision": entry["sae_revision"],
        "file_sha256": entry["lfs_sha256"],
        "load_device": "cpu",
        "full_checkpoint_file_sha256_verified_locally": True,
        "original_checkpoint_tensor_dtypes": {name: str(state[name].dtype) for name in shapes},
    }
    return sae, receipt


def load_sae(entry):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=entry["sae_repo_id"], revision=entry["sae_revision"], filename=entry["filename"]
    )
    return load_pinned_sae(path, entry, entry["layer_zero_based"])


def read_source(key, *, root=ROOT):
    """Fresh original FULL audit, preserving actual source row and model identity."""
    root, relative = Path(root).resolve(), SOURCE_RUNS[key]
    run = root / relative
    report = source.audit_run(run, root=root)
    saved = json.loads((run / "analysis.json").read_bytes())
    if not typed_equal(report, saved) or report["status"] != source.STATUS:
        raise ValueError("Original_FULL_behavior_scientific_audit_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    _, cases, manifest = source.load_inputs(config, root=root)
    rows_list = json.loads((run / "artifacts/baselines.json").read_bytes())
    rows = {row["case_id"]: row for row in rows_list}
    runtime = json.loads((run / "artifacts/runtime.json").read_bytes())
    snapshot = runtime["loaded_initial_weight_snapshot"]
    proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
    if (
        manifest["id"] != source.native.MODELS[key]
        or len(cases) != 100
        or len(rows_list) != 100
        or set(rows) != {c["case_id"] for c in cases}
        or not isinstance(snapshot, dict)
        or snapshot.get("head_dtype") != "torch.bfloat16"
        or not typed_equal(snapshot, runtime["final_weight_snapshot"])
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(snapshot, runtime["restoration"].get("snapshot"))
        or not typed_equal(proof, runtime["model_proof"])
    ):
        raise ValueError("Actual_same100_source_and_unchanged_named_weights_required")
    cache = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    if set(cache) != set(rows):
        raise ValueError("Source_all100_head_cache_required")
    heads = {}
    for cid, row in rows.items():
        state = cache[cid]
        if (
            set(state) != {"head_input", "residuals"}
            or state["residuals"] != {}
            or row["captured_residual_layers"] != []
            or row["residual_sha256"] != {}
            or row["enable_thinking"] is not False
            or row["generation_calls"] != 1
        ):
            raise ValueError("Original_other_size_has_heads_only_not_source_h0")
        source.checked_state(state["head_input"], manifest["hidden_size"])
        if tensor_digest(state["head_input"]) != row["first_head_input_sha256"]:
            raise ValueError("Actual_source_head_SHA_changed")
        heads[cid] = state["head_input"]
    evidence = {
        "run_directory": relative,
        "job_id": report["run_name"],
        "archive_sha256": report["archive_sha256"],
        "source_zip_sha256": report["source_archive_sha256"],
        "analysis_sha256": file_sha(run / "analysis.json"),
        "config_sha256": file_sha(run / "config.toml"),
        "collection_receipt_sha256": file_sha(run / "collection_receipt.json"),
        "full_file_sha256": report["file_sha256"],
        "scientific_status": report["status"],
        "actual_OFF_baselines": 100,
        "source_named_snapshot_available": True,
        "source_residual_captures_available": False,
        "original_workflow_modified": False,
    }
    return evidence, cases, rows, heads, proof, snapshot, manifest


def run_name(asset):
    key = asset["model_key"].lower().replace("-", "")
    return (
        PREFIX
        + key
        + "_"
        + digest(encoded({k: v for k, v in asset.items() if k != "run_name"}))[:12]
    )


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    manifest = asset["model_manifest"]
    return {
        "run": {"name": asset["run_name"], "job": JOB},
        "model": {
            "id": asset["model_id"],
            "revision": manifest["revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False],
            "system_prompt": source.native.SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": asset_path,
            "dataset_path": DATASET_PATH,
            "global_case_count": 100,
            "runtime_suffix": source.native.SUFFIX,
            "capture_residual_layers": asset["sites"],
        },
        "causal": {
            "layers_zero_based": asset["sites"],
            "alphas": list(ALPHAS),
            "RD_seeds": list(SEEDS),
            "bank_widths": [8, 24],
            "max_unique_inputs": 100,
            "maximum_condition_slots": MAX_CONDITION_SLOTS,
            "SAE_loaded": True,
            "reasoning_enabled": False,
            "exact_SAE_training_match": False,
            "base_to_posttrained_transfer": True,
            "intervention_scope": "one_layer_last_prompt_token_only",
            "alpha_search_allowed": False,
            "recipient_condition_routing": False,
            "RD_norm_reference_arm": "K24",
            "dynamic_DISC_only_bank_selection": True,
        },
        "provenance": {
            "cohort_path": asset_path,
            "cohort_sha256": digest(raw_asset),
            "anchor_path": anchor_path,
            "anchor_sha256": digest(raw_anchors),
            "dataset_path": DATASET_PATH,
            "dataset_sha256": DATASET_SHA,
            "model_manifest_path": MODEL_MANIFEST_PATH,
            "model_manifest_sha256": MODEL_MANIFEST_SHA,
            "sae_manifest_path": SAE_MANIFEST_PATH,
            "sae_manifest_sha256": asset["sae_manifest_sha256"],
            "job_source_path": JOB_PATH,
            "job_source_sha256": asset["source_code_sha256"][JOB_PATH],
            "builder_source_path": SCRIPT_PATH,
            "builder_source_sha256": asset["source_code_sha256"][SCRIPT_PATH],
            "model_revision": manifest["revision"],
            "model_config_sha256": manifest["config_sha256"],
            "feature_selection_allowed": True,
            "independent_final_test": False,
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def validate_asset(asset, anchors, *, root=ROOT):
    root, key = Path(root), asset.get("model_key")
    if key not in MODEL_KEYS:
        raise ValueError("Unchanged_posttrained_target_model_required")
    raw_dataset, raw_manifest, raw_sae = (
        (root / p).read_bytes() for p in (DATASET_PATH, MODEL_MANIFEST_PATH, SAE_MANIFEST_PATH)
    )
    if digest(raw_dataset) != DATASET_SHA or digest(raw_manifest) != MODEL_MANIFEST_SHA:
        raise ValueError("Original_same100_dataset_and_model_manifest_required")
    dataset = json.loads(raw_dataset)
    source.dataset._basic_validate(dataset)
    cases = source.native.cases_from_asset(dataset)
    model = json.loads(raw_manifest)["models"][source.native.MODELS[key]]
    sae = validate_manifest(json.loads(raw_sae))["models"][key]
    required = {
        "schema_version": 1,
        "job": JOB,
        "evaluation_role": ROLE,
        "model_id": source.native.MODELS[key],
        "model_manifest": model,
        "dataset_path": DATASET_PATH,
        "dataset_sha256": DATASET_SHA,
        "cases": cases,
        "sites": list(SITES[key]),
        "sae_manifest": sae,
        "sae_manifest_sha256": digest(raw_sae),
        "alphas": list(ALPHAS),
        "RD_seeds": list(SEEDS),
        "maximum_condition_slots": MAX_CONDITION_SLOTS,
        "expected_baselines": 100,
        "base_to_posttrained_transfer": True,
        "exact_SAE_training_match": False,
        "reasoning_enabled": False,
        "source_residual_captures_available": False,
        "fresh_capture_before_feature_selection_required": True,
        "HELD_CF_numeric_encodings_used_for_fit": False,
        "recipient_condition_routing": False,
        "fit_recipe": "eligible_premise_DISC_and_known_equal_family_pool",
        "interpretation_limit": LIMIT,
    }
    if any(not typed_equal(asset.get(k), v) for k, v in required.items()) or asset.get(
        "run_name"
    ) != run_name(asset):
        raise ValueError("Exact_multisize_OFF_only_transfer_protocol_required")
    cids = {c["case_id"] for c in cases}
    rows = asset.get("source_OFF_rows")
    snapshot = asset.get("source_named_weight_snapshot")
    if (
        set(anchors) != {"baseline_rows", "head_inputs", "named_weight_snapshot"}
        or not isinstance(rows, dict)
        or set(rows) != cids
        or not typed_equal(anchors["baseline_rows"], rows)
        or not typed_equal(anchors["named_weight_snapshot"], snapshot)
        or not isinstance(snapshot, dict)
        or snapshot.get("head_dtype") != "torch.bfloat16"
        or set(anchors["head_inputs"]) != cids
        or asset["source_evidence"].get("run_directory") != SOURCE_RUNS[key]
        or asset["source_evidence"].get("scientific_status") != source.STATUS
        or asset["source_model_regime"]["model_proof"].get("model_id") != model["id"]
    ):
        raise ValueError("Exact_actual_source_heads_rows_and_named_snapshot_required")
    for cid, head in anchors["head_inputs"].items():
        source.checked_state(head, model["hidden_size"])
        row = rows[cid]
        if (
            tensor_digest(head) != row["first_head_input_sha256"]
            or row.get("model_id") != model["id"]
            or row.get("enable_thinking") is not False
            or row.get("captured_residual_layers") != []
            or row.get("residual_sha256") != {}
            or row.get("generation_calls") != 1
        ):
            raise ValueError("Source_actual_native_OFF_head_or_behavior_changed")
    return cases, model


def load_inputs(config, *, root=ROOT):
    """History-free remote entry: no original result ZIP/cache/API access."""
    root, p = Path(root), config["provenance"]
    raw, pt = ((root / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if digest(raw) != p["cohort_sha256"] or digest(pt) != p["anchor_sha256"]:
        raise ValueError("Sealed_multisize_transfer_inputs_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)
    if not typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_native_OFF64_fixed_alpha_transfer_config_required")
    hashes = asset["source_code_sha256"]
    if set(hashes) != set(SOURCE_CLOSURE) or any(
        file_sha(root / path) != sha for path, sha in hashes.items()
    ):
        raise ValueError("Frozen_transfer_execution_dependency_closure_changed")
    cases, model = validate_asset(asset, anchors, root=root)
    return asset, cases, model, anchors


def build_inputs(*, root=ROOT):
    """Pure proposals; writes no assets/queue and performs no SAE/model load."""
    root = Path(root)
    official = load_manifest(root=root)
    raw_dataset, raw_model, raw_sae = (
        (root / p).read_bytes() for p in (DATASET_PATH, MODEL_MANIFEST_PATH, SAE_MANIFEST_PATH)
    )
    if digest(raw_dataset) != DATASET_SHA or digest(raw_model) != MODEL_MANIFEST_SHA:
        raise ValueError("Immutable_shared_dataset_or_model_manifest_changed")
    hashes = {path: file_sha(root / path) for path in SOURCE_CLOSURE}
    files, jobs = {}, []
    for key in MODEL_KEYS:
        evidence, cases, rows, heads, proof, snapshot, manifest = read_source(key, root=root)
        asset = {
            "schema_version": 1,
            "job": JOB,
            "evaluation_role": ROLE,
            "model_key": key,
            "model_id": source.native.MODELS[key],
            "model_manifest": manifest,
            "dataset_path": DATASET_PATH,
            "dataset_sha256": DATASET_SHA,
            "cases": cases,
            "sites": list(SITES[key]),
            "sae_manifest": official["models"][key],
            "sae_manifest_sha256": digest(raw_sae),
            "alphas": list(ALPHAS),
            "RD_seeds": list(SEEDS),
            "maximum_condition_slots": MAX_CONDITION_SLOTS,
            "expected_baselines": 100,
            "base_to_posttrained_transfer": True,
            "exact_SAE_training_match": False,
            "reasoning_enabled": False,
            "source_residual_captures_available": False,
            "fresh_capture_before_feature_selection_required": True,
            "HELD_CF_numeric_encodings_used_for_fit": False,
            "recipient_condition_routing": False,
            "fit_recipe": "eligible_premise_DISC_and_known_equal_family_pool",
            "source_OFF_rows": rows,
            "source_model_regime": {"model_proof": proof},
            "source_named_weight_snapshot": snapshot,
            "source_evidence": evidence,
            "source_code_sha256": hashes,
            "interpretation_limit": LIMIT,
        }
        asset["run_name"] = run_name(asset)
        anchors = {"baseline_rows": rows, "head_inputs": heads, "named_weight_snapshot": snapshot}
        validate_asset(asset, anchors, root=root)
        name = asset["run_name"]
        ap, tp, cp = (
            f"experiments/{kind}/{name}.{ext}"
            for kind, ext in (("assets", "json"), ("assets", "pt"), ("configs", "toml"))
        )
        raw_asset, buffer = encoded(asset), io.BytesIO()
        torch.save(anchors, buffer)
        raw_anchors = buffer.getvalue()
        config = config_for(asset, ap, raw_asset, tp, raw_anchors)
        raw_config = render_toml(config).encode()
        if not typed_equal(tomllib.loads(raw_config.decode()), config):
            raise ValueError("Exact_TOML_roundtrip_required")
        for path, raw in ((ap, raw_asset), (tp, raw_anchors), (cp, raw_config)):
            if (root / path).exists() and (root / path).read_bytes() != raw:
                raise ValueError("Same_name_transfer_protocol_inputs_are_immutable")
            files[path] = raw
        entry = job(name, cp, LIMIT, timeout=14400)
        entry.update(
            evaluation_role=ROLE,
            model_key=key,
            model_id=asset["model_id"],
            layers_zero_based=list(SITES[key]),
            expected_unique_inputs=100,
            expected_baselines=100,
            maximum_condition_slots=MAX_CONDITION_SLOTS,
            expected_max_actual_generations=MAX_CONDITION_SLOTS,
            dynamic_feature_groups=True,
            SAE_loaded=True,
            reasoning_enabled=False,
            base_to_posttrained_transfer=True,
            exact_SAE_training_match=False,
            analysis=[
                {
                    "argv": [CPU_PYTHON, AUDIT_PATH, "--analyze-run", "{run_dir}"],
                    "timeout_seconds": 6000,
                }
            ],
        )
        jobs.append(entry)
    info = {
        "status": "pure_multisize_Base_SAE_transfer_proposals",
        "model_keys": list(MODEL_KEYS),
        "new_jobs": [j["id"] for j in jobs],
        "unique_inputs_per_model": 100,
        "maximum_condition_slots_per_model": MAX_CONDITION_SLOTS,
        "base_to_posttrained_transfer": True,
        "exact_SAE_training_match": False,
        "new_compute_calls": 0,
        "queue_writes": 0,
        "SAE_loaded": False,
        "proposed_files": [
            {"path": p, "bytes": len(raw), "sha256": digest(raw)} for p, raw in files.items()
        ],
    }
    return files, jobs, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fetch-manifest", action="store_true")
    args = parser.parse_args(argv)
    if args.fetch_manifest:
        print(encoded(fetch_manifest()).decode(), end="")
        return 0
    files, _, info = build_inputs()
    if args.prepare:
        from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed

        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
    print(json.dumps(info, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
