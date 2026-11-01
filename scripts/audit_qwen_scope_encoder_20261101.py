"""Compare three SAE encoders on trusted local CPU tensors; never download or infer.

Examples: --states captured_states.pt --layer 20 --region last_prefill
          --checkpoint layer20.sae.pt --top-k 50 --chunk-size 32
Only ordinary tensors/dicts accepted by torch.load(weights_only=True) are supported.
An optional --output must be a NEW file; the default creates a fresh audit folder.
Reconstruction is not a semantic or
causal validation, and these diagnostics never alter historical experiment code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindscopex_analysis.qwen_scope_official import (  # noqa: E402
    encode_qwen_scope_official_topk,
    official_qwen_scope_encoding_metadata,
)

VARIANTS = ("official_app", "legacy_centered_absolute", "model_card_value_topk")


def require(value, message):
    if not value:
        raise ValueError(message)


def ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def finite(tensor):
    # Avoid a multi-GB boolean temporary for a full published SAE dictionary.
    # Published W_enc may be transposed/noncontiguous: never flatten/copy it.
    row_width = tensor.shape[-1] if tensor.ndim == 2 else 1
    rows_per_part = max(1, 1_000_000 // max(row_width, 1))
    return all(bool(torch.isfinite(part).all()) for part in tensor.split(rows_per_part, dim=0))


def checkpoint_sae(tensors, top_k):
    require(isinstance(tensors, dict), "checkpoint_tensor_dictionary_required")
    names = ("W_enc", "W_dec", "b_enc", "b_dec")
    require(all(name in tensors for name in names), "four_SAE_tensors_required")
    for name in names:
        value = tensors[name]
        require(
            isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and value.dtype == torch.float32
            and value.layout == torch.strided
            and value.ndim == (2 if name.startswith("W_") else 1),
            "CPU_FP32_strided_checkpoint_matrices_and_biases_required",
        )
        require(finite(value), "finite_checkpoint_tensors_required")
    encoder = tensors["W_enc"]
    require(encoder.ndim == 2 and min(encoder.shape) > 0, "nonempty_encoder_matrix_required")
    width, hidden = encoder.shape
    require(
        tensors["W_dec"].shape == (hidden, width)
        and tensors["b_enc"].shape == (width,)
        and tensors["b_dec"].shape == (hidden,),
        "SAE_encoder_decoder_bias_shapes_must_match",
    )
    require(type(top_k) is int and 1 <= top_k <= width, "valid_integer_top_k_required")
    return SimpleNamespace(
        **{name: tensors[name] for name in names}, top_k=top_k, d_model=hidden, d_sae=width
    )


def state_rows(payload, *, layer=None, region="last_prefill"):
    """Accept a [D]/[N,D] tensor, flat tensor dict, or case->layer->region dict."""
    values = []

    def append(value):
        require(
            isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and value.is_floating_point()
            and value.ndim in (1, 2)
            and value.numel() > 0,
            "nonempty_CPU_float_vectors_or_matrix_required",
        )
        matrix = value.reshape(1, -1) if value.ndim == 1 else value
        for row in matrix.unbind(0):
            require(bool(torch.isfinite(row).all()), "finite_residuals_required")
            values.append(row)

    if isinstance(payload, torch.Tensor):
        append(payload)
    else:
        require(isinstance(payload, dict) and payload, "nonempty_tensor_state_payload_required")
        for key in sorted(payload, key=str):
            value = payload[key]
            if isinstance(value, dict):
                require(type(layer) is int and layer >= 0, "nested_states_require_layer")
                require(not (layer in value and str(layer) in value), "ambiguous_layer_keys")
                site = value.get(layer, value.get(str(layer)))
                require(isinstance(site, dict) and region in site, "requested_layer_region_missing")
                value = site[region]
            append(value)
    require(bool(values), "at_least_one_state_required")
    require(len({row.numel() for row in values}) == 1, "uniform_residual_hidden_width_required")
    return values


def encode_variant(hidden, sae, variant):
    require(variant in VARIANTS, "known_encoder_variant_required")
    if variant == "official_app":
        return encode_qwen_scope_official_topk(hidden, sae)
    with torch.autocast(device_type="cpu", enabled=False):
        x = hidden.float()
        if variant == "legacy_centered_absolute":
            x = x - sae.b_dec
        pre = x @ sae.W_enc.T + sae.b_enc
        require(bool(torch.isfinite(pre).all()), "finite_variant_preactivations_required")
        ranking = pre.abs() if variant == "legacy_centered_absolute" else pre
        indices = torch.argsort(ranking, dim=-1, descending=True, stable=True)[:, : sae.top_k]
        return pre.gather(-1, indices), indices


def audit_states(rows, sae, *, chunk_size=32):
    require(type(chunk_size) is int and 1 <= chunk_size <= 32, "chunk_size_must_be_1_through_32")
    require(
        bool(rows)
        and all(
            isinstance(r, torch.Tensor)
            and r.device.type == "cpu"
            and r.is_floating_point()
            and r.shape == (sae.d_model,)
            for r in rows
        ),
        "matching_CPU_float_state_width",
    )
    count = len(rows)
    total = torch.zeros(sae.d_model, dtype=torch.float64)
    energy = 0.0
    for start in range(0, count, chunk_size):
        hidden = torch.stack(rows[start : start + chunk_size]).float().double()
        require(bool(torch.isfinite(hidden).all()), "finite_FP32_residuals_required")
        total += hidden.sum(0)
        energy += float(hidden.square().sum())
    mean = total / count
    centered_energy = 0.0
    aggregates = {
        name: {"sse": 0.0, "cosines": [], "active": [], "negative": 0, "nonzero": 0}
        for name in VARIANTS
    }
    overlaps = {
        name: {"intersection": 0, "union": 0, "official_active": 0, "empty_union_rows": 0}
        for name in VARIANTS[1:]
    }
    with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
        for start in range(0, count, chunk_size):
            hidden = torch.stack(rows[start : start + chunk_size]).float()
            original = hidden.double()
            centered_energy += float((original - mean).square().sum())
            active_ids = {}
            for name in VARIANTS:
                values, indices = encode_variant(hidden, sae, name)
                # Sparse K-column decoding avoids an additional [batch,d_sae] tensor.
                decoder_columns = sae.W_dec.T[indices]
                reconstruction = torch.bmm(values[:, None, :], decoder_columns).squeeze(1)
                reconstruction += sae.b_dec
                require(
                    bool(torch.isfinite(reconstruction).all()), "finite_reconstruction_required"
                )
                decoded = reconstruction.double()
                record = aggregates[name]
                record["sse"] += float((original - decoded).square().sum())
                record["negative"] += int((values < 0).sum())
                record["nonzero"] += int((values != 0).sum())
                for h, reconstructed, v, ids in zip(
                    original, decoded, values, indices, strict=True
                ):
                    nonzero = v != 0
                    record["active"].append(int(nonzero.sum()))
                    denom = float(h.norm() * reconstructed.norm())
                    record["cosines"].append(
                        float(torch.dot(h, reconstructed)) / denom if denom > 0 else None
                    )
                active_ids[name] = [
                    set(ids[v != 0].tolist()) for v, ids in zip(values, indices, strict=True)
                ]
            for name in VARIANTS[1:]:
                for official, other in zip(active_ids[VARIANTS[0]], active_ids[name], strict=True):
                    overlap = overlaps[name]
                    overlap["intersection"] += len(official & other)
                    overlap["union"] += len(official | other)
                    overlap["official_active"] += len(official)
                    overlap["empty_union_rows"] += int(not official and not other)
    metrics = {}
    for name, record in aggregates.items():
        normalized = ratio(record["sse"], energy)
        cosines = [x for x in record["cosines"] if x is not None]
        metrics[name] = {
            "squared_error_sum": record["sse"],
            "mean_squared_error_per_coordinate": record["sse"] / (count * sae.d_model),
            "normalized_MSE_original_energy": normalized,
            "explained_original_energy": 1 - normalized if normalized is not None else None,
            "dataset_centered_FVU": ratio(record["sse"], centered_energy),
            "mean_row_cosine": sum(cosines) / len(cosines) if cosines else None,
            "cosine_defined_rows": len(cosines),
            "active_nonzero_count_mean": sum(record["active"]) / count,
            "active_nonzero_count_min": min(record["active"]),
            "active_nonzero_count_max": max(record["active"]),
            "negative_coefficients": record["negative"],
            "negative_fraction_of_nonzero_coefficients": ratio(
                record["negative"], record["nonzero"]
            ),
            "negative_fraction_of_K_slots": record["negative"] / (count * sae.top_k),
        }
    for record in overlaps.values():
        record["micro_active_set_Jaccard"] = ratio(record["intersection"], record["union"])
        record["micro_official_active_recall"] = ratio(
            record["intersection"], record["official_active"]
        )
    return {
        "scope": "CPU_reconstruction_and_encoder_agreement_only",
        "model_inference_performed": False,
        "GPU_used": False,
        "checkpoint_downloaded": False,
        "historical_workers_changed": False,
        "semantic_identity_verified": False,
        "causal_effect_verified": False,
        "good_reconstruction_does_not_prove_meaning_or_causality": True,
        "states": count,
        "d_model": sae.d_model,
        "d_sae": sae.d_sae,
        "top_k_slots": sae.top_k,
        "chunk_size": chunk_size,
        "original_energy_sum": energy,
        "dataset_centered_energy_sum": centered_energy,
        "metric_definitions": {
            "normalized_MSE_original_energy": "sum((h-r)^2)/sum(h^2), not population-centered FVU",
            "explained_original_energy": "1-normalized_MSE_original_energy",
            "dataset_centered_FVU": "sum((h-r)^2)/sum((h-dataset_mean(h))^2)",
            "zero_denominators": "undefined ratios are null, never replaced by zero",
            "active_features": "nonzero coefficients; zero TopK fillers excluded from overlap",
            "reconstruction": "FP32 sparse decoder sum plus b_dec; FP64 error/cosine metrics",
            "input_precision": "residuals converted to FP32 before all metric denominators",
            "model_card_value_topk": "uncentered h@W_enc.T+b_enc; signed value TopK, no ReLU",
            "legacy_centered_absolute": "(h-b_dec)@W_enc.T+b_enc; signed absolute TopK",
        },
        "official_encoding": official_qwen_scope_encoding_metadata(),
        "metrics": metrics,
        "active_feature_overlap_against_official": overlaps,
    }


def trusted_load(path):
    path = Path(path)
    require(path.is_file(), "existing_trusted_local_tensor_file_required")
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    after = path.stat()
    require(
        (before.st_size, before.st_mtime_ns, before.st_ino)
        == (after.st_size, after.st_mtime_ns, after.st_ino),
        "trusted_input_changed_during_read",
    )
    return payload, {
        "path": str(path.resolve()),
        "sha256": digest.hexdigest(),
        "bytes": after.st_size,
    }


def audit_files(
    states_path, checkpoint_path, *, top_k=50, layer=None, region="last_prefill", chunk_size=32
):
    require(type(chunk_size) is int and 1 <= chunk_size <= 32, "chunk_size_must_be_1_through_32")
    tensors, checkpoint_receipt = trusted_load(checkpoint_path)
    sae = checkpoint_sae(tensors, top_k)
    payload, states_receipt = trusted_load(states_path)
    rows = state_rows(payload, layer=layer, region=region)
    report = audit_states(rows, sae, chunk_size=chunk_size)
    report["inputs"] = {"checkpoint": checkpoint_receipt, "states": states_receipt}
    report["state_selection"] = {
        "layer_zero_based": layer,
        "region": region,
        "missing_rows_skipped": 0,
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--region", default="last_prefill")
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("output_must_be_a_new_file_never_overwrite_historical_evidence")
    try:
        report = audit_files(
            args.states,
            args.checkpoint,
            top_k=args.top_k,
            layer=args.layer,
            region=args.region,
            chunk_size=args.chunk_size,
        )
        raw = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        output = args.output
        if output is None:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            folder = ROOT / "results/analysis/qwen_scope_encoder_audit_20261101"
            folder = folder / f"{stamp}_{uuid4().hex[:10]}"
            folder.mkdir(parents=True, exist_ok=False)
            output = folder / "audit.json"
        with output.open("x", encoding="utf-8") as stream:
            stream.write(raw + "\n")
        print(json.dumps({"report_path": str(output.resolve()), "states": report["states"]}))
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
