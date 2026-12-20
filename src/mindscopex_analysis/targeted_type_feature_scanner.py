"""CPU own-row canonical SAE encoding and DISC-only candidate-bank compilation.

NEW numeric algorithm, not replication of the historical FP32/batched encoding.
No model calls, downloads, feature interventions or queue operations occur here.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import torch

from mindscopex_analysis.qwen_scope import QwenScopeSAE

ALGORITHM = "targeted_27b_L55_ownrow_fp64_accum_fp32_preact_stable_topk50_v1"
MODEL = "Qwen/Qwen3.5-27B"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
SAE_REVISION = "13d4221569f7ca5d3c1e605e3e3dc95117e4807c"
SAE_FILE_SHA = "4ae6b9621e8cb28b3a4f3c0f7849c40d936026f083604370fc7de1d22565c427"
LAYER = 55
ENCODER_FEATURE_CHUNK = 512
WIDTHS = (8, 24)


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def tensor_sha(tensor):
    import json

    header = json.dumps({"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
                        sort_keys=True, separators=(",", ":")).encode()
    result = hashlib.sha256(header)
    result.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def load_local_pinned_sae(path):
    """Existing file only: exact official pin, CPU load; no HF fallback/download."""
    path = Path(path)
    if not path.is_file() or file_sha(path) != SAE_FILE_SHA:
        raise ValueError("Existing_exact_pinned_L55_SAE_file_required")
    state = torch.load(path, map_location="cpu", weights_only=True)
    shapes = {"W_enc": (81920, 5120), "W_dec": (5120, 81920),
              "b_enc": (81920,), "b_dec": (5120,)}
    if type(state) is not dict or not shapes.keys() <= state.keys():
        raise ValueError("Pinned_SAE_tensors_missing")
    tensors, original_dtypes = {}, {}
    for key, shape in shapes.items():
        value = state[key]
        if (not torch.is_tensor(value) or value.device.type != "cpu"
                or not value.is_floating_point() or tuple(value.shape) != shape):
            raise ValueError("Pinned_27B_W80K_SAE_coordinate_mismatch")
        original_dtypes[key] = str(value.dtype)
        tensors[key] = value.float().contiguous()
        flat = tensors[key].view(-1)
        for start in range(0, flat.numel(), 1_048_576):
            if not bool(torch.isfinite(flat[start:start + 1_048_576]).all()):
                raise ValueError("Nonfinite_pinned_SAE_weight")
    sae = QwenScopeSAE(SAE_REPO, LAYER,
                       *(tensors[key] for key in ("W_enc", "W_dec", "b_enc", "b_dec")), 50)
    proof = {"repo_id": SAE_REPO, "revision": SAE_REVISION,
             "file_sha256": SAE_FILE_SHA, "filename": "layer55.sae.pt",
             "layer_zero_based": LAYER, "training_target_model": MODEL,
             "d_model": 5120, "d_sae": 81920, "topk": 50,
             "original_checkpoint_tensor_dtypes": original_dtypes,
             "canonical_parameter_dtype": "torch.float32", "load_device": "cpu",
             "download_performed": False, "new_numeric_algorithm": ALGORITHM}
    return sae, proof


def canonical_encode(h0, sae):
    """Single own h0; FP64 feature-block GEMV -> FP32, stable signed TopK.

    Stable descending order resolves exact FP32 ties by ascending feature ID.
    Negative/zero retained activations are recorded, not ReLU-clamped. No donor
    padding, decoder-bias subtraction or reconstruction is performed.
    """
    if (not torch.is_tensor(h0) or h0.device.type != "cpu" or h0.dtype != torch.bfloat16
            or h0.shape != (sae.d_model,) or not bool(torch.isfinite(h0).all())):
        raise ValueError("Finite_native_BF16_own_h0_required")
    if (type(sae.top_k) is not int or not 0 < sae.top_k <= sae.d_sae
            or sae.W_enc.device.type != "cpu" or sae.W_enc.dtype != torch.float32
            or sae.b_enc.device.type != "cpu" or sae.b_enc.dtype != torch.float32
            or sae.b_enc.shape != (sae.d_sae,)):
        raise ValueError("CPU_FP32_encoder_and_exact_TopK_required")
    preactivation = torch.empty(sae.d_sae, dtype=torch.float32)
    own = h0.double()
    with torch.inference_mode():
        for start in range(0, sae.d_sae, ENCODER_FEATURE_CHUNK):
            stop = min(start + ENCODER_FEATURE_CHUNK, sae.d_sae)
            block = (sae.W_enc[start:stop].double() @ own + sae.b_enc[start:stop].double()).float()
            if not bool(torch.isfinite(block).all()):
                raise ValueError("Nonfinite_canonical_preactivation")
            preactivation[start:stop] = block
        order = torch.argsort(preactivation, descending=True, stable=True)
        indices = order[:sae.top_k].contiguous()
        values = preactivation[indices].contiguous()
    threshold = float(values[-1])
    ties = torch.nonzero(preactivation == threshold).view(-1).tolist()
    return {
        "indices": indices.tolist(), "values": values.tolist(),
        "indices_sha256": tensor_sha(indices), "values_sha256": tensor_sha(values),
        "h0_sha256": tensor_sha(h0), "algorithm": ALGORITHM,
        "retained_positive": int((values > 0).sum()),
        "retained_negative": int((values < 0).sum()), "retained_zero": int((values == 0).sum()),
        "boundary_value": threshold, "boundary_tie_feature_ids": ties,
        "outside_K_boundary_tie_known": True, "tie_rule": "ascending_feature_ID",
        "row_independent": True, "donor_padding": False,
    }


def sparse_mapping(record):
    ids, values = record.get("indices"), record.get("values")
    if (type(ids) is not list or type(values) is not list or not ids
            or len(ids) != len(values) or len(set(ids)) != len(ids)
            or any(type(fid) is not int or fid < 0 for fid in ids)
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in values)):
        raise ValueError("Typed_finite_signed_sparse_record_required")
    return dict(zip(ids, values, strict=True))


def compile_banks(pair_records, encodings):
    """All variants within a lineage receive one family vote; A/B never pool."""
    pools = defaultdict(list)
    seen = set()
    for pair in pair_records:
        if pair.get("discovery_candidate") is not True:
            continue
        if (pair.get("split") != "discovery" or pair.get("whole_family_FULL_collected") is not True
                or pair.get("behavior_gate") not in ("A_designated_foil", "B_OTHER")):
            raise ValueError("Only_FULL_DISC_behavior_gated_pairs_may_fit")
        if pair["pair_id"] in seen:
            raise ValueError("Duplicate_candidate_pair")
        seen.add(pair["pair_id"])
        pools[pair["primary_type"], pair["behavior_gate"]].append(pair)
    results, banks = [], []
    for (kind, gate), pairs in sorted(pools.items()):
        pair_differences, candidates = [], set()
        groups = sorted({pair["semantic_group"] for pair in pairs})
        minimum_support = 2 if len(groups) >= 2 else 1
        for pair in pairs:
            trap = sparse_mapping(encodings[pair["trap_case_id"]])
            clean = sparse_mapping(encodings[pair["clean_case_id"]])
            positive = {fid: value for fid, value in trap.items() if value > 0}
            candidates.update(positive)
            pair_differences.append({
                "pair_id": pair["pair_id"], "semantic_group": pair["semantic_group"],
                "trap_positive": positive, "clean": clean,
            })
        feature_rows = []
        for fid in sorted(candidates):
            deltas = []
            for pair in pair_differences:
                trap = pair["trap_positive"].get(fid, 0.0)
                clean = max(0.0, pair["clean"].get(fid, 0.0))
                deltas.append({"pair_id": pair["pair_id"],
                               "semantic_group": pair["semantic_group"],
                               "trap_positive_activation": trap,
                               "clean_positive_activation": clean, "difference": trap - clean})
            family_rows = []
            for group in groups:
                own = [row for row in deltas if row["semantic_group"] == group]
                mean = math.fsum(row["difference"] for row in own) / len(own)
                family_rows.append({"semantic_group": group, "n_pairs": len(own),
                                    "mean_difference": mean, "positive_mean_difference": mean > 0})
            support = sum(row["positive_mean_difference"] for row in family_rows)
            mean = math.fsum(row["mean_difference"] for row in family_rows) / len(groups)
            feature_rows.append({
                "feature_id": fid, "positive_family_support": support,
                "all_eligible_families": len(groups), "equal_family_mean_difference": mean,
                "positive_family_fraction": support / len(groups),
                "trap_positive_pair_count": sum(row["trap_positive_activation"] > 0
                                                for row in deltas),
                "positive_contrast_pair_count": sum(row["difference"] > 0 for row in deltas),
                "all_eligible_pairs": len(pairs),
                "trap_positive_pair_fraction": sum(row["trap_positive_activation"] > 0
                                                   for row in deltas) / len(pairs),
                "positive_contrast_pair_fraction": sum(row["difference"] > 0
                                                       for row in deltas) / len(pairs),
                "pair_contrasts": deltas, "family_contrasts": family_rows,
                "eligible_for_bank": support >= minimum_support and mean > 0,
            })
        ranked = sorted(feature_rows, key=lambda row: (
            -row["positive_family_support"], -row["equal_family_mean_difference"], row["feature_id"]
        ))
        qualified = [row for row in ranked if row["eligible_for_bank"]]
        scope = "type_common_candidate" if len(groups) >= 2 else "family_exploratory_candidate"
        group_record = {"primary_type": kind, "gate": gate, "eligible_pairs": len(pairs),
                        "eligible_families": len(groups), "semantic_groups": groups,
                        "minimum_positive_feature_family_support": minimum_support,
                        "scope": scope, "ranked_features": ranked,
                        "positive_supported_candidates": len(qualified),
                        "status": "candidate_banks_only" if qualified else "no_candidates"}
        results.append(group_record)
        by_ids = {}
        for requested in WIDTHS:
            ids = tuple(row["feature_id"] for row in qualified[:requested])
            if not ids:
                continue
            if ids in by_ids:
                by_ids[ids]["requested_widths"].append(requested)
                continue
            bank = {"bank_id": f"L55_{kind}_{gate}_n{len(ids)}",
                    "primary_type": kind, "gate": gate, "scope": scope,
                    "feature_ids": list(ids), "requested_widths": [requested],
                    "actual_width": len(ids),
                    "eligible_pair_ids": sorted(p["pair_id"] for p in pairs),
                    "all_eligible_pairs": len(pairs), "all_eligible_families": len(groups),
                    "semantic_groups": groups,
                    "feature_support": [{k: row[k] for k in (
                        "feature_id", "positive_family_support", "positive_family_fraction",
                        "trap_positive_pair_fraction", "positive_contrast_pair_fraction",
                        "all_eligible_pairs", "all_eligible_families",
                        "equal_family_mean_difference"
                    )} for row in qualified[:requested]],
                    "coefficient_policy": "current_recipient_positive_retained_TopK_only",
                    "causal_effect_tested": False, "minimum_feature_set_claim": False}
            banks.append(bank)
            by_ids[ids] = bank
    return {"groups": results, "banks": banks,
            "status": "candidate_banks_only" if banks else "no_candidates",
            "selection_recipe": {
                "source_split": "discovery", "A_and_B_separate": True,
                "eligible_family_equal_weighting": True, "trap_positive_TopK_only": True,
                "contrast": "max(trap_sparse[f],0)-max(clean_sparse[f],0)",
                "rank": ["positive_family_support_desc", "equal_family_mean_difference_desc",
                         "feature_ID_asc"], "decoder_norm_used_for_ranking": False,
                "requested_widths": list(WIDTHS), "padding_allowed": False,
                "duplicate_feature_ID_banks_deduplicated": True,
                "heldout_or_CF_used_for_selection": False,
            }}


# Public consumer name; identical function/recipe, no alternative numeric path.
canonical_signed_topk = canonical_encode
