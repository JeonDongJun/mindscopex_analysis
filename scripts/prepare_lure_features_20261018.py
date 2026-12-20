"""Build small, source-attested historical direction banks; no GPU execution.

9B vectors are EXACT copies of the Oct17 pre-frozen vectors. Other models use
the same two historical question pairs in their own spaces, explicitly labelled
structural contrasts rather than verified common error features. No current
CONFIRM output enters these banks. Run using the existing CPU-audit Python.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
ASSETS = ROOT / "experiments/assets/jlens_followup_20261010/features_20261018"
MODELS = ("27B", "2B", "9B", "35B-A3B")


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def immutable_json(path, value):
    from experiments.runners.overnight_research import atomic_json

    if path.exists():
        if read(path) != value:
            raise ValueError("Do_not_replace_frozen_study_asset")
    else:
        atomic_json(path, value)
    return path


def layers(depth):
    return [depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]


def prepare():
    import torch

    from experiments.jobs import jlens_generalization_20261010 as science
    from experiments.jobs.sae_precision_bridge import tensor_digest
    from scripts import report_lure_transfer_20261017 as auditor
    from scripts.prepare_lure_features_dataset_20261018 import build_dataset, validate_dataset
    from scripts.prepare_lure_transfer_20261017 import source_parents

    torch.set_num_threads(1)
    ASSETS.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset()
    validate_dataset(dataset)
    cohort = immutable_json(ASSETS / "cohort.json", dataset)
    parents = source_parents(ROOT)
    old_state = read(ROOT / "results/analysis/lure_transfer_20261017/state.json")
    old_identifier = "research_20261017_jfollow_r02_direction_transfer_9b"
    old_run = Path(old_state["jobs"][old_identifier]["run_dir"])
    prior_audit = auditor.audit_run(old_run)
    if not all(
        prior_audit.get(k) is True for k in ("verified", "FULL_verified", "native_proof_verified")
    ):
        raise ValueError("Historical_9B_direction_full_proof_failed")
    historical = torch.load(
        old_run / "artifacts/candidate_bank.pt", map_location="cpu", weights_only=True
    )
    copies = {}
    for candidate in historical:
        layer = candidate["layer"]
        if layer in copies and not torch.equal(copies[layer]["direction"], candidate["direction"]):
            raise ValueError("Repeated_heldout_IDs_must_not_hide_distinct_historical_vectors")
        copies[layer] = candidate
    fit_pairs = read(old_run / "artifacts/followup.json")["eligible_pairs"]
    fit_pairs = [pair for pair in fit_pairs if pair["primary_type"] == "role"]
    if len({pair["family"] for pair in fit_pairs}) != 2:
        raise ValueError("Exactly_two_attested_role_training_rules_required")
    manifest = read(ROOT / "experiments/assets/targeted_qwen35_model_manifest_20261007.json")[
        "models"
    ]
    banks = {}
    for size in MODELS:
        model_id = "Qwen/Qwen3.5-" + size
        metadata = parents[model_id]
        run = ROOT / metadata["source_run_dir"]
        audit = auditor.audit_run(run)
        if not all(
            audit.get(k) is True for k in ("verified", "FULL_verified", "native_proof_verified")
        ):
            raise ValueError("Historical_native_model_parent_full_proof_failed:" + size)
        parent = read(run / "artifacts/followup.json")
        capture = run / "artifacts/captured_states.pt"
        if sha(capture) != parent["captured_states_sha256"]:
            raise ValueError("Historical_native_tensor_SHA_required")
        states = torch.load(capture, map_location="cpu", weights_only=True)
        before = {row["case_id"]: row for row in parent["behavior"]}
        directions, direction_metadata = [], []
        for layer in layers(manifest[model_id]["num_hidden_layers"]):
            if size == "9B":
                candidate = {**copies[layer]}
                scope = "exact_frozen_9B_confirmation"
            else:
                candidate = science.shared_direction(fit_pairs, states, layer)
                scope = "matched_historical_inputs_structural_contrast_other_model"
            if candidate is None:
                continue
            vector = candidate["direction"].float().cpu().contiguous()
            item = {
                "layer": layer,
                "direction": vector,
                "families": candidate["families"],
                "fit_pair_ids": candidate["fit_pair_ids"],
                "fit_scope": scope,
                "candidate_id": f"frozen_L{layer}",
            }
            directions.append(item)
            direction_metadata.append(
                {k: v for k, v in item.items() if k != "direction"}
                | {
                    "shape": list(vector.shape),
                    "dtype": str(vector.dtype),
                    "direction_sha256": tensor_digest(vector),
                    "direction_l2": float(vector.norm()),
                }
            )
        provenance = {
            "source_run_dir": rel(run),
            "source_archive_sha256": sha(run / "artifacts.zip"),
            "source_followup_sha256": sha(run / "artifacts/followup.json"),
            "captured_states_sha256": sha(capture),
            "reference_9B_direction_run": rel(old_run),
            "reference_9B_direction_archive_sha256": sha(old_run / "artifacts.zip"),
            "source_pairs": [
                {
                    **pair,
                    "own_trap_label": before[pair["trap"]]["answer_label"],
                    "own_clean_label": before[pair["clean"]]["answer_label"],
                }
                for pair in fit_pairs
            ],
            "frozen_before_current_CONFIRM_generation": True,
            "own_completed_ON_required_for_matched_other_model_contrast": False,
            "model_reexecuted": False,
        }
        bank = {
            "model_id": model_id,
            "model_revision": manifest[model_id]["revision"],
            "expected_initial_weight_snapshot": parent["native_proof"]["initial_weight_snapshot"],
            "directions": directions,
            "source_provenance": provenance,
        }
        slug = size.lower().replace("-", "")
        path = ASSETS / f"historical_bank_{slug}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (
                len(saved["directions"]) != len(directions)
                or any(
                    not torch.equal(a["direction"], b["direction"])
                    for a, b in zip(saved["directions"], directions, strict=True)
                )
                or saved["source_provenance"] != provenance
            ):
                raise ValueError("Do_not_replace_frozen_direction_bank")
        else:
            torch.save(bank, path)
        metadata_path = ASSETS / f"historical_bank_{slug}.json"
        details = {
            "model_id": model_id,
            "model_revision": manifest[model_id]["revision"],
            "bank_path": rel(path),
            "bank_sha256": sha(path),
            "directions": direction_metadata,
            "source_provenance": provenance,
            "expected_initial_weight_snapshot": bank["expected_initial_weight_snapshot"],
        }
        immutable_json(metadata_path, details)
        banks[model_id] = {
            "bank_path": rel(path),
            "bank_sha256": sha(path),
            "bank_manifest_path": rel(metadata_path),
            "bank_manifest_sha256": sha(metadata_path),
        }
        del states, bank, directions
        gc.collect()
    result = {
        "dataset_path": rel(cohort),
        "dataset_sha256": sha(cohort),
        "n_cases": len(dataset["cases"]),
        "banks": banks,
        "GPU_calls": 0,
        "source_FULL_audits_completed": True,
    }
    immutable_json(ASSETS / "preparation.json", result)
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(prepare(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
