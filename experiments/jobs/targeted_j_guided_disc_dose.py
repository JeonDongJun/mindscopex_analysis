"""Fresh bounded DISC-only J-helpful15 dose driver; original sources stay frozen."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_j_guided_bank_causal as frozen  # noqa: E402
from experiments.jobs.sae_type_intervention import save_tensor  # noqa: E402
from experiments.runners.config import load_toml, validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import j_guided_disc_dose as dose  # noqa: E402
from mindscopex_analysis.models import clear_device_cache  # noqa: E402

JOB = "targeted_j_guided_disc_dose"
PREFIX = "research_20261007_targeted_j_guided_disc_dose_"
ROLE = dose.ROLE


def generate_native(model, processor, case, *, arm, replacement=None):
    row, captured = frozen.generate_native(
        model,
        processor,
        case,
        layer=55,
        arm=arm,
        replacement=replacement,
    )
    row["evaluation_role"] = ROLE
    return row, captured


def run(config_path, output_root):
    from huggingface_hub import hf_hub_download

    from scripts import prepare_targeted_j_guided_disc_dose_20261007 as builder

    config = load_toml(config_path)
    provenance = validate_provenance_assets(config, ROOT)
    asset, anchors = builder.load_inputs(config, root=ROOT)
    original, original_anchors = asset["reference_asset"], anchors["original_anchors"]
    destination = Path(output_root) / config["run"]["name"]
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.name != "job.log" or not p.is_file() or p.is_symlink() for p in destination.iterdir()):
        raise ValueError("Existing_dose_checkpoint_overwrite_forbidden")
    rows, attempts = [], dose.planned_attempts(asset["cases"])
    pre, post, heads, encodings, posts, receipts = {}, {}, {}, {}, {}, {}
    runtime = {"evaluation_role": ROLE, "layer_zero_based": 55, "restoration": {"passed": False}}
    model, controller = None, None
    complete, identity, source, weights, failure = False, True, False, False, None
    started = time.perf_counter()
    for name, value in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
        ("provenance_validation.json", provenance),
        ("reference_rows.json", asset["reference_rows"]),
    ):
        atomic_json(destination / name, value)
    save_tensor(anchors, destination / "source_anchors.pt")

    def summary():
        return dose.evaluate(
            rows,
            attempts,
            asset,
            completed=complete,
            identity=identity,
            source=source,
            weights=weights,
            restoration=runtime["restoration"]["passed"],
        )

    def checkpoint(stage):
        values = {
            "response_ledger.json": rows,
            "attempt_ledger.json": attempts,
            "baselines.json": [r for r in rows if r["arm"] == "baseline"],
            "responses.json": [r for r in rows if r["arm"] != "baseline"],
            "runtime.json": runtime,
            "sparse_activations.json": encodings,
            "control_receipts.json": receipts,
            "summary.json": summary(),
            "reference_verification.json": runtime.get("reference_verification", {}),
            "progress.json": {
                "stage": stage,
                "total": len(attempts),
                "completed": sum(a["status"] != "not_run" for a in attempts),
                "elapsed_seconds": time.perf_counter() - started,
            },
        }
        for name, value in values.items():
            atomic_json(destination / name, value)
        for name, value in (
            ("captured_states.pt", pre),
            ("applied_states.pt", post),
            ("head_inputs.pt", heads),
            ("frozen_posts.pt", posts),
        ):
            save_tensor(value, destination / name)

    def actual(case, arm, replacement=None):
        row, captured = generate_native(model, processor, case, arm=arm, replacement=replacement)
        key = row["condition_key"]
        pre[key], post[key], heads[key] = captured["h0"], captured["actual"], captured["head_input"]
        return row, captured

    checkpoint("model_load")
    try:
        model, processor, proof = frozen.base.native.load_model(config, original["model_manifest"])
        controller = frozen.PrecisionController(model)
        hooks_initial, initial = frozen.base.hook_inventory(model), controller.snapshot()
        if not frozen.typed_equal(initial, original["source_named_weight_snapshot"]):
            raise ValueError("Exact_J_FULL_named_weights_and_native_BF16_head_required")
        builder.guided.source.verify_source_model(proof, original)
        weights = True
        runtime.update(
            model_proof=proof,
            loaded_initial_weight_snapshot=initial,
            source_weight_identity_passed=True,
            encoder_algorithm=original["encoder_algorithm"],
            encoder_protocol=original["encoder_protocol"],
            head_precision_cross_performed=False,
        )
        atomic_json(destination / "model_proof.json", proof)
        pin = original["sae_checkpoint_receipt"]
        sae_path = hf_hub_download(pin["repo_id"], pin["filename"], revision=pin["revision"])
        sae, sae_receipt = frozen.base.load_local_pinned_sae(sae_path)
        if not frozen.typed_equal(sae_receipt, pin):
            raise ValueError("Frozen_own_L55_SAE_checkpoint_changed")
        atomic_json(destination / "sae_checkpoint_receipt.json", sae_receipt)
        directions = {
            fid: original_anchors["decoder_vectors"][:, i].contiguous()
            for i, fid in enumerate(original_anchors["feature_ids"].tolist())
        }
        if any(not torch.equal(d, sae.W_dec[:, fid]) for fid, d in directions.items()):
            raise ValueError("Frozen_own_L55_decoder_columns_changed")
        runtime["reference_verification"] = {}
        for case in asset["cases"]:
            cid = case["case_id"]
            row, captured = actual(case, "baseline")
            builder.verify_baseline(row, captured, asset, anchors)
            encoding = frozen.base.canonical_encode(captured["h0"], sae)
            if not frozen.typed_equal(encoding, original["source_fit_encodings"][cid]):
                raise ValueError("DISC_own_recipient_canonical_encoding_changed")
            encodings[cid] = encoding
            posts[cid], receipts[cid] = dose.make_posts(
                captured["h0"],
                encoding,
                original["banks"],
                directions,
                original_anchors["RD_directions"],
            )
            runtime["reference_verification"][cid] = builder.verify_reference_geometry(
                captured["h0"],
                encoding,
                asset,
                anchors,
                cid,
                directions,
            )
            rows.append(row)
            next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, "baseline"))["status"] = (
                "completed"
            )
            checkpoint("baseline_encode_and_zero_replay_reference_proof")
        source = True
        del sae
        clear_device_cache()
        for attempt in attempts:
            if attempt["status"] != "not_run":
                continue
            cid, arm = attempt["case_id"], attempt["arm"]
            receipt = receipts[cid][arm]
            attempt["control_geometry"] = receipt
            if not receipt["available"]:
                attempt["status"] = "unavailable"
                checkpoint("fixed_dose_interventions")
                continue
            alias = (
                None
                if arm == "identity"
                else next(
                    (
                        r
                        for r in rows
                        if r["case_id"] == cid
                        and torch.equal(post[r["condition_key"]], posts[cid][arm])
                    ),
                    None,
                )
            )
            if alias is not None:
                row = dose.alias_row(alias, arm, receipt)
                key, actual_key = row["condition_key"], row["alias_of_condition_key"]
                pre[key], post[key], heads[key] = (
                    pre[actual_key].clone(),
                    post[actual_key].clone(),
                    heads[actual_key].clone(),
                )
                attempt.update(status="aliased", alias_of_condition_key=actual_key)
            else:
                case = next(c for c in asset["cases"] if c["case_id"] == cid)
                row, captured = actual(case, arm, posts[cid][arm])
                if not torch.equal(captured["h0"], pre[cid + ":baseline"]):
                    raise ValueError("Current_recipient_native_prefill_changed")
                if arm == "identity":
                    baseline = next(
                        r for r in rows if (r["case_id"], r["arm"]) == (cid, "baseline")
                    )
                    if any(
                        not frozen.typed_equal(row[f], baseline[f])
                        for f in (
                            "raw_text",
                            "prompt_token_ids",
                            "generated_token_ids",
                            "first_head_logits",
                            "h0_sha256",
                            "observed_post_sha256",
                        )
                    ) or not torch.equal(heads[cid + ":identity"], heads[cid + ":baseline"]):
                        identity = False
                        raise ValueError("Native_identity_output_or_head_changed")
                row["control_geometry"] = receipt
                attempt["status"] = "completed"
            rows.append(row)
            checkpoint("fixed_dose_interventions")
        if frozen.base.hook_inventory(model) != hooks_initial or not frozen.typed_equal(
            controller.snapshot(),
            initial,
        ):
            raise ValueError("Final_native_hooks_or_named_weights_changed")
        complete = True
    except BaseException as error:
        failure = {
            "details": frozen.base.safe_failure_details(error),
            "source_traceback": frozen.base.safe_source_traceback(error),
        }
        raise
    finally:
        if controller is not None:
            controller.restore()
            runtime["restoration"] = controller.restoration
            runtime["final_weight_snapshot"] = controller.snapshot()
        runtime.update(elapsed_seconds=time.perf_counter() - started, failure=failure)
        checkpoint("complete" if complete else "failed")
        if model is not None:
            del model
        clear_device_cache()
    result = summary()
    if result["causal_protocol_gate"] is not True:
        raise ValueError("Completed_strict_native_dose_protocol_required_before_DONE")
    atomic_json(
        destination / "dose_selection_receipt.json",
        {
            **result["selection"],
            "before_any_CF_math_heldout_transfer": True,
            "source_J_FULL_archive_sha256": asset["reference_FULL"]["archive_sha256"],
            "response_ledger_sha256": builder.scanner.file_sha(
                destination / "response_ledger.json"
            ),
            "attempt_ledger_sha256": builder.scanner.file_sha(destination / "attempt_ledger.json"),
        },
    )
    print(
        f"DONE own-layer native causal L55 dose: {result['n_generated_conditions']}/44 generated",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)
