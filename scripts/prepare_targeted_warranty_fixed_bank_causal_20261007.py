"""Pure warranty12 fixed L63 K8 proposals; native source FULL is mandatory."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tomllib
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_warranty_fixed_bank_causal as science  # noqa: E402
from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import append_targeted_multimodel_behavior_20261007 as common  # noqa: E402
from scripts import build_targeted_warranty_factorial_20261007 as creator  # noqa: E402
from scripts import prepare_targeted_fixed_bank_transfer_l63_v2_20261007 as frozen  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_warranty_fixed_bank_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_warranty_fixed_bank_causal_20261007.py"
ASSET_PATH = creator.ASSET_PATH
ASSET_SHA = "f8490e74a5d72b93467220c5a464b9c9b621421e9c01540cdb7e85166e8e7838"
SOURCE_JOB_ID = "targeted_20261007_warrantyfactorial12_27b_c01"
BANK_RUN = (
    "results/runs/20261007-040321_"
    "research_20261007_targeted_type_bank_generic_causal_v2_L63_2728d602f1c0_c01"
)
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            "scripts/build_targeted_warranty_factorial_20261007.py",
            ASSET_PATH,
            creator.SOURCE_PATH,
            common.JOB_PATH,
            common.BUILDER_PATH,
            *frozen.SOURCE_CLOSURE,
        )
    )
)
PINS = {
    "experiments/jobs/targeted_fixed_bank_transfer_l63_v2.py": (
        "beb7e699154f692d16df61f0b4581592c15df86cde58afcfbcf58a9c964c896f"
    ),
    "scripts/prepare_targeted_fixed_bank_transfer_l63_v2_20261007.py": (
        "35c2fc1d612bd99d88ff48799a94247d3021d79395f883d980f784b5c044ad84"
    ),
    "experiments/jobs/targeted_l63_transfer_binding.py": (
        "b7a9aa480eb9dfdfe2d388454f588ec340cfce8c90644666a7a8953d35df0032"
    ),
    "scripts/build_targeted_warranty_factorial_20261007.py": (
        "6926cfc64092eec3be3422a9441e70e40d83490f7422c3d76dbace279786e4f9"
    ),
}
KIND = "native_V1_FULL_frozen_warranty12_posthoc_recipient"
REQUIRED = frozen.REQUIRED
encoded, save_fixed = frozen.encoded, frozen.save_fixed


def private_namespace():
    ns = {
        **vars(frozen),
        "science": science,
        "ROOT": ROOT,
        "JOB_PATH": JOB_PATH,
        "SCRIPT_PATH": SCRIPT_PATH,
        "SOURCE_CLOSURE": SOURCE_CLOSURE,
    }
    for key, function in vars(frozen).items():
        if isinstance(function, FunctionType) and function.__module__ == frozen.__name__:
            clone = FunctionType(
                function.__code__,
                ns,
                function.__name__,
                function.__defaults__,
                function.__closure__,
            )
            clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
            ns[key] = clone
    return ns


_BOUND = private_namespace()
_VERIFY = _BOUND["verify_frozen_support"]
_VALIDATE = _BOUND["validate_asset_anchors"]


def verify_frozen_support(root=ROOT):
    _VERIFY(root)
    for path, expected in PINS.items():
        if frozen.core.file_sha(Path(root) / path) != expected:
            raise ValueError("Frozen_L63_transfer_and_warranty_source_changed")
    if frozen.core.file_sha(Path(root) / ASSET_PATH) != ASSET_SHA:
        raise ValueError("Exact_prespecified_warranty12_asset_required")


def read_recipient(run_dir, *, root=ROOT, plan=None, state=None):
    """Fresh original common V1 FULL, without selecting wrong/correct recipients."""
    root = Path(root).resolve()
    run = frozen.planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if (
        config["run"] != {"name": SOURCE_JOB_ID, "job": common.probe.JOB}
        or config["model"]["id"] != frozen.core.MODEL
        or config["probe"]["cohort_path"] != ASSET_PATH
        or config["provenance"]["cohort_sha256"] != ASSET_SHA
        or config["probe"]["capture_residual_layers"] != [47, 55, 63]
    ):
        raise ValueError("Exact_all12_27B_V1_warranty_recipient_protocol_required")
    if plan is not None or state is not None:
        if plan is None or state is None:
            raise ValueError("Both_queue_and_state_context_required")
        matches = [j for j in plan["jobs"] if j["id"] == SOURCE_JOB_ID]
        record = state.get("jobs", {}).get(SOURCE_JOB_ID, {})
        if (
            len(matches) != 1
            or record.get("status") != "succeeded"
            or record.get("fingerprint") != fingerprint(matches[0])
            or (root / matches[0]["config"]).read_bytes() != (run / "config.toml").read_bytes()
            or frozen.planner.repository_run(record["run_dir"], root) != run
        ):
            raise ValueError("Actual_complete_same_warranty_source_queue_definition_required")
    proof = common.audit_run(run, root=root)
    if proof.get("status") != "verified_complete_multimodel_behavior":
        raise ValueError("Fresh_complete_native_warranty12_FULL_required")
    values, hashes, receipt = frozen.verify_full_bundle(run, common.REQUIRED)
    source = creator.build_asset(root=root)
    if values["cohort.json"] != source or len(values["baselines.json"]) != 24:
        raise ValueError("Whole12_OFF_ON_source_cannot_be_filtered")
    cases = common.probe.cases_from_asset(source)
    actual_cases = values["case_metadata.json"]
    if actual_cases != cases:
        raise ValueError("Exact_original_warranty12_case_metadata_required")
    rows = {r["case_id"]: r for r in values["baselines.json"] if r["enable_thinking"] is False}
    cache = torch.load(run / "artifacts/prefill_states.pt", weights_only=True, map_location="cpu")
    cids = {c["case_id"] for c in cases}
    if set(rows) != cids:
        raise ValueError("All12_original_OFF_rows_required_even_correct_or_invalid")
    h0s, heads = {}, {}
    for cid in cids:
        current = cache[cid + "::OFF"]
        h0s[cid] = science.base.checked_vector(current["residuals"][63], torch.bfloat16)
        heads[cid] = science.base.checked_vector(current["head_input"], torch.bfloat16)
        if (
            rows[cid].get("first_head_input_sha256") != frozen.tensor_digest(heads[cid])
            or type(rows[cid].get("first_head_logits")) is not dict
        ):
            raise ValueError("Every_recipient_actual_native_first_head_required")
    record = {
        "kind": KIND,
        "run_directory": run.relative_to(root).as_posix(),
        "proof": proof,
        "source_job": common.probe.JOB,
        "asset_path": ASSET_PATH,
        "dataset_sha256": ASSET_SHA,
        "source_zip_sha256": frozen.core.file_sha(run / "source.zip"),
        "source_config_sha256": frozen.core.file_sha(run / "config.toml"),
        "cache_file_sha256": frozen.core.file_sha(run / "artifacts/prefill_states.pt"),
        "FULL_all_member_sha256": hashes,
        "FULL_collection_receipt": receipt,
        "all12_prespecified_included_without_outcome_filter": True,
    }
    tagged = [{**case, "transfer_scope": science.SCOPE} for case in cases]
    return record, tagged, rows, h0s, heads


def recipients(authority, *, warranty_run=None, root=ROOT, plan=None, state=None, **_kwargs):
    if warranty_run is None:
        return []
    return [read_recipient(warranty_run, root=root, plan=plan, state=state)]


def recheck_recipient_source(asset, *, root=ROOT, plan=None, state=None, **_kwargs):
    source = asset["recipient_source"]
    if source["kind"] != KIND:
        raise ValueError("Only_explicit_known_warranty12_recipient_adapter_allowed")
    record, cases, rows, h0s, heads = read_recipient(
        source["run_directory"], root=root, plan=plan, state=state
    )
    if not frozen.typed_equal(record, source):
        raise ValueError("Exact_fresh_warranty_recipient_FULL_provenance_required")
    return record, {c["case_id"]: c for c in cases}, rows, h0s, heads


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    _VALIDATE(asset, anchors, root=root)
    authority = asset["bank_authority"]
    original_runtime_cases = common.probe.cases_from_asset(creator.build_asset(root=root))
    all_ids = [c["case_id"] for c in original_runtime_cases]
    expected = [
        c for c in original_runtime_cases if c["case_id"] in {c["case_id"] for c in asset["cases"]}
    ]
    tagged = [{**c, "transfer_scope": science.SCOPE} for c in expected]
    if (
        authority["layer_zero_based"] != 63
        or authority["receipt"]["arm"] != "K8"
        or authority["fit_pair_ids"] != ["warranty_exclusion_precedence__p01"]
        or asset["alpha"] != 1.25
        or len(asset["fixed_bank"]["feature_ids"]) != 8
        or asset["recipient_source"]["kind"] != KIND
        or asset["all12_original_case_ids"] != all_ids
        or asset["all12_case_order_chunked_without_outcome_selection"] is not True
        or asset["case_chunk_index"] not in (0, 1)
        or [c["case_id"] for c in asset["cases"]]
        != all_ids[asset["case_chunk_index"] * 8 : (asset["case_chunk_index"] + 1) * 8]
        or not frozen.typed_equal(asset["cases"], tagged)
    ):
        raise ValueError("Only_fixed_L63_K8_all12_prespecified_warranty_transfer_allowed")
    return asset, anchors


_BOUND.update(
    verify_frozen_support=verify_frozen_support,
    validate_asset_anchors=validate_asset_anchors,
    recipients=recipients,
    recheck_recipient_source=recheck_recipient_source,
)
load_inputs = _BOUND["load_inputs"]
config_for = _BOUND["config_for"]
verify_model_continuity = _BOUND["verify_model_continuity"]
audit_run = _BOUND["audit_run"]


def resolved_source(*, warranty_run=None, plan=None, state=None, root=ROOT):
    if warranty_run is not None:
        run = frozen.planner.repository_run(warranty_run, Path(root).resolve())
        return str(run) if (run / "collection_receipt.json").is_file() else None
    if plan is None or state is None:
        return None
    record = state.get("jobs", {}).get(SOURCE_JOB_ID, {})
    return record.get("run_dir") if record.get("status") == "succeeded" else None


def build_inputs(*, warranty_run=None, root=ROOT, checkpoint=None, plan=None, state=None):
    """Zero proposal before actual recipient FULL; bank never sees new outcomes."""
    root = Path(root).resolve()
    verify_frozen_support(root)
    source = resolved_source(warranty_run=warranty_run, plan=plan, state=state, root=root)
    status = {
        "status": "waiting_actual_27B_warranty12_FULL",
        "proposals": 0,
        "GPU_calls": 0,
        "queue_writes": 0,
        "feature_selection_allowed": False,
        "logical_conditions_if_ready": 72,
        "source_family_count": 1,
    }
    if source is None:
        return {}, [], status
    recipient = read_recipient(source, root=root, plan=plan, state=state)
    authorities = _BOUND["generic_authorities"](
        [BANK_RUN], root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    if len(authorities) != 1:
        raise ValueError("Exactly_one_original_L63_K8_positive_DISC_authority_required")
    authority, decoder = authorities[0]
    record, cases, rows, h0s, heads = recipient
    codes = {p: frozen.core.file_sha(root / p) for p in SOURCE_CLOSURE}
    model_manifest = json.loads((root / frozen.base_builder.MODEL_MANIFEST_PATH).read_bytes())[
        "models"
    ][frozen.core.MODEL]
    files, jobs = {}, []
    for index in range(0, len(cases), 8):
        chunk, cids = cases[index : index + 8], [c["case_id"] for c in cases[index : index + 8]]
        name = (
            science.PREFIX + frozen.planner.digest(encoded([authority, record, cids, codes]))[:12]
        )
        asset = {
            "schema_version": 1,
            "run_name": name,
            "evaluation_role": science.ROLE,
            "metadata_family_protocol": science.FAMILY_PROTOCOL,
            "stage": "fixed_sealed_bank_transfer",
            "layer_zero_based": 63,
            "bank_authority": authority,
            "alpha": 1.25,
            "fixed_bank": authority["fixed_bank"],
            "bank_primary_type": authority["bank_primary_type"],
            "encoder_protocol": authority["encoder_protocol"],
            "encoder_algorithm": authority["encoder_protocol"]["algorithm"],
            "source_named_weight_snapshot": authority["source_named_weight_snapshot"],
            "source_model_regime": authority["source_model_regime"],
            "sae_checkpoint_receipt": authority["sae_checkpoint_receipt"],
            "decoder_sha256": authority["decoder_sha256"],
            "model_manifest": model_manifest,
            "recipient_source": record,
            "recipient_model_proofs": _BOUND["recipient_model_proofs"](record, root=root),
            "cases": chunk,
            "source_OFF_rows": {cid: rows[cid] for cid in cids},
            "source_h0_sha256": {cid: frozen.tensor_digest(h0s[cid]) for cid in cids},
            "source_code_sha256": codes,
            "feature_selection_allowed": False,
            "heldout_reranking_allowed": False,
            "independent_final_test": False,
            "historical_named_and_pinned_recipient_regimes_distinct": True,
            "interpretation_limit": science.LIMIT,
            "all12_original_case_ids": [c["case_id"] for c in cases],
            "all12_case_order_chunked_without_outcome_selection": True,
            "case_chunk_index": index // 8,
        }
        anchors = {
            **decoder,
            "layer_zero_based": 63,
            "h0_by_case": {cid: h0s[cid] for cid in cids},
            "head_input_by_case": {cid: heads[cid] for cid in cids},
            "RD_directions": science.base.frozen_random_directions(),
        }
        validate_asset_anchors(asset, anchors, root=root)
        ap, pp, cp = (
            "experiments/assets/" + name + ".json",
            "experiments/assets/" + name + ".pt",
            "experiments/configs/" + name + ".toml",
        )
        raw, stream = encoded(asset), io.BytesIO()
        torch.save(anchors, stream)
        pt = stream.getvalue()
        if (root / pp).exists():
            prior = (root / pp).read_bytes()
            if not frozen.tensor_tree_equal(
                torch.load(io.BytesIO(prior), weights_only=True), anchors
            ):
                raise ValueError("Frozen_warranty_recipient_anchors_changed")
            pt = prior
        config = config_for(asset, ap, raw, pp, pt)
        files.update({ap: raw, pp: pt, cp: frozen.render_toml(config).encode()})
        entry = frozen.job(name, cp, science.LIMIT, timeout=3600, dependencies=[])
        entry.update(
            max_attempts=1,
            min_remaining_seconds=900,
            expected_unique_inputs=len(chunk),
            expected_condition_slots=len(science.planned_attempts(chunk)),
            evaluation_role=science.ROLE,
            feature_selection_allowed=False,
            layer_zero_based=63,
            source_family_count=1,
            analysis=[
                {
                    "argv": [
                        frozen.base_builder.NATIVE_PYTHON,
                        SCRIPT_PATH,
                        "--analyze-run",
                        "{run_dir}",
                        "--queue",
                        frozen.base_builder.AUDIT_QUEUE,
                        "--state",
                        frozen.base_builder.AUDIT_STATE,
                    ],
                    "timeout_seconds": 900,
                }
            ],
        )
        jobs.append(entry)
    status.update(
        status="fixed_L63_K8_warranty12_proposals",
        proposals=len(jobs),
        logical_conditions=sum(j["expected_condition_slots"] for j in jobs),
    )
    return files, jobs, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warranty-run", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.analyze_run:
        proof = audit_run(args.analyze_run, checkpoint=args.checkpoint, plan=plan, state=state)
        save_fixed(args.analyze_run / "analysis.json", encoded(proof))
        print(json.dumps(proof, ensure_ascii=False))
        return
    files, jobs, status = build_inputs(
        warranty_run=args.warranty_run, checkpoint=args.checkpoint, plan=plan, state=state
    )
    proposal = (
        "experiments/plans/" + science.PREFIX + frozen.planner.digest(encoded(jobs))[:12] + ".json"
    )
    if args.prepare and jobs:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {
                **status,
                "prepared": bool(args.prepare and jobs),
                "proposal": proposal,
                "files": list(files),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
