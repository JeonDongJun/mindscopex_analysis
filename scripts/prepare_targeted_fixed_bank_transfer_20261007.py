"""Pure sealed DISC-bank transfer proposals; strict FULL native L55 audits.

No model, queue or source-state mutation is performed by proposal construction.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_fixed_bank_transfer as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as core  # noqa: E402
from scripts import append_targeted_multimodel_behavior_v2_20261007 as math_v2  # noqa: E402
from scripts import prepare_targeted_j_guided_disc_dose_20261007 as dose  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as base_builder  # noqa: E402
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as generic  # noqa: E402
from scripts import prepare_targeted_type_bank_layer_causal_20261007 as own_builder  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

planner, encoded = generic.planner, generic.planner.encoded
JOB_PATH = "experiments/jobs/targeted_fixed_bank_transfer.py"
SCRIPT_PATH = "scripts/prepare_targeted_fixed_bank_transfer_20261007.py"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            *generic.SOURCE_CLOSURE,
            *dose.SOURCE_CLOSURE,
            math_v2.JOB_PATH,
            math_v2.BUILDER_PATH,
        )
    )
)
REQUIRED = own_builder.REQUIRED
ANCHOR_KEYS = own_builder.ANCHOR_KEYS
DOSE_PINS = {
    dose.CORE_PATH: "f67f655c7773fdb26c88e84c8c69504055781ea817cc48a1334f2599ac29d636",
    dose.JOB_PATH: "d7e5fd68109fa09e1dad9fe7b2b0e1ab83498d487b20f81017232b0bc0500474",
    dose.SCRIPT_PATH: "5aecaf3053d4103f340d23e8ecf9f23f1f322d8cb70d3cadb6a66dfc316c9110",
}
MATH_IDS = (
    "numeric_control_subtract_zero",
    "numeric_control_add_fifty",
    "numeric_control_add_two",
    "numeric_control_add_three",
    "numeric_control_add_seven",
    "numeric_control_multiply_twelve",
)
MATH_ASSET = "experiments/assets/targeted_cat_behavior_20261007_v2.json"
MATH_SHA = "8864d22a67d82ba3f527f2f8d0f5ba21f488a4e9c1b4fee3bf5c5add93e4930f"
DEFAULT_MATH_RUN = "results/runs/20261007-002639_targeted_20261007_cat18v2_27b_c01"
GENERIC_RULE = "K8_if_any_active_DISC_wrong_to_correct_and_all_DISC_clean_preserved_else_K24"


def verify_frozen_support(root=ROOT):
    generic.verify_frozen_support(root)
    for path, expected in DOSE_PINS.items():
        if core.file_sha(Path(root) / path) != expected:
            raise ValueError("Frozen_DISC_dose_source_changed")


def read_asset(run_dir, loader, *, root=ROOT):
    run = planner.repository_run(run_dir, Path(root).resolve())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    return run, config, *loader(config, root=root)


def dose_authority(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    proof = dose.audit_run(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    sealed = proof["sealed_receipt"]
    if (
        proof.get("causal_protocol_gate") is not True
        or sealed.get("before_any_CF_math_heldout_transfer") is not True
        or sealed["selection"].get("DISC_only") is not True
        or sealed["selection"].get("CF_math_heldout_used") is not False
    ):
        raise ValueError("FULL_sealed_DISC_wrong_trap_correct_clean_authority_required")
    alpha = sealed["selection"]["selected_alpha"]
    if alpha is None:
        return None
    if sealed["selection"].get("baseline_trap_wrong_clean_correct") is not True:
        raise ValueError("Selected_dose_requires_wrong_trap_and_correct_clean")
    science.checked_alpha(alpha)
    if alpha not in dose.dose.DOSES:
        raise ValueError("Alpha_must_be_selected_from_frozen_DISC_grid")
    _, _, asset, anchors = read_asset(run_dir, dose.load_inputs, root=root)
    original = anchors["original_anchors"]
    bank = copy.deepcopy(sealed["bank_helpful15"])
    ids = bank["feature_ids"]
    columns = [original["feature_ids"].tolist().index(fid) for fid in ids]
    decoder = original["decoder_vectors"][:, columns].contiguous()
    if tensor_digest(decoder) != sealed["helpful15_decoder_sha256"]:
        raise ValueError("Helpful15_subset_decoder_not_original24_union_required")
    authority = {
        "kind": "FULL_sealed_DISC_fixed_grid_dose",
        "receipt": sealed,
        "source_run_directories": [sealed["source_run_directory"]],
        "source_run_proofs": [proof],
        "selected_alpha": alpha,
        "fixed_bank": bank,
        "layer_zero_based": 55,
        "bank_primary_type": asset["cases"][0]["primary_type"],
        "fit_semantic_groups": sorted({c["semantic_group"] for c in asset["cases"]}),
        "fit_pair_ids": [sealed["pair_id"]],
        "source_named_weight_snapshot": sealed["source_named_weight_snapshot"],
        "source_model_regime": asset["reference_asset"]["source_model_regime"],
        "sae_checkpoint_receipt": sealed["sae_checkpoint_receipt"],
        "encoder_protocol": sealed["encoder_protocol"],
        "decoder_sha256": tensor_digest(decoder),
        "heldout_CF_math_used_for_selection": False,
        "selection_rule": dose.dose.RULE,
        "scope": "family_exploratory",
    }
    return authority, {
        "feature_ids": torch.tensor(ids, dtype=torch.long),
        "decoder_vectors": decoder,
        "decoder_bias": original["decoder_bias"].clone(),
    }


def select_generic_arm(rows, cases, banks):
    """Only complete DISC trap/clean outcomes select the fixed width, never CF."""
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    disc = [c for c in cases if c["condition"] in {"trap", "clean"}]
    if not disc or any(c["split"] != "discovery" for c in disc):
        raise ValueError("Only_DISC_trap_clean_may_choose_width")
    arm_banks = science.base.bank_arms(banks)
    for requested in (8, 24):
        arm = "K8" if requested == 8 and "K8" in arm_banks else "K24"
        if requested not in arm_banks[arm]["requested_widths"]:
            continue
        cleans = [lookup.get((c["case_id"], arm)) for c in disc if c["condition"] == "clean"]
        clean_ok = bool(cleans and all(r and r["answer_label"] == "correct" for r in cleans))
        rescues = [
            c["case_id"]
            for c in disc
            if c["condition"] == "trap"
            and lookup.get((c["case_id"], "baseline"), {}).get("answer_label") in {"lure", "other"}
            and lookup.get((c["case_id"], arm), {}).get("answer_label") == "correct"
            and lookup.get((c["case_id"], arm), {}).get("actual_edit_l2", 0.0) > 0
        ]
        if clean_ok and rescues:
            return {
                "arm": arm,
                "requested_width_selected": requested,
                "physical_width_aliases": arm_banks[arm]["requested_widths"],
                "rescue_DISC_case_ids": rescues,
                "all_DISC_clean_case_ids": [
                    c["case_id"] for c in disc if c["condition"] == "clean"
                ],
                "rule": GENERIC_RULE,
                "CF_math_heldout_used": False,
            }
    return None


def generic_authorities(run_dirs, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """All chunks of each frozen bank group are required; missing chunks yield no authority."""
    groups = {}
    if len(set(map(str, run_dirs))) != len(run_dirs):
        raise ValueError("Duplicate_DISC_source_run_refused")
    for directory in run_dirs:
        proof = generic.audit_run(
            directory, root=root, checkpoint=checkpoint, plan=plan, state=state
        )
        run, _, asset, anchors = read_asset(directory, generic.load_inputs, root=root)
        if asset["layer_zero_based"] != 55:
            raise ValueError("This_transfer_only_accepts_own_L55_bank")
        key = (
            asset["bundle_id"],
            asset["primary_type"],
            asset["behavior_gate"],
            asset["bank_scope"],
        )
        group = groups.setdefault(key, [])
        group.append((run, proof, asset, anchors))
    result = []
    for entries in groups.values():
        first = entries[0][2]
        expected_pairs = set(first["original_DISC_pair_ids"])
        actual_pairs = [pid for _, _, a, _ in entries for pid in a["tested_pair_ids"]]
        if set(actual_pairs) != expected_pairs or len(actual_pairs) != len(set(actual_pairs)):
            continue
        if any(
            not typed_equal(a["banks"], first["banks"])
            or not typed_equal(a["source_runs"], first["source_runs"])
            or not typed_equal(a["source_model_regime"], first["source_model_regime"])
            for _, _, a, _ in entries
        ):
            raise ValueError("One_frozen_bank_group_regime_required")
        cases = [c for _, _, a, _ in entries for c in a["cases"]]
        rows = [
            r
            for run, _, _, _ in entries
            for r in json.loads((run / "artifacts/response_ledger.json").read_bytes())
        ]
        choice = select_generic_arm(rows, cases, first["banks"])
        if choice is None:
            continue
        bank = copy.deepcopy(science.base.bank_arms(first["banks"])[choice["arm"]])
        named = [
            json.loads((r / "artifacts/runtime.json").read_bytes())[
                "loaded_initial_weight_snapshot"
            ]
            for r, _, _, _ in entries
        ]
        if any(not typed_equal(value, named[0]) for value in named):
            raise ValueError("All_DISC_bank_runs_must_have_exact_named_weight_continuity")
        old = entries[0][3]
        ids = bank["feature_ids"]
        columns = [old["feature_ids"].tolist().index(fid) for fid in ids]
        decoder = old["decoder_vectors"][:, columns].contiguous()
        authority = {
            "kind": "FULL_all_generic_DISC_bank_chunks",
            "source_run_directories": [
                r.relative_to(Path(root)).as_posix() for r, _, _, _ in entries
            ],
            "source_run_proofs": [p for _, p, _, _ in entries],
            "receipt": choice,
            "selected_alpha": float(generic.science.ALPHA),
            "fixed_bank": bank,
            "layer_zero_based": 55,
            "bank_primary_type": first["primary_type"],
            "fit_semantic_groups": sorted(
                {c["semantic_group"] for c in cases if c["condition"] in {"trap", "clean"}}
            ),
            "fit_pair_ids": sorted(expected_pairs),
            "source_named_weight_snapshot": named[0],
            "source_model_regime": first["source_model_regime"],
            "sae_checkpoint_receipt": first["sae_checkpoint_receipt"],
            "encoder_protocol": first["encoder_protocol"],
            "decoder_sha256": tensor_digest(decoder),
            "heldout_CF_math_used_for_selection": False,
            "selection_rule": GENERIC_RULE,
            "scope": first["bank_scope"],
            "recipient_generic_source_runs": first["source_runs"],
        }
        result.append(
            (
                authority,
                {
                    "feature_ids": torch.tensor(ids, dtype=torch.long),
                    "decoder_vectors": decoder,
                    "decoder_bias": old["decoder_bias"].clone(),
                },
            )
        )
    return result


def replay_authority(authority, *, root=ROOT, checkpoint=None, plan=None, state=None):
    if authority["kind"] == "FULL_sealed_DISC_fixed_grid_dose":
        result = dose_authority(
            authority["source_run_directories"][0],
            root=root,
            checkpoint=checkpoint,
            plan=plan,
            state=state,
        )
        candidates = [] if result is None else [result]
    elif authority["kind"] == "FULL_all_generic_DISC_bank_chunks":
        candidates = generic_authorities(
            authority["source_run_directories"],
            root=root,
            checkpoint=checkpoint,
            plan=plan,
            state=state,
        )
    else:
        raise ValueError("Unknown_unsealed_bank_authority")
    matches = [item for item in candidates if typed_equal(item[0], authority)]
    if len(matches) != 1:
        raise ValueError("Exact_reaudited_DISC_sealed_bank_authority_required")
    return matches[0]


def math_source(run_dir, *, root=ROOT):
    """Explicit frozen RUNNER V2 adapter; no V1/cache-schema fallback."""
    run = planner.repository_run(run_dir, Path(root).resolve())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if (
        config["run"]["job"] != math_v2.probe.JOB
        or config["model"]["id"] != core.MODEL
        or config["probe"]["cohort_path"] != MATH_ASSET
        or config["provenance"]["cohort_sha256"] != MATH_SHA
    ):
        raise ValueError("Normal_controls_require_exact_27B_cat_RUNNER_V2_source")
    proof = math_v2.audit_run(run, root=root)
    cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
    rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    progress = json.loads((run / "artifacts/progress.json").read_bytes())
    for value, expected in (
        (len(rows), 2 * len(cases)),
        (receipt.get("baseline_rows"), len(rows)),
        (receipt.get("intervention_rows"), 0),
        (progress.get("completed"), len(rows)),
        (progress.get("total"), len(rows)),
    ):
        if type(value) is not int or value != expected:
            raise ValueError("Typed_complete_V2_normal_control_counts_required")
    cache = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    off = {r["case_id"]: r for r in rows if r["enable_thinking"] is False}
    selected = [c for c in cases if c["case_id"] in MATH_IDS]
    if len(selected) != 6 or {c["case_id"] for c in selected} != set(MATH_IDS):
        raise ValueError("Exactly_six_original_arithmetic_controls_required")
    record = {
        "kind": "explicit_runner_V2_normal_math",
        "run_directory": run.relative_to(Path(root)).as_posix(),
        "proof": proof,
        "source_job": math_v2.probe.JOB,
        "source_config_sha256": core.file_sha(run / "config.toml"),
        "source_zip_sha256": core.file_sha(run / "source.zip"),
        "cache_file_sha256": core.file_sha(run / "artifacts/prefill_states.pt"),
    }
    return (
        record,
        selected,
        {cid: off[cid] for cid in MATH_IDS},
        {cid: cache[cid + "::OFF"]["residuals"][55] for cid in MATH_IDS},
        {cid: cache[cid + "::OFF"]["head_input"] for cid in MATH_IDS},
    )


def known_CF_source(authority, *, root=ROOT, checkpoint=None, plan=None, state=None):
    if authority["kind"] != "FULL_sealed_DISC_fixed_grid_dose":
        return None  # Generic DISC already generated its paired CF at the same frozen alpha.
    run, _, asset, _ = read_asset(
        authority["source_run_directories"][0], dose.load_inputs, root=root
    )
    proof, old, _, rows, tensors = dose.read_reference(
        asset["reference_FULL"]["run_directory"],
        root=root,
        checkpoint=checkpoint,
        plan=plan,
        state=state,
    )
    expected_conditions = {"counterfactual_1", "counterfactual_2"}
    selected = [c for c in old["cases"] if c["condition"] in expected_conditions]
    if (
        len(selected) != 2
        or {c["condition"] for c in selected} != expected_conditions
        or any(c["pair_id"] not in authority["fit_pair_ids"] for c in selected)
    ):
        raise ValueError("Exactly_two_known_development_CF_recipients_required")
    ids = [c["case_id"] for c in selected]
    off = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    record = {
        "kind": "J_FULL_same_family_known_CF",
        "proof": proof,
        "run_directory": asset["reference_FULL"]["run_directory"],
        "source_job": dose.guided.science.JOB,
    }
    return (
        record,
        selected,
        {cid: off[cid] for cid in ids},
        {cid: tensors["captured_states"][cid + ":baseline"] for cid in ids},
        {cid: tensors["head_inputs"][cid + ":baseline"] for cid in ids},
    )


def held_source(run_dirs, *, root=ROOT, plan=None, state=None):
    if not run_dirs:
        return None
    if len(run_dirs) != 3 or len(set(map(str, run_dirs))) != 3:
        raise ValueError("Whole96_three_distinct_generic_FULL_sources_required")
    records, cases, rows, h0s, heads = [], {}, {}, {}, {}
    for directory in run_dirs:
        record, contents = planner.collect_source(directory, root=root, plan=plan, state=state)
        if contents is None:
            return None
        records.append(record)
    template = {
        "layer_zero_based": 55,
        "source_runs": records,
        "all_cohort_cases_FULL_verified": True,
        "asset_path": generic.ASSET_PATH,
        "dataset_sha256": generic.ASSET_SHA,
        "model_regime": records[0]["model_regime"],
        "native_named_weight_snapshot": None,
    }
    cases, rows, h0s, heads = generic.source_cases(template, root=root, plan=plan, state=state)
    if any(not typed_equal(r["model_regime"], records[0]["model_regime"]) for r in records):
        raise ValueError("Recipient_whole96_one_pinned_file_regime_required")
    held_pairs = {
        c["pair_id"] for c in cases.values() if c["split"] == "internal_heldout_development"
    }
    selected = [c for c in cases.values() if c["pair_id"] in held_pairs]
    if (
        len(held_pairs) != 8
        or len(selected) != 24
        or len({c["semantic_group"] for c in selected}) != 4
    ):
        raise ValueError("Fixed_four_whole_families_24_HELD_inputs_required")
    record = {
        "kind": "generic_V1_whole96_FULL_internal_family_held",
        "source_runs": records,
        "source_job": planner.TARGETED_JOB,
        "dataset_sha256": generic.ASSET_SHA,
    }
    ids = [c["case_id"] for c in selected]
    return (
        record,
        selected,
        {cid: rows[cid] for cid in ids},
        {cid: h0s[cid] for cid in ids},
        {cid: heads[cid] for cid in ids},
    )


def recipients(
    authority,
    *,
    math_run=None,
    typepilot_runs=(),
    include_known_CF=True,
    root=ROOT,
    checkpoint=None,
    plan=None,
    state=None,
):
    groups = []
    sources = []
    if include_known_CF:
        sources.append(
            (
                "same_family_CF_known_development",
                known_CF_source(
                    authority, root=root, checkpoint=checkpoint, plan=plan, state=state
                ),
            )
        )
    if math_run is not None:
        sources.append(("normal_math", math_source(math_run, root=root)))
    sources.append(
        (
            "typepilot_whole_family_held_development",
            held_source(typepilot_runs, root=root, plan=plan, state=state),
        )
    )
    for scope, item in sources:
        if item is None:
            continue
        record, cases, rows, h0s, heads = item
        if scope == "typepilot_whole_family_held_development" and (
            {c["semantic_group"] for c in cases} & set(authority["fit_semantic_groups"])
        ):
            raise ValueError("Exclude_entire_DISC_fit_family_from_whole_family_transfer")
        if set(h0s) != {c["case_id"] for c in cases} or set(heads) != set(h0s):
            raise ValueError("Every_recipient_native_h0_and_head_required_no_fabrication")
        for cid in h0s:
            science.base.checked_vector(h0s[cid], torch.bfloat16)
            science.base.checked_vector(heads[cid], torch.bfloat16)
            if not isinstance(rows[cid].get("first_head_logits"), dict) or rows[cid].get(
                "first_head_input_sha256"
            ) != tensor_digest(heads[cid]):
                raise ValueError("Every_recipient_actual_first_native_head_proof_required")
        tagged = [{**c, "transfer_scope": scope} for c in cases]
        groups.append((record, tagged, rows, h0s, heads))
    return groups


def recheck_recipient_source(asset, *, root=ROOT, checkpoint=None, plan=None, state=None):
    source = asset["recipient_source"]
    kind = source["kind"]
    authority = asset["bank_authority"]
    if kind == "explicit_runner_V2_normal_math":
        items = recipients(
            authority, math_run=source["run_directory"], include_known_CF=False, root=root
        )
    elif kind == "J_FULL_same_family_known_CF":
        items = recipients(authority, root=root, checkpoint=checkpoint, plan=plan, state=state)
    elif kind == "generic_V1_whole96_FULL_internal_family_held":
        items = recipients(
            authority,
            typepilot_runs=[r["run_directory"] for r in source["source_runs"]],
            include_known_CF=False,
            root=root,
            plan=plan,
            state=state,
        )
    else:
        raise ValueError("Unknown_recipient_FULL_adapter_no_fallback")
    matches = [v for v in items if typed_equal(v[0], source)]
    if len(matches) != 1:
        raise ValueError("Exact_reaudited_recipient_FULL_provenance_required")
    record, cases, rows, h0s, heads = matches[0]
    return record, {c["case_id"]: c for c in cases}, rows, h0s, heads


def verify_model_continuity(proof, asset):
    base_builder.verify_source_model(proof, asset)
    expected = asset["recipient_model_proofs"]
    fields = (
        "requested_revision",
        "config_sha256",
        "verified_snapshot_shards",
        "head_dtype",
        "model_class",
        "processor_class",
        "tokenizer_class",
        "chat_template_sha256",
    )
    if not expected or any(
        any(not typed_equal(proof.get(k), old.get(k)) for k in fields) for old in expected
    ):
        raise ValueError("Actual_recipient_native_pinned_file_model_protocol_changed")


def execution_case(case, row):
    """Source family is unchanged; scored-row family explicitly names primary_type."""
    expected = {**case, "evaluation_role": science.ROLE}
    if "family" in case:
        if (
            type(case["family"]) is not str
            or not case["family"]
            or row.get("family") != case["primary_type"]
        ):
            raise ValueError("Exact_source_family_and_declared_scoring_type_required")
        expected["family"] = case["primary_type"]
    return expected


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = base_builder.config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config["run"]["job"] = science.JOB
    config["causal"] = {
        "alpha": asset["alpha"],
        "encoder_algorithm": asset["encoder_algorithm"],
        "stage": "fixed_sealed_bank_transfer",
        "max_unique_inputs": 8,
        "maximum_condition_slots": len(science.planned_attempts(asset["cases"])),
        "feature_selection_allowed": False,
        "strength_selection_allowed": False,
        "bank_authority_kind": asset["bank_authority"]["kind"],
        "metadata_family_protocol": science.FAMILY_PROTOCOL,
    }
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    science.checked_layer(asset["layer_zero_based"])
    science.checked_alpha(asset["alpha"])
    authority = asset["bank_authority"]
    if (
        authority.get("kind")
        not in {"FULL_sealed_DISC_fixed_grid_dose", "FULL_all_generic_DISC_bank_chunks"}
        or not typed_equal(authority.get("layer_zero_based"), 55)
        or asset.get("bank_primary_type") != authority.get("bank_primary_type")
        or not authority.get("fit_pair_ids")
        or not authority.get("fit_semantic_groups")
        or not authority.get("source_run_directories")
        or not authority.get("source_run_proofs")
    ):
        raise ValueError("Explicit_verified_DISC_authority_namespace_required")
    if (
        asset["evaluation_role"] != science.ROLE
        or asset.get("metadata_family_protocol") != science.FAMILY_PROTOCOL
        or asset["stage"] != "fixed_sealed_bank_transfer"
        or asset.get("feature_selection_allowed") is not False
        or asset.get("heldout_reranking_allowed") is not False
        or authority.get("heldout_CF_math_used_for_selection") is not False
        or not typed_equal(asset["alpha"], authority["selected_alpha"])
        or not typed_equal(asset["fixed_bank"], authority["fixed_bank"])
        or not typed_equal(
            asset["source_named_weight_snapshot"], authority["source_named_weight_snapshot"]
        )
        or not typed_equal(asset["encoder_protocol"], own.encoder_protocol(55, root=root))
        or asset["encoder_algorithm"] != asset["encoder_protocol"]["algorithm"]
        or asset["decoder_sha256"] != authority["decoder_sha256"]
    ):
        raise ValueError("Frozen_sealed_DISC_transfer_recipe_required")
    cases = asset["cases"]
    if (
        not 0 < len(cases) <= 8
        or len({c["case_id"] for c in cases}) != len(cases)
        or any(c.get("transfer_scope") not in science.SCOPES for c in cases)
        or len({c["transfer_scope"] for c in cases}) != 1
    ):
        raise ValueError("One_stratum_unique_bounded_transfer_inventory_required")
    ids = asset["fixed_bank"]["feature_ids"]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(type(i) is not int or not 0 <= i < 81920 for i in ids)
    ):
        raise ValueError("Own_L55_nonempty_feature_namespace_required")
    if set(anchors) != ANCHOR_KEYS or not typed_equal(anchors["layer_zero_based"], 55):
        raise ValueError("Exact_frozen_transfer_anchor_keys_required")
    if (
        anchors["feature_ids"].dtype != torch.long
        or anchors["feature_ids"].tolist() != ids
        or anchors["decoder_vectors"].dtype != torch.float32
        or anchors["decoder_vectors"].shape != (5120, len(ids))
        or not bool(torch.isfinite(anchors["decoder_vectors"]).all())
        or tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]
    ):
        raise ValueError("Sealed_own_L55_decoder_columns_or_SHA_changed")
    science.base.checked_vector(anchors["decoder_bias"], torch.float32)
    cids = {c["case_id"] for c in cases}
    if any(
        set(mapping) != cids
        for mapping in (
            anchors["h0_by_case"],
            anchors["head_input_by_case"],
            asset["source_OFF_rows"],
            asset["source_h0_sha256"],
        )
    ):
        raise ValueError("Every_source_raw_h0_head_case_required")
    for cid in cids:
        h0, head = anchors["h0_by_case"][cid], anchors["head_input_by_case"][cid]
        science.base.checked_vector(h0, torch.bfloat16)
        science.base.checked_vector(head, torch.bfloat16)
        if (
            tensor_digest(h0) != asset["source_h0_sha256"][cid]
            or tensor_digest(head) != asset["source_OFF_rows"][cid].get("first_head_input_sha256")
            or type(asset["source_OFF_rows"][cid].get("first_head_logits")) is not dict
        ):
            raise ValueError("Exact_actual_native_h0_head_firstlogit_required")
    if not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions()):
        raise ValueError("Frozen_three_RD_direction_bytes_required")
    manifest = own.load_manifest(root)
    entry = next(r for r in manifest["layers"] if r["layer"] == 55)
    for key, expected in (
        ("repo_id", manifest["repo_id"]),
        ("revision", manifest["revision"]),
        ("filename", entry["filename"]),
        ("file_sha256", entry["lfs_sha256"]),
        ("layer_zero_based", 55),
    ):
        if not typed_equal(asset["sae_checkpoint_receipt"].get(key), expected):
            raise ValueError("Matched_official_own_L55_SAE_pin_required")
    if not typed_equal(asset["sae_checkpoint_receipt"], authority["sae_checkpoint_receipt"]):
        raise ValueError("Sealed_bank_SAE_namespace_cannot_change")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    verify_frozen_support(root)
    p = config["provenance"]
    raw, anchor_raw = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if (
        planner.digest(raw) != p["cohort_sha256"]
        or planner.digest(anchor_raw) != p["anchor_sha256"]
    ):
        raise ValueError("Frozen_transfer_input_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if not typed_equal(
        config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], anchor_raw)
    ):
        raise ValueError("Exact_sealed_transfer_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Complete_transfer_source_closure_required")
    for path, expected in asset["source_code_sha256"].items():
        if core.file_sha(Path(root) / path) != expected:
            raise ValueError("Frozen_transfer_algorithm_source_changed")
    return validate_asset_anchors(asset, anchors, root=root)


def recipient_model_proofs(record, *, root=ROOT):
    paths = (
        [r["run_directory"] for r in record["source_runs"]]
        if "source_runs" in record
        else [record["run_directory"]]
    )
    return [
        json.loads(
            (
                planner.repository_run(p, Path(root).resolve()) / "artifacts/model_proof.json"
            ).read_bytes()
        )
        for p in paths
    ]


def build_inputs(
    *,
    dose_run=None,
    generic_DISC_runs=(),
    math_run=None,
    typepilot_runs=(),
    include_known_CF=True,
    root=ROOT,
    checkpoint=None,
    plan=None,
    state=None,
):
    """Pure immutable bytes. No valid sealed authority means zero proposed jobs."""
    root = Path(root).resolve()
    verify_frozen_support(root)
    authorities = []
    if dose_run:
        if not (planner.repository_run(dose_run, root) / "config.toml").is_file():
            return {}, [], {"status": "waiting_FULL_sealed_dose", "proposals": 0}
        item = dose_authority(dose_run, root=root, checkpoint=checkpoint, plan=plan, state=state)
        if item is not None:
            authorities.append(item)
    if generic_DISC_runs:
        authorities.extend(
            generic_authorities(
                generic_DISC_runs, root=root, checkpoint=checkpoint, plan=plan, state=state
            )
        )
    status = {
        "status": "waiting_no_sealed_qualifying_DISC_bank",
        "proposals": 0,
        "GPU_calls": 0,
        "queue_writes": 0,
        "feature_selection_allowed": False,
        "transfer_outcomes_used_for_selection": False,
    }
    if not authorities:
        return {}, [], status
    files, proposals = {}, []
    codes = {p: core.file_sha(root / p) for p in SOURCE_CLOSURE}
    model_manifest = json.loads((root / base_builder.MODEL_MANIFEST_PATH).read_bytes())["models"][
        core.MODEL
    ]
    for authority, decoder in authorities:
        for record, cases, rows, h0s, heads in recipients(
            authority,
            math_run=math_run,
            typepilot_runs=typepilot_runs,
            include_known_CF=include_known_CF,
            root=root,
            checkpoint=checkpoint,
            plan=plan,
            state=state,
        ):
            # All recipients in a job remain in the same named stratum.
            for index in range(0, len(cases), 8):
                chunk = cases[index : index + 8]
                key = planner.digest(
                    encoded([authority, record, [c["case_id"] for c in chunk], codes])
                )[:12]
                name = science.PREFIX + key
                cids = [c["case_id"] for c in chunk]
                asset = {
                    "schema_version": 1,
                    "run_name": name,
                    "evaluation_role": science.ROLE,
                    "metadata_family_protocol": science.FAMILY_PROTOCOL,
                    "stage": "fixed_sealed_bank_transfer",
                    "layer_zero_based": 55,
                    "bank_authority": authority,
                    "alpha": authority["selected_alpha"],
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
                    "recipient_model_proofs": recipient_model_proofs(record, root=root),
                    "cases": chunk,
                    "source_OFF_rows": {cid: rows[cid] for cid in cids},
                    "source_h0_sha256": {cid: tensor_digest(h0s[cid]) for cid in cids},
                    "source_code_sha256": codes,
                    "feature_selection_allowed": False,
                    "heldout_reranking_allowed": False,
                    "independent_final_test": False,
                    "historical_named_and_pinned_recipient_regimes_distinct": True,
                    "interpretation_limit": science.LIMIT,
                }
                anchors = {
                    **decoder,
                    "layer_zero_based": 55,
                    "h0_by_case": {cid: h0s[cid] for cid in cids},
                    "head_input_by_case": {cid: heads[cid] for cid in cids},
                    "RD_directions": science.base.frozen_random_directions(),
                }
                validate_asset_anchors(asset, anchors, root=root)
                ap, pp = ("experiments/assets/" + name + s for s in (".json", ".pt"))
                raw = encoded(asset)
                buffer = io.BytesIO()
                torch.save(anchors, buffer)
                pt = buffer.getvalue()
                if (root / pp).exists():
                    previous = (root / pp).read_bytes()
                    if not tensor_tree_equal(
                        torch.load(io.BytesIO(previous), map_location="cpu", weights_only=True),
                        anchors,
                    ):
                        raise ValueError("Existing_transfer_anchor_is_immutable")
                    pt = previous
                config = config_for(asset, ap, raw, pp, pt)
                cp = "experiments/configs/" + name + ".toml"
                proposed = {ap: raw, pp: pt, cp: render_toml(config).encode()}
                for path, payload in proposed.items():
                    if (root / path).exists() and (root / path).read_bytes() != payload:
                        raise ValueError("Existing_transfer_proposal_is_immutable")
                files.update(proposed)
                dependencies = [p["run_name"] for p in authority["source_run_proofs"]]
                entry = job(name, cp, science.LIMIT, timeout=3600, dependencies=dependencies)
                entry.update(
                    max_attempts=1,
                    min_remaining_seconds=1200,
                    expected_unique_inputs=len(chunk),
                    expected_condition_slots=len(science.planned_attempts(chunk)),
                    evaluation_role=science.ROLE,
                    layer_zero_based=55,
                    stage="fixed_sealed_bank_transfer",
                    feature_selection_allowed=False,
                    bank_sealed_before_transfer=True,
                    transfer_scope=chunk[0]["transfer_scope"],
                )
                entry["analysis"] = [
                    {
                        "argv": [
                            base_builder.NATIVE_PYTHON,
                            SCRIPT_PATH,
                            "--analyze-run",
                            "{run_dir}",
                            "--queue",
                            base_builder.AUDIT_QUEUE,
                            "--state",
                            base_builder.AUDIT_STATE,
                        ],
                        "timeout_seconds": 900,
                    }
                ]
                proposals.append(entry)
    status.update(
        status="sealed_fixed_transfer_proposals" if proposals else "waiting_FULL_recipient_cohorts",
        proposals=len(proposals),
    )
    return files, proposals, status


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """Original gates are replayed at the ACTUAL own layer; no tolerance relaxation."""
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    authority, decoder = replay_authority(
        asset["bank_authority"], root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    if (
        not torch.equal(decoder["feature_ids"], anchors["feature_ids"])
        or not torch.equal(decoder["decoder_vectors"], anchors["decoder_vectors"])
        or not torch.equal(decoder["decoder_bias"], anchors["decoder_bias"])
    ):
        raise ValueError("Sealed_DISC_decoder_coordinates_changed")
    layer = asset["layer_zero_based"]
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_own_layer_remote_job_identity_required")
    _, original_cases, original_rows, original_h0s, original_heads = recheck_recipient_source(
        asset,
        root=root,
        plan=plan,
        state=state,
    )
    for case in asset["cases"]:
        cid = case["case_id"]
        if (
            not typed_equal(case, original_cases[cid])
            or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
            or not torch.equal(anchors["h0_by_case"][cid], original_h0s[cid])
        ):
            raise ValueError("Original_own_layer_FULL_recipient_source_changed")
        if cid in anchors["head_input_by_case"] and not torch.equal(
            anchors["head_input_by_case"][cid], original_heads[cid]
        ):
            raise ValueError("Original_available_native_head_input_changed")
    saved_anchors = torch.load(
        run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True
    )
    if not tensor_tree_equal(saved_anchors, anchors):
        raise ValueError("Archived_actual_own_layer_source_anchors_changed")
    for key, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
    ):
        if not typed_equal(values[key], expected):
            raise ValueError("Actual_own_layer_case_or_recipe_inventory_changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        config_path = "experiments/configs/" + asset["run_name"] + ".toml"
        if (
            archive.testzip() is not None
            or len(archive.namelist()) != len(set(archive.namelist()))
            or archive.namelist().count(config_path) != 1
            or archive.read(config_path) != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Exact_uploaded_generic_config_and_unique_ZIP_required")
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Exact_uploaded_own_layer_source_and_inputs_required")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.planned_attempts(asset["cases"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [
        (a["case_id"], a["arm"]) for a in expected_attempts
    ]:
        raise ValueError("Exact_fixed_bank_transfer_matrix_required")
    row_keys = {(row["case_id"], row["arm"]) for row in rows}
    if len(row_keys) != len(rows) or row_keys != {
        (a["case_id"], a["arm"]) for a in attempts if a["status"] in {"completed", "aliased"}
    }:
        raise ValueError("One_actual_generation_per_available_condition_required")
    for key, expected in (
        ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
    ):
        if not typed_equal(values[key], expected):
            raise ValueError("Exact_own_layer_ledger_partitions_required")
    tensors = {
        name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("captured_states", "applied_states", "head_inputs", "frozen_posts")
    }
    keys = {row["condition_key"] for row in rows}
    if any(
        set(tensors[key]) != keys for key in ("captured_states", "applied_states", "head_inputs")
    ):
        raise ValueError("Actual_own_layer_every_generation_tensor_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        pin = asset["sae_checkpoint_receipt"]
        checkpoint = hf_hub_download(
            pin["repo_id"], pin["filename"], revision=pin["revision"], local_files_only=True
        )
    sae, sae_receipt = own.load_local_layer_sae(checkpoint, layer, own.load_manifest(root))
    if not typed_equal(sae_receipt, values["sae_checkpoint_receipt.json"]):
        raise ValueError("Actual_own_layer_SAE_file_receipt_changed")
    directions = {
        fid: anchors["decoder_vectors"][:, i].contiguous()
        for i, fid in enumerate(anchors["feature_ids"].tolist())
    }
    if any(not torch.equal(direction, sae.W_dec[:, fid]) for fid, direction in directions.items()):
        raise ValueError("Actual_own_layer_decoder_column_changed")
    if not torch.equal(anchors["decoder_bias"], sae.b_dec):
        raise ValueError("Actual_pinned_SAE_decoder_bias_changed")
    lookup = {(row["case_id"], row["arm"]): row for row in rows}
    cases = {case["case_id"]: case for case in asset["cases"]}
    geometries = values["control_receipts.json"]
    if any(
        set(value) != set(cases)
        for value in (values["sparse_activations.json"], geometries, tensors["frozen_posts"])
    ):
        raise ValueError("Every_current_recipient_encoding_and_geometry_required")
    for cid in cases:
        initial = tensors["captured_states"][cid + ":baseline"]
        science.base.verify_baseline(
            lookup[cid, "baseline"],
            {"h0": initial, "head_input": tensors["head_inputs"][cid + ":baseline"]},
            asset["source_OFF_rows"][cid],
            anchors["h0_by_case"][cid],
            anchors["head_input_by_case"].get(cid),
        )
        encoding = own.canonical_layer_encode(initial, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_current_recipient_own_layer_encoding_changed")
        posts, receipts = science.make_posts(
            initial,
            encoding,
            asset["fixed_bank"],
            directions,
            anchors["RD_directions"],
            asset["alpha"],
        )
        if not tensor_tree_equal(posts, tensors["frozen_posts"][cid]) or not typed_equal(
            receipts, geometries[cid]
        ):
            raise ValueError("Actual_own_layer_BF16_posts_or_RD_norm_receipts_changed")
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm = attempt["arm"]
            if arm == "baseline":
                expected = "completed"
            elif not receipts[arm]["available"]:
                expected = "unavailable"
            elif arm == "identity":
                expected = "completed"
            else:
                before = [a["arm"] for a in attempts if a["case_id"] == cid][
                    : [a["arm"] for a in attempts if a["case_id"] == cid].index(arm)
                ]
                duplicate = next(
                    (
                        a
                        for a in before
                        if (cid, a) in lookup
                        and torch.equal(tensors["applied_states"][cid + ":" + a], posts[arm])
                    ),
                    None,
                )
                expected = "aliased" if duplicate is not None else "completed"
            if attempt["status"] != expected or (
                arm != "baseline" and not typed_equal(attempt["control_geometry"], receipts[arm])
            ):
                raise ValueError("Unavailable_noop_denominators_or_RD_geometry_changed")
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        if not typed_equal(row.get("first_head_input_capture_count"), 1) or not typed_equal(
            row.get("first_head_logits", {}).get("capture_count"), 1
        ):
            raise ValueError("Typed_actual_first_head_capture_count_required")
        if key != cid + ":" + arm:
            raise ValueError("Exact_actual_condition_tensor_key_required")
        # The frozen SOURCE case is checked separately above. Only the declared
        # execution-role field changes in the causal row, never its user text/gold.
        causal_case = execution_case(cases[cid], row)
        attempt = next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, arm))
        aliased = attempt["status"] == "aliased"
        if aliased:
            original_key = row.get("alias_of_condition_key")
            original = next((r for r in rows if r["condition_key"] == original_key), None)
            if (
                original is None
                or original["case_id"] != cid
                or original["generation_calls"] != 1
                or attempt.get("alias_of_condition_key") != original_key
                or row.get("alias_reason") != "identical_actual_BF16_physical_state"
            ):
                raise ValueError("Actual_physical_alias_source_generation_required")
            wanted = {
                **original,
                "arm": arm,
                "condition_key": key,
                "generation_calls": 0,
                "generation_reused_noop": True,
                "alias_of_condition_key": original_key,
                "alias_reason": "identical_actual_BF16_physical_state",
                "control_geometry": geometries[cid][arm],
            }
            if not typed_equal(row, wanted) or any(
                not torch.equal(tensors[k][key], tensors[k][original_key])
                for k in ("captured_states", "applied_states", "head_inputs")
            ):
                raise ValueError("Alias_must_equal_actual_generation_and_physical_state_exactly")
        else:
            audit_row(
                row,
                causal_case,
                config,
                {"head_input": tensors["head_inputs"][key], "residuals": {}},
                {cid + "::OFF": row["prompt_token_ids"]},
            )
        h0, actual = tensors["captured_states"][key], tensors["applied_states"][key]
        expected = (
            tensors["captured_states"][cid + ":baseline"]
            if arm == "baseline"
            else tensors["frozen_posts"][cid][arm]
        )
        if not torch.equal(h0, tensors["captured_states"][cid + ":baseline"]) or not torch.equal(
            actual, expected
        ):
            raise ValueError("Actual_own_layer_prefill_h0_and_physical_post_changed")
        for field, value in (
            ("layer_zero_based", layer),
            ("module_path", science.base.native.native.BLOCK.format(layer=layer)),
            ("token_position", "last_actual_native_prefill_token"),
            ("h0_sha256", tensor_digest(h0)),
            ("observed_post_sha256", tensor_digest(actual)),
            ("actual_delta_sha256", tensor_digest(actual.float() - h0.float())),
            ("actual_edit_l2", science.base.physical_norm(actual.float() - h0.float())),
            ("prefill_capture_count", 1),
            ("applied_prefill_capture_count", 1),
            ("evaluation_role", science.ROLE),
            ("generation_reused_noop", aliased),
            ("generation_calls", 0 if aliased else 1),
            ("seed", 42),
            ("enable_thinking", False),
        ):
            if not typed_equal(row.get(field), value):
                raise ValueError("Actual_own_layer_typed_physical_receipt_changed")
        identity_fields = (
            "raw_text",
            "generated_token_ids",
            "prompt_token_ids",
            "first_head_logits",
        )
        if arm == "identity" and (
            any(
                not typed_equal(row[field], lookup[cid, "baseline"][field])
                for field in identity_fields
            )
            or not torch.equal(
                tensors["head_inputs"][key], tensors["head_inputs"][cid + ":baseline"]
            )
        ):
            raise ValueError("Actual_identity_output_or_head_input_changed")
        if arm != "baseline" and not typed_equal(row["control_geometry"], geometries[cid][arm]):
            raise ValueError("Actual_row_own_layer_control_geometry_changed")
    runtime = values["runtime.json"]
    verify_model_continuity(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("metadata_family_protocol") != science.FAMILY_PROTOCOL
        or not typed_equal(runtime.get("layer_zero_based"), layer)
        or runtime.get("encoder_algorithm") != asset["encoder_algorithm"]
        or not typed_equal(runtime.get("encoder_protocol"), asset["encoder_protocol"])
        or runtime.get("bank_authority_kind") != asset["bank_authority"]["kind"]
        or runtime.get("fresh_named_weights_continuity_scope")
        != "this_run_initial_to_final_not_historical"
        or runtime.get("source_named_weight_snapshot_available")
        is not (asset["source_named_weight_snapshot"] is not None)
        or runtime.get("head_precision_cross_performed") is not False
    ):
        raise ValueError("Actual_own_layer_runtime_model_encoder_policy_changed")
    initial, final = runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
    if (
        not typed_equal(initial, final)
        or initial.get("head_dtype") != "torch.bfloat16"
        or (
            asset["source_named_weight_snapshot"] is not None
            and not typed_equal(initial, asset["source_named_weight_snapshot"])
        )
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(runtime["restoration"].get("snapshot"), initial)
        or runtime.get("failure") is not None
    ):
        raise ValueError("Exact_native_whole_named_weight_continuity_and_restoration_required")
    complete = values["progress.json"].get("stage") == "complete"
    summary = science.evaluate(
        rows,
        attempts,
        asset,
        completed=complete,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if not typed_equal(summary, values["summary.json"]) or not summary["causal_protocol_gate"]:
        raise ValueError("FULL_own_layer_causal_recount_failed")
    progress = values["progress.json"]
    if (
        not typed_equal(progress.get("completed"), len(attempts))
        or not typed_equal(progress.get("total"), len(attempts))
        or not typed_equal(receipt.get("baseline_rows"), len(cases))
        or not typed_equal(receipt.get("intervention_rows"), len(rows) - len(cases))
    ):
        raise ValueError("FULL_actual_own_layer_matrix_denominator_changed")
    del sae
    return {
        **summary,
        "status": "verified_FULL_sealed_DISC_fixed_bank_native_BF16_transfer_development",
        "run_name": config["run"]["name"],
        "run_directory": run.relative_to(root).as_posix(),
        "run_dir": str(run),
        "job": science.JOB,
        "layer": layer,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "bank_authority_kind": asset["bank_authority"]["kind"],
        "bank_id": asset["fixed_bank"]["bank_id"],
        "case_ids_tested": sorted(cases),
        "fit_pair_ids": asset["bank_authority"]["fit_pair_ids"],
        "transfer_scope": asset["cases"][0]["transfer_scope"],
        "counts": {
            "cases": len(cases),
            "baselines": len(cases),
            "interventions": len(rows) - len(cases),
            "actual_generations": summary["n_generated_conditions"],
            "planned_conditions": len(attempts),
            "unavailable": summary["n_unavailable_conditions"],
            "aliases": summary["n_aliased_conditions"],
        },
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dose-run")
    parser.add_argument("--generic-DISC-run", action="append", default=[])
    parser.add_argument("--math-run")
    parser.add_argument("--typepilot-run", action="append", default=[])
    parser.add_argument("--exclude-known-CF", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run", type=Path)
    actions.add_argument("--analyze-run", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        run = args.audit_run or args.analyze_run
        proof = audit_run(run, checkpoint=args.checkpoint, plan=plan, state=state)
        if args.analyze_run:
            atomic_json(run / "analysis.json", proof)
        print(json.dumps(proof, ensure_ascii=False, allow_nan=False))
        return
    files, jobs, status = build_inputs(
        dose_run=args.dose_run,
        generic_DISC_runs=args.generic_DISC_run,
        math_run=args.math_run,
        typepilot_runs=args.typepilot_run,
        include_known_CF=not args.exclude_known_CF,
        checkpoint=args.checkpoint,
        plan=plan,
        state=state,
    )
    if args.prepare:
        for path, payload in files.items():
            save_fixed(ROOT / path, payload)
        if args.proposal_path:
            save_fixed(args.proposal_path, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {**status, "files": list(files), "jobs": jobs, "prepared": args.prepare},
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
