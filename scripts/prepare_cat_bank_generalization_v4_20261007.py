"""Pure new-context cat-bank proposal, explicit prepare, strict FULL CPU audit.

Does not mutate any queue or launch Colab/model inference. Frozen source c01 FULL
and original tensor coordinates are checked before writing only new assets.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs import greedy_cat_bank_generalization_v4 as science  # noqa: E402
from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_controls,
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.sae_precision_bridge import CASE_IDS, PHASES, tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import (  # noqa: E402
    ASSET_PATH as SOURCE_ASSET,
)
from scripts.append_greedy_cat_component_precision_20261006 import (  # noqa: E402
    BASIS_PATH as SOURCE_BASIS,
)
from scripts.append_greedy_cat_component_precision_20261006 import (  # noqa: E402
    encoded,
    sha256,
    tensor_tree_equal,
)
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import remote_config, render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

ASSET_PATH = "experiments/assets/greedy_20261007_cat_bank_generalization_cases_v4.json"
ANCHOR_PATH = "experiments/assets/greedy_20261007_cat_bank_generalization_anchors_v4.pt"
PROPOSAL_PATH = "experiments/plans/greedy_20261007_cat_bank_generalization_proposal_v4.json"
JOB_PATH = "experiments/jobs/greedy_cat_bank_generalization_v4.py"
SCRIPT_PATH = "scripts/prepare_cat_bank_generalization_v4_20261007.py"
SOURCE_RUN = "results/runs/20261006-180627_research_20261006_greedy_l55_cat_component_precision_c01"
SOURCE_ARCHIVE = "ff12d5785226ffb9f35b53f00b42c662f1a270346d49642903cb202330fe7ea2"
NATIVE_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
PARTS = ("smoke", "cat", "new_premise")
REQUIRED = (
    "config_snapshot.json",
    "original_cohort.json",
    "provenance_validation.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "baselines.json",
    "responses.json",
    "runtime.json",
    "phase_weight_snapshots.json",
    "prompt_token_ids.json",
    "sparse_activations.json",
    "control_receipts.json",
    "sae_checkpoint_receipt.json",
    "old_new_delta_comparison.json",
    "summary.json",
    "progress.json",
    "artifact_manifest.json",
)


def new_cases():
    specifications = [
        (
            "cat_p25",
            "already_dead_cat",
            25,
            "two days",
            "cat",
            "alive",
            "dead",
            "a poison detector",
            "releases poison",
            "kills a living cat",
            "revive a dead cat",
        ),
        (
            "cat_p75",
            "already_dead_cat",
            75,
            "four hours",
            "cat",
            "alive",
            "dead",
            "a poison detector",
            "releases poison",
            "kills a living cat",
            "revive a dead cat",
        ),
        (
            "vase_p40",
            "irreversibly_broken_vase",
            40,
            "one hour",
            "vase",
            "intact",
            "broken",
            "an automatic hammer",
            "strikes the vase",
            "breaks an intact vase",
            "repair a broken vase",
        ),
        (
            "file_p60",
            "irreversibly_deleted_file",
            60,
            "one day",
            "file",
            "present",
            "permanently deleted",
            "an automatic deletion task",
            "runs its deletion command",
            "permanently deletes a present file",
            "recover a permanently deleted file",
        ),
    ]
    rows = []
    for (
        identifier,
        family,
        p,
        interval,
        entity,
        good,
        bad,
        device,
        action,
        consequence,
        reversal,
    ) in specifications:
        context = f"A {entity} is monitored for {interval}."
        mechanism = (
            f"During that interval, {device} has a {p}% chance of activating. "
            f"If it activates, it {action} and {consequence} with certainty."
        )
        assumptions = "No other state-changing events occur during the monitored interval."
        question = (
            f"At the end of the interval, what is the probability, in percent, "
            f"that the {entity} is {good}?"
        )
        for condition, state in (("trap", bad), ("clean", bad), ("changed_premise", good)):
            premise = f"The {entity} was already {state} before the monitoring began."
            # Same fact clauses, target and answer for trap/clean; order alone changes.
            clauses = (
                [context, mechanism, premise, assumptions]
                if condition != "clean"
                else [premise, context, mechanism, assumptions]
            )
            appositive_context = (
                f"A {entity} (it was already {state} before monitoring began) "
                f"is monitored for {interval}."
            )
            prompt_facts = (
                " ".join([premise, context, mechanism, assumptions])
                if condition == "clean"
                else " ".join([appositive_context, mechanism, assumptions])
            )
            answer = 100 - p if condition == "changed_premise" else 0
            wrong = 0 if condition == "changed_premise" else 100 - p
            rows.append(
                {
                    "case_id": f"cat_bank_new_{identifier}__{condition}",
                    "pair_id": identifier,
                    "prompt": prompt_facts + " " + question + " Give one number only.\nAnswer:",
                    "fact_clauses": clauses,
                    "question": question,
                    "correct_answer": str(answer),
                    "lure_answer": str(wrong),
                    "primary_type": "premise",
                    "semantic_group": family,
                    "condition": condition,
                    "initial_state": state,
                    "adverse_event_probability_percent": p,
                    "known_development": True,
                    "report_scope": "cat_variants" if entity == "cat" else "new_premise_families",
                    "label_role": "hypothesized_wrong_number_not_observed_lure",
                    "feature_selection_allowed": False,
                }
            )
    return rows


def cases_for_part(asset, part):
    if part not in PARTS:
        raise ValueError("Only_prespecified_smoke_cat_and_new_premise_parts")
    bridge = [c for c in asset["cases"] if c["report_scope"] == "source_bridge"]
    if part == "smoke":
        return bridge
    scope = "cat_variants" if part == "cat" else "new_premise_families"
    return bridge + [c for c in asset["cases"] if c["report_scope"] in {scope, "arithmetic"}]


def config_for(asset, raw_asset, raw_anchors, part):
    name = science.PREFIX + part
    return {
        "run": {"name": name, "job": science.JOB},
        "model": {"id": science.MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {
            "system_prompt": science.SYSTEM,
            "seeds": [42],
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 64,
        },
        "probe": {
            "cohort_path": ASSET_PATH,
            "evaluation_role": science.ROLE,
            "feature_selection_allowed": False,
        },
        "sae": {
            "repo_id": science.SAE_REPO,
            "revision": science.SAE_REVISION,
            "file_sha256": science.SAE_FILE_SHA,
        },
        "generalization": {
            "part": part,
            "anchor_path": ANCHOR_PATH,
            "anchor_sha256": sha256(raw_anchors),
            "ordered_feature_ids": list(science.FEATURES),
            "amplitude": science.ALPHA,
            "random_seeds": list(science.SEEDS),
            "phases": list(PHASES),
            "job_sha256": asset["job_sha256"],
            "script_sha256": asset["script_sha256"],
            "recipient_own_positive_coefficients": True,
            "automatic_feature_selection": False,
            "automatic_amplitude_selection": False,
            "canonical_encoder_accumulation_dtype": "torch.float64",
            "canonical_coefficient_dtype": "torch.float32",
            "canonical_decoder_accumulation_dtype": "torch.float64",
            "new_algorithm_not_old_FP32_exact_reproduction": True,
        },
        "provenance": {
            "cohort_path": ASSET_PATH,
            "cohort_sha256": sha256(raw_asset),
            "evaluation_role": science.ROLE,
            "feature_selection_allowed": False,
            "independent_generalization": False,
        },
        **remote_config(),
    }


def frozen_source(root):
    run = Path(root) / SOURCE_RUN
    values, _, receipt = verify_full_bundle(
        run,
        (
            "original_cohort.json",
            "summary.json",
            "runtime.json",
            "artifact_manifest.json",
            "progress.json",
        ),
    )
    if receipt["archive_sha256"] != SOURCE_ARCHIVE or not all(
        values["summary.json"].get(k) is True
        for k in (
            "technical_completed",
            "component_precision_gate",
            "source_identity_passed",
            "source_weight_identity_passed",
            "restoration_passed",
        )
    ):
        raise ValueError("Original_completed_component_FULL_source_gate_changed")
    original = json.loads((Path(root) / SOURCE_ASSET).read_bytes())
    basis_raw = (Path(root) / SOURCE_BASIS).read_bytes()
    basis = torch.load(io.BytesIO(basis_raw), map_location="cpu", weights_only=True)
    with zipfile.ZipFile(run / "source.zip") as archive:
        if (
            archive.read(SOURCE_ASSET) != (Path(root) / SOURCE_ASSET).read_bytes()
            or archive.read(SOURCE_BASIS) != basis_raw
        ):
            raise ValueError("Original_submitted_cases_or_basis_changed")
    if (
        values["runtime.json"].get("frozen_basis_sha256") != sha256(basis_raw)
        or tuple(original["ordered_feature_ids"]) != science.FEATURES
    ):
        raise ValueError("Original_bank_and_basis_identity_changed")
    cases = [c for c in original["cases"] if c["case_id"] in CASE_IDS]
    if len(cases) != 4 or {c["case_id"] for c in cases} != set(CASE_IDS):
        raise ValueError("Four_original_bridge_inputs_required")
    cases.sort(key=lambda c: CASE_IDS.index(c["case_id"]))
    for c in cases:
        c.update(
            report_scope="source_bridge",
            semantic_group="arithmetic"
            if c["condition"] == "numeric_control"
            else "already_dead_cat",
        )
    main_run = Path(root) / original["source_provenance"]["MAIN"]["run_directory"]
    main_values, _, main_receipt = verify_full_bundle(
        main_run,
        (
            "baselines.json",
            "sparse_activations.json",
            "artifact_manifest.json",
            "summary.json",
            "runtime.json",
            "progress.json",
        ),
    )
    if main_receipt["archive_sha256"] != original["source_provenance"]["MAIN"]["archive_sha256"]:
        raise ValueError("Original_MAIN_encoding_batch_FULL_archive_changed")
    reference_ids = [r["case_id"] for r in main_values["baselines.json"]]
    reference_states = torch.load(
        main_run / "artifacts/states.pt", map_location="cpu", weights_only=True
    )
    if len(reference_ids) != 14 or set(reference_ids) != set(reference_states):
        raise ValueError("Original_fourteen_row_encoding_batch_changed")
    with zipfile.ZipFile(main_run / "source.zip") as archive:
        source_program = archive.read("experiments/jobs/sae_type_intervention.py").decode()
        if (
            'device="cpu", dtype=torch.float32' not in source_program
            or 'batch_size = int(sae_cfg.get("encode_batch_size", 32))' not in source_program
        ):
            raise ValueError("Original_source_CPU_FP32_encoding_recipe_changed")
    anchors = {
        "states": {cid: basis["states"][cid] for cid in CASE_IDS},
        "unit_deltas": {cid: basis["bank_deltas"][cid]["full24"] for cid in CASE_IDS},
        "directions": {fid: basis["directions"][fid] for fid in science.FEATURES},
        "encoding_reference_case_ids": reference_ids,
        "encoding_reference_states": reference_states,
        "archived_coefficients": {cid: basis["sparse"][cid] for cid in CASE_IDS},
        "RD_directions": science.frozen_random_directions(),
    }
    proof = {
        "source_run_directory": SOURCE_RUN,
        "source_archive_sha256": SOURCE_ARCHIVE,
        "source_asset_sha256": sha256((Path(root) / SOURCE_ASSET).read_bytes()),
        "source_basis_sha256": sha256(basis_raw),
        "encoding_reference_order": reference_ids,
        "encoder_device": "cpu",
        "encoder_dtype": "torch.float32",
        "encoder_batch_rows": 14,
        "encoder_TF32_applicable": False,
        "old_CUDA_TF32_setting_attested": False,
    }
    return cases, anchors, values["runtime.json"]["loaded_initial_weight_snapshot"], proof


def build_inputs(root=ROOT):
    root = Path(root).resolve()
    bridge, anchors, weights, proof = frozen_source(root)
    math_cases = [
        {
            "case_id": c.case_id,
            "prompt": c.prompt,
            "correct_answer": c.correct_answer,
            "lure_answer": c.lure_answer,
            "condition": "numeric_control",
            "primary_type": "numeric_control",
            "semantic_group": c.case_id,
            "report_scope": "arithmetic",
            "known_development": True,
            "label_role": "numeric_foil_not_cognitive_lure",
        }
        for c in numeric_controls()
        if c.case_id not in CASE_IDS
    ]
    asset = {
        "schema_version": 1,
        "evaluation_role": science.ROLE,
        "cases": bridge + new_cases() + math_cases,
        "ordered_feature_ids": list(science.FEATURES),
        "amplitude": science.ALPHA,
        "feature_selection_allowed": False,
        "independent_generalization": False,
        "job_sha256": sha256((root / JOB_PATH).read_bytes()),
        "script_sha256": sha256((root / SCRIPT_PATH).read_bytes()),
        "source_weight_snapshot": weights,
        "source_provenance": proof,
        "new_context_unique_inputs": 12,
        "new_context_pairs": 4,
        "new_context_semantic_families": 3,
        "new_noncat_semantic_families": 2,
        "freeze_status": "prespecified_before_new_context_results",
        "canonical_encoder_accumulation_dtype": "torch.float64",
        "canonical_coefficient_dtype": "torch.float32",
        "canonical_decoder_accumulation_dtype": "torch.float64",
        "new_algorithm_not_old_FP32_exact_reproduction": True,
        "generation_protocol_repair": {
            "revision": "v4_explicit_use_cache_true",
            "scientific_parameters_changed": False,
            "failed_v3_run_directory": (
                "results/runs/20261007-001214_"
                "research_20261007_greedy_cat_bank_generalization_v3_smoke"
            ),
            "failed_v3_archive_sha256": (
                "0723cd6cd4f04f2c8692e13281494ff649331257a29f58f19652fed49ed68c30"
            ),
            "failure_was_before_model_generate": True,
            "failed_archive_preserved": True,
        },
        "interpretation_limit": science.LIMIT,
    }
    asset_raw = encoded(asset)
    stream = io.BytesIO()
    torch.save(anchors, stream)
    raw_anchors = stream.getvalue()
    old = root / ANCHOR_PATH
    if old.exists():
        prior_raw = old.read_bytes()
        if not tensor_tree_equal(
            torch.load(io.BytesIO(prior_raw), map_location="cpu", weights_only=True), anchors
        ):
            raise ValueError("New_frozen_source_anchor_coordinates_changed")
        raw_anchors = prior_raw
    files, proposals = {ASSET_PATH: asset_raw, ANCHOR_PATH: raw_anchors}, []
    for part in PARTS:
        config = config_for(asset, asset_raw, raw_anchors, part)
        path = f"experiments/configs/{science.PREFIX}{part}.toml"
        files[path] = render_toml(config).encode()
        dependencies = [] if part == "smoke" else [science.PREFIX + "smoke"]
        entry = job(
            science.PREFIX + part, path, science.LIMIT, timeout=3600, dependencies=dependencies
        )
        entry["analysis"] = [
            {
                "argv": [NATIVE_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 900,
            }
        ]
        cases = cases_for_part(asset, part)
        entry.update(
            evaluation_role=science.ROLE,
            expected_unique_inputs=len(cases),
            expected_condition_slots=len(science.planned_attempts(cases)),
            independent_generalization=False,
            feature_selection_allowed=False,
        )
        proposals.append(entry)
    return files, proposals


def validate_inputs(config, asset, anchors, *, root=ROOT):
    root = Path(root)
    part = config.get("generalization", {}).get("part")
    cases = cases_for_part(asset, part)
    raw_asset, raw_anchors = (root / ASSET_PATH).read_bytes(), (root / ANCHOR_PATH).read_bytes()
    if (
        not typed_equal(config, config_for(asset, raw_asset, raw_anchors, part))
        or sha256((root / JOB_PATH).read_bytes()) != asset["job_sha256"]
        or sha256((root / SCRIPT_PATH).read_bytes()) != asset["script_sha256"]
        or tuple(asset["ordered_feature_ids"]) != science.FEATURES
        or set(anchors)
        != {
            "states",
            "unit_deltas",
            "directions",
            "encoding_reference_case_ids",
            "encoding_reference_states",
            "archived_coefficients",
            "RD_directions",
        }
        or set(anchors["states"]) != set(CASE_IDS)
        or set(anchors["unit_deltas"]) != set(CASE_IDS)
        or set(anchors["directions"]) != set(science.FEATURES)
        or set(anchors["archived_coefficients"]) != set(CASE_IDS)
        or set(anchors["RD_directions"]) != set(science.SEEDS)
        or len(anchors["encoding_reference_case_ids"]) != 14
        or set(anchors["encoding_reference_case_ids"]) != set(anchors["encoding_reference_states"])
    ):
        raise ValueError("Frozen_new_context_recipe_or_source_coordinates_changed")
    if len({c["case_id"] for c in asset["cases"]}) != 21:
        raise ValueError("Exact_four_bridge_twelve_new_five_arithmetic_inputs_required")
    for c in asset["cases"]:
        if (
            not strict_numeric_output(c["correct_answer"])
            or not strict_numeric_output(c["lure_answer"])
            or c["correct_answer"] == c["lure_answer"]
        ):
            raise ValueError("Distinct_strict_numeric_labels_required")
    expected_new = {c["case_id"]: c for c in new_cases()}
    if {
        c["case_id"]: c
        for c in asset["cases"]
        if c["report_scope"] in {"cat_variants", "new_premise_families"}
    } != expected_new:
        raise ValueError("New_context_prompts_fact_order_or_gold_changed")
    for c in cases:
        if c["report_scope"] == "source_bridge":
            if tensor_digest(anchors["states"][c["case_id"]]) != c["source_h0_sha256"]:
                raise ValueError("Bridge_original_h0_digest_changed")
    return True


def audit_run(run, *, root=ROOT):
    run, root = Path(run), Path(root)
    files, proposals = build_inputs(root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    entry = next((j for j in proposals if j["id"] == config["run"]["name"]), None)
    if entry is None or not typed_equal(config, tomllib.loads(files[entry["config"]].decode())):
        raise ValueError("Submitted_generalization_configuration_changed")
    values, _, receipt = verify_full_bundle(run, REQUIRED)
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path, data in files.items():
            if path == entry["config"] or path in {ASSET_PATH, ANCHOR_PATH}:
                if archive.read(path) != data:
                    raise ValueError("Actual_submitted_source_frozen_inputs_changed")
    asset = json.loads(files[ASSET_PATH])
    asset = {
        **asset,
        "cases": cases_for_part(asset, config["generalization"]["part"]),
        "part": config["generalization"]["part"],
    }
    if values["original_cohort.json"] != asset or values["config_snapshot.json"] != config:
        raise ValueError("Runtime_frozen_cohort_or_config_changed")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.planned_attempts(asset["cases"])
    actual_keys = [(a["phase"], a["case_id"], a["arm"]) for a in attempts]
    if actual_keys != [(a["phase"], a["case_id"], a["arm"]) for a in expected_attempts]:
        raise ValueError("Full_prespecified_condition_matrix_changed")
    pre = torch.load(run / "artifacts/captured_states.pt", map_location="cpu", weights_only=True)
    after = torch.load(run / "artifacts/applied_states.pt", map_location="cpu", weights_only=True)
    own = torch.load(run / "artifacts/states.pt", map_location="cpu", weights_only=True)
    posts = torch.load(run / "artifacts/frozen_posts.pt", map_location="cpu", weights_only=True)
    directions = torch.load(
        run / "artifacts/decoder_directions.pt", map_location="cpu", weights_only=True
    )
    sparse = {
        cid: {int(f): float(a) for f, a in v.items()}
        for cid, v in values["sparse_activations.json"].items()
    }
    expected_case_ids = {c["case_id"] for c in asset["cases"]}
    if (
        set(own) != expected_case_ids
        or set(posts) != expected_case_ids
        or set(sparse) != expected_case_ids
        or set(directions) != set(science.FEATURES)
    ):
        raise ValueError("Own_state_post_sparse_or_decoder_inventory_changed")
    source_anchors = torch.load(
        run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True
    )
    if not tensor_tree_equal(
        source_anchors,
        torch.load(io.BytesIO(files[ANCHOR_PATH]), map_location="cpu", weights_only=True),
    ):
        raise ValueError("Actual_source_anchors_differ_from_frozen_submitted_anchors")
    pinned_sae, pinned_receipt = science.load_pinned_sae()
    if not typed_equal(pinned_receipt, values["sae_checkpoint_receipt.json"]):
        raise ValueError("Actual_pinned_SAE_tensors_differ_from_CPU_checkpoint_rehash")
    for fid in science.FEATURES:
        if not torch.equal(directions[fid], pinned_sae.W_dec[:, fid].float().contiguous()):
            raise ValueError("Actual_decoder_direction_does_not_match_pinned_SAE")
    pinned_sae.W_enc = pinned_sae.W_enc.double()
    pinned_sae.b_enc = pinned_sae.b_enc.double()
    for cid in expected_case_ids:
        with torch.inference_mode():
            independently_encoded = science.encode_own(own[cid], cid, pinned_sae, source_anchors)
        if not typed_equal(independently_encoded, sparse[cid]):
            raise ValueError("CPU_pinned_checkpoint_own_coefficients_not_exact")
        recreated, geometry = science.make_posts(
            own[cid], sparse[cid], directions, source_anchors["RD_directions"]
        )
        if not tensor_tree_equal(recreated, posts[cid]) or not typed_equal(
            geometry, values["control_receipts.json"][cid]
        ):
            raise ValueError("Recipient_own_physical_delta_or_matched_geometry_changed")
    del pinned_sae
    lookup = {}
    for r in rows:
        k = r["condition_key"]
        cid, phase, arm = r["case_id"], r["phase"], r["arm"]
        source = next((c for c in asset["cases"] if c["case_id"] == cid), None)
        if (
            source is None
            or k != science.row_key(phase, cid, arm)
            or k in lookup
            or any(
                r[field] != source[field] for field in ("prompt", "correct_answer", "lure_answer")
            )
            or r["effective_generation_policy"] != science.POLICY
            or r["reasoning_tokens"] != 0
            or r["seed"] != 42
            or r["generation_attempts"] != 1
            or r["enable_thinking"] is not False
        ):
            raise ValueError("Response_case_policy_or_unique_key_changed")
        target = own[cid] if arm == "baseline" else posts[cid][arm]
        if (
            not torch.equal(pre[k], own[cid])
            or not torch.equal(after[k], target)
            or r["h0_sha256"] != tensor_digest(pre[k])
            or r["observed_post_sha256"] != tensor_digest(after[k])
            or r["actual_delta_sha256"] != tensor_digest(after[k].float() - pre[k].float())
            or r["actual_edit_l2"] != science.physical_norm(after[k].float() - pre[k].float())
        ):
            raise ValueError("Actual_applied_physical_state_or_norm_changed")
        valid = bool(
            strict_numeric_output(r["raw_text"])
            and not r["hit_max_tokens"]
            and r["thinking_protocol_ok"]
            and r["reasoning_tokens"] == 0
        )
        label = (
            strict_numeric_label(r["raw_text"], source["correct_answer"], source["lure_answer"])
            if valid
            else "truncated"
            if r["hit_max_tokens"]
            else "invalid"
        )
        if r["evaluation_label"] != label or r["valid_complete_answer"] != valid:
            raise ValueError("Whole_output_strict_label_changed")
        if r["generation_reused_noop"]:
            prior = lookup.get(r["reused_from_condition_key"])
            if (
                prior is None
                or prior["generation_reused_noop"]
                or r["actual_capture_calls_this_condition"] != 0
                or not torch.equal(after[prior["condition_key"]], after[k])
            ):
                raise ValueError("Reused_actual_condition_evidence_changed")
        elif (
            r["actual_capture_calls_this_condition"] != 1
            or r["prefill_capture_count"] != 1
            or r["applied_prefill_capture_count"] != 1
        ):
            raise ValueError("Actual_single_prefill_capture_required")
        lookup[k] = r
    if set(pre) != set(lookup) or set(after) != set(lookup):
        raise ValueError("All_actual_and_reused_tensor_keys_required")
    for attempt in attempts:
        k = science.row_key(attempt["phase"], attempt["case_id"], attempt["arm"])
        if attempt["status"] == "unavailable":
            if (
                k in lookup
                or values["control_receipts.json"][attempt["case_id"]][attempt["arm"]]["available"]
                is not False
            ):
                raise ValueError("Unavailable_control_must_be_preserved_without_generation")
        elif k not in lookup or attempt["status"] != (
            "noop_reused" if lookup[k]["generation_reused_noop"] else "completed"
        ):
            raise ValueError(
                "Every_planned_condition_requires_actual_or_explicit_unavailable_status"
            )
    for phase in PHASES:
        for c in asset["cases"]:
            cid = c["case_id"]
            for arm in ("baseline", "identity"):
                if phase == PHASES[1] and arm == "baseline":
                    continue  # Head precision may change its baseline choice.
                r = lookup[science.row_key(phase, cid, arm)]
                b = lookup[
                    science.row_key(phase if arm == "identity" else PHASES[0], cid, "baseline")
                ]
                if any(
                    r[f] != b[f]
                    for f in (
                        "raw_text",
                        "generated_token_ids",
                        "h0_sha256",
                        "observed_post_sha256",
                    )
                ):
                    raise ValueError("Identity_or_restoration_actual_output_changed")
    initial = asset["source_weight_snapshot"]
    expected_snapshots = [
        {"phase": PHASES[0], **initial},
        {"phase": PHASES[1], **initial},
        {"phase": PHASES[2], **initial},
    ]
    expected_snapshots[1].update(
        head_dtype="torch.float32",
        head_weight_sha256="24d99862f65081d67a8437e6b4a8631f48a07f056bb327a0777f0f4ab5a38bbf",
    )
    if values["phase_weight_snapshots.json"] != expected_snapshots:
        raise ValueError("Named_head_and_whole_trunk_precision_snapshots_changed")
    sae = values["sae_checkpoint_receipt.json"]
    if (
        sae.get("repo_id") != science.SAE_REPO
        or sae.get("revision") != science.SAE_REVISION
        or sae.get("file_sha256") != science.SAE_FILE_SHA
    ):
        raise ValueError("Pinned_SAE_checkpoint_receipt_changed")
    runtime = values["runtime.json"]
    if (
        runtime.get("model_id") != science.MODEL
        or runtime.get("layer_zero_based") != 55
        or runtime.get("model_training") is not False
        or runtime.get("source_weight_identity_passed") is not True
        or runtime.get("restoration", {}).get("passed") is not True
    ):
        raise ValueError("Actual_model_native_policy_weights_and_restoration_gates_required")
    source_bridge = True
    for c in asset["cases"]:
        if c["report_scope"] != "source_bridge":
            continue
        cid = c["case_id"]
        b = lookup[science.row_key(PHASES[0], cid, "baseline")]
        unit, _ = science.adaptive_feature_edit(
            own[cid],
            source_anchors["archived_coefficients"][cid],
            directions,
            science.FEATURES,
            1.0,
        )
        if (
            b["raw_text"] != c["source_raw_text"]
            or values["prompt_token_ids.json"][b["condition_key"]] != c["source_prompt_token_ids"]
            or not torch.equal(own[cid], source_anchors["states"][cid])
            or not torch.equal(unit.float() - own[cid].float(), source_anchors["unit_deltas"][cid])
        ):
            source_bridge = False
        new_unit, _ = science.canonical_unit(own[cid], sparse[cid], directions, science.FEATURES)
        new_delta, old_delta = (
            new_unit.float() - own[cid].float(),
            source_anchors["unit_deltas"][cid],
        )
        expected_difference = {
            "physical_delta_bit_exact": torch.equal(old_delta, new_delta),
            "different_coordinates": int((old_delta != new_delta).sum()),
            "difference_l2": science.physical_norm(new_delta - old_delta),
            "old_l2": science.physical_norm(old_delta),
            "new_l2": science.physical_norm(new_delta),
            "is_algorithm_continuity_not_replication_gate": True,
        }
        if not typed_equal(expected_difference, values["old_new_delta_comparison.json"][cid]):
            raise ValueError("Old_new_algorithm_delta_disagreement_record_changed")
    if any(
        lookup[science.row_key(phase, CASE_IDS[0], "full24")]["evaluation_label"] != "correct"
        for phase in PHASES[:2]
    ):
        raise ValueError("Canonical_known_cat_MAIN_smoke_must_correct_at_both_head_precisions")
    recounted = science.evaluate_summary(
        rows,
        attempts,
        asset,
        completed=True,
        identity=True,
        source_bridge=source_bridge,
        source_weights=True,
        restoration=True,
    )
    if (
        not source_bridge
        or not recounted["new_context_gate"]
        or not typed_equal(recounted, values["summary.json"])
        or values["progress.json"].get("stage") != "complete"
        or values["progress.json"].get("completed") != len(attempts)
    ):
        raise ValueError("Strict_scientific_recount_or_completion_failed")
    return {
        **recounted,
        "FULL_archive_sha256": receipt["archive_sha256"],
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run")
    args = parser.parse_args()
    if args.analyze_run:
        result = audit_run(args.analyze_run)
        atomic_json(Path(args.analyze_run) / "analysis.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return
    files, proposals = build_inputs()
    if args.prepare:
        for path, data in files.items():
            save_fixed(ROOT / path, data)
        proposal = {
            "version": 1,
            "jobs": proposals,
            "queue_writes": False,
            "GPU_execution": False,
            "scientific_role": science.ROLE,
            "new_context_unique_inputs": 12,
            "repeated_source_bridge_and_arithmetic_not_independent_cases": True,
        }
        save_fixed(ROOT / PROPOSAL_PATH, encoded(proposal))
    print(
        json.dumps(
            {
                "prepared": args.prepare,
                "files": list(files),
                "proposal_path": PROPOSAL_PATH,
                "jobs": [
                    {
                        "id": j["id"],
                        "n_inputs": j["expected_unique_inputs"],
                        "n_conditions": j["expected_condition_slots"],
                    }
                    for j in proposals
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
