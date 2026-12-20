"""Pure fixed decode-only transfer proposals and strict FULL trajectory audits."""

from __future__ import annotations

import argparse
import ast
import copy
import inspect
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_route_temporal_transfer as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts import prepare_targeted_fixed_bank_transfer_20261007 as recipients  # noqa: E402
from scripts import prepare_targeted_route_temporal_causal_20261007 as frozen  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_route_temporal_transfer.py"
SCRIPT_PATH = "scripts/prepare_targeted_route_temporal_transfer_20261007.py"
SOURCE_RUN = "results/runs/20261007-045355_research_20261007_route_temporal_668d6450198f"
SOURCE_CLOSURE = tuple(dict.fromkeys(
    (JOB_PATH, SCRIPT_PATH, *frozen.SOURCE_CLOSURE, *recipients.SOURCE_CLOSURE)))
SUPPORT_PINS = {
    frozen.JOB_PATH: "5db2aa0c44cba265960de1551b24fb85288211cb8acc89bbb45fd882366d2908",
    frozen.SCRIPT_PATH: "7f340ce4b8320b44b348c225511685a19f9aa9ffc5aa285d03db4c871c1afbcd",
    recipients.SCRIPT_PATH: "735a04afa84f3bb1a0b548af500eb6421ff7e72a895f29ea4dcd3a25b8dff915",
}
STATUS = "verified_FULL_posthoc_fixed_L55_K24_decode_only_transfer_diagnostic"
AUTHORITY_RULE = "fixed_decode_only_K24_active_DISC_trap_rescue_and_DISC_clean_preservation"
encoded, digest, core = frozen.encoded, frozen.digest, frozen.core
source_builder = frozen.source_builder
REQUIRED = frozen.REQUIRED
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"


def verify_support(root=ROOT):
    frozen.verify_support(root)
    for path, expected in SUPPORT_PINS.items():
        if core.file_sha(Path(root) / path) != expected:
            raise ValueError("Frozen_decode_or_explicit_recipient_adapter_changed")
    return True


def seal_authority(proof, template, rows, source_record):
    """New explicit posthoc authority; no CF/HELD/dose/feature re-selection."""
    if (proof.get("status") != "verified_FULL_fixed_K24_temporal_coverage_diagnostic"
            or proof.get("causal_protocol_gate") is not True
            or proof.get("transfer_authority_granted") is not False
            or not typed_equal(proof.get("n_planned_conditions"), 30)
            or not typed_equal(template.get("alpha"), 1.25)
            or not typed_equal(template.get("layer_zero_based"), 55)):
        raise ValueError("Actual_FULL_source_and_original_false_flag_required")
    cases = template["cases"]
    ids = {c["condition"]: c["case_id"] for c in cases}
    if set(ids) != {"trap", "clean", "counterfactual"} or len(cases) != 3:
        raise ValueError("Original_DISC_pair_source_required")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    trap, clean = (lookup[ids[c], "decode_only:K24"] for c in ("trap", "clean"))
    before_trap, before_clean = (lookup[ids[c], "baseline"] for c in ("trap", "clean"))
    if (before_trap["answer_label"] not in ("lure", "other")
            or before_clean["valid_complete_answer"] is not True
            or before_clean["answer_label"] != "correct"
            or trap["valid_complete_answer"] is not True or trap["answer_label"] != "correct"
            or type(trap.get("nonzero_edit_steps")) is not int or trap["nonzero_edit_steps"] <= 0
            or clean["valid_complete_answer"] is not True or clean["answer_label"] != "correct"):
        return None
    authority = {"schema_version": 1, "kind": "explicit_posthoc_decode_only_fixed_bank",
                 "selection_rule": AUTHORITY_RULE, "source_run": source_record,
                 "source_scientific_proof": proof, "source_original_transfer_flag": False,
                 "source_flag_modified": False, "layer_zero_based": 55, "alpha": 1.25,
                 "timing": "decode_only", "bank": copy.deepcopy(template["bank"]),
                 "fit_pair_ids": [cases[0]["pair_id"]],
                 "fit_semantic_groups": sorted({c["semantic_group"] for c in cases}),
                 "DISC_gate_case_ids": [ids["trap"], ids["clean"]],
                 "CF_HELD_math_used_for_selection": False,
                 "feature_strength_or_timing_search_in_transfer": False,
                 "bank_rankings_changed": False, "independent_final_test": False}
    authority["authority_sha256"] = digest(encoded(authority))
    return authority


def read_source(source_run=SOURCE_RUN, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = frozen.source_builder.planner.repository_run(source_run, root)
    if run != (root / SOURCE_RUN).resolve():
        raise ValueError("Exact_completed_temporal_source_only")
    verify_support(root)
    proof = frozen.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    template, anchors = frozen.load_inputs(config, root=root)
    values, hashes, receipt = verify_full_bundle(run, frozen.REQUIRED)
    record = {"run_directory": SOURCE_RUN, "archive_sha256": receipt["archive_sha256"],
              "config_sha256": core.file_sha(run / "config.toml"),
              "source_zip_sha256": core.file_sha(run / "source.zip"),
              "artifact_file_sha256": hashes, "scientific_proof_sha256": digest(encoded(proof))}
    authority = seal_authority(proof, template, values["response_ledger.json"], record)
    return template, anchors, authority


def recipient_groups(*, math_run, typepilot_runs, root=ROOT, plan=None, state=None):
    if math_run is None or len(typepilot_runs) != 3:
        raise ValueError("Prespecified_six_math_and_whole24_HELD_sources_required")
    groups = []
    math = recipients.math_source(math_run, root=root)
    held = recipients.held_source(typepilot_runs, root=root, plan=plan, state=state)
    if held is None:
        return []
    for scope, item in (("normal_math", math), ("whole_family_HELD_development", held)):
        record, cases, rows, h0s, heads = item
        groups.append((scope, record, sorted(cases, key=lambda c: c["case_id"]),
                       rows, h0s, heads))
    return groups


def recipe_asset(template, bank_anchors, authority, scope, record, cases, rows, h0s, heads,
                 index, *, root=ROOT):
    short = "math" if scope == "normal_math" else f"h{index:02}"
    name = science.PREFIX + authority["source_run"]["archive_sha256"][:12] + "_" + short
    ids = {c["case_id"] for c in cases}
    anchors = {**copy.deepcopy(bank_anchors),
               "h0_by_case": {cid: h0s[cid] for cid in sorted(ids)},
               "head_input_by_case": {cid: heads[cid] for cid in sorted(ids)},
               "bank_source_anchors": copy.deepcopy(bank_anchors)}
    asset = {**copy.deepcopy(template), "run_name": name, "evaluation_role": science.ROLE,
             "interpretation_limit": science.LIMIT, "cases": copy.deepcopy(cases),
             "source_template": copy.deepcopy(template), "bank_authority": authority,
             "source_baselines": {cid: rows[cid] for cid in sorted(ids)},
             "source_h0_sha256": {cid: tensor_digest(h0s[cid]) for cid in sorted(ids)},
             "source_head_sha256": {cid: tensor_digest(heads[cid]) for cid in sorted(ids)},
             "recipient_source": record, "recipient_scope": scope, "chunk_index": index,
             "recipient_model_proofs": recipients.recipient_model_proofs(record, root=root),
             "expected_baselines": len(cases), "expected_condition_slots": 6 * len(cases),
             "phases": list(science.PHASES), "source_reference_new_generations": 0,
             "recipient_outcomes_used_for_selection": False,
             "old_transfer_authority_flag_modified": False,
             "source_code_sha256": {p: core.file_sha(Path(root) / p) for p in SOURCE_CLOSURE}}
    return asset, anchors


def validate_asset(asset, anchors, *, root=ROOT):
    verify_support(root)
    template = asset["source_template"]
    frozen.validate_asset(template, anchors["bank_source_anchors"], root=root)
    authority = asset["bank_authority"]
    if (authority.get("kind") != "explicit_posthoc_decode_only_fixed_bank"
            or authority.get("selection_rule") != AUTHORITY_RULE
            or authority.get("source_original_transfer_flag") is not False
            or authority.get("source_flag_modified") is not False
            or authority.get("CF_HELD_math_used_for_selection") is not False
            or authority.get("feature_strength_or_timing_search_in_transfer") is not False
            or not typed_equal(authority.get("layer_zero_based"), 55)
            or not typed_equal(authority.get("alpha"), 1.25)
            or authority.get("timing") != "decode_only"
            or authority.get("bank_rankings_changed") is not False
            or authority.get("independent_final_test") is not False
            or digest(encoded({k: v for k, v in authority.items() if k != "authority_sha256"}))
            != authority.get("authority_sha256")):
        raise ValueError("Explicit_sealed_posthoc_DISC_only_authority_required")
    cases = asset["cases"]
    ids = {c["case_id"] for c in cases}
    if (not 0 < len(cases) <= 8 or len(ids) != len(cases)
            or not typed_equal(asset.get("expected_baselines"), len(cases))
            or not typed_equal(asset.get("expected_condition_slots"), 6 * len(cases))
            or asset.get("evaluation_role") != science.ROLE
            or not typed_equal(asset.get("alpha"), 1.25)
            or not typed_equal(asset.get("layer_zero_based"), 55)
            or asset.get("phases") != ["decode_only"]
            or asset.get("recipient_outcomes_used_for_selection") is not False
            or asset.get("old_transfer_authority_flag_modified") is not False
            or not typed_equal(asset["bank"], template["bank"])
            or not typed_equal(authority["bank"], template["bank"])
            or not typed_equal(asset["source_named_weight_snapshot"],
                               template["source_named_weight_snapshot"])
            or not typed_equal(asset["model_manifest"], template["model_manifest"])
            or not typed_equal(asset["sae_checkpoint_receipt"], template["sae_checkpoint_receipt"])
            or asset["encoder_protocol"] != template["encoder_protocol"]):
        raise ValueError("Frozen_own_K24_decode_only_bounded_recipient_recipe_required")
    if asset["recipient_scope"] not in ("normal_math", "whole_family_HELD_development"):
        raise ValueError("Prespecified_recipient_stratum_required")
    if asset["recipient_scope"] == "normal_math" and ids != set(recipients.MATH_IDS):
        raise ValueError("All_six_literal_math_controls_required")
    if asset["recipient_scope"] == "whole_family_HELD_development" and (
            any(c["semantic_group"] in authority["fit_semantic_groups"] for c in cases)
            or any(c["split"] not in ("internal_heldout_development", "safety_only")
                   for c in cases)):
        raise ValueError("Exclude_entire_fit_family_and_discovery_recipients")
    expected_keys = set(template_key for template_key in anchors["bank_source_anchors"])
    if set(anchors) != expected_keys | {"bank_source_anchors"}:
        raise ValueError("Exact_own_decoder_and_recipient_anchor_inventory_required")
    for key in expected_keys - {"h0_by_case", "head_input_by_case"}:
        if not tensor_tree_equal(anchors[key], anchors["bank_source_anchors"][key]):
            raise ValueError("Source_bank_decoder_RD_or_layer_changed")
    for key in ("h0_by_case", "head_input_by_case"):
        if set(anchors[key]) != ids:
            raise ValueError("Every_recipient_actual_native_anchor_required")
        for cid in ids:
            science.base.checked_vector(anchors[key][cid], torch.bfloat16)
            expected_sha = asset["source_h0_sha256" if key == "h0_by_case"
                                 else "source_head_sha256"][cid]
            if tensor_digest(anchors[key][cid]) != expected_sha:
                raise ValueError("Recipient_actual_native_anchor_SHA_changed")
    if set(asset["source_baselines"]) != ids:
        raise ValueError("Every_original_recipient_OFF_row_required")
    for cid in ids:
        row = asset["source_baselines"][cid]
        if (row.get("first_head_input_sha256") != asset["source_head_sha256"][cid]
                or not isinstance(row.get("first_head_logits"), dict)):
            raise ValueError("Actual_recipient_first_native_head_proof_required")
    if (set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE)
            or any(core.file_sha(Path(root) / p) != sha
                   for p, sha in asset["source_code_sha256"].items())):
        raise ValueError("Exact_frozen_transfer_source_closure_required")
    return asset, anchors


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = frozen.config_for(asset["source_template"], asset_path, raw, anchor_path, anchor_raw)
    config["run"] = {"name": asset["run_name"], "job": science.JOB}
    config["causal"].update(stage="posthoc_fixed_decode_only_transfer",
                            phases=["decode_only"], maximum_condition_slots=asset[
                                "expected_condition_slots"],
                            posthoc_authority_sha256=asset["bank_authority"]["authority_sha256"])
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def load_inputs(config, *, root=ROOT):
    """Runtime reads only sealed inputs/code/manifest, never past results or planners."""
    verify_support(root)
    p = config["provenance"]
    raw, pt = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if digest(raw) != p["cohort_sha256"] or digest(pt) != p["anchor_sha256"]:
        raise ValueError("Exact_sealed_transfer_input_bytes_required")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)
    if not typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_frozen_decode_only_transfer_config_required")
    return validate_asset(asset, anchors, root=root)


def verify_model_continuity(proof, asset):
    frozen.source_builder.base_builder.verify_source_model(proof, asset["source_asset"])
    fields = ("requested_revision", "config_sha256", "verified_snapshot_shards", "head_dtype",
              "model_class", "processor_class", "tokenizer_class", "chat_template_sha256")
    if not asset["recipient_model_proofs"] or any(
            any(not typed_equal(proof.get(k), previous.get(k)) for k in fields)
            for previous in asset["recipient_model_proofs"]):
        raise ValueError("Current_and_historical_recipient_pinned_file_proofs_required")
    return True


verify_baseline, verify_identity = frozen.verify_baseline, frozen.verify_identity


def verify_unmodified_prefill(row, events, tensors, baseline, baseline_events, baseline_tensors):
    """Decode-only starts from the exact untouched native prefill/first-token prefix."""
    if (not tensors or not baseline_tensors
            or not tensor_tree_equal(tensors[0], baseline_tensors[0])
            or not typed_equal(row["prompt_token_ids"], baseline["prompt_token_ids"])
            or not typed_equal(row["generated_token_ids"][0], baseline["generated_token_ids"][0])
            or not typed_equal(events[0]["input_token_ids"],
                               baseline_events[0]["input_token_ids"])):
        raise ValueError("Decode_only_actual_native_prefill_head_first_token_changed")
    if len(tensors) > 1 and len(baseline_tensors) > 1 and (
            not torch.equal(tensors[1]["h0"], baseline_tensors[1]["h0"])
            or not typed_equal(events[1]["input_token_ids"],
                               baseline_events[1]["input_token_ids"])):
        raise ValueError("Decode_only_first_actual_decode_own_input_state_changed")
    return True


def build_inputs(*, source_run=SOURCE_RUN, math_run=recipients.DEFAULT_MATH_RUN,
                 typepilot_runs=(), root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    if not (root / source_run / "artifacts.zip").is_file():
        return {}, [], {"status": "waiting_actual_FULL_decode_only_source"}
    template, source_anchors, authority = read_source(
        source_run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if authority is None:
        return {}, [], {"status": "no_qualifying_DISC_decode_only_rescue", "new_jobs": 0}
    groups = recipient_groups(math_run=math_run, typepilot_runs=typepilot_runs,
                              root=root, plan=plan, state=state)
    if not groups:
        return {}, [], {"status": "waiting_complete_recipient_FULL_sources"}
    files, jobs = {}, []
    for scope, record, cases, rows, h0s, heads in groups:
        if {c["semantic_group"] for c in cases} & set(authority["fit_semantic_groups"]):
            raise ValueError("No_DISC_family_recipients_allowed")
        for index, start in enumerate(range(0, len(cases), 8), 1):
            selected = cases[start:start + 8]
            asset, anchors = recipe_asset(template, source_anchors, authority, scope, record,
                                          selected, rows, h0s, heads, index, root=root)
            validate_asset(asset, anchors, root=root)
            raw = encoded(asset)
            asset_path = "experiments/assets/" + asset["run_name"] + ".json"
            anchor_path = "experiments/assets/" + asset["run_name"] + ".pt"
            pt = io.BytesIO()
            torch.save(anchors, pt)
            anchor_raw = pt.getvalue()
            if (root / anchor_path).exists():
                previous = (root / anchor_path).read_bytes()
                if not tensor_tree_equal(torch.load(io.BytesIO(previous), map_location="cpu",
                                                    weights_only=True), anchors):
                    raise ValueError("Existing_same_name_anchors_immutable")
                anchor_raw = previous
            config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
            config_path = "experiments/configs/" + asset["run_name"] + ".toml"
            files.update({asset_path: raw, anchor_path: anchor_raw,
                          config_path: render_toml(config).encode()})
            entry = job(asset["run_name"], config_path, science.LIMIT, timeout=3600)
            entry.update(depends_on=[], max_attempts=1, min_remaining_seconds=1200,
                         evaluation_role=science.ROLE, layer_zero_based=55,
                         expected_unique_inputs=len(selected),
                         expected_condition_slots=6 * len(selected),
                         source_full_preconditions_validated_at_prepare=True,
                         posthoc_bank_authority_sha256=authority["authority_sha256"],
                         recipient_scope=scope, feature_selection_allowed=False,
                         analysis=[{"argv": [CPU_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}",
                                              "--queue", "experiments/queues/"
                                              "targeted_validation_20261007.json",
                                              "--state", "/home/jdj98/mindscopex_supervision/"
                                              "targeted_validation_20261007/state.json"],
                                    "timeout_seconds": 900}])
            jobs.append(entry)
    if len(jobs) != 4 or sum(j["expected_condition_slots"] for j in jobs) != 180:
        raise ValueError("Prespecified_24_HELD_plus_six_math_180_slots_required")
    for path, raw in files.items():
        if (root / path).exists() and (root / path).read_bytes() != raw:
            raise ValueError("Existing_proposal_inputs_immutable")
    return files, jobs, {"status": "sealed_posthoc_fixed_decode_transfer_proposal",
                         "proposals": 4, "planned_conditions": 180,
                         "source_original_transfer_flag": False, "GPU_calls": 0}


def verify_source_link(asset, anchors, *, root=ROOT, checkpoint=None, plan=None, state=None):
    template, source_anchors, authority = read_source(
        asset["bank_authority"]["source_run"]["run_directory"], root=root,
        checkpoint=checkpoint, plan=plan, state=state)
    record = asset["recipient_source"]
    if asset["recipient_scope"] == "normal_math":
        item = recipients.math_source(record["run_directory"], root=root)
    else:
        item = recipients.held_source([r["run_directory"] for r in record["source_runs"]],
                                      root=root, plan=plan, state=state)
    if item is None or authority is None:
        raise ValueError("Actual_science_FULL_source_and_recipients_required")
    current_record, cases, rows, h0s, heads = item
    ordered = sorted(cases, key=lambda c: c["case_id"])
    start = (asset["chunk_index"] - 1) * 8
    expected, current = recipe_asset(template, source_anchors, authority, asset["recipient_scope"],
                                     current_record, ordered[start:start + 8], rows, h0s, heads,
                                     asset["chunk_index"], root=root)
    if not typed_equal(expected, asset) or not tensor_tree_equal(current, anchors):
        raise ValueError("Every_exact_reaudited_source_recipe_anchor_required")
    return True


class _AuditCounts(ast.NodeTransformer):
    def visit_Constant(self, node):
        replacements = {30: "expected_slots", 3: "n_inputs", 27: "expected_slots-n_inputs"}
        if type(node.value) is int and node.value in replacements:
            return ast.copy_location(ast.parse(replacements[node.value], mode="eval").body, node)
        if node.value == "verified_FULL_fixed_K24_temporal_coverage_diagnostic":
            return ast.copy_location(ast.Constant(value=STATUS), node)
        return node


def _bind_audit():
    tree = _AuditCounts().visit(ast.parse(inspect.getsource(frozen.audit_run)))
    body = tree.body[0].body
    for index, node in enumerate(body):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(
                node.value.func, ast.Name) and node.value.func.id == "load_inputs":
            body[index + 1:index + 1] = ast.parse(
                "n_inputs=len(asset['cases']); expected_slots=6*n_inputs").body
            break
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "marker"
                                                for t in node.targets):
            node.value = ast.parse(
                "f'DONE route decode transfer: {expected_slots}/{expected_slots} ' "
                "'actual generations; ' "
                "f\"{summary['forward_calls']} native forwards\"", mode="eval").body
    namespace = {**vars(frozen), "science": science, "ROOT": ROOT, "REQUIRED": REQUIRED,
                 "load_inputs": load_inputs, "verify_source_link": verify_source_link,
                 "verify_baseline": verify_baseline, "verify_identity": verify_identity}
    # The immutable auditor's tensor, numeric, actual cache-chain, raw score,
    # role projection and restoration checks remain the same; only inventory/counts,
    # source boundary and this driver's exact DONE contract are explicitly rebound.
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    return namespace["audit_run"]


_AUDIT = _bind_audit()


def recipient_statistics(rows, cases):
    """Descriptive type/lineage denominators, never used to select a recipient or bank."""
    baseline = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    groups = []
    for primary in sorted({c["primary_type"] for c in cases}):
        selected = [c for c in cases if c["primary_type"] == primary]
        ids = {c["case_id"] for c in selected}
        for arm in sorted({r["arm"] for r in rows} - {"baseline", "identity"}):
            own_rows = [r for r in rows if r["case_id"] in ids and r["arm"] == arm]
            correct_before = sum(baseline[cid]["answer_label"] == "correct"
                                 and baseline[cid]["valid_complete_answer"] for cid in ids)
            after_correct = sum(r["answer_label"] == "correct" and r["valid_complete_answer"]
                                for r in own_rows)
            groups.append({
                "primary_type": primary, "arm": arm, "inputs": len(ids),
                "semantic_groups": sorted({c["semantic_group"] for c in selected}),
                "semantic_group_count": len({c["semantic_group"] for c in selected}),
                "condition_counts": {condition: sum(c["condition"] == condition for c in selected)
                                     for condition in sorted({c["condition"] for c in selected})},
                "baseline_correct": correct_before, "after_correct": after_correct,
                "baseline_designated_foil": sum(baseline[cid]["answer_label"] == "lure"
                                                 for cid in ids),
                "baseline_OTHER": sum(baseline[cid]["answer_label"] == "other" for cid in ids),
                "baseline_invalid_or_truncated": sum(
                    baseline[cid]["valid_complete_answer"] is not True for cid in ids),
                "after_invalid_or_truncated": sum(
                    r["valid_complete_answer"] is not True for r in own_rows),
                "active_wrong_complete_to_correct": sum(
                    baseline[r["case_id"]]["valid_complete_answer"]
                    and baseline[r["case_id"]]["answer_label"] in {"lure", "other"}
                    and r["nonzero_edit_steps"] > 0 and r["valid_complete_answer"]
                    and r["answer_label"] == "correct" for r in own_rows),
                "correct_to_noncorrect": sum(
                    baseline[r["case_id"]]["answer_label"] == "correct"
                    and baseline[r["case_id"]]["valid_complete_answer"]
                    and not (r["answer_label"] == "correct" and r["valid_complete_answer"])
                    for r in own_rows),
                "physical_noop_trajectory_inputs": sum(
                    r["nonzero_edit_steps"] == 0 for r in own_rows),
            })
    return groups


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    result = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if result["job"] != science.JOB or result["status"] != STATUS:
        raise ValueError("Own_transfer_FULL_audit_identity_required")
    config = tomllib.loads((Path(run_dir) / "config.toml").read_text(encoding="utf8"))
    asset, _ = load_inputs(config, root=root)
    proof = json.loads((Path(run_dir) / "artifacts/model_proof.json").read_bytes())
    verify_model_continuity(proof, asset)
    rows = json.loads((Path(run_dir) / "artifacts/response_ledger.json").read_bytes())
    ledgers = json.loads((Path(run_dir) / "artifacts/trajectory_ledger.json").read_bytes())
    states = torch.load(Path(run_dir) / "artifacts/trajectory_states.pt", map_location="cpu",
                        weights_only=True)
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    for row in rows:
        if row["arm"] == "baseline":
            continue
        baseline = lookup[row["case_id"], "baseline"]
        key, baseline_key = row["condition_key"], baseline["condition_key"]
        verify_unmodified_prefill(row, ledgers[key], states[key], baseline,
                                  ledgers[baseline_key], states[baseline_key])
    result.update(recipient_scope=asset["recipient_scope"],
                  posthoc_bank_authority=asset["bank_authority"],
                  historical_recipient_named_snapshot_claimed=False,
                  recipient_outcomes_used_for_selection=False,
                  independent_final_validation=False, new_feature_fit_performed=False,
                  recipient_type_strata=recipient_statistics(rows, asset["cases"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default=SOURCE_RUN)
    parser.add_argument("--math-run", default=recipients.DEFAULT_MATH_RUN)
    parser.add_argument("--typepilot-runs", nargs="*", default=[])
    parser.add_argument("--checkpoint")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit-run", type=Path)
    group.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run, checkpoint=args.checkpoint,
                           plan=plan, state=state)
        if args.analyze_run:
            atomic_json(args.analyze_run / "analysis.json", result)
    else:
        files, jobs, status = build_inputs(source_run=args.source_run, math_run=args.math_run,
                                          typepilot_runs=args.typepilot_runs,
                                          checkpoint=args.checkpoint, plan=plan, state=state)
        if args.prepare:
            for path, raw in files.items():
                save_fixed(ROOT / path, raw)
        result = {**status, "new_jobs": jobs, "applied": False,
                  "proposed_files": {p: {"sha256": digest(raw), "bytes": len(raw)}
                                     for p, raw in files.items()}}
        if args.proposal_path:
            if not args.prepare:
                parser.error("--proposal-path requires --prepare")
            save_fixed(args.proposal_path, encoded(result))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
