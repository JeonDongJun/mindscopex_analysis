"""Prepare ALL prespecified frozen width banks on the already-observed corpus.

Pure build_inputs performs local evidence checks only. Pending source layers are
explicitly skipped, never read as partial results. Only --apply appends a queue.
No source or target answer success is used to select layers, banks, or doses.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_controls,
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.sae_type_intervention import (  # noqa: E402
    additional_case_inputs,
    cohort_cases,
)
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_candidate_width_20261006 as width  # noqa: E402
from scripts import append_greedy_hagendorff_transfer_20261006 as source  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    json_bytes,
    save_fixed,
    sha256,
    verified_payloads,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    COHORT_PATH,
    append_only,
    frozen_cohort,
    remote_config,
    render_toml,
)
from scripts.append_greedy_layer_transfer_20261006 import FRESH_SHA256  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

LAYERS = (47, 55, 31, 39, 63)
SOURCE_IDS = {layer: f"research_20261006_greedy_candidate_width_l{layer}" for layer in LAYERS}
PREFIX = "research_20261006_greedy_width_reused_transfer"
ROLE = "exploratory_reused_synthetic_transfer_from_development"
FRACTIONS = (0.5, 1.0)
RANDOM_SEEDS = (19101, 19102, 19103)
REQUIRED = (
    *source.SOURCE_FILES, "original_cohort.json", "cohort.json", "feature_bank_source.json",
    "random_active_audit.json", "sparse_activations.json", "prompt_token_ids.json",
)
LIMITATION = (
    "All five prespecified layer width banks and every supported source selection are evaluated, "
    "not source winners or a target-informed rerank. This synthetic42 corpus has already been "
    "observed: reused exploratory transfer, not a new independent final test. Its twelve paired "
    "semantic families plus same-family counterfactuals are not42 independent mechanisms. "
    "Source positive ranks remain based only on the original development contrast. L47/L55 "
    "discovery and width sources use legacy SYSTEM; every target uses MAIN SYSTEM, so their "
    "transfer also changes that instruction. Wider banks change edit norm and composition. "
    "All42 cases, already-correct cases, no-ops, invalid outputs and unavailable matched-active "
    "controls remain visible. No universal four-type or best-layer claim is authorized."
)


def case_inventory(cohort, *, additional=False):
    cases, metadata = cohort_cases(cohort)
    for case in numeric_controls():
        cases.append(case)
        metadata[case.case_id] = {
            "pair_id": "", "target_type": "numeric_control", "semantic_group": case.case_id,
            "split": "control", "condition": case.condition, "dataset": "numeric_control",
            "known_development": False,
        }
    if additional:
        extra, tags = additional_case_inputs(cohort, existing_ids=metadata)
        cases.extend(extra)
        metadata.update(tags)
    if len(cases) != len({case.case_id for case in cases}):
        raise ValueError("Frozen inventory contains duplicate case IDs")
    return {case.case_id: case for case in cases}, metadata


def validate_matrix(values, config, bank, *, cases, metadata):
    """Validate every required main/direction arm and all unavailable RA receipts."""
    baselines, rows = values["baselines.json"], values["responses.json"]
    n, layer = len(cases), config["model"]["layer"]
    source.source_identity_gate(
        values, values["_receipt"], config, layer=layer, name=config["run"]["name"],
    )
    summary, runtime = values["summary.json"], values["runtime.json"]
    if (summary.get("n_cases") != n or len(baselines) != n
            or {row["case_id"] for row in baselines} != set(cases)
            or summary.get("selection_mode") != "frozen_confirmation"
            or values["selected_features.json"] != bank["selections"]
            or summary.get("selections") != bank["selections"]
            or values["feature_bank_source.json"] != {
                "path": config["sae"]["feature_bank_path"], "bank": bank,
            }
            or runtime.get("token_site") != "last"):
        raise ValueError("Frozen inventory/bank/selection mode differs from actual run")
    sparse, tokens = values["sparse_activations.json"], values["prompt_token_ids.json"]
    if set(sparse) != set(cases) or set(tokens) != set(cases):
        raise ValueError("Every frozen input token/state inventory is required")
    originals = {row["case_id"]: row for row in baselines}
    for row in baselines + rows:
        case_id = row.get("case_id")
        if case_id not in cases:
            raise ValueError("Unknown response case")
        case, tags = cases[case_id], metadata[case_id]
        if (any(row.get(key) != getattr(case, key) for key in
                ("prompt", "correct_answer", "lure_answer"))
                or row.get("family") != case.family
                or any(row.get(key) != tags[key] for key in
                       ("target_type", "semantic_group", "split", "condition", "dataset"))
                or row.get("evaluation_role") != config["probe"]["evaluation_role"]
                or row.get("mode") != "non_thinking"
                or row.get("effective_generation_policy") != runtime["effective_generation_policy"]
                or type(row.get("hit_max_tokens")) is not bool
                or type(row.get("thinking_protocol_ok")) is not bool
                or type(row.get("valid_complete_answer")) is not bool
                or not source.integer(row.get("output_tokens")) or row["output_tokens"] > 64
                or not source.integer(row.get("generation_attempts"), 1)
                or row["generation_attempts"] != 1
                or not isinstance(tokens[case_id], list) or not tokens[case_id]
                or any(not source.integer(token) for token in tokens[case_id])
                or row.get("input_tokens") != len(tokens[case_id])):
            raise ValueError("Response prompt/labels/protocol/seed/budget differs from frozen case")
        label = ("truncated" if row["hit_max_tokens"] else "invalid"
                 if not strict_numeric_output(row["raw_text"]) else strict_numeric_label(
                     row["raw_text"], case.correct_answer, case.lure_answer))
        if row.get("answer_label") != label:
            raise ValueError("Stored label disagrees with strict whole raw answer")
        expected_complete = not row["hit_max_tokens"] and strict_numeric_output(row["raw_text"])
        if row["valid_complete_answer"] != expected_complete:
            raise ValueError("Stored completion disagrees with actual raw output")
    selections, fractions = bank["selections"], config["sae"]["fractions"]
    random_seeds = config["sae"]["random_seeds"]
    required = {(cid, "identity", "self", 0.0) for cid in cases}
    required |= {
        (cid, name, arm, fraction)
        for cid in cases for name in selections for fraction in fractions
        for arm in ["suppress", *[f"random_direction_{seed}" for seed in random_seeds]]
    }
    actual, main = {}, {}
    for row in rows:
        key = (row["case_id"], row.get("source_type"), row.get("arm"), row.get("fraction"))
        is_ra = key[2] in {f"random_active_{seed}" for seed in random_seeds}
        if (key in actual or key not in required and not (
                is_ra and key[1] in selections and key[3] in fractions)
                or not source.finite(row.get("edit_l2")) or not source.finite(key[3])
                or type(row.get("generation_reused_noop")) is not bool
                or not source.integer(row.get("prefill_patch_count"))
                or not isinstance(row.get("active_features"), list)
                or not source.integer(row.get("active_feature_count"))
                or row["active_feature_count"] != len(row["active_features"])
                or row.get("baseline_label") != originals[key[0]]["answer_label"]):
            raise ValueError("Unknown/duplicate edited arm or malformed edit receipt")
        actual[key] = row
        active_ids = []
        for active in row["active_features"]:
            fid = active.get("feature_id")
            own = sparse[key[0]].get(str(fid), 0)
            if (not source.integer(fid) or fid >= 81920 or not source.finite(own) or own <= 0
                    or active.get("activation") != own or not source.finite(active.get("removed"))
                    or not 0 < active["removed"] <= own or "added" in active):
                raise ValueError("Edit does not subtract the recipient's own positive coefficient")
            active_ids.append(fid)
        if len(set(active_ids)) != len(active_ids):
            raise ValueError("Edited feature IDs duplicated")
        if key[2] == "suppress":
            members = {member["feature_id"] for member in selections[key[1]]["members"]}
            positive = sorted(fid for fid in members if sparse[key[0]].get(str(fid), 0) > 0)
            if active_ids != positive or any(
                item["removed"] != item["activation"] * key[3] for item in row["active_features"]
            ):
                raise ValueError("Main arm must use all fixed-bank recipient-positive features")
            main[(key[0], key[1], key[3])] = row
        elif key[2] == "self" or key[2].startswith("random_direction_"):
            if active_ids:
                raise ValueError("Identity/direction comparison falsely records SAE features")
            if key[2] == "self" and row["edit_l2"] != 0:
                raise ValueError("Identity comparison claims a nonzero edit")
        elif set(active_ids) & {
            member["feature_id"] for member in selections[key[1]]["members"]
        }:
            raise ValueError("Matched random-active edit overlaps frozen bank")
        if row["generation_reused_noop"]:
            if (row["prefill_patch_count"] != 0 or row["edit_l2"] != 0
                    or row["raw_text"] != originals[key[0]]["raw_text"]):
                raise ValueError("Cached no-op is not exact original output")
        elif row["prefill_patch_count"] != 1:
            raise ValueError("Generated intervention must patch one prefill position")
    if not required.issubset(actual):
        raise ValueError("Missing identity/main/random-direction arm")
    for key, row in actual.items():
        if key[2].startswith("random_direction_"):
            target = main[(key[0], key[1], key[3])]
            if abs(row["edit_l2"] - target["edit_l2"]) > max(
                0.03 * target["edit_l2"], 1e-5
            ) + 1e-8:
                raise ValueError("Random direction is not realized-norm matched")
    audits, keys, matched = values["random_active_audit.json"], set(), 0
    for audit in audits:
        key = (audit.get("case_id"), audit.get("source_type"),
               audit.get("fraction"), audit.get("seed"))
        if (key in keys or key[0] not in cases or key[1] not in selections
                or key[2] not in fractions or key[3] not in random_seeds
                or type(audit.get("matched")) is not bool):
            raise ValueError("Foreign/duplicate matched-active attempt receipt")
        keys.add(key)
        row = actual.get((key[0], key[1], f"random_active_{key[3]}", key[2]))
        if audit["matched"] is not (row is not None):
            raise ValueError("Matched-active receipt disagrees with row availability")
        if row is not None:
            control = row.get("control_metadata", {})
            recorded = {k: v for k, v in audit.items()
                        if k not in {"case_id", "source_type", "fraction", "seed"}}
            target = main[key[:2] + (key[2],)]
            if (control != recorded or row["active_features"] != control.get("active_features")
                    or row["edit_l2"] != control.get("edit_l2")
                    or abs(row["edit_l2"] - target["edit_l2"])
                    > max(0.03 * target["edit_l2"], 1e-5) + 1e-8
                    or target["edit_l2"] > 1e-12
                    and row["active_feature_count"] != target["active_feature_count"]):
                raise ValueError("Available random-active control is not count/norm matched")
            matched += 1
    wanted = {(cid, name, fraction, seed) for cid in cases for name in selections
              for fraction in fractions for seed in random_seeds}
    if keys != wanted:
        raise ValueError("Missing matched or unavailable random-active receipt")
    reused = sum(row["generation_reused_noop"] for row in rows)
    if (summary.get("n_noop_reused") != reused
            or summary.get("n_generated_interventions") != len(rows) - reused):
        raise ValueError("Generated/no-op denominator differs from actual rows")
    return {"cases": n, "main_case_arms": len(main), "random_active_attempts": len(keys),
            "random_active_matched": matched, "random_active_unavailable": len(keys) - matched,
            "n_noop_reused": reused, "n_generated_interventions": len(rows) - reused}


def verified_width_source(root, layer, plan, state):
    """Reconstruct original ranks, then verify the complete width run and all banks."""
    name = SOURCE_IDS[layer]
    entry = next((item for item in plan["jobs"] if item["id"] == name), None)
    prior = state.get("jobs", {}).get(name, {})
    if entry is None or prior.get("status") != "succeeded":
        raise width.legacy.SourceUnavailable("prespecified_width_source_not_succeeded")
    if prior.get("fingerprint") != fingerprint(entry):
        raise ValueError("Width source definition fingerprint changed")
    source_config, ranks, rank_proof = width.verified_source(root, layer, plan, state)
    selections, skipped = width.prefix_selections(ranks)
    bank_path = f"experiments/assets/greedy_20261006_width_l{layer}_bank.json"
    rank_path = f"experiments/assets/greedy_20261006_width_l{layer}_full_rank.json"
    bank_bytes, rank_bytes = (root / bank_path).read_bytes(), (root / rank_path).read_bytes()
    bank, full_rank = json.loads(bank_bytes), json.loads(rank_bytes)
    expected_bank = {
        "model_id": source.MODEL, "layer": layer, "sae_repo_id": source.SAE_REPO,
        "evaluation_role": width.ROLE, "selections": selections, "source_provenance": rank_proof,
        "prefixes_prespecified": list(width.PREFIXES), "all_positive_prespecified": True,
        "all_positive_not_prefix_fallback": True, "independent_final_test": False,
    }
    expected_rank = {
        "evaluation_role": width.ROLE, "source_provenance": rank_proof, "ranks": ranks,
        "unsupported_prefixes": [row for row in skipped if "requested_prefix" in row],
        "skipped_candidate_rules": skipped, "all_positive_prespecified": True,
        "interpretation_limit": width.LIMITATION,
    }
    if (not source.typed_equal(bank, expected_bank)
            or not source.typed_equal(full_rank, expected_rank)):
        raise ValueError("Width full bank/rank differs from replayed original positive rank")
    run = source.run_directory(root, prior.get("run_dir"))
    config_bytes = (run / "config.toml").read_bytes()
    if config_bytes != (root / entry["config"]).read_bytes():
        raise ValueError("Submitted width source configuration bytes changed")
    config = tomllib.loads(config_bytes.decode())
    if (config["sae"].get("feature_bank_path") != bank_path
            or config["generation"] != source_config["generation"]
            or config["model"] != source_config["model"]
            or config["probe"].get("evaluation_role") != width.ROLE
            or config["probe"].get("case_selection_path")
            or config["probe"].get("additional_cases_path")
            or config["probe"].get("include_transfer_probes") is not False
            or config["probe"].get("include_numeric_controls") is not True
            or config["probe"].get("evaluate_discovery") is not True
            or config["sae"].get("fractions") != list(FRACTIONS)
            or config["sae"].get("random_seeds") != list(RANDOM_SEEDS)
            or config["provenance"].get("feature_bank_sha256") != sha256(bank_bytes)
            or config["provenance"].get("source_full_rank_sha256") != sha256(rank_bytes)):
        raise ValueError("Width source inventory/SYSTEM/doses/bank hash changed")
    validated = validate_provenance_assets(config, root)
    values, hashes, receipt = verified_payloads(run, REQUIRED)
    with zipfile.ZipFile(run / "source.zip") as archive:
        for item in validated.values():
            path = Path(item["path"])
            if not path.is_relative_to(root) or sha256(
                archive.read(path.relative_to(root).as_posix())
            ) != item["sha256"]:
                raise ValueError("Width submitted source archive frozen asset changed")
        if archive.read(bank_path) != bank_bytes or archive.read(rank_path) != rank_bytes:
            raise ValueError("Width submitted full bank/rank differs from local source")
    cohort = width.discovery.frozen_cohort(root)
    expected_cohort = {**copy.deepcopy(cohort), "evaluation_role": width.ROLE}
    if values["original_cohort.json"] != cohort or values["cohort.json"] != expected_cohort:
        raise ValueError("Width source must retain every original source pair")
    cases, tags = case_inventory(cohort)
    values["_receipt"] = receipt
    audit = validate_matrix(values, config, bank, cases=cases, metadata=tags)
    if audit["cases"] != 66:
        raise ValueError("Width source must retain all66 original development cases")
    proof = {
        "source_job_id": name, "source_job_fingerprint": prior["fingerprint"],
        "source_run_directory": run.relative_to(root).as_posix(),
        "source_archive_sha256": receipt["archive_sha256"],
        "source_submitted_archive_sha256": sha256((run / "source.zip").read_bytes()),
        "source_config_sha256": sha256(config_bytes),
        "source_bank_path": bank_path, "source_bank_sha256": sha256(bank_bytes),
        "source_selected_features_sha256": hashes["selected_features.json"],
        "source_rank_path": rank_path, "source_rank_sha256": sha256(rank_bytes),
        "original_positive_rank_replayed": True, "all_source_selections_retained": True,
        "source_system_prompt": config["generation"]["system_prompt"],
        "source_target_system_prompt_identical": config["generation"]["system_prompt"] == SYSTEM,
        "source_discovery_job_id": width.SOURCE_IDS[layer],
    }
    return bank, proof


def build_inputs(root, plan, state):
    """Pure proposals: source outcomes and target results never enter selection."""
    root = Path(root).resolve()
    _, target_sha = frozen_cohort(root)
    if target_sha != FRESH_SHA256:
        raise ValueError("Reused42 frozen corpus checksum changed")
    files, additions, skipped = {}, [], []
    for layer in LAYERS:
        try:
            bank, origin = verified_width_source(root, layer, plan, state)
        except width.legacy.SourceUnavailable as error:
            skipped.append({"layer": layer, "source_job_id": SOURCE_IDS[layer],
                            "reason": str(error)})
            continue
        bank_path = f"experiments/assets/greedy_20261006_width_reused_l{layer}_bank.json"
        target_bank = copy.deepcopy(bank)
        target_bank.update(evaluation_role=ROLE, source_provenance=copy.deepcopy(origin),
                           feature_selection_allowed=False, feature_reranking_allowed=False,
                           evaluation_is_reused_benchmark=True, selection_note=LIMITATION)
        files[bank_path] = json_bytes(target_bank)
        name = f"{PREFIX}_l{layer}"
        provenance = {
            **origin, "cohort_path": COHORT_PATH, "cohort_sha256": target_sha,
            "additional_cases_path": COHORT_PATH, "additional_cases_sha256": target_sha,
            "feature_bank_path": bank_path, "feature_bank_sha256": sha256(files[bank_path]),
            "evaluation_role": ROLE, "feature_selection_allowed": False,
            "feature_reranking_allowed": False, "fresh_outcomes_read_for_selection": False,
            "posthoc_case_selection_allowed": False, "outcome_based_bank_selection_allowed": False,
            "outcome_based_layer_selection_allowed": False,
            "outcome_based_dose_selection_allowed": False, "all_source_selections_retained": True,
            "prespecified_layers": list(LAYERS), "target_already_observed": True,
            "evaluation_is_reused_benchmark": True, "independent_generalization": False,
            "independent_final_test": False, "type_universal_claim": False,
            "layer_optimum_claim": False, "interpretation_limit": LIMITATION,
        }
        config = {
            "run": {"name": name, "job": "sae_type_intervention"},
            "model": {"id": source.MODEL, "layer": layer, "dtype": "auto", "device_map": "auto"},
            "sae": {"repo_id": source.SAE_REPO, "operation": "suppress",
                    "feature_bank_path": bank_path, "fractions": list(FRACTIONS),
                    "encode_batch_size": 32, "random_seeds": list(RANDOM_SEEDS),
                    "random_match_attempts": 64},
            "generation": {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                           "system_prompt": SYSTEM, "max_new_tokens": 64},
            "probe": {"cohort_path": COHORT_PATH, "additional_cases_path": COHORT_PATH,
                      "include_numeric_controls": True, "include_transfer_probes": False,
                      "evaluate_discovery": False, "discovery_requires_behavior": False,
                      "token_site": "last", "evaluation_role": ROLE},
            "provenance": provenance, **remote_config(),
        }
        path = "experiments/configs/" + name + ".toml"
        files[path] = render_toml(config).encode()
        entry = job(name, path, LIMITATION, timeout=3600, dependencies=[SOURCE_IDS[layer]])
        entry["analysis"].insert(0, {
            "argv": ["{python}", "scripts/append_greedy_width_transfer_20261006.py",
                     "--audit-run", "{run_dir}"], "timeout_seconds": 240,
        })
        entry.update(evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
                     expected_total_cases=42, expected_pair_cases=24,
                     expected_counterfactual_cases=12, expected_arithmetic_cases=6,
                     expected_main_case_arms=42 * 2 * len(bank["selections"]),
                     expected_banks=len(bank["selections"]), all_source_selections_retained=True,
                     prespecified_layers=list(LAYERS), feature_selection_allowed=False,
                     evaluation_is_reused_benchmark=True, independent_generalization=False,
                     independent_final_test=False)
        additions.append(entry)
    return files, additions, skipped


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    plan = plan if plan is not None else json.loads((root / width.newer.QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / width.newer.STATE_PATH).read_bytes())
    config_bytes = (run_dir / "config.toml").read_bytes()
    config = tomllib.loads(config_bytes.decode())
    layer = config.get("model", {}).get("layer")
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("Unknown prespecified width transfer layer")
    files, jobs, _ = build_inputs(root, plan, state)
    entry = next((item for item in jobs if item["id"] == config.get("run", {}).get("name")), None)
    if entry is None or config_bytes != files[entry["config"]]:
        raise ValueError("Submitted transfer recipe changed or its source is unavailable")
    validated = validate_provenance_assets(config, root)
    bank_path = config["sae"]["feature_bank_path"]
    if (root / bank_path).read_bytes() != files[bank_path]:
        raise ValueError("Frozen target bank bytes changed")
    with zipfile.ZipFile(run_dir / "source.zip") as archive:
        for item in validated.values():
            path = Path(item["path"])
            if not path.is_relative_to(root) or sha256(
                archive.read(path.relative_to(root).as_posix())
            ) != item["sha256"]:
                raise ValueError("Submitted target frozen corpus or bank changed")
    asset, target_sha = frozen_cohort(root)
    if target_sha != FRESH_SHA256:
        raise ValueError("Reused42 corpus changed after submission")
    values, _, receipt = verified_payloads(run_dir, REQUIRED)
    if (values["original_cohort.json"] != asset or values["cohort.json"]
            != {**copy.deepcopy(asset), "evaluation_role": ROLE}):
        raise ValueError("Run did not preserve the full reused corpus")
    cases, tags = case_inventory(asset, additional=True)
    if len(cases) != 42:
        raise ValueError("Target must retain all42 cases")
    values["_receipt"] = receipt
    audit = validate_matrix(
        values, config, json.loads(files[bank_path]), cases=cases, metadata=tags,
    )
    return {"status": "passed", **audit, "layer": layer, "evaluation_role": ROLE,
            "target_already_observed": True, "independent_generalization": False,
            "source_target_system_prompt_identical": config["provenance"][
                "source_target_system_prompt_identical"], "interpretation_limit": LIMITATION}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / width.newer.STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if state.get("deadline") != plan.get("deadline"):
        raise ValueError("Queue/source state deadlines disagree")
    files, additions, skipped = build_inputs(root, plan, state)
    for relative, content in files.items():
        if (root / relative).exists() and (root / relative).read_bytes() != content:
            raise ValueError("Changed frozen width transfer input: " + relative)
    proposed = append_only(plan, additions)
    for relative, content in files.items():
        save_fixed(root / relative, content)
    for entry in additions:
        validate_provenance_assets(tomllib.loads(files[entry["config"]].decode()), root)
    validate_plan(proposed, root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during preparation")
    validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
    if apply and additions:
        atomic_json(queue_path, proposed)
    return {"applied": bool(apply and additions), "new_jobs": additions, "skipped": skipped,
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(proposed["jobs"]),
            "prespecified_layers": list(LAYERS), "evaluation_role": ROLE,
            "target_already_observed": True, "independent_final_test": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / width.newer.QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / width.newer.STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    args = parser.parse_args()
    if args.audit_run is not None and args.apply:
        parser.error("Read-only audit cannot append the queue")
    result = (audit_run(args.audit_run) if args.audit_run is not None else
              prepare(args.queue, state_path=args.state, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
