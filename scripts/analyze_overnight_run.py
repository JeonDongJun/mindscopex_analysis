"""Validate collected causal responses and write reviewable overnight summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


def atomic_json(path, payload, *, replace_attempts=20):
    """Keep the old checkpoint intact while retrying Windows/DrvFS file sharing.

    A brief reader holding the destination open can deny an otherwise atomic
    replace. Never fall back to truncating the live destination in place.
    """
    if replace_attempts < 1:
        raise ValueError("Positive replace_attempts required")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
        temporary = Path(f.name)
    try:
        for attempt in range(replace_attempts):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == replace_attempts - 1:
                    raise
                time.sleep(min(0.02 * (attempt + 1), 0.2))
    finally:
        # A persistent denial leaves the original valid JSON untouched.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def valid_numeric(row):
    raw = row.get("numeric_scoring_text", row["raw_text"]).strip()
    # Strip suffixes only, repeatedly: Qwen may emit both stop markers in
    # either order, with whitespace between them. Interior prose stays invalid.
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if raw.endswith(marker):
                raw = raw[: -len(marker)].strip()
                break
        else:
            break
    return bool(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", raw))


def valid_complete(row):
    return valid_numeric(row) and not row["hit_max_tokens"]


def discovery_gate_status(config, cohort):
    """Only explicit boolean False forbids behavior-derived SAE discovery."""
    reasons = []
    for scope, values in (("config.diagnostic", config.get("diagnostic")),
                          ("config.probe", config.get("probe")), ("cohort", cohort)):
        if not isinstance(values, dict):
            continue
        for flag in ("feature_selection_allowed", "automatic_sae_discovery_gate_allowed"):
            if values.get(flag) is False:
                reasons.append(f"{scope}.{flag}=false")
    return {"discovery_gate_disabled": bool(reasons), "disable_reasons": reasons,
            "explicit_boolean_false_only": True}


def analyze(run_dir):
    artifacts = run_dir / "artifacts"
    summary = json.loads((artifacts / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((artifacts / "config_snapshot.json").read_text(encoding="utf-8"))
    rows = json.loads((artifacts / "responses.json").read_text(encoding="utf-8"))
    baselines = json.loads((artifacts / "baselines.json").read_text(encoding="utf-8"))
    if isinstance(baselines, dict):
        baselines = list(baselines.values())
    base_by_key = {(r["case_id"], r["seed"], r.get("enable_thinking", False)): r for r in baselines}
    if len(base_by_key) != len(baselines):
        raise ValueError("Duplicate baseline seeds/cases")
    for row in rows:
        baseline = base_by_key[(row["case_id"], row["seed"], row.get("enable_thinking", False))]
        if row.get("generation_reused_noop", False):
            if row.get("prefill_patch_count") != 0 or row.get("edit_l2") != 0:
                raise ValueError("Reused row is not a genuine zero-change control")
            if row["raw_text"] != baseline["raw_text"]:
                raise ValueError("Zero-change cached output differs from baseline")
        elif row.get("prefill_patch_count", 1) != 1:
            raise ValueError("Prefill intervention was not applied exactly once")
        if row.get("baseline_raw_text", baseline["raw_text"]) != baseline["raw_text"]:
            raise ValueError("Baseline pairing mismatch")
        if row.get("baseline_label", baseline["answer_label"]) != baseline["answer_label"]:
            raise ValueError("Baseline label pairing mismatch")
        identity = (
            row.get("source_case") == "identity"
            or row.get("phase") == "identity"
            or row.get("arm") in {"self", "identity"}
        )
        if identity and row["raw_text"] != baseline["raw_text"]:
            raise ValueError("Identity control changed output")
    grouped = defaultdict(list)
    default_operation = summary.get(
        "sae_operation", config.get("sae", {}).get("operation", "suppress")
    )
    for row in rows:
        if (
            row.get("source_case") == "identity"
            or row.get("phase") == "identity"
            or row.get("arm") in {"self", "identity"}
        ):
            continue
        key = (
            row.get("phase", row.get("split", "evaluation")),
            row.get("source_case", ""),
            row.get("source_type", row.get("feature_set", "")),
            row["case_id"],
            row["arm"],
            row.get("fraction", 1.0),
            row.get("sae_operation", default_operation),
        )
        grouped[key].append(row)
    groups = []
    for (phase, source, source_type, case, arm, fraction, operation), group in grouped.items():
        base = [
            base_by_key[(r["case_id"], r["seed"], r.get("enable_thinking", False))] for r in group
        ]
        correct = sum(
            r["answer_label"] == "correct" and valid_numeric(r) and not r["hit_max_tokens"]
            for r in group
        )
        base_correct = sum(
            r["answer_label"] == "correct" and valid_numeric(r) and not r["hit_max_tokens"]
            for r in base
        )
        groups.append(
            {
                "phase": phase,
                "source_case": source,
                "source_type": source_type,
                "case_id": case,
                "arm": arm,
                "fraction": fraction,
                "sae_operation": operation,
                "condition": group[0].get("condition", ""),
                "target_type": group[0].get("primary_type", group[0].get("target_type", "")),
                "n": len(group),
                "baseline_correct": base_correct,
                "baseline_lure": sum(
                    r["answer_label"] == "lure" and valid_complete(r) for r in base
                ),
                "correct": correct,
                "correct_gain": correct - base_correct,
                "lure": sum(r["answer_label"] == "lure" for r in group),
                "paired_lure_to_correct": sum(
                    original["answer_label"] == "lure"
                    and edited["answer_label"] == "correct"
                    and valid_complete(original)
                    and valid_complete(edited)
                    for original, edited in zip(base, group, strict=True)
                ),
                "paired_other_to_correct": sum(
                    original["answer_label"] == "other"
                    and edited["answer_label"] == "correct"
                    and valid_complete(original)
                    and valid_complete(edited)
                    for original, edited in zip(base, group, strict=True)
                ),
                "paired_correct_to_wrong": sum(
                    original["answer_label"] == "correct"
                    and edited["answer_label"] in {"lure", "other"}
                    and valid_complete(original)
                    and valid_complete(edited)
                    for original, edited in zip(base, group, strict=True)
                ),
                "paired_correct_to_lure": sum(
                    original["answer_label"] == "correct"
                    and edited["answer_label"] == "lure"
                    and valid_complete(original)
                    and valid_complete(edited)
                    for original, edited in zip(base, group, strict=True)
                ),
                "paired_correct_to_other": sum(
                    original["answer_label"] == "correct"
                    and edited["answer_label"] == "other"
                    and valid_complete(original)
                    and valid_complete(edited)
                    for original, edited in zip(base, group, strict=True)
                ),
                "paired_correct_to_correct": sum(
                    original["answer_label"] == "correct"
                    and edited["answer_label"] == "correct"
                    and valid_complete(original)
                    and valid_complete(edited)
                    for original, edited in zip(base, group, strict=True)
                ),
                "lure_rescued_seeds": [
                    edited["seed"]
                    for original, edited in zip(base, group, strict=True)
                    if original["answer_label"] == "lure"
                    and edited["answer_label"] == "correct"
                    and valid_complete(original)
                    and valid_complete(edited)
                ],
                "lure_induced_seeds": [
                    edited["seed"]
                    for original, edited in zip(base, group, strict=True)
                    if original["answer_label"] == "correct"
                    and edited["answer_label"] == "lure"
                    and valid_complete(original)
                    and valid_complete(edited)
                ],
                "invalid_numeric": sum(not valid_numeric(r) for r in group),
                "raw_think_tags": sum(
                    "<think>" in r["raw_text"] or "</think>" in r["raw_text"] for r in group
                ),
                "truncated": sum(r["hit_max_tokens"] for r in group),
                "seconds": sum(r["elapsed_seconds"] for r in group),
            }
        )
    test_groups = [
        g for g in groups if g["phase"] not in {"discovery", "fit"} and "random" not in g["arm"]
    ]
    harm = [g for g in test_groups if g["correct_gain"] < 0]
    gain = [g for g in test_groups if g["correct_gain"] > 0]
    feature_path = artifacts / "selected_features.json"
    features = json.loads(feature_path.read_text(encoding="utf-8")) if feature_path.exists() else {}
    behavior = summary.get("behavior_inventory", summary.get("behavior_summary", {}))
    timed_rows = baselines if config["run"]["job"] == "cohort_reasoning_behavior" else rows
    audited_rows = timed_rows
    result = {
        "run_dir": str(run_dir),
        "run_name": config["run"]["name"],
        "job": config["run"]["job"],
        "layer": summary.get("layer"),
        "analyzed_at": datetime.now(timezone(timedelta(hours=9))).isoformat(),
        "counts": {
            "baselines": len(baselines),
            "interventions": len(rows),
            "audit_source": "baselines" if audited_rows is baselines else "interventions",
            "invalid_numeric": sum(not valid_numeric(r) for r in audited_rows),
            "truncated": sum(r["hit_max_tokens"] for r in audited_rows),
            "raw_think_tags": sum(
                "<think>" in r["raw_text"] or "</think>" in r["raw_text"] for r in audited_rows
            ),
        },
        "timing": {
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "model_load_seconds": summary.get("model_load_seconds"),
            "generation_seconds": summary.get("generation_seconds"),
            "mean_response_seconds": sum(
                r["elapsed_seconds"]
                for r in timed_rows
                if not r.get("generation_reused_noop", False)
            )
            / max(1, sum(not r.get("generation_reused_noop", False) for r in timed_rows)),
        },
        "signals": {
            "improved_case_arms": len(gain),
            "harmed_case_arms": len(harm),
            "amplification_correct_to_lure_case_arms": sum(
                g["sae_operation"] == "amplify"
                and "random" not in g["arm"]
                and g["paired_correct_to_lure"] > 0
                for g in groups
            ),
            "direction_diagnostic_lure_induction_cases": len(
                {
                    (g["case_id"], seed)
                    for g in groups
                    if g["sae_operation"] == "amplify" and g["arm"] == "amplify"
                    for seed in g["lure_induced_seeds"]
                }
            ),
            "development_lure_rescue_case_arms": sum(
                "random" not in g["arm"]
                and g["correct_gain"] > 0
                and g["paired_lure_to_correct"] > 0
                for g in groups
            ),
            "heldout_trap_improved_case_arms": sum(
                g["phase"] == "heldout" and g["condition"] == "trap" for g in gain
            ),
            "heldout_trap_lure_rescue_case_arms": sum(
                g["phase"] == "heldout"
                and g["condition"] == "trap"
                and g["paired_lure_to_correct"] > 0
                for g in gain
            ),
            "heldout_trap_lure_rescues": len(
                {
                    (g["case_id"], seed)
                    for g in gain
                    if g["phase"] == "heldout" and g["condition"] == "trap"
                    for seed in g["lure_rescued_seeds"]
                }
            ),
            "numeric_control_harms": sum(g["condition"] == "numeric_control" for g in harm),
            "candidate_features": len(summary.get("selected", [])),
            "feature_sets_nonempty": sum(
                bool(v.get("members", [])) and not v.get("external_development_candidate", False)
                for v in features.values()
            )
            if isinstance(features, dict)
            else 0,
            "feature_types_nonempty": len(
                {
                    v.get("parent_type", name.split("__", 1)[0])
                    for name, v in features.items()
                    if v.get("members") and not v.get("external_development_candidate", False)
                }
            )
            if isinstance(features, dict)
            else 0,
        },
        "feature_bank_sha256": hashlib.sha256(
            json.dumps(features, sort_keys=True).encode()
        ).hexdigest(),
        "behavior": behavior,
        "groups": groups,
        "diagnostic_interpretation": (
            "Amplification correct-to-lure changes are reverse-direction causal diagnostics, "
            "not task-performance improvements. Count main-arm case/seed outcomes once across "
            "feature banks and doses; random controls are reported separately."
            if any(g["sae_operation"] == "amplify" for g in groups)
            else None
        ),
        "feature_sets": features,
        "interpretation_limit": summary.get("interpretation_limit", summary.get("limitations", [])),
        "summary": {k: v for k, v in summary.items() if k not in {"groups", "responses"}},
    }
    truncated_cases = sorted(
        {r["case_id"] for r in baselines if r.get("enable_thinking", False) and r["hit_max_tokens"]}
    )
    result["signals"]["reasoning_truncated_cases"] = len(truncated_cases)
    result["baseline_audit"] = {
        "invalid_numeric": sum(not valid_numeric(r) for r in baselines),
        "truncated": sum(r["hit_max_tokens"] for r in baselines),
        "thinking_mode_responses": sum(r.get("enable_thinking", False) for r in baselines),
        "mean_response_seconds": sum(r["elapsed_seconds"] for r in baselines)
        / max(1, len(baselines)),
    }
    if config["run"]["job"] == "cohort_reasoning_behavior":
        root = Path(__file__).resolve().parents[1]
        policy = summary.get(
            "effective_generation_policy",
            {
                "do_sample": config.get("generation", {}).get("do_sample", True),
                "num_beams": config.get("generation", {}).get("num_beams", 1),
            },
        )
        result["effective_generation_policy"] = policy
        is_greedy = policy.get("do_sample") is False
        # This relaxed gate selects old DEV pairs for *sampling stability*, not
        # new independent questions or causal feature confirmation. Freeze the
        # initial source run's pair list; followups never select from their own
        # future responses to expand that original list.
        cohort = json.loads((artifacts / "cohort.json").read_text(encoding="utf-8"))
        discovery_gate = discovery_gate_status(config, cohort)
        gate_disabled = discovery_gate["discovery_gate_disabled"]
        result["feature_discovery_gate"] = discovery_gate
        result["discovery_gate_disabled"] = gate_disabled
        result["discovery_gate_disable_reasons"] = discovery_gate["disable_reasons"]
        off_by_case = defaultdict(list)
        for baseline in baselines:
            if baseline.get("enable_thinking", False) is False:
                off_by_case[baseline["case_id"]].append(baseline)

        def complete_outcome(row, label):
            return (
                row["answer_label"] == label
                and valid_complete(row)
                and row.get("thinking_protocol_ok", True) is True
                and row.get("scoring_status", "completed") == "completed"
            )

        inventory, selected_pairs = [], []
        for pair in cohort["pairs"]:
            trap_rows = off_by_case[pair["trap"]["case_id"]]
            clean_rows = off_by_case[pair["clean"]["case_id"]]
            trap_lure = sum(complete_outcome(row, "lure") for row in trap_rows)
            clean_correct = sum(complete_outcome(row, "correct") for row in clean_rows)
            eligible = trap_lure >= 1 and clean_correct >= 1
            inventory.append(
                {
                    "pair_id": pair["pair_id"],
                    "primary_type": pair["primary_type"],
                    "semantic_group": pair["semantic_group"],
                    "off_trap_n": len(trap_rows),
                    "off_clean_n": len(clean_rows),
                    "off_trap_lure": trap_lure,
                    "off_clean_correct": clean_correct,
                    "sampling_candidate": eligible and not gate_disabled,
                    "descriptive_behavior_eligible": eligible,
                    "both_conditions_tested_off": bool(trap_rows and clean_rows),
                }
            )
            if eligible:
                selected_pairs.append(pair)
        n_eligible_groups = len({pair["semantic_group"] for pair in selected_pairs})
        result["signals"]["behavior_descriptive_eligible_pairs"] = len(selected_pairs)
        result["signals"]["behavior_descriptive_eligible_groups"] = n_eligible_groups
        result["signals"]["behavior_lure_candidate_pairs"] = (
            0 if gate_disabled else len(selected_pairs)
        )
        result["signals"]["behavior_lure_candidate_groups"] = (
            0 if gate_disabled else n_eligible_groups
        )
        result["behavior_sampling_inventory"] = inventory
        if not gate_disabled:
            atomic_json(
                root
                / "experiments/assets/overnight_generated"
                / (config["run"]["name"] + "_lure_pair_cases.json"),
                {
                    "case_ids": [
                        pair[condition]["case_id"]
                        for pair in selected_pairs
                        for condition in ("trap", "clean")
                    ],
                    "pair_ids": [pair["pair_id"] for pair in selected_pairs],
                    "source_run": str(run_dir),
                    "source_run_name": config["run"]["name"],
                    "source_model_id": config.get("model", {}).get("id"),
                    "source_cohort_id": cohort.get("cohort_id"),
                    "effective_generation_policy": policy,
                    "evaluation_role": "development",
                    "n_pairs": len(selected_pairs),
                    "n_semantic_groups": result["signals"]["behavior_lure_candidate_groups"],
                    "selection": (
                        "Initial source OFF trap lure >=1 and same-pair OFF clean correct >=1; "
                        "complete numeric outcomes only; both conditions frozen."
                    ),
                    "interpretation_limit": (
                        (
                            "Greedy DEV behavior gate, not a sampling-stability estimate. "
                            if is_greedy
                            else "Conditioned DEV sampling-stability followup. "
                        )
                        + "Not independent question generalization. Initial fixed-inventory "
                        "results remain the unconditional denominator."
                    ),
                },
            )
        # Never remove or overwrite a previously generated candidate file when
        # a later read encounters an explicit prohibition. New analysis records
        # the disabled gate; exact ON truncation retries remain allowed below.
        generated_path = (
            root
            / "experiments/assets/overnight_generated"
            / (config["run"]["name"] + "_truncated_cases.json")
        )
        atomic_json(
            generated_path,
            {
                "case_ids": truncated_cases,
                "attempt_keys": [
                    {"case_id": row["case_id"], "enable_thinking": True, "seed": row["seed"]}
                    for row in baselines
                    if row.get("enable_thinking", False) and row["hit_max_tokens"]
                ],
                "source_run": str(run_dir),
                "source_run_name": config["run"]["name"],
                "source_model_id": config.get("model", {}).get("id"),
                "effective_generation_policy": policy,
                "selection": "reasoning-on length-limit failures only; budget diagnostic",
            },
        )
    if config["run"]["job"] == "sae_type_intervention":
        root = Path(__file__).resolve().parents[1]
        generated_path = (
            root
            / "experiments/assets/overnight_generated"
            / (config["run"]["name"] + "_feature_bank.json")
        )
        atomic_json(
            generated_path,
            {
                "model_id": config["model"]["id"],
                "layer": config["model"]["layer"],
                "sae_repo_id": config["sae"]["repo_id"],
                "selections": features,
                "source_run": str(run_dir),
                "source_cohort_id": summary.get("cohort_id"),
                "selection_note": "Freeze feature IDs before reading confirmation outputs.",
            },
        )
    atomic_json(run_dir / "analysis.json", result)
    return result


def refresh_index(root):
    runs = []
    run_root = root / "results/runs"
    paths = set(run_root.glob("*overnight*/analysis.json"))
    paths.update(run_root.glob("*daytime*/analysis.json"))
    paths.update(run_root.glob("*research_20261006*/analysis.json"))
    for path in sorted(paths):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    destination = root / "results/analysis/overnight_20261004"
    atomic_json(destination / "index.json", {"runs": runs})
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--state", type=Path, help="Explicit supervisor state for report refresh")
    args = parser.parse_args()
    result = analyze(args.run_dir.resolve())
    root = Path(__file__).resolve().parents[1]
    destination = refresh_index(root)
    render = root / "scripts/render_overnight_report.py"
    if render.is_file() and args.state is not None:
        try:
            rendered = subprocess.run(
                [sys.executable, str(render), "--state", str(args.state.resolve())],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if rendered.returncode:
                print("Report refresh failed: " + rendered.stderr[-1000:], file=sys.stderr)
        except (subprocess.TimeoutExpired, OSError) as exc:
            print("Report refresh failed: " + str(exc), file=sys.stderr)
    print(
        json.dumps(
            {
                "run": result["run_name"],
                "signals": result["signals"],
                "index": str(destination / "index.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
