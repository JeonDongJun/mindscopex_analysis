"""Audit the exploratory one-order OFF control without running a model.

Semantic agreement uses the inverse option map. Retaining a printed letter is a
different observation. Neither measure establishes general position bias.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from scripts import report_cognitive_traps_choice_margin_20261102 as evidence
except ModuleNotFoundError:  # Direct invocation: Python places scripts/ on sys.path.
    import report_cognitive_traps_choice_margin_20261102 as evidence

ROOT = Path(__file__).resolve().parents[1]
FROZEN_EVIDENCE_SHA = "6a5a9da554f9aad9965bce35c844e31227fa70bd13d7181069d82d2f5148a7c1"
ROTATED_SHA = "81d01a61e7513d229c6037191081abb0fcccb3b86c9f919e1e20cb1c179215c4"
CONFIG_SHA = "32d2517d807c8ec4de9949a5b3f7710f835bfa9c25074663d6a59fb2a99debc6"
EXPERIMENT = "cognitive_traps_2b_option_rotation_20261102"
ROTATION = {"A": "D", "B": "A", "C": "B", "D": "C"}
INVERSE = {new: old for old, new in ROTATION.items()}
VALID = {"correct", "lure", "other"}
OUTCOMES = ("correct", "lure", "other", "format_error", "truncated", "error")
CONDITIONS = evidence.CONDITIONS
COHORTS = evidence.COHORTS
require, sha, digest = evidence.require, evidence.sha, evidence.digest


def visible_letter(text: str, initial_thinking=False) -> str | None:
    """Independently collect visible spans; malformed/nested thought tags fail."""
    pieces, cursor, thinking = [], 0, initial_thinking
    for tag in re.finditer(r"</?think>", text, re.IGNORECASE):
        if not thinking:
            pieces.append(text[cursor : tag.start()])
        opening = not tag.group().startswith("</")
        if opening == thinking:
            return None
        thinking, cursor = opening, tag.end()
    if thinking:
        return None
    pieces.append(text[cursor:])
    match = re.fullmatch(r"\s*(?:(?:[Aa]nswer|정답)\s*:\s*)?([A-D])\s*", "".join(pieces))
    return match[1] if match else None


def independent_grade(row: dict, case: dict, stop_ids: list[int]) -> tuple[str, str | None]:
    if row.get("status") == "error":
        return "error", None
    require(row.get("status") == "ok", "Unknown execution status")
    ids = row.get("generated_ids")
    require(
        isinstance(ids, list)
        and 0 < len(ids) <= 64
        and all(type(token) is int and token >= 0 for token in ids),
        "Invalid generated IDs/budget",
    )
    require(digest(ids) == row.get("generated_ids_sha256"), "Generated ID SHA mismatch")
    require(len(ids) == row.get("generated_tokens"), "Generated token count mismatch")
    ended = ids[-1] in stop_ids
    truncated = len(ids) == 64 and not ended
    require(ended or truncated, "OFF generation ended without EOS or its full budget")
    require(row.get("eos_terminated") is ended, "Recorded EOS termination mismatch")
    require(
        row.get("finish_reason") == ("length" if truncated else "eos"), "Finish reason mismatch"
    )
    text = row.get("score_text")
    require(isinstance(text, str), "Missing score text")
    answer = visible_letter(text)
    if len(ids) == 2 and ids[0] in evidence.LABEL_IDS.values() and ended:
        decoded_label = next(
            label for label, token in evidence.LABEL_IDS.items() if token == ids[0]
        )
        require(text.strip() == decoded_label, "Immediate label token/score text mismatch")
    if truncated:
        return "truncated", answer  # A visible middle answer never rescues censoring.
    if answer is None:
        return "format_error", None
    return (
        "correct"
        if answer == case["correct_answer"]
        else "lure"
        if answer == case["lure_answer"]
        else "other"
    ), answer


def classify(trap: str, clean: str) -> str:
    for outcome in ("error", "truncated", "format_error"):
        if outcome in (trap, clean):
            return outcome
    return evidence.branch(trap, clean)


def rotation_cases(path: Path) -> tuple[list[dict], list[dict], set[str]]:
    require(sha(path) == ROTATED_SHA, "Registered rotated dataset SHA mismatch")
    originals, pilot_ids = evidence._authored_cases()
    payload = evidence.read_json(path)
    require(
        payload.get("dataset_id") == EXPERIMENT
        and payload.get("source_dataset_sha256") == evidence.DATASET_SHA
        and payload.get("option_rotation_map") == ROTATION
        and payload.get("n_cases") == 192,
        "Rotated dataset provenance mismatch",
    )
    rows = payload["cases"]
    index = {row["parent_english_case_id"]: row for row in rows}
    require(len(rows) == len(index) == 192, "192 unique rotated parent cases required")
    require(len({row["case_id"] for row in rows}) == 192, "Duplicate rotated case ID")
    require(set(index) == {row["case_id"] for row in originals}, "Rotated parent coverage mismatch")
    worlds = defaultdict(set)
    for original in originals:
        expected = copy.deepcopy(original)
        for field in ("case_id", "scenario_id", "pair_id"):
            expected[field] += "__rot1"
        expected["options"] = {new: original["options"][old] for old, new in ROTATION.items()}
        for field in ("correct_answer", "lure_answer", "shortcut_answer"):
            expected[field] = ROTATION[original[field]]
        expected.update(
            parent_english_case_id=original["case_id"],
            original_scenario_id=original["scenario_id"],
            option_rotation_map=ROTATION,
        )
        row = index[original["case_id"]]
        require(
            digest(row) == digest(expected), f"Semantic or rotation-map change: {row['case_id']}"
        )
        for field in ("correct_answer", "lure_answer", "shortcut_answer"):
            require(
                row["options"][row[field]] == original["options"][original[field]],
                f"Answer semantic content changed: {field}",
            )
        require(row["condition"] not in worlds[row["scenario_id"]], "Duplicate rotated condition")
        worlds[row["scenario_id"]].add(row["condition"])
    require(
        len(worlds) == 48 and all(conditions == set(CONDITIONS) for conditions in worlds.values()),
        "48 complete rotated quartets required",
    )
    return originals, rows, pilot_ids


def original_records(
    summary: dict, originals: list[dict], stop_ids: list[int]
) -> tuple[dict, list]:
    by_case = {row["case_id"]: row for row in originals}
    require(
        summary.get("inputs", {}).get("dataset_sha256") == evidence.DATASET_SHA
        and summary["inputs"].get("pilot_dataset_sha256") == evidence.PILOT_SHA,
        "Primary dataset/pilot SHA mismatch",
    )
    coverage = summary.get("coverage", {})
    require(
        (coverage.get("cases"), coverage.get("worlds"), coverage.get("families")) == (192, 48, 12)
        and coverage.get("independent_grading_passed") is True
        and coverage.get("complete") is True
        and coverage.get("planned_sequences") == coverage.get("observed_sequences") == 384,
        "Primary summary coverage/grading mismatch",
    )
    source_files, found, all_rows = [], {}, {}
    for record in summary["inputs"].get("behavior_files", []):
        path = evidence.resolve_artifact(record["path"])
        require(sha(path) == record["sha256"], "Original raw behavior SHA mismatch")
        source_files.append({"path": str(path.resolve()), "sha256": sha(path)})
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.strip():
                continue
            row = evidence.parse_json(line)
            source_key = row.get("case_id"), row.get("mode")
            require(
                source_key[0] in by_case
                and source_key[1] in ("off", "on")
                and source_key not in all_rows,
                "Unexpected/duplicate original response",
            )
            require(line.endswith(b"\n"), "Unflushed original response row")
            all_rows[source_key] = row
            if row.get("mode") != "off":
                continue
            key = row.get("case_id")
            require(key in by_case and key not in found, "Duplicate/unexpected original OFF case")
            require(line.endswith(b"\n"), "Unflushed original OFF row")
            evidence.audit_original(row, by_case[key], stop_ids)
            found[key] = row
    require(found.keys() == by_case.keys(), "Exactly 192 original OFF records required")
    require(
        set(all_rows) == {(key, mode) for key in by_case for mode in ("off", "on")},
        "All original 384 responses must remain covered",
    )
    full_details = summary.get("details", [])
    full_index = {(row["case_id"], row["mode"]): row for row in full_details}
    require(
        len(full_details) == len(full_index) == 384 and full_index.keys() == all_rows.keys(),
        "Primary full response coverage mismatch",
    )
    for key, raw in all_rows.items():
        require(
            (full_index[key].get("answer"), full_index[key].get("outcome"))
            == (raw.get("answer"), raw.get("outcome")),
            "Original summary/raw response changed",
        )
    details = [r for r in summary.get("details", []) if r.get("mode") == "off"]
    index = {r["case_id"]: r for r in details}
    require(
        len(details) == len(index) == 192 and index.keys() == found.keys(), "Primary OFF coverage"
    )
    for key, raw in found.items():
        for field in (
            "answer",
            "outcome",
            "family",
            "condition",
            "scenario_id",
            "correct_answer",
            "lure_answer",
        ):
            require(
                index[key].get(field) == raw.get(field), "Original summary/raw response changed"
            )
        for field in ("question", "options"):
            require(
                index[key].get(field) == by_case[key][field], "Original authored content mismatch"
            )
    return found, source_files


def operation_receipt(run_dir: Path, name: str) -> tuple[Path, dict]:
    candidates = [base / name for base in (run_dir, run_dir.parent, run_dir.parent.parent)]
    existing = [path for path in candidates if path.is_file()]
    require(bool(existing), f"Missing operation receipt: {name}")
    return existing[0], evidence.read_json(existing[0])


def audit_receipts(run_dir: Path, dataset: Path, cases: list[dict]) -> tuple[dict, list]:
    files = {
        name: run_dir / name
        for name in (
            "behavior.jsonl",
            "run_receipt.json",
            "model_receipt.json",
            "source_config.json",
            "config_snapshot.json",
        )
    }
    for path in files.values():
        require(path.is_file(), f"Missing rotated run artifact: {path}")
    require(sha(files["source_config.json"]) == CONFIG_SHA, "Registered source config SHA mismatch")
    source_config = evidence.read_json(files["source_config.json"])
    snapshot = evidence.read_json(files["config_snapshot.json"])
    require(digest(source_config) == digest(snapshot), "Typed source config/snapshot mismatch")
    required = {
        "model_id": evidence.MODEL_ID,
        "model_revision": evidence.REVISION,
        "model_dtype": "float16",
        "attn_implementation": "sdpa",
        "device": "cuda:0",
        "modes": [False],
        "max_new_tokens_off": 64,
        "seed": 42,
        "sae_entries": [],
        "expected_cases": 192,
        "expected_behavior_sequences": 192,
    }
    require(
        all(snapshot.get(k) == v for k, v in required.items()) and "limit" not in snapshot,
        "Frozen native OFF configuration mismatch",
    )
    receipt = evidence.read_json(files["run_receipt.json"])
    require(
        receipt.get("config_sha256") == CONFIG_SHA
        and receipt.get("source_sha256") == evidence.BEHAVIOR_WORKER_SHA
        and receipt.get("dataset_sha256") == sha(dataset) == ROTATED_SHA
        and receipt.get("selected_cases_sha256") == digest(cases)
        and receipt.get("model_id") == evidence.MODEL_ID
        and receipt.get("model_revision") == evidence.REVISION
        and receipt.get("seed") == 42
        and receipt.get("generation_policy")
        == "greedy; tokenizer enable_thinking boolean; no forced close",
        "Run receipt SHA/policy mismatch",
    )
    require(
        sha(files["model_receipt.json"]) == evidence.MODEL_RECEIPT_SHA,
        "Original model receipt SHA mismatch",
    )
    model = evidence.read_json(files["model_receipt.json"])
    status_path, status = operation_receipt(run_dir, "driver_status.json")
    validation_path, validation = operation_receipt(run_dir, "input_validation_receipt.json")
    equivalence_path, equivalence = operation_receipt(run_dir, "model_equivalence_receipt.json")
    order_path, order = operation_receipt(run_dir, "execution_order_receipt.json")
    require(
        status.get("experiment_id") == EXPERIMENT
        and status.get("status") == "complete"
        and status.get("exit_code") == 0
        and status.get("planned_sequences") == 192
        and status.get("actual_sequences") == 192
        and status.get("model_equivalence_passed") is True
        and status.get("source_config_sha256") == CONFIG_SHA
        and status.get("dataset_sha256") == ROTATED_SHA
        and status.get("scientific_worker_sha256") == evidence.BEHAVIOR_WORKER_SHA
        and status.get("behavior_sha256") == sha(files["behavior.jsonl"]),
        "Completed driver/behavior SHA mismatch",
    )
    require(
        validation.get("status") == "passed"
        and validation.get("cases") == 192
        and validation.get("worlds") == 48
        and validation.get("modes") == [False]
        and validation.get("original_dataset_sha256") == evidence.DATASET_SHA
        and validation.get("dataset_sha256") == ROTATED_SHA
        and validation.get("source_config_sha256") == CONFIG_SHA
        and validation.get("source_config_alias_sha256") == CONFIG_SHA
        and validation.get("scientific_worker_sha256") == evidence.BEHAVIOR_WORKER_SHA
        and validation.get("rotation_map") == ROTATION
        and validation.get("new_SAE_or_hidden_state_collection") is False,
        "Input validation gate mismatch",
    )
    require(
        equivalence.get("complete_receipt_data_equal") is True
        and equivalence.get("complete_receipt_bytes_equal") is True
        and equivalence.get("generation_started_before_gate") is False
        and equivalence.get("original_model_receipt_sha256") == evidence.MODEL_RECEIPT_SHA
        and equivalence.get("new_model_receipt_sha256") == sha(files["model_receipt.json"]),
        "Model equivalence gate mismatch",
    )
    require(
        order.get("scientific_worker_sha256") == evidence.BEHAVIOR_WORKER_SHA
        and order.get("source_config_sha256") == CONFIG_SHA
        and order.get("dataset_sha256") == ROTATED_SHA
        and order.get("native_mode") == "OFF"
        and order.get("max_new_tokens") == 64
        and order.get("seed") == 42,
        "Execution policy receipt mismatch",
    )
    files.update({p.name: p for p in (status_path, validation_path, equivalence_path, order_path)})
    provenance = [
        {"name": name, "path": str(path.resolve()), "sha256": sha(path)}
        for name, path in files.items()
    ]
    return {"model": model, "status": status}, provenance


def comparison(rows: list[dict], *, cohort="all", family="all", condition="all") -> dict:
    counts = {name: Counter(r[f"{name}_outcome"] for r in rows) for name in ("original", "rotated")}
    choices = {
        name: Counter(r[f"{name}_answer"] for r in rows if r[f"{name}_outcome"] in VALID)
        for name in counts
    }
    valid = [r for r in rows if r["both_valid_choices"]]
    result = {
        "cohort": cohort,
        "family": family,
        "condition": condition,
        "planned_cases": len(rows),
        "both_valid_choices": len(valid),
    }
    for name in counts:
        for outcome in OUTCOMES:
            result[f"{name}_{outcome}"] = counts[name][outcome]
            result[f"{name}_{outcome}_fraction_planned"] = (
                counts[name][outcome] / len(rows) if rows else None
            )
        result[f"{name}_accuracy"] = result[f"{name}_correct_fraction_planned"]
        for label in "ABCD":
            result[f"{name}_selected_{label}"] = choices[name][label]
        result[f"{name}_without_valid_choice"] = len(rows) - sum(choices[name].values())
    semantic = sum(r["semantic_answer_consistent"] is True for r in valid)
    retention = sum(r["printed_label_retained"] is True for r in valid)
    result.update(
        semantic_answer_consistent=semantic,
        printed_label_retained=retention,
        neither_consistent_nor_retained=len(valid) - semantic - retention,
        semantic_fraction_both_valid=semantic / len(valid) if valid else None,
        retention_fraction_both_valid=retention / len(valid) if valid else None,
        semantic_fraction_planned=semantic / len(rows) if rows else None,
        retention_fraction_planned=retention / len(rows) if rows else None,
        original_correct_to_wrong=sum(
            r["original_outcome"] == "correct" and r["rotated_outcome"] in {"lure", "other"}
            for r in rows
        ),
        original_wrong_to_correct=sum(
            r["original_outcome"] in {"lure", "other"} and r["rotated_outcome"] == "correct"
            for r in rows
        ),
        original_correct_to_nonanswer=sum(
            r["original_outcome"] == "correct" and r["rotated_outcome"] not in VALID for r in rows
        ),
        original_wrong_to_nonanswer=sum(
            r["original_outcome"] in {"lure", "other"} and r["rotated_outcome"] not in VALID
            for r in rows
        ),
    )
    return result


def pair_comparison(rows: list[dict], *, cohort="all", family="all") -> dict:
    result = {"cohort": cohort, "family": family, "planned_worlds": len(rows)}
    for name in ("original", "rotated"):
        n = sum(r[f"{name}_eligible"] for r in rows)
        result[f"{name}_eligible"] = n
        result[f"{name}_eligible_fraction"] = n / len(rows) if rows else None
    for transition in ("survived", "lost", "gained", "neither"):
        result[transition] = sum(r["eligibility_transition"] == transition for r in rows)
    result["lost_with_nonanswer"] = sum(
        r["eligibility_transition"] == "lost"
        and r["rotated_branch"] in {"error", "truncated", "format_error"}
        for r in rows
    )
    return result


def build_summary(run_dir: Path, behavior_summary: Path, dataset: Path) -> dict:
    require(
        sha(Path(evidence.__file__)) == FROZEN_EVIDENCE_SHA, "Frozen evidence utility SHA changed"
    )
    originals, rotated, pilot_ids = rotation_cases(dataset)
    receipts, artifacts = audit_receipts(run_dir, dataset, rotated)
    primary = evidence.read_json(behavior_summary)
    old, original_sources = original_records(
        primary, originals, receipts["model"]["generation_stop_ids"]
    )
    by_parent = {case["parent_english_case_id"]: case for case in rotated}
    by_rotated = {case["case_id"]: case for case in rotated}
    received = {}
    for line in (run_dir / "behavior.jsonl").read_bytes().splitlines(keepends=True):
        if not line.strip():
            continue
        require(line.endswith(b"\n"), "Unflushed rotation JSONL row")
        row = evidence.parse_json(line)
        key = row.get("case_id")
        require(key in by_rotated and key not in received, "Duplicate/unexpected rotation case")
        received[key] = row
    require(
        len(received) == 192 and received.keys() == by_rotated.keys(),
        "Exactly 192 unique rotation rows required",
    )
    cases, variants = [], defaultdict(dict)
    for original in originals:
        rotated_case = by_parent[original["case_id"]]
        row, previous = received[rotated_case["case_id"]], old[original["case_id"]]
        for field in (
            "case_id",
            "scenario_id",
            "family",
            "condition",
            "correct_answer",
            "lure_answer",
        ):
            require(row.get(field) == rotated_case[field], f"Rotation row case binding: {field}")
        require(
            row.get("mode") == "off"
            and row.get("enable_thinking") is False
            and row.get("max_new_tokens") == 64
            and row.get("scoring_protocol") == evidence.PROTOCOL
            and row.get("generation_stop_ids") == receipts["model"]["generation_stop_ids"],
            "Rotation native OFF/EOS policy mismatch",
        )
        require(
            row.get("run_key") == hashlib.sha256(row["case_id"].encode()).hexdigest()[:20] + "_off",
            "Rotation run key mismatch",
        )
        prompt = row.get("prompt", {})
        old_block = "\n".join(f"{label}. {original['options'][label]}" for label in "ABCD")
        new_block = "\n".join(f"{label}. {rotated_case['options'][label]}" for label in "ABCD")
        require(
            previous["prompt"]["text"].count(old_block) == 1, "Original option block is not unique"
        )
        expected_text = previous["prompt"]["text"].replace(old_block, new_block, 1)
        ids = prompt.get("input_ids")
        require(
            prompt.get("text") == expected_text
            and prompt.get("initial_thinking") is False
            and prompt.get("enable_thinking") is False
            and isinstance(ids, list)
            and ids
            and all(type(i) is int and i >= 0 for i in ids)
            and prompt.get("ids_sha256") == digest(ids)
            and prompt.get("text_sha256") == hashlib.sha256(expected_text.encode()).hexdigest(),
            "Rotation prompt changes more than the option order or its hashes differ",
        )
        outcome, parsed = independent_grade(
            row, rotated_case, receipts["model"]["generation_stop_ids"]
        )
        require(
            (row.get("outcome"), row.get("answer")) == (outcome, parsed),
            "Independent rotation grading mismatch",
        )
        old_answer = previous["answer"]
        valid = outcome in VALID
        semantic_old_label = INVERSE[parsed] if valid else None
        semantic_equal = semantic_old_label == old_answer if valid else None
        retained = parsed == old_answer if valid else None
        require(
            not (semantic_equal and retained),
            "Derangement cannot preserve both label and semantic choice",
        )
        result = {
            "parent_english_case_id": original["case_id"],
            "rotated_case_id": row["case_id"],
            "original_scenario_id": original["scenario_id"],
            "rotated_scenario_id": row["scenario_id"],
            "family": original["family"],
            "condition": original["condition"],
            "cohort": "pilot" if original["case_id"] in pilot_ids else "additional",
            "original_gold_label": original["correct_answer"],
            "rotated_gold_label": rotated_case["correct_answer"],
            "original_lure_label": original["lure_answer"],
            "rotated_lure_label": rotated_case["lure_answer"],
            "original_answer": old_answer,
            "original_outcome": previous["outcome"],
            "rotated_answer": parsed,
            "rotated_outcome": outcome,
            "rotated_answer_in_original_labels": semantic_old_label,
            "original_selected_content": original["options"][old_answer],
            "rotated_selected_content": rotated_case["options"][parsed] if valid else None,
            "both_valid_choices": valid,
            "semantic_answer_consistent": semantic_equal,
            "printed_label_retained": retained,
            "rotated_generated_tokens": row.get("generated_tokens"),
        }
        if valid:
            require(
                semantic_equal
                == (result["original_selected_content"] == result["rotated_selected_content"]),
                "Semantic mapping/content agreement mismatch",
            )
        cases.append(result)
        variants[original["scenario_id"]][original["condition"]] = result
    require(
        Counter(r["rotated_outcome"] for r in cases) == receipts["status"].get("outcomes"),
        "Driver outcome counts mismatch",
    )
    require(
        sum(r["rotated_outcome"] == "error" for r in cases)
        == receipts["status"].get("transport_errors"),
        "Driver error count mismatch",
    )
    primary_pairs = [r for r in primary.get("pairs", []) if r.get("mode") == "off"]
    pair_index = {r["scenario_id"]: r for r in primary_pairs}
    require(
        len(primary_pairs) == len(pair_index) == 48 and pair_index.keys() == variants.keys(),
        "Primary OFF quartet coverage",
    )
    worlds = []
    for scenario_id, group in variants.items():
        require(set(group) == set(CONDITIONS), "Four conditions per world required")
        require(
            len({r["cohort"] for r in group.values()})
            == len({r["family"] for r in group.values()})
            == 1,
            "World cohort/family mismatch",
        )
        trap, clean = group["trap"], group["clean"]
        before = classify(trap["original_outcome"], clean["original_outcome"])
        after = classify(trap["rotated_outcome"], clean["rotated_outcome"])
        pair = pair_index[scenario_id]
        require(
            pair.get("branch") == before and pair.get("eligible") is (before == "eligible"),
            "Original eligible/branch changed",
        )
        require(
            pair.get("cohort") == trap["cohort"] and pair.get("family") == trap["family"],
            "Original pair metadata mismatch",
        )
        transition = (
            "survived"
            if before == after == "eligible"
            else "lost"
            if before == "eligible"
            else "gained"
            if after == "eligible"
            else "neither"
        )
        worlds.append(
            {
                "original_scenario_id": scenario_id,
                "rotated_scenario_id": trap["rotated_scenario_id"],
                "family": trap["family"],
                "cohort": trap["cohort"],
                "original_branch": before,
                "rotated_branch": after,
                "original_eligible": before == "eligible",
                "rotated_eligible": after == "eligible",
                "eligibility_transition": transition,
                **{
                    f"{order}_{condition}_outcome": group[condition][f"{order}_outcome"]
                    for order in ("original", "rotated")
                    for condition in CONDITIONS
                },
            }
        )
    require(
        len(worlds) == 48
        and Counter(r["cohort"] for r in worlds) == {"pilot": 12, "additional": 36},
        "World/cohort denominators",
    )
    family_counts = Counter(r["family"] for r in worlds)
    require(len(family_counts) == 12 and set(family_counts.values()) == {4}, "Family denominators")
    cohort_summary, family_summary, world_summary = [], [], []
    for cohort in COHORTS:
        selected = [r for r in cases if cohort == "all" or r["cohort"] == cohort]
        selected_worlds = [r for r in worlds if cohort == "all" or r["cohort"] == cohort]
        for condition in ("all", *CONDITIONS):
            cohort_summary.append(
                comparison(
                    [r for r in selected if condition == "all" or r["condition"] == condition],
                    cohort=cohort,
                    condition=condition,
                )
            )
        world_summary.append(pair_comparison(selected_worlds, cohort=cohort))
        for family in sorted(family_counts):
            family_summary.append(
                comparison(
                    [r for r in selected if r["family"] == family], cohort=cohort, family=family
                )
            )
            world_summary.append(
                pair_comparison(
                    [r for r in selected_worlds if r["family"] == family],
                    cohort=cohort,
                    family=family,
                )
            )
    transitions = Counter((r["original_outcome"], r["rotated_outcome"]) for r in cases)
    return {
        "schema_version": 1,
        "experiment_id": EXPERIMENT,
        "audit": {
            "status": "PASS",
            "cases": 192,
            "worlds": 48,
            "families": 12,
            "independent_grading_passed": True,
            "semantic_rotation_verified": True,
            "original_answers_and_outcomes_preserved": True,
            "original_sequences_SHA_bound": 384,
            "original_OFF_independently_graded": 192,
            "rotated_OFF_independently_graded": 192,
            "new_model_inference_by_reporter": 0,
            "decode_scope": (
                "Independent visible-span/EOS grading of saved score_text and IDs; "
                "immediate one-token labels are tied directly to pinned IDs; "
                "arbitrary full transcripts are not redecoded with a tokenizer."
            ),
        },
        "inputs": {
            "dataset": {"path": str(dataset.resolve()), "sha256": sha(dataset)},
            "behavior_summary": {
                "path": str(behavior_summary.resolve()),
                "sha256": sha(behavior_summary),
            },
            "original_behavior_files": original_sources,
            "rotated_artifacts": artifacts,
            "reporter_sha256": sha(Path(__file__)),
            "evidence_utility_sha256": FROZEN_EVIDENCE_SHA,
        },
        "rotation_map_old_to_new": ROTATION,
        "rotation_map_new_to_old": INVERSE,
        "gold_label_distributions": {
            "original": dict(Counter(case["correct_answer"] for case in originals)),
            "rotated": dict(Counter(case["correct_answer"] for case in rotated)),
        },
        "cohort_case_comparisons": cohort_summary,
        "family_case_comparisons": family_summary,
        "world_comparisons": world_summary,
        "cases": cases,
        "worlds": worlds,
        "outcome_transitions": [
            {"original": before, "rotated": after, "cases": transitions[before, after]}
            for before in OUTCOMES
            for after in OUTCOMES
        ],
        "eligible_world_ids": {
            name: [r["original_scenario_id"] for r in worlds if r["eligibility_transition"] == name]
            for name in ("survived", "lost", "gained")
        },
        "counterfactual_policy": (
            "CF lure denotes original-gold persistence; condition-wise counts remain "
            "separate, and eligible uses trap/clean only."
        ),
        "limitations": [
            "원래 OFF 결과와 라벨 분포를 확인한 뒤 정한 단일 회전의 탐색적 대조다.",
            "같은 내용의 보기 순서와 글자 연결을 바꾸었으나 토큰 문맥도 바뀐다.",
            "각 조건은 한 번의 greedy 관측이며 일반적인 위치 편향·인과 기전의 확증이 아니다.",
            (
                "의미 선택 일관성과 같은 글자 유지는 서로 다른 기술값이며 "
                "오답을 일관되게 고를 수도 있다."
            ),
            "의미 일관성·글자 유지의 유효 선택 쌍 분모와 계획192 분모를 함께 보고한다.",
            "잘림·형식·실행 오류는 지정 미끼나 유효한 선택으로 바꾸지 않는다.",
            "반사실의 lure는 원래 gold 지속 선택이며 원래 trap의 미끼 효과와 합쳐 해석하지 않는다.",
            (
                "48세계는 12규칙 안에 묶인 개발 자료이며 "
                "파일럿12·추가36을 독립 holdout으로 부르지 않는다."
            ),
            (
                "새 적격 세계와 기존 적격의 생존·소실은 개발 자료의 순서 민감성이다. "
                "새 holdout 재현이 필요하다."
            ),
        ],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(summary: dict) -> str:
    overall = summary["cohort_case_comparisons"][0]
    pairs = summary["world_comparisons"][0]
    lines = [
        "# OFF 보기 순서의 단일 회전 대조",
        "",
        (
            "원래 결과를 확인한 뒤 정한 탐색적 대조다. "
            "원래 384응답은 보존하고 새 native OFF192응답을 별도로 비교한다."
        ),
        "",
        (
            "SHA·192문항 연결·48세계 quartet·의미 보존·독립 채점 감사 **PASS**. "
            "후처리의 모델 추론 0회."
        ),
        "새 A/B/C/D는 원래 B/C/D/A의 내용을 표시한다. 원래 A→새 D, B→A, C→B, D→C이다.",
        "",
        "| 조건 순서 | 계획 문항 | 정답 | 미끼 | 기타 오답 | 형식 오류 | 잘림 | 실행 오류 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("original", "rotated"):
        lines.append(
            f"| {name} | 192 | " + " | ".join(str(overall[f"{name}_{o}"]) for o in OUTCOMES) + " |"
        )
    lines += [
        "",
        f"계획 분모의 정확도는 원래 {overall['original_accuracy']:.2%}, "
        f"회전 {overall['rotated_accuracy']:.2%}다.",
        "",
        "| 조건(각 48문항) | 원래 정답 | 회전 정답 | 원래 미끼 | 회전 미끼 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["cohort_case_comparisons"]:
        if row["cohort"] == "all" and row["condition"] != "all":
            lines.append(
                f"| {row['condition']} | {row['original_correct']} "
                f"| {row['rotated_correct']} | {row['original_lure']} | {row['rotated_lure']} |"
            )
    lines += ["", "| 선택 라벨 | 원래 | 회전 |", "| --- | ---: | ---: |"]
    for label in "ABCD":
        lines.append(
            f"| {label} | {overall[f'original_selected_{label}']} "
            f"| {overall[f'rotated_selected_{label}']} |"
        )
    lines.append(
        f"| 유효 선택 없음 | {overall['original_without_valid_choice']} "
        f"| {overall['rotated_without_valid_choice']} |"
    )
    lines += [
        "",
        (
            f"유효 선택이 양쪽에 있는 사례 {overall['both_valid_choices']}/192. "
            f"inverse map 후 의미 선택 일치 {overall['semantic_answer_consistent']}건, "
            f"같은 글자 유지 {overall['printed_label_retained']}건이다."
        ),
        "이 회전에는 고정 라벨이 없어 두 값은 동시에 참일 수 없다. 의미 일치는 정답 여부와 다르다.",
        (
            f"정답→오답 {overall['original_correct_to_wrong']}건, "
            f"오답→정답 {overall['original_wrong_to_correct']}건, "
            f"정답→비응답 {overall['original_correct_to_nonanswer']}건, "
            f"오답→비응답 {overall['original_wrong_to_nonanswer']}건이다."
        ),
        "",
        (
            f"적격(trap 미끼·clean 정답)은 {pairs['original_eligible']}/48 "
            f"→ {pairs['rotated_eligible']}/48이다. 기존 후보 생존 {pairs['survived']}세계, "
            f"소실 {pairs['lost']}세계, 새 후보 {pairs['gained']}세계다."
        ),
        "이 변화는 이 개발 자료의 순서 민감성이다. 새로운 일반화·확증 결과로 해석하지 않는다.",
        "",
        "| 집단 | 계획 문항 | 원래 정답 | 회전 정답 | 의미 일치/유효쌍 | 글자 유지/유효쌍 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in summary["cohort_case_comparisons"]:
        if row["condition"] == "all":
            lines.append(
                f"| {row['cohort']} | {row['planned_cases']} | {row['original_correct']} "
                f"| {row['rotated_correct']} "
                f"| {row['semantic_answer_consistent']}/{row['both_valid_choices']} "
                f"| {row['printed_label_retained']}/{row['both_valid_choices']} |"
            )
    lines += [
        "",
        (
            "모든 조건의 미끼 합계에는 CF의 원래 gold 지속 선택이 포함된다. "
            "조건별 표는 JSON/CSV에 따로 남기며 적격 분모에는 trap·clean만 사용한다."
        ),
        (
            "임의 전체 응답을 tokenizer로 다시 해독하지는 않았다. "
            "저장된 score_text를 독립 파싱하고 EOS·ID SHA를 확인했으며, "
            "즉시 선택한 한 토큰 라벨은 고정 ID와 직접 대조했다."
        ),
        "",
        *[f"- {text}" for text in summary["limitations"]],
        "",
    ]
    for name, ids in summary["eligible_world_ids"].items():
        lines.append(f"{name}: " + (", ".join(f"`{value}`" for value in ids) if ids else "없음"))
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--behavior-summary", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(
        not args.output.exists() or not any(args.output.iterdir()),
        "Use a new or empty output directory",
    )
    summary = build_summary(args.run_dir, args.behavior_summary, args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("case_comparisons.csv", summary["cases"]),
        ("world_pairs.csv", summary["worlds"]),
        ("cohort_summary.csv", summary["cohort_case_comparisons"]),
        ("family_summary.csv", summary["family_case_comparisons"]),
        ("world_summary.csv", summary["world_comparisons"]),
    ):
        write_csv(args.output / name, rows)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output / "report.md").write_text(markdown_report(summary), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "audit": summary["audit"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
