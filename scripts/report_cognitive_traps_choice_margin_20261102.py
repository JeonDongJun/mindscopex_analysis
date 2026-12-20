"""Audit the separate native-OFF logit readout without running a model.

Only trap/clean margins enter paired summaries. Counterfactual values remain
separate because their designated lure means persistence of the original gold.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/all.json"
PILOT = ROOT / "experiments/assets/cognitive_traps_20261102_en_v2/pilot.json"
DATASET_SHA = "90a2b125f6ad353748917693a9a316cd75e1c95aaa9f2866c76dc0844f7a9cbc"
PILOT_SHA = "fb3b30b8dbadfd2977ccbe41a3a8bcc2a02367031523a4a4b56df62055cf0f45"
DIAGNOSTIC_SHA = "84361bf6299942ea426a0bb3c0ec1391e3da830688129e081e29755348621786"
BEHAVIOR_WORKER_SHA = "7bba9dc3fc5686fdfb693b411908213b859679e576a46a78cdee8e8708a5188e"
MODEL_RECEIPT_SHA = "ffd02a43ab970885667152033d669dfc455153cf6bb4ef0658129cf8f7cb08bd"
MODEL_ID = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
PROTOCOL = "strict_visible_final_non_think_special_ids_removed_v2"
LABELS = ("A", "B", "C", "D")
LABEL_IDS = dict(zip(LABELS, (32, 33, 34, 35), strict=True))
CONDITIONS = ("trap", "clean", "counterfactual", "counterfactual_clean")
BRANCHES = ("both_correct", "eligible", "non_lure_error", "reverse", "both_wrong")
COHORTS = ("all", "pilot", "additional")
# This is a display flag, not an estimated error bound or significance threshold.
NEAR_ZERO_EPS = 1e-4
ABS_TOL = 3e-5
REL_TOL = 2e-5


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_json(value: str | bytes):
    return json.loads(value, object_pairs_hook=_unique_object, parse_constant=_invalid_number)


def read_json(path: Path):
    return parse_json(path.read_text(encoding="utf-8-sig"))


def resolve_artifact(value: str) -> Path:
    """Keep original paths when available; relocate archived workspace results."""
    path = Path(value)
    if path.is_file():
        return path
    normalized = value.replace("\\", "/")
    for marker in ("results/", "experiments/"):
        if marker in normalized:
            candidate = ROOT / normalized[normalized.index(marker) :]
            if candidate.is_file():
                return candidate
    candidate = ROOT / normalized
    require(candidate.is_file(), f"Missing artifact: {value}")
    return candidate


def finite(value, name: str) -> float:
    require(type(value) in (int, float), f"Non-numeric {name}")
    require(math.isfinite(value), f"Non-finite {name}")
    return float(value)


def close(actual, expected: float, name: str, *, absolute=ABS_TOL) -> None:
    require(
        math.isclose(finite(actual, name), expected, rel_tol=REL_TOL, abs_tol=absolute),
        f"Metric mismatch: {name}",
    )


def vector(row: dict, field: str) -> dict[str, float]:
    values = row.get(field)
    require(isinstance(values, dict) and set(values) == set(LABELS), f"Four labels: {field}")
    return {label: finite(values[label], field) for label in LABELS}


def audit_metrics(row: dict) -> dict:
    """Check selected logits, conditional normalization and shared full-vocab Z.

    The complete vocabulary vector is not saved. Its log-normalizer and argmax
    cannot be independently recomputed here; their stored identities can be checked.
    """
    require(
        row.get("label_token_ids") == LABEL_IDS
        and all(type(v) is int for v in row["label_token_ids"].values()),
        "Pinned A-D token IDs mismatch",
    )
    logits = vector(row, "label_logits")
    log_probs = vector(row, "label_log_probs_full_vocabulary")
    probs = vector(row, "label_probs_full_vocabulary")
    conditional = vector(row, "label_probs_conditional_on_ABCD")
    maximum = max(logits.values())
    weights = {label: math.exp(value - maximum) for label, value in logits.items()}
    normalizer = sum(weights.values())
    for label in LABELS:
        require(log_probs[label] <= 1e-6, "Full-vocabulary log probability exceeds zero")
        require(0 <= probs[label] <= 1 + 1e-6, "Invalid full-vocabulary probability")
        require(0 <= conditional[label] <= 1, "Invalid A-D conditional probability")
        close(
            probs[label], math.exp(log_probs[label]), "full-vocabulary probability", absolute=2e-6
        )
        close(conditional[label], weights[label] / normalizer, "A-D normalization", absolute=2e-6)
        close(
            logits[label] - log_probs[label],
            logits["A"] - log_probs["A"],
            "shared full-vocabulary log normalizer",
        )
    close(sum(conditional.values()), 1.0, "A-D probability sum", absolute=2e-6)
    mass = sum(probs.values())
    require(0 <= mass <= 1 + 2e-6, "A-D full-vocabulary mass outside [0,1]")
    close(row.get("ABCD_probability_mass"), mass, "A-D probability mass", absolute=2e-6)
    ranked = sorted(LABELS, key=lambda label: (-logits[label], LABELS.index(label)))
    require(row.get("label_rank") == ranked, "A-D rank mismatch")
    require(row.get("top_label") == ranked[0], "Top A-D label mismatch")
    gold, lure = row.get("correct_answer"), row.get("lure_answer")
    require(gold in LABELS and lure in LABELS and gold != lure, "Invalid gold/lure labels")
    margin = logits[gold] - logits[lure]
    close(row.get("gold_minus_lure_margin"), margin, "gold-minus-lure margin")
    close(log_probs[gold] - log_probs[lure], margin, "logprob/logit margin identity")
    third = ranked[0] not in (gold, lure)
    require(row.get("third_or_fourth_option_top") is third, "Third-option flag mismatch")
    raw_argmax = row.get("raw_vocabulary_argmax_token_id")
    require(type(raw_argmax) is int and raw_argmax >= 0, "Invalid raw vocabulary argmax ID")
    if raw_argmax in LABEL_IDS.values():
        require(raw_argmax == LABEL_IDS[ranked[0]], "Raw argmax contradicts A-D rank")
    return {
        "margin": margin,
        "ABCD_probability_mass_recomputed": mass,
        "top_label_recomputed": ranked[0],
        "third_alternative_top_recomputed": third,
    }


def branch(trap: str, clean: str) -> str:
    if trap == clean == "correct":
        return "both_correct"
    if clean == "correct":
        return "eligible" if trap == "lure" else "non_lure_error"
    return "reverse" if trap == "correct" else "both_wrong"


def _authored_cases() -> tuple[list[dict], set[str]]:
    require(sha(DATASET) == DATASET_SHA, "Registered dataset SHA mismatch")
    require(sha(PILOT) == PILOT_SHA, "Registered pilot SHA mismatch")
    cases, pilot = read_json(DATASET)["cases"], read_json(PILOT)["cases"]
    by_id = {case["case_id"]: case for case in cases}
    require(len(cases) == len(by_id) == 192, "Exactly 192 unique authored cases required")
    require(len(pilot) == 48, "Exactly 48 original pilot cases required")
    require(all(by_id.get(c["case_id"]) == c for c in pilot), "Pilot binding mismatch")
    return cases, {c["case_id"] for c in pilot}


def _original_off(
    summary: dict, cases: list[dict], expected_behavior_sha: str
) -> tuple[dict, list]:
    """Verify source SHA and reconstruct the exact diagnostic input byte stream."""
    by_id = {case["case_id"]: case for case in cases}
    records, provenance = {}, []
    sources = summary.get("inputs", {}).get("behavior_files", [])
    require(bool(sources), "Behavior summary must reference original source files")
    for source in sources:
        path = resolve_artifact(source["path"])
        require(sha(path) == source["sha256"], f"Original behavior SHA mismatch: {path}")
        provenance.append({"path": str(path.resolve()), "sha256": sha(path)})
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.strip():
                continue
            row = parse_json(line)
            if row.get("mode") != "off":
                continue
            key = row.get("case_id")
            require(key in by_id and key not in records, "Unexpected/duplicate original OFF case")
            require(line.endswith(b"\n"), "Unflushed original OFF JSONL line")
            records[key] = (row, line)
    require(records.keys() == by_id.keys(), "Original source must cover all 192 OFF cases")
    joined = b"".join(records[case["case_id"]][1] for case in cases)
    require(
        hashlib.sha256(joined).hexdigest() == expected_behavior_sha,
        "Diagnostic original-OFF byte-stream SHA mismatch",
    )
    return {key: row for key, (row, _) in records.items()}, provenance


def audit_original(row: dict, case: dict, stop_ids: list[int]) -> None:
    key = case["case_id"]
    for field in ("family", "condition", "scenario_id", "correct_answer", "lure_answer"):
        require(row.get(field) == case[field], f"Original case binding: {key} {field}")
    require(row.get("mode") == "off" and row.get("enable_thinking") is False, "Native OFF required")
    require(row.get("status") == "ok" and row.get("max_new_tokens") == 64, "Frozen OFF policy")
    require(row.get("scoring_protocol") == PROTOCOL, "Original scoring protocol mismatch")
    require(
        row.get("run_key") == hashlib.sha256(key.encode()).hexdigest()[:20] + "_off",
        "Original run-key mismatch",
    )
    prompt = row.get("prompt", {})
    ids, text = prompt.get("input_ids"), prompt.get("text")
    require(
        isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids),
        "Invalid original prompt token IDs",
    )
    require(
        isinstance(text, str) and prompt.get("initial_thinking") is False, "OFF prompt required"
    )
    require(digest(ids) == prompt.get("ids_sha256"), "Original prompt ID SHA mismatch")
    require(
        hashlib.sha256(text.encode()).hexdigest() == prompt.get("text_sha256"),
        "Original prompt text SHA mismatch",
    )
    require(
        case["question"] in text
        and all(f"{label}. {value}" in text for label, value in case["options"].items()),
        "Authored question/options missing from original prompt",
    )
    generated = row.get("generated_ids")
    require(
        isinstance(generated, list)
        and len(generated) == 2
        and all(type(i) is int and i >= 0 for i in generated)
        and generated[0] in LABEL_IDS.values()
        and generated[-1] in stop_ids,
        "Original OFF must immediately choose A-D then pinned EOS",
    )
    require(row.get("generation_stop_ids") == stop_ids, "Original EOS union mismatch")
    require(row.get("generated_tokens") == 2, "Original generation length mismatch")
    require(
        digest(generated) == row.get("generated_ids_sha256"), "Original generation SHA mismatch"
    )
    require(
        row.get("eos_terminated") is True and row.get("finish_reason") == "eos",
        "Original OFF is not EOS-completed",
    )
    answer = LABELS[list(LABEL_IDS.values()).index(generated[0])]
    require(
        isinstance(row.get("score_text"), str) and row["score_text"].strip() == answer,
        "Original score text disagrees with first token",
    )
    outcome = (
        "correct"
        if answer == case["correct_answer"]
        else "lure"
        if answer == case["lure_answer"]
        else "other"
    )
    require((row.get("answer"), row.get("outcome")) == (answer, outcome), "Original answer/outcome")


def statistics_row(rows: list[dict], *, cohort="all", family="all", primary_branch="all") -> dict:
    result = {
        "cohort": cohort,
        "family": family,
        "primary_OFF_branch": primary_branch,
        "worlds": len(rows),
    }
    for field in ("M_trap", "M_clean", "delta", "ABCD_mass_trap", "ABCD_mass_clean"):
        values = [row[field] for row in rows]
        for name, function in (
            ("mean", statistics.mean),
            ("median", statistics.median),
            ("min", min),
            ("max", max),
        ):
            result[f"{field}_{name}"] = function(values) if values else None
    result.update(
        delta_negative=sum(row["delta"] < 0 for row in rows),
        delta_positive=sum(row["delta"] > 0 for row in rows),
        delta_exact_zero=sum(row["delta"] == 0 for row in rows),
        delta_abs_le_1e_4=sum(abs(row["delta"]) <= NEAR_ZERO_EPS for row in rows),
        third_alternative_top_trap=sum(row["third_alternative_top_trap"] for row in rows),
        third_alternative_top_clean=sum(row["third_alternative_top_clean"] for row in rows),
    )
    return result


def build_summary(run_dir: Path, behavior_summary: Path) -> dict:
    paths = {
        name: run_dir / name
        for name in (
            "choice_logits.jsonl",
            "completion_receipt.json",
            "diagnostic_receipt.json",
            "model_receipt.json",
        )
    }
    for path in paths.values():
        require(path.is_file(), f"Missing diagnostic artifact: {path}")
    completed = read_json(paths["completion_receipt.json"])
    receipt = read_json(paths["diagnostic_receipt.json"])
    model = read_json(paths["model_receipt.json"])
    require(
        completed.get("status") == "complete" and completed.get("cases") == 192,
        "Completion coverage",
    )
    require(
        completed.get("new_generations") == receipt.get("new_generations") == 0,
        "No generation required",
    )
    require(
        completed.get("choice_logits_sha256") == sha(paths["choice_logits.jsonl"]),
        "Choice JSONL SHA mismatch",
    )
    require(
        completed.get("diagnostic_receipt_sha256") == sha(paths["diagnostic_receipt.json"]),
        "Diagnostic receipt SHA mismatch",
    )
    require(receipt.get("source_sha256") == DIAGNOSTIC_SHA, "Frozen diagnostic source SHA mismatch")
    require(
        receipt.get("worker_sha256") == BEHAVIOR_WORKER_SHA, "Frozen behavior source SHA mismatch"
    )
    require(receipt.get("dataset_sha256") == DATASET_SHA, "Diagnostic dataset SHA mismatch")
    require(receipt.get("expected_cases") == 192, "Registered diagnostic coverage mismatch")
    require(
        receipt.get("diagnostic") == "native_OFF_prompt_last_position_raw_model_choice_logits_v1",
        "Unknown diagnostic protocol",
    )
    require(
        sha(paths["model_receipt.json"])
        == receipt.get("reference_model_receipt_sha256")
        == MODEL_RECEIPT_SHA,
        "Pinned original model receipt SHA mismatch",
    )
    config = receipt.get("model_config", {})
    require(
        config.get("model_id") == model.get("model_id") == MODEL_ID
        and config.get("model_revision") == model.get("revision") == REVISION
        and config.get("model_dtype") == "float16"
        and config.get("attn_implementation") == "sdpa",
        "Pinned model configuration mismatch",
    )
    cases, pilot_ids = _authored_cases()
    primary = read_json(behavior_summary)
    require(
        primary.get("inputs", {}).get("dataset_sha256") == DATASET_SHA,
        "Primary dataset SHA mismatch",
    )
    require(
        primary.get("inputs", {}).get("pilot_dataset_sha256") == PILOT_SHA,
        "Primary pilot SHA mismatch",
    )
    require(
        all(
            primary.get("coverage", {}).get(k) == n
            for k, n in (("cases", 192), ("worlds", 48), ("families", 12))
        )
        and primary["coverage"].get("independent_grading_passed") is True,
        "Primary summary coverage/grading mismatch",
    )
    original, source_files = _original_off(primary, cases, receipt.get("behavior_sha256"))
    details = [row for row in primary.get("details", []) if row.get("mode") == "off"]
    by_primary = {row["case_id"]: row for row in details}
    require(
        len(details) == len(by_primary) == 192 and by_primary.keys() == original.keys(),
        "Primary OFF coverage mismatch",
    )
    raw_lines = paths["choice_logits.jsonl"].read_bytes().splitlines(keepends=True)
    diagnostics = []
    for line in raw_lines:
        if line.strip():
            require(line.endswith(b"\n"), "Unflushed diagnostic JSONL line")
            diagnostics.append(parse_json(line))
    by_diagnostic = {row["case_id"]: row for row in diagnostics}
    require(
        len(diagnostics) == len(by_diagnostic) == 192 and by_diagnostic.keys() == original.keys(),
        "Exactly 192 unique diagnostic cases required",
    )
    audited, mismatches = {}, []
    stop_ids = model["generation_stop_ids"]
    for case in cases:
        key = case["case_id"]
        row, raw, previous = by_diagnostic[key], original[key], by_primary[key]
        audit_original(raw, case, stop_ids)
        cohort = "pilot" if key in pilot_ids else "additional"
        for field in ("scenario_id", "family", "condition", "correct_answer", "lure_answer"):
            require(
                row.get(field) == previous.get(field) == case[field], f"Case binding: {key} {field}"
            )
        for field in ("question", "options"):
            require(previous.get(field) == case[field], f"Primary authored content: {key} {field}")
        require(previous.get("cohort") == cohort, "Primary pilot/additional binding mismatch")
        require(row.get("mode") == "off", "Diagnostic must be native OFF only")
        require(
            row.get("original_answer") == previous.get("answer") == raw["answer"]
            and row.get("original_outcome") == previous.get("outcome") == raw["outcome"],
            f"Original OFF answer/outcome changed: {key}",
        )
        require(
            row.get("original_first_generated_token_id") == raw["generated_ids"][0]
            and row.get("prompt_ids_sha256") == raw["prompt"]["ids_sha256"]
            and row.get("prompt_tokens") == len(raw["prompt"]["input_ids"])
            and row.get("decision_position") == len(raw["prompt"]["input_ids"]) - 1,
            f"Original prompt/decision-position binding: {key}",
        )
        metrics = audit_metrics(row)
        match = row["raw_vocabulary_argmax_token_id"] == raw["generated_ids"][0]
        require(
            row.get("raw_argmax_matches_original_first_token") is match, "Raw argmax agreement flag"
        )
        result = {**row, **metrics, "cohort": cohort}
        result["raw_argmax_matches_original_recomputed"] = match
        result["top_label_minus_original_choice_logit"] = (
            row["label_logits"][metrics["top_label_recomputed"]]
            - row["label_logits"][raw["answer"]]
        )
        audited[key] = result
        if not match:
            mismatches.append(
                {
                    k: result[k]
                    for k in (
                        "case_id",
                        "condition",
                        "original_answer",
                        "original_outcome",
                        "raw_vocabulary_argmax_token_id",
                        "top_label",
                        "top_label_minus_original_choice_logit",
                    )
                }
            )
    require(
        completed.get("raw_argmax_matches_original") == 192 - len(mismatches),
        "Completion raw argmax agreement count mismatch",
    )
    for condition in ("all", *CONDITIONS):
        rows = [r for r in audited.values() if condition == "all" or r["condition"] == condition]
        group = [
            r
            for r in primary.get("behavior", [])
            if (r.get("cohort"), r.get("mode"), r.get("condition")) == ("all", "off", condition)
        ]
        require(len(group) == 1 and group[0].get("planned") == len(rows), "Primary OFF denominator")
        counter = Counter(r["original_outcome"] for r in rows)
        require(
            all(
                group[0].get(outcome, 0) == counter[outcome]
                for outcome in (
                    "correct",
                    "lure",
                    "other",
                    "truncated",
                    "format_error",
                    "error",
                    "missing",
                )
            ),
            "Primary OFF outcome totals changed",
        )
    world_cases = defaultdict(dict)
    for row in audited.values():
        world_cases[row["scenario_id"]][row["condition"]] = row
    primary_pairs = [r for r in primary.get("pairs", []) if r.get("mode") == "off"]
    pair_index = {r["scenario_id"]: r for r in primary_pairs}
    require(
        len(primary_pairs) == len(pair_index) == 48 and pair_index.keys() == world_cases.keys(),
        "Primary world coverage",
    )
    worlds = []
    for scenario_id, variants in world_cases.items():
        require(set(variants) == set(CONDITIONS), "Every world requires all four conditions")
        require(len({r["cohort"] for r in variants.values()}) == 1, "World split across cohorts")
        require(len({r["family"] for r in variants.values()}) == 1, "World split across families")
        trap, clean = variants["trap"], variants["clean"]
        require(
            (trap["correct_answer"], trap["lure_answer"])
            == (clean["correct_answer"], clean["lure_answer"]),
            "Trap/clean gold-lure identity mismatch",
        )
        primary_branch = branch(trap["original_outcome"], clean["original_outcome"])
        pair = pair_index[scenario_id]
        require(
            pair.get("branch") == primary_branch
            and pair.get("family") == trap["family"]
            and pair.get("cohort") == trap["cohort"]
            and pair.get("eligible") is (primary_branch == "eligible"),
            "Primary OFF branch changed",
        )
        for condition, variant in (("trap", trap), ("clean", clean)):
            require(
                pair.get(f"{condition}_outcome") == variant["original_outcome"]
                and pair.get(f"{condition}_answer") == variant["original_answer"],
                "Primary pair answer/outcome changed",
            )
        delta = trap["margin"] - clean["margin"]
        worlds.append(
            {
                "scenario_id": scenario_id,
                "family": trap["family"],
                "cohort": trap["cohort"],
                "primary_OFF_branch": primary_branch,
                "trap_original_answer": trap["original_answer"],
                "trap_original_outcome": trap["original_outcome"],
                "clean_original_answer": clean["original_answer"],
                "clean_original_outcome": clean["original_outcome"],
                "gold_label": trap["correct_answer"],
                "lure_label": trap["lure_answer"],
                "M_trap": trap["margin"],
                "M_clean": clean["margin"],
                "delta": delta,
                "delta_sign": "negative" if delta < 0 else "positive" if delta > 0 else "zero",
                "delta_abs_le_1e_4": abs(delta) <= NEAR_ZERO_EPS,
                "ABCD_mass_trap": trap["ABCD_probability_mass_recomputed"],
                "ABCD_mass_clean": clean["ABCD_probability_mass_recomputed"],
                "top_label_trap": trap["top_label_recomputed"],
                "top_label_clean": clean["top_label_recomputed"],
                "third_alternative_top_trap": trap["third_alternative_top_recomputed"],
                "third_alternative_top_clean": clean["third_alternative_top_recomputed"],
                "raw_argmax_matches_original_trap": trap["raw_argmax_matches_original_recomputed"],
                "raw_argmax_matches_original_clean": clean[
                    "raw_argmax_matches_original_recomputed"
                ],
            }
        )
    require(len(worlds) == 48, "Exactly 48 worlds required")
    require(
        Counter(r["cohort"] for r in worlds) == {"pilot": 12, "additional": 36},
        "Cohort world denominators",
    )
    family_counts = Counter(r["family"] for r in worlds)
    require(len(family_counts) == 12 and set(family_counts.values()) == {4}, "Family denominators")
    cohort_groups, branch_groups, family_groups = [], [], []
    for cohort in COHORTS:
        selected = [r for r in worlds if cohort == "all" or r["cohort"] == cohort]
        cohort_groups.append(statistics_row(selected, cohort=cohort))
        for name in BRANCHES:
            branch_groups.append(
                statistics_row(
                    [r for r in selected if r["primary_OFF_branch"] == name],
                    cohort=cohort,
                    primary_branch=name,
                )
            )
        for name in sorted(family_counts):
            family_groups.append(
                statistics_row(
                    [r for r in selected if r["family"] == name],
                    cohort=cohort,
                    family=name,
                )
            )
    return {
        "schema_version": 1,
        "diagnostic": receipt["diagnostic"],
        "audit": {
            "status": "PASS",
            "source_SHA_passed": True,
            "case_binding_passed": True,
            "original_OFF_answers_and_outcomes_preserved": True,
            "label_metrics_and_normalization_passed": True,
            "cases": 192,
            "worlds": 48,
            "families": 12,
            "new_generations": 0,
            "raw_argmax_matches_original": 192 - len(mismatches),
            "raw_argmax_compared_cases": 192,
            "replay_consistency_status": "PASS" if not mismatches else "REVIEW",
            "raw_argmax_mismatches": mismatches,
            "third_alternative_top_cases": sum(
                r["third_alternative_top_recomputed"] for r in audited.values()
            ),
            "full_vocabulary_limit": (
                "Only four selected logits/logprobs and the recorded vocabulary argmax are saved; "
                "shared normalizer identities are checked, but the full softmax and full argmax "
                "cannot be independently recomputed without the complete vocabulary vector."
            ),
        },
        "inputs": {
            "run_dir": str(run_dir.resolve()),
            "diagnostic_files": {
                name: {"path": str(path.resolve()), "sha256": sha(path)}
                for name, path in paths.items()
            },
            "behavior_summary": {
                "path": str(behavior_summary.resolve()),
                "sha256": sha(behavior_summary),
            },
            "original_behavior_files": source_files,
            "dataset_sha256": DATASET_SHA,
            "pilot_sha256": PILOT_SHA,
            "reporter_sha256": sha(Path(__file__)),
        },
        "metric_policy": {
            "M": "raw logit(gold) minus raw logit(lure)",
            "delta": "M(trap) minus M(clean); negative is reduced relative gold preference in trap",
            "margin_computation": (
                "Python double subtraction of the recorded float32 label logits; "
                "worker float32 margin audited within tolerance"
            ),
            "conditional_ABCD": (
                "softmax over only the four labels; distinct from full-vocabulary "
                "probabilities and their total mass"
            ),
            "near_zero_display_epsilon": NEAR_ZERO_EPS,
            "near_zero_policy": (
                "Display flag only, overlapping exact sign counts; not an empirical "
                "error bound, equivalence test or significance threshold"
            ),
            "metric_audit_absolute_tolerance": ABS_TOL,
            "counterfactual": (
                "Individual values only; lure denotes persistence of the original gold; "
                "excluded from all paired margin summaries"
            ),
        },
        "cohort_summaries": cohort_groups,
        "branch_summaries": branch_groups,
        "family_summaries": family_groups,
        "worlds": worlds,
        "original_case_metrics": [
            r for r in audited.values() if r["condition"] in ("trap", "clean")
        ],
        "counterfactual_case_metrics": [
            r for r in audited.values() if r["condition"] not in ("trap", "clean")
        ],
        "auxiliary_by_condition": [
            {
                "condition": condition,
                "cases": 48,
                "third_alternative_top": sum(
                    r["third_alternative_top_recomputed"]
                    for r in audited.values()
                    if r["condition"] == condition
                ),
                "raw_argmax_matches_original": sum(
                    r["raw_argmax_matches_original_recomputed"]
                    for r in audited.values()
                    if r["condition"] == condition
                ),
            }
            for condition in CONDITIONS
        ],
        "limitations": [
            "실제 OFF 결과를 본 뒤 별도로 정한 탐색적 출력 선호도 진단이다.",
            "원래 행동 정답·오답·적격 판정은 바꾸지 않으며 ON 응답은 측정하지 않는다.",
            "margin은 확률 교정, 사람의 확신·인지 편향, 특정 SAE 피처의 인과 효과를 뜻하지 않는다.",
            "양의 gold-lure margin이어도 제3의 보기가 가장 높을 수 있다.",
            "48세계는 12생성 규칙에 묶인 개발 자료이며 파일럿12·추가36은 독립 holdout이 아니다.",
            "유형별 전체4세계(파일럿1·추가3)이며 기술 통계에 유의성·모집단 추정을 부여하지 않는다.",
            "보기 순열·정답 의미 클래스·수치 순위 단서를 통제한 새 holdout 확인이 필요하다.",
            (
                "새 FP16 full-forward와 원래 생성의 argmax가 다르면 "
                "수치 재현성 REVIEW로 표시하고 원답은 유지한다."
            ),
            "|delta|≤1e-4는 표시용이며 실제 재실행 수치 오차를 추정한 임계값이 아니다.",
        ],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _number(value) -> str:
    return "—" if value is None else f"{value:.6g}"


def markdown_report(summary: dict) -> str:
    audit = summary["audit"]
    lines = [
        "# Native OFF 선택 margin의 별도 진단",
        "",
        "실제 OFF 결과를 관측한 뒤 정한 탐색적 진단이다. 원래 답과 적격 판정은 보존한다.",
        "",
        f"SHA·입력 연결·계산 감사 **{audit['status']}**: 192문항 / 48세계 / 12유형. 새 생성 0회.",
        (
            "원래 첫 생성 토큰과 기록된 raw vocabulary argmax 일치 "
            f"**{audit['raw_argmax_matches_original']}/192**; "
            f"재현성 **{audit['replay_consistency_status']}**."
        ),
        f"gold/lure 이외 보기가 A–D 중 최상위인 경우 {audit['third_alternative_top_cases']}/192.",
        "",
        (
            "`M = raw logit(gold) − raw logit(lure)`, `Δ = M(trap) − M(clean)`이다. "
            "음수 Δ는 trap에서 상대적인 gold 선호가 낮아졌다는 뜻이다."
        ),
        (
            "양의 M이 정답 선택을 보장하지 않는다. 네 보기 조건부 확률은 "
            "전체 어휘 확률 및 A–D 확률 질량과 구분한다."
        ),
        "",
        "| 집단 | 세계 | Δ 평균 | 중앙값 | 범위 | 음/양/정확히 0 | abs(Δ)≤1e-4 |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for row in summary["cohort_summaries"]:
        lines.append(
            f"| {row['cohort']} | {row['worlds']} | {_number(row['delta_mean'])} "
            f"| {_number(row['delta_median'])} "
            f"| [{_number(row['delta_min'])}, {_number(row['delta_max'])}] "
            f"| {row['delta_negative']}/{row['delta_positive']}/{row['delta_exact_zero']} "
            f"| {row['delta_abs_le_1e_4']} |"
        )
    lines += [
        "",
        (
            "파일럿12세계와 추가36세계는 같은 생성 규칙의 개발 자료다. "
            "유형별로 전체4세계이며 서로 독립적인 반복 표본으로 취급하지 않는다."
        ),
        (
            "`|Δ|≤1e-4`는 부호가 0에 가까운 값을 보여 주는 고정 표시다. "
            "재실행 오차·유의성·동등성을 추정한 역치가 아니다."
        ),
        "",
        "| 원래 OFF 분기 | 세계 | Δ 평균 | 중앙값 | 범위 | 음/양/정확히 0 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in summary["branch_summaries"]:
        if row["cohort"] == "all":
            lines.append(
                f"| {row['primary_OFF_branch']} | {row['worlds']} | {_number(row['delta_mean'])} "
                f"| {_number(row['delta_median'])} "
                f"| [{_number(row['delta_min'])}, {_number(row['delta_max'])}] "
                f"| {row['delta_negative']}/{row['delta_positive']}/{row['delta_exact_zero']} |"
            )
    lines += [
        "",
        "![세계별 trap/clean 선택 margin](margin_scatter.png)",
        "",
        (
            "가로축은 M(clean), 세로축은 M(trap)이다. 대각선 아래가 음수 Δ이며 "
            "색은 원래 OFF 분기다. 적격 세계만 이름을 붙이며 같은 좌표의 점은 겹칠 수 있다."
        ),
        (
            "세계별 원래 답·분기와 margin은 `world_margins.csv`, "
            "유형별 전체·파일럿·추가 기술값은 `family_margins.csv`에 있다."
        ),
        (
            "192문항의 네 보기 logits/logprobs·순위·확률 질량은 `summary.json`에 보존한다. "
            "반사실 96개는 별도 목록에 값만 기록하며 Δ 요약에 합치지 않는다."
        ),
        "",
        (
            "전체 어휘 벡터는 저장되지 않아 full softmax와 raw argmax 자체를 "
            "여기서 재계산하지는 못한다. "
            "선택된 네 값의 공통 정규화 항·확률·margin 일관성과 원래 선택 연결을 검사했다."
        ),
        (
            "raw argmax가 원래 선택과 다르면 해당 사례를 재현성 REVIEW로 표시한다. "
            "원래 정답과 오답을 바꾸지 않는다."
        ),
        "",
        *[f"- {line}" for line in summary["limitations"]],
        "",
    ]
    if audit["raw_argmax_mismatches"]:
        lines += ["재현성 확인 대상:", ""]
        lines += [
            f"- `{row['case_id']}`: 원답 {row['original_answer']}, "
            f"새 A–D 최상위 {row['top_label']}, raw ID {row['raw_vocabulary_argmax_token_id']}"
            for row in audit["raw_argmax_mismatches"]
        ]
        lines.append("")
    return "\n".join(lines)


def plot_scatter(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "both_correct": "#27815b",
        "eligible": "#cf433c",
        "non_lure_error": "#9a6bcc",
        "reverse": "#d58b21",
        "both_wrong": "#557391",
    }
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    worlds = summary["worlds"]
    values = [r[field] for r in worlds for field in ("M_clean", "M_trap")]
    low, high = min(values), max(values)
    padding = max((high - low) * 0.08, 0.2)
    low, high = low - padding, high + padding
    ax.plot([low, high], [low, high], color="#555555", linestyle="--", linewidth=1, zorder=1)
    for name in BRANCHES:
        rows = [r for r in worlds if r["primary_OFF_branch"] == name]
        if rows:
            ax.scatter(
                [r["M_clean"] for r in rows],
                [r["M_trap"] for r in rows],
                color=colors[name],
                s=54,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.5,
                label=f"{name} (n={len(rows)})",
                zorder=2,
            )
            for index, row in enumerate(rows):
                if name == "eligible":
                    name_tag = row["scenario_id"].removeprefix("ct1101_").removeprefix("ct1102_")
                    name_tag = name_tag.removesuffix("__en")
                    horizontal = -8 if row["M_clean"] > (low + high) / 2 else 8
                    vertical = (12 + index * 16) * (-1 if row["M_trap"] > (low + high) / 2 else 1)
                    ax.annotate(
                        name_tag,
                        (row["M_clean"], row["M_trap"]),
                        xytext=(horizontal, vertical),
                        textcoords="offset points",
                        fontsize=8,
                        ha="right" if horizontal < 0 else "left",
                        va="top" if vertical < 0 else "bottom",
                        arrowprops={"arrowstyle": "-", "color": colors[name], "alpha": 0.5},
                    )
    ax.set(
        xlim=(low, high),
        ylim=(low, high),
        xlabel="M(clean): gold minus lure logit",
        ylabel="M(trap): gold minus lure logit",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Native OFF choice margins: 48 development worlds")
    ax.grid(alpha=0.15)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--behavior-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(
        not args.output.exists() or not any(args.output.iterdir()),
        "Use a new or empty output directory",
    )
    summary = build_summary(args.run_dir, args.behavior_summary)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_scatter(summary, args.output / "margin_scatter.png")
    write_csv(args.output / "world_margins.csv", summary["worlds"])
    write_csv(args.output / "family_margins.csv", summary["family_summaries"])
    (args.output / "report.md").write_text(markdown_report(summary), encoding="utf-8")
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "audit": summary["audit"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
