"""Audit downloaded pilot artifacts and render descriptive, standalone reports.

No inference or tensor checkpoint is loaded. Each compressed sparse file is
opened once, with its compressed SHA256 computed during the same streaming pass.
Missing/error/truncated outputs retain their planned denominators. Sparse feature
IDs are always namespaced by the pinned checkpoint and layer.
"""

# Keep the standalone HTML and JavaScript source on authored lines.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ("correct", "lure", "other", "format_error", "truncated", "error", "missing")
REGIONS = ("prompt_query", "prompt_facts")
PAIRED_REGIONS = (*REGIONS, "answer_prediction")
VALID_FINAL_OUTCOMES = {"correct", "lure", "other"}
LURE_INTERPRETATION = (
    "counterfactual·counterfactual_clean의 lure는 원래 정답을 계속 고른 오류이므로, "
    "모든 조건의 지정 오답 합계를 trap 효과로 해석하지 않는다."
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def jsonl(path):
    if Path(path).exists():
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def resolve_artifact(root, recorded, *, run_key=None, kind=None):
    """Resolve remote absolute receipts after downloading their directory tree."""
    root = Path(root)
    text = str(recorded or "").replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    candidates = [Path(text), root / text]
    if run_key:
        candidates.append(root / "states" / run_key / name)
    if kind:
        candidates.append(root / kind / name)
    candidates.append(root / name)
    for marker in ("experiments/", "results/"):
        if marker in text:
            candidates.append(ROOT / text[text.index(marker) :])
    return next((path for path in candidates if path.is_file()), None)


class Issues:
    def __init__(self):
        self.items = {}

    def add(self, code, detail="", level="error"):
        item = self.items.setdefault(
            code, {"code": code, "level": level, "count": 0, "examples": []}
        )
        item["count"] += 1
        if detail and len(item["examples"]) < 5:
            item["examples"].append(str(detail))

    def rows(self):
        return [self.items[key] for key in sorted(self.items)]


class HashReader:
    def __init__(self, raw):
        self.raw, self.hash = raw, hashlib.sha256()

    def read(self, size=-1):
        data = self.raw.read(size)
        self.hash.update(data)
        return data


def visible_answer(text, initial_thinking=False):
    thinking, cursor, visible = initial_thinking, 0, []
    for match in re.finditer(r"</?think>", text, flags=re.IGNORECASE):
        if not thinking:
            visible.append(text[cursor : match.start()])
        opening = not match.group().startswith("</")
        if opening == thinking:
            return None
        thinking, cursor = opening, match.end()
    if thinking:
        return None
    visible.append(text[cursor:])
    match = re.fullmatch(r"\s*(?:(?:[Aa]nswer|정답)\s*:\s*)?([A-D])\s*", "".join(visible))
    return match[1] if match else None


def independently_score(row, case):
    if row.get("status") == "error":
        return "error", None
    answer = visible_answer(
        row.get("score_text", ""), row.get("prompt", {}).get("initial_thinking", False)
    )
    if row.get("finish_reason") == "length":
        return "truncated", answer
    if answer is None:
        return "format_error", None
    return (
        "correct"
        if answer == case["correct_answer"]
        else "lure"
        if answer == case["lure_answer"]
        else "other"
    ), answer


def common_prompt_keys(off, on, case):
    def keys(row):
        prompt = row.get("prompt", {})
        start = prompt.get("text", "").rfind(case["question"])
        if start < 0:
            return set()
        output = set()
        for token_id, offset in zip(prompt.get("input_ids", []), prompt.get("offsets", [])):
            left, right = offset
            if start <= left < right <= start + len(case["question"]):
                output.add((left - start, right - start, token_id))
        return output

    return keys(off) & keys(on)


def row_scope(row):
    regions = row.get("regions", [])
    if any(
        region.startswith("prompt_fact_")
        or region in {"prompt_query", "prompt_options", "generation_reasoning", "generation_final"}
        for region in regions
    ):
        return "content"
    if any(
        region in {"prompt_template", "generation_special", "generation_delimiter"}
        for region in regions
    ):
        return "special_template"
    return "unaligned"


def normalized_regions(row, *, valid_final=None):
    regions = set(
        "prompt_facts" if value.startswith("prompt_fact_") else value
        for value in row.get("regions", ["unannotated"])
    )
    valid_final = row.get("outcome") in VALID_FINAL_OUTCOMES if valid_final is None else valid_final
    if valid_final:
        if row.get("is_answer_prediction_position"):
            regions.add("answer_prediction")
        if row.get("is_final_label"):
            regions.add("final_answer_label")
    return regions


def _counter(values):
    counts = Counter(values)
    return {outcome: counts[outcome] for outcome in OUTCOMES}


def generation_costs(cases, behavior, config):
    """Describe observed work; absent measurements are never replaced by zero."""
    rows = []

    def measured(selected, field):
        return [
            row[field]
            for row in selected
            if isinstance(row.get(field), (int, float))
            and not isinstance(row[field], bool)
            and math.isfinite(row[field])
            and row[field] >= 0
        ]

    for mode in ("off", "on"):
        observed = [row for (case_id, row_mode), row in behavior.items() if row_mode == mode]
        for cohort in ("all_observed", "valid_completed"):
            selected = (
                observed
                if cohort == "all_observed"
                else [row for row in observed if row["outcome"] in VALID_FINAL_OUTCOMES]
            )
            tokens = measured(selected, "generated_tokens")
            times = measured(selected, "elapsed_seconds")
            rows.append(
                {
                    "mode": mode,
                    "cohort": cohort,
                    "planned_runs": len(cases),
                    "observed_runs": len(observed),
                    "selected_runs": len(selected),
                    "missing_runs": len(cases) - len(observed),
                    "truncated_runs": sum(row["outcome"] == "truncated" for row in selected),
                    "error_runs": sum(row["outcome"] == "error" for row in selected),
                    "configured_max_new_tokens": config.get("max_new_tokens_" + mode),
                    "observed_budget_values": sorted(set(measured(selected, "max_new_tokens"))),
                    "token_observations": len(tokens),
                    "missing_token_measurements": len(selected) - len(tokens),
                    "generated_tokens_sum": sum(tokens) if tokens else None,
                    "generated_tokens_mean": statistics.fmean(tokens) if tokens else None,
                    "generated_tokens_median": statistics.median(tokens) if tokens else None,
                    "generated_tokens_max": max(tokens) if tokens else None,
                    "time_observations": len(times),
                    "missing_time_measurements": len(selected) - len(times),
                    "elapsed_seconds_sum": sum(times) if times else None,
                    "elapsed_seconds_median": statistics.median(times) if times else None,
                }
            )
    return rows


def audit_behavior(cases, behavior, issues):
    by_id = {case["case_id"]: case for case in cases}
    rows, keys = {}, {}
    for row in behavior:
        case_id, mode = row["case_id"], row.get("mode")
        if case_id not in by_id or mode not in {"off", "on"}:
            issues.add("unexpected_behavior_sample", (case_id, mode))
            continue
        key = case_id, mode
        if key in rows:
            issues.add("duplicate_behavior_sample", key)
        case = by_id[case_id]
        for field in ("family", "condition", "correct_answer", "lure_answer"):
            if row.get(field) != case[field]:
                issues.add("behavior_metadata_mismatch", (key, field))
        outcome, answer = independently_score(row, case)
        if (outcome, answer) != (row.get("outcome"), row.get("answer")):
            issues.add("independent_behavior_score_mismatch", key)
        if row.get("status") == "ok":
            generated = row.get("generated_ids", [])
            if len(generated) != row.get("generated_tokens"):
                issues.add("generated_token_count_mismatch", key)
            if row.get("generated_ids_sha256") != digest(generated):
                issues.add("generated_token_hash_mismatch", key)
            if row.get("prompt", {}).get("ids_sha256") != digest(
                row.get("prompt", {}).get("input_ids", [])
            ):
                issues.add("prompt_token_hash_mismatch", key)
        rows[key] = {**row, "outcome": outcome, "answer": answer}
        if row["run_key"] in keys and keys[row["run_key"]] != key:
            issues.add("run_key_collision", row["run_key"])
        keys[row["run_key"]] = key
    records = []
    for case in cases:
        for mode in ("off", "on"):
            row = rows.get((case["case_id"], mode))
            records.append(
                {
                    "case_id": case["case_id"],
                    "scenario_id": case["scenario_id"],
                    "family": case["family"],
                    "condition": case["condition"],
                    "mode": mode,
                    "outcome": row["outcome"] if row else "missing",
                    "answer": row.get("answer") if row else None,
                    "generated_tokens": row.get("generated_tokens") if row else None,
                    "elapsed_seconds": row.get("elapsed_seconds") if row else None,
                }
            )
    summaries = []
    for mode in ("off", "on"):
        for family in ["ALL", *sorted({case["family"] for case in cases})]:
            for condition in ["ALL", *sorted({case["condition"] for case in cases})]:
                selected = [
                    r
                    for r in records
                    if r["mode"] == mode
                    and (family == "ALL" or r["family"] == family)
                    and (condition == "ALL" or r["condition"] == condition)
                ]
                if selected:
                    summaries.append(
                        {
                            "mode": mode,
                            "family": family,
                            "condition": condition,
                            "planned": len(selected),
                            **_counter(r["outcome"] for r in selected),
                        }
                    )
    transitions = []
    for case in cases:
        off = rows.get((case["case_id"], "off"), {})
        on = rows.get((case["case_id"], "on"), {})
        transitions.append(
            {
                "case_id": case["case_id"],
                "family": case["family"],
                "condition": case["condition"],
                "off": off.get("outcome", "missing"),
                "on": on.get("outcome", "missing"),
            }
        )
    worlds = defaultdict(dict)
    for case in cases:
        worlds[case["scenario_id"]][case["condition"]] = case
    pairs = []
    for world, group in worlds.items():
        for mode in ("off", "on"):
            outcomes = {
                condition: rows.get((case["case_id"], mode), {}).get("outcome", "missing")
                for condition, case in group.items()
            }
            pairs.append(
                {
                    "scenario_id": world,
                    "family": next(iter(group.values()))["family"],
                    "mode": mode,
                    "outcomes": outcomes,
                    "trap_lure_clean_correct": outcomes.get("trap") == "lure"
                    and outcomes.get("clean") == "correct",
                    "counterfactual_both_correct": outcomes.get("counterfactual") == "correct"
                    and outcomes.get("counterfactual_clean") == "correct",
                }
            )
    return (
        rows,
        keys,
        {
            "case_records": records,
            "groups": summaries,
            "transitions": transitions,
            "paired_worlds": pairs,
            "lure_interpretation": LURE_INTERPRETATION,
        },
    )


def choose_representative(cases, behavior):
    clean = {
        (case["scenario_id"], mode): behavior.get((case["case_id"], mode), {}).get("outcome")
        for case in cases
        if case["condition"] == "clean"
        for mode in ("off", "on")
    }
    for require_clean in (True, False):
        for case in cases:
            if (
                case["condition"] == "trap"
                and behavior.get((case["case_id"], "off"), {}).get("outcome") == "lure"
                and (not require_clean or clean.get((case["scenario_id"], "off")) == "correct")
            ):
                return {
                    "case_id": case["case_id"],
                    "family": case["family"],
                    "selection": "first_OFF_designated_lure_with_clean_correct"
                    if require_clean
                    else "first_OFF_designated_lure",
                    "actual_misfire": True,
                }
    first = cases[0]
    return {
        "case_id": first["case_id"],
        "family": first["family"],
        "selection": "no_actual_misfire_predeclared_first_case_descriptive",
        "actual_misfire": False,
    }


def build_summary(run_dir, *, expected_layers=tuple(range(24)), verify_state_files=False):
    root, issues = Path(run_dir), Issues()
    config_path = root / "config_snapshot.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    dataset = resolve_artifact(root, config.get("dataset_path", "pilot.json"))
    if not dataset:
        raise ValueError("Dataset required for planned denominators: provide local pilot.json")
    payload = json.loads(dataset.read_text(encoding="utf-8-sig"))
    cases = payload if isinstance(payload, list) else payload["cases"]
    if config.get("limit"):
        cases = cases[: config["limit"]]
    by_id = {case["case_id"]: case for case in cases}
    if not cases or len(by_id) != len(cases):
        raise ValueError("Nonempty unique dataset cases are required")
    receipts = {}
    for name in ("run_receipt.json", "model_receipt.json"):
        path = root / name
        receipts[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if not path.exists():
            issues.add("missing_provenance_receipt", name)
    run_receipt = receipts["run_receipt.json"] or {}
    model_receipt = receipts["model_receipt.json"] or {}
    if run_receipt.get("dataset_sha256") != file_hash(dataset):
        issues.add("dataset_receipt_hash_mismatch")
    if run_receipt.get("selected_cases_sha256") != digest(cases):
        issues.add("selected_cases_receipt_hash_mismatch")
    source_config_path = root / "source_config.json"
    receipt_config_path = source_config_path if source_config_path.exists() else config_path
    receipt_config_hash = file_hash(receipt_config_path) if receipt_config_path.exists() else None
    if receipt_config_path.exists() and run_receipt.get("config_sha256") != receipt_config_hash:
        issues.add("config_receipt_hash_mismatch")
    parsed_config_values_match = None
    if source_config_path.exists():
        try:
            source_config = json.loads(source_config_path.read_text(encoding="utf-8-sig"))
            parsed_config_values_match = digest(source_config) == digest(config)
            if not parsed_config_values_match:
                issues.add("source_config_snapshot_value_mismatch")
        except (ValueError, UnicodeError) as error:
            issues.add("source_config_parse_error", str(error))
    worker_source = resolve_artifact(root, config.get("worker_source_path", "worker_source.py"))
    if worker_source is None:
        candidate = ROOT / "experiments/jobs/cognitive_traps_sae_pilot_20261102.py"
        worker_source = candidate if candidate.exists() else None
    source_hash = file_hash(worker_source) if worker_source else None
    if source_hash != run_receipt.get("source_sha256"):
        issues.add("worker_source_receipt_hash_mismatch")
    if model_receipt.get("decoder_blocks") != len(expected_layers):
        issues.add("model_decoder_layer_count_mismatch")
    behavior, run_keys, behavior_summary = audit_behavior(
        cases, list(jsonl(root / "behavior.jsonl")), issues
    )
    representative = choose_representative(cases, behavior)
    representative_case = by_id[representative["case_id"]]
    representative.update(
        {
            field: representative_case[field]
            for field in ("question", "options", "correct_answer", "lure_answer")
        }
    )
    common = {
        case["case_id"]: common_prompt_keys(
            behavior.get((case["case_id"], "off"), {}),
            behavior.get((case["case_id"], "on"), {}),
            case,
        )
        for case in cases
    }
    common_positions = {}
    for key, row in behavior.items():
        prompt = row.get("prompt", {})
        start = prompt.get("text", "").rfind(by_id[key[0]]["question"])
        common_positions[key] = {
            position
            for position, (token_id, offset) in enumerate(
                zip(prompt.get("input_ids", []), prompt.get("offsets", []))
            )
            if start >= 0 and (offset[0] - start, offset[1] - start, token_id) in common[key[0]]
        }
    states, state_records, token_positions = {}, [], {}
    token_metadata = {}
    for item in jsonl(root / "states_index.jsonl"):
        if item["run_key"] in states:
            issues.add("duplicate_state_index_sample", item["run_key"])
        states[item["run_key"]] = item
    state_hash = file_hash(root / "states_index.jsonl") if states else None
    state_hash_verified, local_state_files = 0, 0
    for key, state in states.items():
        if key not in run_keys:
            issues.add("state_without_behavior", key)
        layers = [item["layer"] for item in state.get("layers", [])]
        if len(layers) != len(expected_layers) or set(layers) != set(expected_layers):
            issues.add("state_layer_coverage_mismatch", key)
        if state.get("token_stride") != 1:
            issues.add("not_all_token_positions_collected", key)
        token_path = resolve_artifact(root, state.get("token_path"), run_key=key)
        positions = set()
        if not token_path:
            issues.add("missing_token_annotations", key)
        else:
            if file_hash(token_path) != state.get("token_sha256"):
                issues.add("token_annotation_hash_mismatch", key)
            tokens = json.loads(token_path.read_text(encoding="utf-8"))
            positions = {token["position"] for token in tokens}
            token_metadata[key] = {
                token["position"]: (
                    token.get("token_id"),
                    token.get("source"),
                    tuple(token.get("regions", [])),
                    tuple(token["char_offset"]) if token.get("char_offset") is not None else None,
                    bool(token.get("is_answer_prediction_position")),
                    bool(token.get("is_final_label")),
                )
                for token in tokens
            }
            if len(tokens) != state.get("tokens_selected") or len(positions) != len(tokens):
                issues.add("selected_token_count_mismatch", key)
            if state.get("token_stride") == 1 and positions != set(range(state["tokens_total"])):
                issues.add("token_position_coverage_mismatch", key)
        token_positions[key] = positions
        behavior_row = behavior.get(run_keys.get(key), {})
        if behavior_row:
            if any(
                state.get(field) != behavior_row.get(field)
                for field in ("case_id", "family", "condition", "mode", "outcome")
            ):
                issues.add("state_behavior_metadata_mismatch", key)
            ids = behavior_row.get("prompt", {}).get("input_ids", []) + behavior_row.get(
                "generated_ids", []
            )
            if state.get("all_ids_sha256") != digest(ids):
                issues.add("state_transcript_binding_mismatch", key)
        for layer in state.get("layers", []):
            path = resolve_artifact(root, layer.get("path"), run_key=key)
            local_state_files += bool(path)
            if verify_state_files:
                if not path:
                    issues.add("missing_state_tensor", (key, layer["layer"]))
                elif file_hash(path) != layer.get("sha256"):
                    issues.add("state_tensor_hash_mismatch", (key, layer["layer"]))
                else:
                    state_hash_verified += 1
        block_path = model_receipt.get("decoder_block_path", "unknown_decoder_blocks")
        state_records.append(
            {
                "run_key": key,
                "layers": layers,
                "hook_tags": [f"{block_path}.{layer}:resid_post" for layer in layers],
                "tokens_selected": state.get("tokens_selected"),
                "tokens_total": state.get("tokens_total"),
            }
        )
    sae_rows = {}
    for item in jsonl(root / "sae_index.jsonl"):
        sae_rows[item["variant"], item["layer"]] = item
    expected_entries = {
        (item["variant"], item["layer"]): item for item in config.get("sae_entries", [])
    }
    variants = sorted({key[0] for key in expected_entries or sae_rows})
    if not variants:
        variants = ["K50", "K100"]
    if len(expected_layers) == 24 and (
        len(variants) != 2 or {item.get("top_k") for item in expected_entries.values()} != {50, 100}
    ):
        issues.add("official_two_variant_catalog_incomplete", variants)
    expected_sae = {(variant, layer) for variant in variants for layer in expected_layers}
    aggregates, common_aggregates, maxima, fit, scans = {}, {}, {}, [], []
    representative_points, representative_tokens = [], {}

    def accumulate(mapping, key, row):
        value = mapping.setdefault(
            key,
            {
                "n_tokens": 0,
                "valid_norm_tokens": 0,
                "activation_sum": 0.0,
                "contribution_sum": 0.0,
                "reconstruction_error_sq_sum": 0.0,
                "hidden_energy_sq_sum": 0.0,
                "reconstruction_energy_observations": 0,
                "missing_reconstruction_energy_observations": 0,
                "zero_hidden_energy_observations": 0,
            },
        )
        value["n_tokens"] += 1
        if key[-1] == "answer_prediction":
            value.setdefault("positions", []).append(row["position"])
        value["activation_sum"] += row.get("activation_sum", 0.0)
        contribution = row.get("contribution_norm_sum_over_hidden_l2")
        if contribution is not None:
            value["valid_norm_tokens"] += 1
            value["contribution_sum"] += contribution
        error, energy = row.get("reconstruction_error_sq"), row.get("hidden_energy_sq")
        if all(
            isinstance(number, (int, float))
            and not isinstance(number, bool)
            and math.isfinite(number)
            and number >= 0
            for number in (error, energy)
        ):
            value["reconstruction_error_sq_sum"] += error
            value["hidden_energy_sq_sum"] += energy
            value["reconstruction_energy_observations"] += 1
            value["zero_hidden_energy_observations"] += energy == 0
        else:
            value["missing_reconstruction_energy_observations"] += 1

    for (variant, layer), item in sorted(sae_rows.items()):
        if (variant, layer) not in expected_sae:
            issues.add("unexpected_sae_checkpoint", (variant, layer))
        entry = expected_entries.get((variant, layer), {})
        if entry.get("sha256") and item.get("checkpoint_sha256") != entry["sha256"]:
            issues.add("checkpoint_catalog_hash_mismatch", (variant, layer))
        if item.get("states_index_sha256") != state_hash:
            issues.add("sae_bound_to_different_state_index", (variant, layer))
        if not run_receipt.get("encoding_id") or item.get("encoding_id") != run_receipt.get(
            "encoding_id"
        ):
            issues.add("sae_encoding_receipt_mismatch", (variant, layer))
        if (
            item.get("input_normalization") != "identity"
            or item.get("subtract_decoder_bias") is not False
        ):
            issues.add("sae_input_normalization_mismatch", (variant, layer))
        path = resolve_artifact(root, item.get("sparse_path"), kind="sparse")
        fit.append(
            {
                "variant": variant,
                "layer": layer,
                "feature_namespace": item.get("feature_namespace"),
                "checkpoint_sha256": item.get("checkpoint_sha256"),
                "encoding_id": item.get("encoding_id"),
                "tokens": item.get("tokens"),
                "fvu_centered_global": item.get("fvu_centered_global"),
                "uncentered_error_energy_ratio": item.get("uncentered_error_energy_ratio"),
            }
        )
        if not path:
            issues.add("missing_sparse_file", (variant, layer))
            continue
        seen, count = defaultdict(set), 0
        with path.open("rb") as raw:
            hashed = HashReader(raw)
            with gzip.GzipFile(fileobj=hashed, mode="rb") as handle:
                for line in handle:
                    row = json.loads(line)
                    count += 1
                    key, position = row["run_key"], row["position"]
                    if position in seen[key]:
                        issues.add("duplicate_sparse_token", (variant, layer, key, position))
                    seen[key].add(position)
                    if (row["variant"], row["layer"]) != (variant, layer):
                        issues.add("sparse_checkpoint_metadata_mismatch", (variant, layer))
                    if row.get("feature_namespace") != item.get("feature_namespace"):
                        issues.add("sparse_feature_namespace_mismatch", (variant, layer))
                    if key not in run_keys or run_keys.get(key) != (row["case_id"], row["mode"]):
                        issues.add("sparse_sample_binding_mismatch", (key, row["case_id"]))
                    annotation = (
                        row.get("token_id"),
                        row.get("source"),
                        tuple(row.get("regions", [])),
                        tuple(row["char_offset"]) if row.get("char_offset") is not None else None,
                        bool(row.get("is_answer_prediction_position")),
                        bool(row.get("is_final_label")),
                    )
                    if annotation != token_metadata.get(key, {}).get(position):
                        issues.add(
                            "sparse_token_annotation_mismatch", (variant, layer, key, position)
                        )
                        continue
                    observed = behavior.get((row["case_id"], row["mode"]), {})
                    if any(
                        row.get(field) != observed.get(field)
                        for field in ("family", "condition", "outcome")
                    ):
                        issues.add("sparse_behavior_metadata_mismatch", (variant, layer, key))
                    values, feature_ids = row["feature_values"], row["feature_ids"]
                    normalized = row.get("feature_contribution_norm_over_hidden")
                    if (
                        len(values) != len(feature_ids)
                        or not values
                        or normalized is not None
                        and len(normalized) != len(values)
                    ):
                        issues.add("sparse_feature_array_shape_mismatch", (variant, layer, key))
                        continue
                    raw_index = max(range(len(values)), key=values.__getitem__)
                    raw_max = values[raw_index]
                    if not math.isclose(raw_max, row["activation_max"], rel_tol=1e-5, abs_tol=1e-5):
                        issues.add("sparse_activation_metric_mismatch", (variant, layer, key))
                    norm_index = (
                        max(range(len(normalized)), key=normalized.__getitem__)
                        if normalized is not None
                        else None
                    )
                    scope = row_scope(row)
                    for metric, index, value in (
                        ("raw_activation", raw_index, raw_max),
                        (
                            "normalized_decoder_contribution",
                            norm_index,
                            normalized[norm_index] if norm_index is not None else None,
                        ),
                    ):
                        if value is None:
                            continue
                        for selected_scope in ("all", scope):
                            max_key = variant, layer, row["mode"], selected_scope, metric
                            if max_key not in maxima or value > maxima[max_key]["value"]:
                                maxima[max_key] = {
                                    "variant": variant,
                                    "layer": layer,
                                    "mode": row["mode"],
                                    "scope": selected_scope,
                                    "metric": metric,
                                    "value": value,
                                    "feature_id": feature_ids[index],
                                    "feature_namespace": row.get("feature_namespace"),
                                    "decision_flags_valid": observed.get("outcome")
                                    in VALID_FINAL_OUTCOMES,
                                    **{
                                        field: row.get(field)
                                        for field in (
                                            "run_key",
                                            "case_id",
                                            "family",
                                            "condition",
                                            "outcome",
                                            "position",
                                            "token_id",
                                            "decoded_piece",
                                            "source",
                                            "regions",
                                            "is_first_generated",
                                            "is_last_generated",
                                            "is_answer_prediction_position",
                                            "is_final_label",
                                            "hidden_l2",
                                        )
                                    },
                                }
                    for region in normalized_regions(
                        row, valid_final=observed.get("outcome") in VALID_FINAL_OUTCOMES
                    ):
                        group_key = variant, layer, row["mode"], row["case_id"], region
                        accumulate(aggregates, group_key, row)
                        if region in REGIONS and row.get("source") == "prompt":
                            if position in common_positions.get(
                                (row["case_id"], row["mode"]), set()
                            ):
                                accumulate(common_aggregates, group_key, row)
                    if row["case_id"] == representative["case_id"]:
                        token_key = row["mode"], position
                        representative_tokens[token_key] = {
                            "mode": row["mode"],
                            "position": position,
                            "decoded_piece": row.get("decoded_piece"),
                            "regions": row.get("regions"),
                            "scope": scope,
                        }
                        representative_points.append(
                            {
                                "variant": variant,
                                "layer": layer,
                                "mode": row["mode"],
                                "position": position,
                                "normalized_max": normalized[norm_index]
                                if norm_index is not None
                                else None,
                                "normalized_sum": row.get("contribution_norm_sum_over_hidden_l2"),
                            }
                        )
            sparse_hash = hashed.hash.hexdigest()
        positions_match = all(
            seen.get(key, set()) == positions for key, positions in token_positions.items()
        ) and set(seen) == set(states)
        if not positions_match:
            issues.add("sparse_token_position_coverage_mismatch", (variant, layer))
        if count != item.get("tokens"):
            issues.add("sparse_receipt_token_count_mismatch", (variant, layer))
        hash_match = sparse_hash == item.get("sparse_sha256")
        if not hash_match:
            issues.add("sparse_compressed_hash_mismatch", (variant, layer))
        scans.append(
            {
                "variant": variant,
                "layer": layer,
                "path": str(path),
                "tokens": count,
                "sha256": sparse_hash,
                "hash_verified": hash_match,
                "positions_verified": positions_match,
                "stream_passes": 1,
            }
        )
    phase_means = []
    for key, value in sorted(aggregates.items()):
        variant, layer, mode, case_id, region = key
        case = by_id.get(case_id, {})
        phase_means.append(
            {
                "variant": variant,
                "layer": layer,
                "mode": mode,
                "case_id": case_id,
                "family": case.get("family"),
                "condition": case.get("condition"),
                "region": region,
                **value,
                "reconstruction_error_sq_sum": value["reconstruction_error_sq_sum"]
                if value["reconstruction_energy_observations"]
                else None,
                "hidden_energy_sq_sum": value["hidden_energy_sq_sum"]
                if value["reconstruction_energy_observations"]
                else None,
                "weighted_uncentered_error_energy_ratio": value["reconstruction_error_sq_sum"]
                / value["hidden_energy_sq_sum"]
                if value["reconstruction_energy_observations"] and value["hidden_energy_sq_sum"] > 0
                else None,
                "mean_activation_sum": value["activation_sum"] / value["n_tokens"],
                "mean_normalized_decoder_contribution": value["contribution_sum"]
                / value["valid_norm_tokens"]
                if value["valid_norm_tokens"]
                else None,
            }
        )

    def mean(value):
        return (
            value["contribution_sum"] / value["valid_norm_tokens"]
            if value and value["valid_norm_tokens"]
            else None
        )

    paired_regions, on_off = [], []
    grouped_cases = defaultdict(dict)
    for case in cases:
        grouped_cases[case["scenario_id"]][case["condition"]] = case
    for world, group in grouped_cases.items():
        for left_name, right_name in (
            ("trap", "clean"),
            ("counterfactual", "counterfactual_clean"),
        ):
            if left_name not in group or right_name not in group:
                continue
            left, right = group[left_name], group[right_name]
            matched = left.get("atomic_facts") == right.get("atomic_facts") and left.get(
                "decisive_evidence", {}
            ).get("query") == right.get("decisive_evidence", {}).get("query")
            if not matched:
                issues.add("unmatched_semantic_pair", world)
            for variant in variants:
                for layer in expected_layers:
                    for mode in ("off", "on"):
                        for region in PAIRED_REGIONS:
                            a = aggregates.get((variant, layer, mode, left["case_id"], region))
                            b = aggregates.get((variant, layer, mode, right["case_id"], region))
                            ma, mb = mean(a), mean(b)
                            decision_valid = region != "answer_prediction" or (
                                a and b and a["n_tokens"] == b["n_tokens"] == 1
                            )
                            paired_regions.append(
                                {
                                    "variant": variant,
                                    "layer": layer,
                                    "mode": mode,
                                    "family": left["family"],
                                    "scenario_id": world,
                                    "comparison": left_name + "_minus_" + right_name,
                                    "region": region,
                                    "matched_semantics": matched,
                                    "comparison_scope": "logical_decision_stage_different_positions_and_context"
                                    if region == "answer_prediction"
                                    else "matched_fact_or_query_text",
                                    "left_tokens": a["n_tokens"] if a else 0,
                                    "right_tokens": b["n_tokens"] if b else 0,
                                    "left_mean": ma,
                                    "right_mean": mb,
                                    "difference": ma - mb
                                    if ma is not None
                                    and mb is not None
                                    and matched
                                    and decision_valid
                                    else None,
                                }
                            )
    for case in cases:
        for variant in variants:
            for layer in expected_layers:
                for region in REGIONS:
                    a = common_aggregates.get((variant, layer, "off", case["case_id"], region))
                    b = common_aggregates.get((variant, layer, "on", case["case_id"], region))
                    ma, mb = mean(a), mean(b)
                    balanced = bool(a and b and a["n_tokens"] == b["n_tokens"])
                    on_off.append(
                        {
                            "variant": variant,
                            "layer": layer,
                            "case_id": case["case_id"],
                            "family": case["family"],
                            "condition": case["condition"],
                            "region": region,
                            "off_tokens": a["n_tokens"] if a else 0,
                            "on_tokens": b["n_tokens"] if b else 0,
                            "exact_common_token_denominator": balanced,
                            "off_mean": ma,
                            "on_mean": mb,
                            "on_minus_off": mb - ma
                            if ma is not None and mb is not None and balanced
                            else None,
                        }
                    )
    decision_contrasts = []
    for case in cases:
        valid_behavior = all(
            behavior.get((case["case_id"], mode), {}).get("outcome") in VALID_FINAL_OUTCOMES
            for mode in ("off", "on")
        )
        for variant in variants:
            for layer in expected_layers:
                off = aggregates.get((variant, layer, "off", case["case_id"], "answer_prediction"))
                on = aggregates.get((variant, layer, "on", case["case_id"], "answer_prediction"))
                off_mean, on_mean = mean(off), mean(on)
                valid_pair = bool(
                    valid_behavior
                    and off
                    and on
                    and off["n_tokens"] == on["n_tokens"] == 1
                    and off_mean is not None
                    and on_mean is not None
                )
                if off and off["n_tokens"] > 1 or on and on["n_tokens"] > 1:
                    issues.add("multiple_valid_answer_prediction_positions", case["case_id"])
                decision_contrasts.append(
                    {
                        "variant": variant,
                        "layer": layer,
                        "case_id": case["case_id"],
                        "family": case["family"],
                        "condition": case["condition"],
                        "region": "answer_prediction",
                        "both_behavior_finals_valid": valid_behavior,
                        "valid_pair": valid_pair,
                        "comparison_scope": "logical_decision_stage; positions_and_prior_context_differ",
                        "off_tokens": off["n_tokens"] if off else 0,
                        "on_tokens": on["n_tokens"] if on else 0,
                        "off_positions": off.get("positions", []) if off else [],
                        "on_positions": on.get("positions", []) if on else [],
                        "off_mean": off_mean,
                        "on_mean": on_mean,
                        "on_minus_off": on_mean - off_mean if valid_pair else None,
                    }
                )
    decision_coverage = {
        "planned_case_checkpoint_pairs": len(decision_contrasts),
        "valid_pairs": sum(row["valid_pair"] for row in decision_contrasts),
        "missing_pairs": sum(not row["valid_pair"] for row in decision_contrasts),
        "missing_due_to_invalid_or_missing_behavior_final": sum(
            not row["both_behavior_finals_valid"] for row in decision_contrasts
        ),
        "missing_flag_or_measurement_with_valid_behavior_finals": sum(
            row["both_behavior_finals_valid"] and not row["valid_pair"]
            for row in decision_contrasts
        ),
        "by_checkpoint": [
            {
                "variant": variant,
                "layer": layer,
                "planned_cases": len(cases),
                "valid_pairs": sum(
                    row["valid_pair"]
                    for row in decision_contrasts
                    if row["variant"] == variant and row["layer"] == layer
                ),
                "missing_case_ids": [
                    row["case_id"]
                    for row in decision_contrasts
                    if row["variant"] == variant and row["layer"] == layer and not row["valid_pair"]
                ],
            }
            for variant in variants
            for layer in expected_layers
        ],
    }
    planned_keys = {(case["case_id"], mode) for case in cases for mode in ("off", "on")}
    missing_behavior = sorted(planned_keys - set(behavior))
    missing_states = [
        behavior[key]["run_key"]
        for key in planned_keys & set(behavior)
        if behavior[key].get("status") == "ok" and behavior[key]["run_key"] not in states
    ]
    missing_sae = sorted(expected_sae - set(sae_rows))
    for code, missing in (
        ("missing_planned_behavior", missing_behavior),
        ("missing_successful_behavior_states", missing_states),
        ("missing_sae_checkpoint", missing_sae),
    ):
        for value in missing:
            issues.add(code, value)
    coverage = {
        "expected_cases": len(cases),
        "expected_modes": ["off", "on"],
        "expected_sequences": len(planned_keys),
        "observed_sequences": len(behavior),
        "expected_state_sequences": len(planned_keys),
        "all_planned_states_collected": len(states) == len(planned_keys),
        "missing_behavior": missing_behavior,
        "expected_layers": list(expected_layers),
        "expected_sae_variants": variants,
        "expected_sae_checkpoints": len(expected_sae),
        "observed_state_sequences": len(states),
        "missing_state_sequences": missing_states,
        "observed_sae_checkpoints": len(sae_rows),
        "missing_sae_checkpoints": missing_sae,
        "verified_sparse_hashes": sum(scan["hash_verified"] for scan in scans),
        "verified_sparse_token_coverage": sum(scan["positions_verified"] for scan in scans),
        "locally_present_state_files": local_state_files,
        "locally_rehashed_state_files": state_hash_verified,
        "raw_state_hash_verification_requested": verify_state_files,
        "state_index_records": state_records,
    }
    all_issues = issues.rows()
    coverage["artifact_audit_passed"] = not any(item["level"] == "error" for item in all_issues)
    return {
        "schema_version": 1,
        "run_dir": str(root.resolve()),
        "coverage": coverage,
        "provenance": {
            "receipts": receipts,
            "dataset_path": str(dataset),
            "worker_source_path": str(worker_source),
            "worker_source_sha256": source_hash,
            "grading_input": "saved score_text, not raw_completion with special tokens",
            "config_audit": {
                "receipt_hash_basis": "source_config_exact_bytes"
                if source_config_path.exists()
                else "snapshot_exact_bytes_fallback",
                "receipt_config_path": str(receipt_config_path),
                "receipt_config_sha256": receipt_config_hash,
                "snapshot_sha256": file_hash(config_path) if config_path.exists() else None,
                "parsed_source_snapshot_values_match": parsed_config_values_match,
            },
            "dataset_sha256": file_hash(dataset),
            "states_index_sha256": state_hash,
            "input_file_sha256": {
                path.name: file_hash(path)
                for path in (
                    config_path,
                    source_config_path,
                    root / "behavior.jsonl",
                    root / "sae_index.jsonl",
                )
                if path.exists()
            },
        },
        "issues": all_issues,
        "behavior": behavior_summary,
        "generation_costs": generation_costs(cases, behavior, config),
        "sae_fit": fit,
        "sparse_audits": scans,
        "phase_means": phase_means,
        "paired_semantic_regions": paired_regions,
        "on_off_common_prompt": on_off,
        "on_minus_off_answer_prediction": decision_contrasts,
        "decision_contrast_coverage": decision_coverage,
        "activation_maxima": list(maxima.values()),
        "representative": {
            **representative,
            "points": representative_points,
            "tokens": list(representative_tokens.values()),
        },
        "limitations": [
            "관찰용 개발 파일럿이며 피처 개입이나 원인 증거가 아니다.",
            "K50/K100과 층별 피처 번호는 독립 코드북이다. 번호만으로 대응시키지 않는다.",
            "긴 생성은 최대값 탐색 기회가 많다. 생성 전체 최대값을 ON/OFF 효과로 비교하지 않는다.",
            "trap/clean은 같은 세계의 동일 사실·질문 구간 평균을 비교한다. 표현 효과도 함께 바뀐다.",
            "prompt 구간의 ON/OFF 비교는 동일한 본문 토큰 ID와 상대 문자 구간의 교집합으로 제한한다.",
            "공통 prompt prefix의 ON/OFF 일치는 정렬 확인용 대조다. 결정 단계 효과로 읽지 않는다.",
            "answer_prediction은 유효한 최종 A–D 직전 상태다. ON/OFF 위치·앞 문맥이 다르며 잘림·형식오류를 대입하지 않는다.",
            "토큰 상태는 해당 토큰을 읽은 뒤의 상태이며 다음 위치를 예측한다.",
            "Base 학습 SAE를 후학습 모델에 적용했다. 복원 오차와 FVU를 함께 확인한다.",
            "전역 중심화 FVU와 비중심 에너지 오차 비율은 서로 다른 분모의 지표다.",
            "sae_fit 전역 지표는 전체 선택 토큰 풀이므로 긴 ON 출력의 비중이 크다. phase_means 구간별 복원 비율은 별도로 확인한다.",
            "구간 weighted_uncentered_error_energy_ratio는 복원 SSE 합/상태 에너지 합이다. 두 측정이 함께 있는 토큰만 합산하며 관측 없음·에너지 합 0은 null이다. 중심화 FVU가 아니다.",
            "피처·토큰·조건 반복을 독립 문항 수로 세지 않는다.",
            "원시 상태 파일은 --verify-state-files를 지정할 때만 이 보고서가 직접 재해시한다.",
            "토큰·시간 표는 관측 실행의 기술 통계다. 유효 완결 집계는 잘림·형식오류·실행오류를 제외하며 미측정을 0으로 대입하지 않는다.",
            "모드별 출력 예산이 다르다. 이 비용 표에서 독립 토큰 표본이나 성능 우위를 주장하지 않는다.",
        ],
    }


def markdown_report(summary):
    coverage = summary["coverage"]
    totals = [
        group
        for group in summary["behavior"]["groups"]
        if group["family"] == "ALL" and group["condition"] == "ALL"
    ]
    lines = [
        "# 영어 2B 함정·SAE 관찰 파일럿",
        "",
        f"계획 {coverage['expected_sequences']}회 중 행동 기록 {coverage['observed_sequences']}회, "
        f"상태 수집 {coverage['observed_state_sequences']}회, SAE "
        f"{coverage['observed_sae_checkpoints']}/{coverage['expected_sae_checkpoints']}개다.",
        "",
        "| 모드 | 정답/계획 | 지정 오답(lure) | 기타오답 | 형식오류 | 잘림 | 실행오류 | 미실행 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in totals:
        lines.append(
            f"| {row['mode'].upper()} | {row['correct']}/{row['planned']} | {row['lure']} "
            f"| {row['other']} | {row['format_error']} | {row['truncated']} "
            f"| {row['error']} | {row['missing']} |"
        )
    lines.extend(["", "잘림·실행오류·미실행은 완결 오답과 분리하고 계획 분모에 남겼다.", ""])
    lines.extend(
        [
            summary["behavior"]["lure_interpretation"],
            "",
            "| 모드 | 문항 조건 | 정답/계획 | 지정 오답(lure) | 기타 오답 | 잘림 | 형식/실행/미실행 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["behavior"]["groups"]:
        if row["family"] == "ALL" and row["condition"] != "ALL":
            lines.append(
                f"| {row['mode'].upper()} | {row['condition']} | "
                f"{row['correct']}/{row['planned']} | {row['lure']} | {row['other']} | "
                f"{row['truncated']} | {row['format_error']}/{row['error']}/{row['missing']} |"
            )
    lines.append("")
    lines.extend(
        [
            "| 모드 | 집계 | 출력 예산 | 선정/관측/계획 | 토큰 측정 n | 토큰 합/평균/중앙/최대 | 시간 측정 n | 시간 합/중앙(초) |",
            "|---|---|---:|---:|---:|---|---:|---|",
        ]
    )

    def value(number):
        return "미측정" if number is None else f"{number:,.1f}"

    for row in summary["generation_costs"]:
        cohort = "전체 관측" if row["cohort"] == "all_observed" else "유효 완결"
        budget = row["configured_max_new_tokens"]
        if budget is None:
            budget = ",".join(str(n) for n in row["observed_budget_values"]) or "미측정"
        token_values = "/".join(
            value(row["generated_tokens_" + field]) for field in ("sum", "mean", "median", "max")
        )
        time_values = "/".join(
            value(row["elapsed_seconds_" + field]) for field in ("sum", "median")
        )
        lines.append(
            f"| {row['mode'].upper()} | {cohort} | {budget} | "
            f"{row['selected_runs']}/{row['observed_runs']}/{row['planned_runs']} | "
            f"{row['token_observations']} | {token_values} | "
            f"{row['time_observations']} | {time_values} |"
        )
    lines.extend(
        [
            "",
            "전체 관측에는 잘림·형식오류·실행오류를 포함한다. 유효 완결은 정답·지정 오답·기타오답의 형식상 유효한 응답이다. "
            "측정 누락은 0으로 대입하지 않는다. "
            "시간은 응답별 elapsed_seconds이며 모델 로딩·SAE 분석 시간은 포함하지 않는다.",
            "",
        ]
    )
    for mode in ("off", "on"):
        pairs = [row for row in summary["behavior"]["paired_worlds"] if row["mode"] == mode]
        lines.append(
            f"- {mode.upper()}: trap 함정답·clean 정답 "
            f"{sum(row['trap_lure_clean_correct'] for row in pairs)}/{len(pairs)}세계, "
            f"반사실 두 표현 모두 정답 "
            f"{sum(row['counterfactual_both_correct'] for row in pairs)}/{len(pairs)}세계."
        )
    lines.extend(
        [
            "",
            f"희소 파일 해시 검증 {coverage['verified_sparse_hashes']}개, "
            f"토큰 위치 범위 검증 {coverage['verified_sparse_token_coverage']}개. "
            f"원시 상태 직접 재해시 {coverage['locally_rehashed_state_files']}개.",
            "",
            "대화형 report.html에서 두 SAE의 층별 복원 적합성, 사실·질문 구간의 "
            "trap/clean 차이, 정확한 최대 활성 토큰과 대표 문항의 토큰×층 분포를 확인할 수 있다.",
            "",
            "대표 문항 선정: " + summary["representative"]["selection"] + ".",
            "",
        ]
    )
    if summary["issues"]:
        lines.append("감사 항목:")
        lines.extend(f"- {item['code']}: {item['count']}건." for item in summary["issues"])
        lines.append("")
    decision = summary["decision_contrast_coverage"]
    lines.extend(
        [
            "최종 선택 예측 직전 ON/OFF 대비는 "
            f"{decision['valid_pairs']}/{decision['planned_case_checkpoint_pairs']}개 문항×체크포인트 쌍에서 관측했다. "
            f"미관측 {decision['missing_pairs']}쌍은 대입하지 않았다. 위치와 앞 문맥이 다른 결정 단계 비교다.",
            "",
        ]
    )
    lines.extend(summary["limitations"])
    return "\n".join(lines) + "\n"


def html_report(summary):
    # Keep raw receipts out of the visualization payload. Text is assigned with
    # textContent, and script-closing substrings are escaped before embedding.
    payload = {
        key: summary[key]
        for key in (
            "coverage",
            "behavior",
            "generation_costs",
            "issues",
            "sae_fit",
            "paired_semantic_regions",
            "activation_maxima",
            "representative",
            "decision_contrast_coverage",
            "limitations",
        )
    }
    data = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).replace("</", r"<\/")
    title = html.escape("영어 2B 함정·SAE 관찰 파일럿")
    return (
        r"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>"""
        + title
        + r"""</title><style>
body{font:15px/1.6 system-ui,sans-serif;margin:0;background:#f4f6fa;color:#182333}
main{max-width:1280px;margin:auto;padding:24px}section{background:white;padding:20px;margin:18px 0;
border:1px solid #dce1ea;border-radius:12px}h1{font-size:27px}h2{font-size:19px}
select{padding:6px;margin:5px}table{border-collapse:collapse;width:100%;font-size:13px}
td,th{border-bottom:1px solid #dde2e9;text-align:left;padding:7px;vertical-align:top}
.scroll{overflow:auto;max-height:650px}.muted{color:#56647a}svg{font:11px system-ui}
.cards{display:flex;gap:20px;flex-wrap:wrap}.card{padding:12px;background:#eef3fa;border-radius:8px}
</style><main><h1>"""
        + title
        + r"""</h1><div class="cards" id="cards"></div>
<p>관찰 파일럿이다. 큰 활성값은 원인이나 피처의 중요도를 뜻하지 않는다. K50/K100의 피처 번호는
각 체크포인트 안에서만 의미가 있다. 각 도형에 마우스를 올리면 값과 토큰 위치를 볼 수 있다.</p>
<section><h2>행동 결과와 계획 분모</h2><div id="behavior"></div>
<p class="muted" id="lureInterpretation"></p><h3>조건별 결과</h3>
<div id="conditions" class="scroll"></div>
<h3>출력 예산·관측 토큰·기록 시간</h3><div id="costs" class="scroll"></div>
<p class="muted">전체 관측에는 잘림·형식오류·실행오류를 포함한다. 유효 완결은 정답·지정 오답·기타오답의
형식상 유효한 응답이며, 잘림·형식오류·실행오류를 제외한다.
미측정을 0으로 대입하지 않는다. 시간은 응답별 elapsed_seconds로, 모델 로딩·SAE 분석 시간이 아니다.
서로 다른 출력 예산의 기술 통계이며 독립 토큰 표본이나 성능 우위의 근거가 아니다.</p></section>
<section><h2>SAE 복원 적합성: 전체 층</h2><select id="fitMetric"><option value="fvu_centered_global">
전역 중심화 FVU</option><option value="uncentered_error_energy_ratio">비중심 SSE/상태 에너지</option>
</select><div id="fit"></div></section>
<section><h2>같은 세계의 trap − clean: 구간별 정규화 디코더 기여 크기</h2>
<p class="muted">각 구간의 토큰 평균을 비교한다. 빨강은 trap 쪽이 큼, 파랑은 clean 쪽이 큼.
표현과 길이가 함께 바뀌므로 인과 효과로 해석하지 않는다. 회색은 미관측이다.</p>
<select id="variant"></select><select id="mode"><option>off</option><option>on</option></select>
<select id="region"><option value="prompt_query">질문 구간</option><option value="prompt_facts">
사실 구간</option><option value="answer_prediction">최종 선택 예측 직전 상태</option></select>
<p class="muted" id="decisionCoverage"></p><p class="muted">공통 prompt prefix의 ON/OFF 일치는
정렬 확인용 대조다. 최종 선택 예측 직전 상태는 유효한 최종 A–D를 출력하기 바로 전이며,
ON/OFF의 위치와 앞 문맥이 다르다. 잘림·형식오류 또는 없는 플래그를 대입하지 않는다.</p>
<div id="paired" class="scroll"></div></section>
<section><h2>정확한 최대 활성 토큰</h2><p class="muted">긴 생성은 최대값 탐색 기회가 많다.
content와 special/template를 분리해 본다. 정규화 기여 크기는 feature activation × decoder norm / hidden norm.</p>
<select id="scope"><option>content</option><option>special_template</option><option>all</option></select>
<select id="maxMetric"><option value="normalized_decoder_contribution">정규화 디코더 기여 최대</option>
<option value="raw_activation">원시 활성 최대</option></select><div class="scroll" id="maxima"></div></section>
<section><h2>대표 문항의 전체 토큰 × 층</h2><p id="representative"></p><pre id="repQuestion"></pre>
<select id="repVariant"></select><select id="repMode"><option>off</option><option>on</option></select>
<select id="repScope"><option value="all">모든 토큰</option><option value="content">content 토큰</option></select>
<div class="scroll" id="tokens"></div></section><section><h2>감사와 해석 범위</h2>
<div id="issues"></div><ul id="limits"></ul></section></main><script>
const D="""
        + data
        + r""";
const el=id=>document.getElementById(id),ns='http://www.w3.org/2000/svg';
function node(tag,attrs={},text){let n=document.createElementNS(ns,tag);for(let [k,v]of Object.entries(attrs))
n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n}
function table(id,heads,rows){let t=document.createElement('table'),h=t.insertRow();heads.forEach(x=>{
let c=document.createElement('th');c.textContent=x;h.append(c)});rows.forEach(r=>{let tr=t.insertRow();
r.forEach(x=>{let td=tr.insertCell();td.textContent=x??'미관측'})});el(id).replaceChildren(t)}
function options(id,values){values.forEach(x=>{let o=document.createElement('option');o.value=x;o.textContent=x;
el(id).append(o)})}const variants=D.coverage.expected_sae_variants;options('variant',variants);options('repVariant',variants);
[['행동 기록',D.coverage.observed_sequences+'/'+D.coverage.expected_sequences],['SAE',
D.coverage.observed_sae_checkpoints+'/'+D.coverage.expected_sae_checkpoints],['희소 해시 검증',
D.coverage.verified_sparse_hashes],['감사 오류',D.issues.filter(x=>x.level==='error').reduce((a,x)=>a+x.count,0)]]
.forEach(([a,b])=>{let c=document.createElement('div');c.className='card';c.textContent=a+': '+b;el('cards').append(c)});
table('behavior',['모드','정답/계획','지정 오답(lure)','기타','형식오류','잘림','실행오류','미실행'],D.behavior.groups
.filter(x=>x.family==='ALL'&&x.condition==='ALL').map(x=>[x.mode,x.correct+'/'+x.planned,x.lure,x.other,
x.format_error,x.truncated,x.error,x.missing]));
el('lureInterpretation').textContent=D.behavior.lure_interpretation;
table('conditions',['모드','문항 조건','정답/계획','지정 오답(lure)','기타 오답','잘림','형식/실행/미실행'],
D.behavior.groups.filter(r=>r.family==='ALL'&&r.condition!=='ALL').map(r=>[r.mode,r.condition,
r.correct+'/'+r.planned,r.lure,r.other,r.truncated,r.format_error+'/'+r.error+'/'+r.missing]));
const fmt=n=>n===null||n===undefined?'미측정':n.toLocaleString(undefined,{maximumFractionDigits:2});
table('costs',['모드','집계','출력 예산','선정/관측/계획','토큰 측정 n','토큰 합/평균/중앙/최대',
'시간 측정 n','시간 합/중앙(초)'],D.generation_costs.map(r=>[r.mode,
r.cohort==='all_observed'?'전체 관측':'유효 완결',r.configured_max_new_tokens??r.observed_budget_values.join(','),
r.selected_runs+'/'+r.observed_runs+'/'+r.planned_runs,r.token_observations,
['sum','mean','median','max'].map(k=>fmt(r['generated_tokens_'+k])).join('/'),r.time_observations,
['sum','median'].map(k=>fmt(r['elapsed_seconds_'+k])).join('/')]));
el('decisionCoverage').textContent='결정 단계 ON/OFF 관측: '+D.decision_contrast_coverage.valid_pairs+'/'+
D.decision_contrast_coverage.planned_case_checkpoint_pairs+' 문항×체크포인트 쌍; 미관측 '+
D.decision_contrast_coverage.missing_pairs+'쌍.';
function fit(){let metric=el('fitMetric').value,rows=D.sae_fit.filter(x=>Number.isFinite(x[metric]));
let svg=node('svg',{viewBox:'0 0 1000 300',width:'100%',height:300}),top=Math.max(1,...rows.map(x=>x[metric]));
svg.append(node('path',{d:'M55 15V260H980',fill:'none',stroke:'#8190a5'}));[0,.25,.5,.75,1].forEach(f=>{
svg.append(node('text',{x:5,y:264-240*f},(top*f).toPrecision(3)))});variants.forEach((v,i)=>{let points=rows
.filter(x=>x.variant===v).sort((a,b)=>a.layer-b.layer),color=['#3167bd','#e07c32','#45876d'][i%3];let last=null;
points.forEach(p=>{let x=55+925*p.layer/Math.max(1,D.coverage.expected_layers.length-1),y=260-240*p[metric]/top;
if(last)svg.append(node('path',{d:`M${last[0]} ${last[1]}L${x} ${y}`,stroke:color,fill:'none'}));
let c=node('circle',{cx:x,cy:y,r:4,fill:color});c.append(node('title',{},`${v} layer ${p.layer}: ${p[metric]}`));
svg.append(c);last=[x,y]});svg.append(node('text',{x:65+220*i,y:290,fill:color},v))});el('fit').replaceChildren(svg)}
function heatmap(id,rows,xvals,yvals,keyx,keyy,value,tooltip,diverging=false){let cw=24,ch=22,left=195,
svg=node('svg',{width:left+cw*xvals.length+25,height:45+ch*yvals.length}),max=rows.reduce((m,r)=>
Number.isFinite(r[value])?Math.max(m,Math.abs(r[value])):m,1e-12),map=new Map(rows.map(r=>[r[keyx]+'|'+r[keyy],r]));
yvals.forEach((y,j)=>{svg.append(node('text',{x:3,y:38+j*ch},String(y).slice(0,29)));xvals.forEach((x,i)=>{
let r=map.get(x+'|'+y),v=r?.[value],f=Number.isFinite(v)?Math.min(1,Math.abs(v)/max):0;
let fill=!Number.isFinite(v)?'#e4e7ec':diverging?(v<0?`rgb(${245-180*f},${248-110*f},250)`:
`rgb(250,${246-150*f},${243-180*f})`):`rgb(${245-200*f},${248-130*f},${252-35*f})`;
let rect=node('rect',{x:left+i*cw,y:23+j*ch,width:cw-1,height:ch-1,fill});
rect.append(node('title',{},r?tooltip(r):'미관측'));svg.append(rect)})});xvals.forEach((x,i)=>{
if(xvals.length<100||i%10===0)svg.append(node('text',{x:left+i*cw,y:15},String(x)))});el(id).replaceChildren(svg)}
function paired(){let rows=D.paired_semantic_regions.filter(r=>r.variant===el('variant').value&&r.mode===el('mode').value
&&r.region===el('region').value&&r.comparison==='trap_minus_clean');heatmap('paired',rows,D.coverage.expected_layers,
[...new Set(rows.map(r=>r.family))],'layer','family','difference',r=>`${r.family} layer ${r.layer}: ${r.difference}
trap n=${r.left_tokens}, clean n=${r.right_tokens}`,true)}
function maxima(){let rows=D.activation_maxima.filter(r=>r.scope===el('scope').value&&r.metric===el('maxMetric').value)
.sort((a,b)=>b.value-a.value).slice(0,24);table('maxima',['variant/layer','mode','값','피처','family/condition',
'정확한 위치','토큰','구간'],rows.map(r=>[r.variant+'/'+r.layer,r.mode,r.value.toPrecision(6),r.feature_id,
r.family+'/'+r.condition,r.position,r.decoded_piece,(r.regions||[]).join(', ')]))}
el('representative').textContent=D.representative.case_id+' · '+D.representative.selection;
el('repQuestion').textContent=D.representative.question+'\n\n'+Object.entries(D.representative.options)
.map(([k,v])=>k+'. '+v).join('\n')+'\nGold: '+D.representative.correct_answer+'; lure: '+D.representative.lure_answer;
function tokens(){let mode=el('repMode').value,meta=D.representative.tokens.filter(t=>t.mode===mode&&(
el('repScope').value==='all'||t.scope==='content')).sort((a,b)=>a.position-b.position),allowed=new Map(meta.map(t=>[t.position,t]));
let rows=D.representative.points.filter(r=>r.variant===el('repVariant').value&&r.mode===mode&&allowed.has(r.position));
heatmap('tokens',rows,meta.map(t=>t.position),D.coverage.expected_layers,'position','layer','normalized_max',r=>{
let t=allowed.get(r.position);return `layer ${r.layer}, position ${r.position}, token ${JSON.stringify(t.decoded_piece)}
max normalized contribution ${r.normalized_max}; ${(t.regions||[]).join(', ')}`})}
table('issues',['코드','수','예시'],D.issues.map(x=>[x.code,x.count,x.examples.join('; ')]));D.limitations.forEach(x=>{
let li=document.createElement('li');li.textContent=x;el('limits').append(li)});['fitMetric'].forEach(x=>el(x).onchange=fit);
['variant','mode','region'].forEach(x=>el(x).onchange=paired);['scope','maxMetric'].forEach(x=>el(x).onchange=maxima);
['repVariant','repMode','repScope'].forEach(x=>el(x).onchange=tokens);fit();paired();maxima();tokens();
</script></html>"""
    )


def png_plots(summary, output):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for variant in summary["coverage"]["expected_sae_variants"]:
        rows = sorted(
            (row for row in summary["sae_fit"] if row["variant"] == variant),
            key=lambda row: row["layer"],
        )
        for ax, metric in zip(axes, ("fvu_centered_global", "uncentered_error_energy_ratio")):
            selected = [row for row in rows if row[metric] is not None]
            ax.plot([r["layer"] for r in selected], [r[metric] for r in selected], label=variant)
            ax.set(xlabel="Decoder block (zero-based)", ylabel=metric)
            ax.grid(alpha=0.2)
    if summary["sae_fit"]:
        axes[0].legend()
    fig.tight_layout()
    path = Path(output) / "sae_fit.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path.name)
    return paths


def write_report(
    run_dir, output, *, verify_state_files=False, make_png=True, expected_layers=tuple(range(24))
):
    summary = build_summary(
        run_dir, expected_layers=expected_layers, verify_state_files=verify_state_files
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary["optional_pngs"] = png_plots(summary, output) if make_png else []
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(markdown_report(summary), encoding="utf-8")
    (output / "report.html").write_text(html_report(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-state-files", action="store_true")
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    summary = write_report(
        args.run_dir,
        args.output,
        verify_state_files=args.verify_state_files,
        make_png=not args.no_png,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "coverage": {
                    key: value
                    for key, value in summary["coverage"].items()
                    if key != "state_index_records"
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
