"""Prepare all 11 known-DEV clarification pairs without selecting behavior outcomes.

The original clean twins contain algebra or solving hints. This is a behavior
diagnostic, not a pure trap-feature contrast or an independent transfer test.
The pure build_inputs function writes nothing; queue append requires --apply.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tomllib
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from mindscopex_analysis.feature_type_cohort import numeric_label  # noqa: E402
from scripts.append_greedy_discovered_transfer_20261006 import run_directory  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_hagendorff27b_20261006 import render_toml as flat_toml  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402

DATASET = "hagendorff_same_answer_clean_dev_v1"
RAW_PATH = "src/mindscopex_analysis/data/" + DATASET + ".json"
RAW_SHA256 = "63ae32a23c9eb6775b39966a579b3ea8f03ce1c50c5d036c8d7519262b4b1adb"
COMMON_PATH = "experiments/assets/research_20261006_common_dev_cohort.json"
COHORT_PATH = "experiments/assets/greedy_20261006_hagendorff_clean_clarification_dev.json"
PREFIX = "research_20261006_greedy_hagendorff_clean_gate"
ROLE = "development_clarification_behavior_diagnostic"
GROUPS = {"crt_difference": "two_item_cost_difference",
          "crt_growth": "doubling_halfway_step", "crt_rate": "parallel_worker_rate"}
EXPECTED_SOURCE_IDS = [
    "hagendorff_crt_difference_" + number
    for number in ("003", "008", "012", "014", "028", "030", "032", "040", "048")
] + ["hagendorff_crt_growth_035", "hagendorff_crt_rate_004"]
EXPECTED_OVERLAP = {"hagclean_hagendorff_crt_difference_003",
                    "hagclean_hagendorff_crt_growth_035"}
LIMITATION = (
    "All 11 pairs are previously constructed development items selected after earlier 9B "
    "behavior, not an independent final test. Nine price variants share one structure; "
    "there are only three structural families. Every clean includes an explicit relation "
    "or solving hint. This measures clarification behavior, not a pure trap-specific "
    "feature contrast; no automatic SAE feature-discovery gate or common-feature claim. "
    "Two source lineages/traps overlap the common cohort, whose cleans were rewritten; "
    "they are not exact duplicate submitted pairs. Report all 22 cases, format/protocol "
    "failures and truncation separately. Exact ON8192 follow-ups are not new evidence units."
)


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def render_toml(config):
    body = flat_toml(config).split("\n", 1)[1]
    return "# All eleven known-DEV clarification pairs; solving hints remain explicit.\n" + body


def typed_equal(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def clean_review(row):
    """Record the already performed text audit; never repair the source question."""
    identifier, question = row["source_case_id"], row["question"]
    if identifier.endswith(("003", "008", "012", "014", "048")):
        kind, severity = "explicit_algebraic_relation", "high"
        match = re.search(r"If .*?(?:\. |$)", question)
        warning = "Adds a variable-based equation for the expensive item's price."
    elif row["family"] == "crt_difference":
        kind, severity = "verbal_relation_restatement", "moderate"
        match = re.search(r"In other words, .*?\. ", question)
        warning = "Repeats the price relation in directly additive wording."
    elif row["family"] == "crt_growth":
        kind, severity = "explicit_intermediate_solution_step", "high"
        match = re.search(r"Since .*?\. ", question)
        warning = "States that one minute before full coverage is half coverage."
    else:
        kind, severity = "explicit_rate_calculation", "high"
        match = re.search(r"The per-carpenter .*?\. ", question)
        warning = "States the per-carpenter rate division used to solve the question."
    if match is None:
        raise ValueError("Frozen clean no longer matches its independent text audit")
    return {"review_kind": "manual_read_original_facts_target_and_hints",
            "warning_kind": kind, "severity": severity, "warning_text": warning,
            "warning_excerpt": match.group().strip(), "contains_solution_hint": True,
            "ground_truth_and_target_preserved": True, "numeric_final_answer_announced": False,
            "pure_trap_contrast": False, "source_question_modified": False,
            "external_validation": False}


def frozen_source(root):
    root = Path(root)
    raw = (root / RAW_PATH).read_bytes()
    if sha256(raw) != RAW_SHA256:
        raise ValueError("Original reviewed RAW asset SHA changed; re-review, do not overwrite")
    source = json.loads(raw)
    rows = source.get("cases")
    if (source.get("dataset_id") != DATASET or not isinstance(rows, list) or len(rows) != 22
            or source.get("n_pairs") != 11 or source.get("n_cases") != 22):
        raise ValueError("Require the entire reviewed 11-pair RAW inventory")
    by_pair = defaultdict(dict)
    ids = set()
    for row in rows:
        condition = row.get("condition")
        if (condition not in {"trap", "clean"} or row.get("family") not in GROUPS
                or not row.get("question", "").strip() or row.get("case_id") in ids
                or condition in by_pair[row["pair_id"]]):
            raise ValueError("RAW requires unique, complete trap/clean rows and questions")
        correct, lure = (numeric_label(row[key]) for key in ("correct_answer", "lure_answer"))
        if Decimal(correct) == Decimal(lure):
            raise ValueError("RAW correct/lure must be distinct native-scale numbers")
        ids.add(row["case_id"])
        by_pair[row["pair_id"]][condition] = row
    if (len(by_pair) != 11 or any(set(pair) != {"trap", "clean"} for pair in by_pair.values())
            or [pair["trap"]["source_case_id"] for pair in by_pair.values()]
            != EXPECTED_SOURCE_IDS):
        raise ValueError("All prespecified source items must retain original order")
    for pair in by_pair.values():
        trap, clean = pair["trap"], pair["clean"]
        for field in ("source_case_id", "family", "semantic_id"):
            if trap[field] != clean[field]:
                raise ValueError("Trap/clean source lineage mismatch")
        for field in ("correct_answer", "lure_answer"):
            if numeric_label(trap[field]) != numeric_label(clean[field]):
                raise ValueError("Trap/clean labels differ; published control is not a clean")
        if trap["family"] == "crt_difference":
            prices = [Decimal(v) for v in re.findall(r"\$([0-9]+(?:\.[0-9]+)?)", trap["question"])]
            if len(prices) != 2 or (prices[0] - prices[1]) / 2 != Decimal(
                numeric_label(trap["correct_answer"])
            ):
                raise ValueError("Price label does not match the independently derived answer")
        elif trap["family"] == "crt_growth":
            if numeric_label(trap["correct_answer"]) != "29":
                raise ValueError("Doubling in 30 minutes gives half coverage at 29 minutes")
        elif numeric_label(trap["correct_answer"]) != "5":
            raise ValueError("Five carpenters/five chairs/five days gives five days per chair")
        clean_review(clean)
    if (root / RAW_PATH).read_bytes() != raw:
        raise ValueError("Original RAW changed during capture")
    return source, by_pair


def make_cohort(root=ROOT):
    """Native label normalization only; every source question remains byte-identical."""
    root = Path(root)
    source, by_pair = frozen_source(root)
    common_raw = (root / COMMON_PATH).read_bytes()
    common = json.loads(common_raw)
    common_pairs = {p["source_pair_id"]: p for p in common["pairs"]
                    if p["dataset"] == DATASET}
    if set(common_pairs) != EXPECTED_OVERLAP:
        raise ValueError("Expected exactly two previously used common source lineages")
    pairs, overlaps = [], []
    for source_pair_id, originals in by_pair.items():
        trap = originals["trap"]
        pair_id = DATASET + "::" + source_pair_id
        group = GROUPS[trap["family"]]
        review = clean_review(originals["clean"])
        pair = {
            "pair_id": pair_id, "source_pair_id": source_pair_id, "dataset": DATASET,
            "semantic_id": trap["semantic_id"], "semantic_group": group, "lineage_id": group,
            "primary_type": "relation", "secondary_types": [],
            "taxonomy_tags": ["relation_omission_or_reversal"], "split": "discovery",
            "source_split": "development", "known_development": True,
            "pair_kind": "same_answer_clarification_with_solution_hints",
            "source_screening_status": source["screening_status"], "evaluation_role": ROLE,
            "independent_generalization": False, "feature_selection_allowed": False,
            "clean_feature_contrast_pure_trap_claim": False, "clean_review": review,
            "source_raw_path": RAW_PATH, "source_raw_sha256": RAW_SHA256,
            "source_case_id": trap["source_case_id"],
        }
        for condition, original in originals.items():
            row = copy.deepcopy(original)
            row.update(case_id=DATASET + "::" + original["case_id"], pair_id=pair_id,
                       source_case_id=original["case_id"],
                       published_source_case_id=original["source_case_id"], dataset=DATASET,
                       source_question=original["question"],
                       prompt=original["question"] + "\nAnswer:",
                       source_prompt=original["question"] + "\nAnswer:",
                       source_correct_answer=original["correct_answer"],
                       source_lure_answer=original["lure_answer"],
                       correct_answer=numeric_label(original["correct_answer"]),
                       lure_answer=numeric_label(original["lure_answer"]),
                       semantic_group=group, lineage_id=group, primary_type="relation",
                       family="relation", source_family=original["family"], split="discovery",
                       source_split="development", known_development=True, evaluation_role=ROLE)
            pair[condition] = row
        if source_pair_id in common_pairs:
            old = common_pairs[source_pair_id]
            overlap = {"pair_id": pair_id, "common_pair_id": old["pair_id"],
                       "common_cohort_path": COMMON_PATH, "shared_source_lineage": True,
                       "raw_trap_question_identical": trap["question"]
                       == old["trap"].get("source_question", old["trap"]["question"]),
                       "case_ids_equal": {condition: pair[condition]["case_id"]
                                          == old[condition]["case_id"]
                                          for condition in ("trap", "clean")},
                       "submitted_prompts_equal": {condition: pair[condition]["prompt"]
                                                   == old[condition]["prompt"]
                                                   for condition in ("trap", "clean")},
                       "common_clean_question": old["clean"]["question"],
                       "source_clean_question": pair["clean"]["question"],
                       "common_clean_rewritten": pair["clean"]["question"]
                       != old["clean"]["question"], "common_split": old["split"],
                       "exact_duplicate_submitted_pair": all(
                           pair[c]["prompt"] == old[c]["prompt"] for c in ("trap", "clean"))}
            pair["common_overlap"] = copy.deepcopy(overlap)
            overlaps.append(overlap)
        pairs.append(pair)
    if (root / COMMON_PATH).read_bytes() != common_raw:
        raise ValueError("Common cohort changed during overlap capture")
    return {
        "schema_version": 1, "dataset_id": "greedy_20261006_hagendorff_clean_clarification_dev",
        "freeze_status": "frozen_after_manual_hint_audit_before_new_behavior",
        "evaluation_role": ROLE, "known_development": True, "independent_generalization": False,
        "feature_selection_allowed": False, "automatic_sae_discovery_gate_allowed": False,
        "clean_feature_contrast_pure_trap_claim": False,
        "n_pairs": 11, "n_cases": 22, "n_semantic_groups": 3,
        "independence_unit": "semantic_group", "split_is_development_only": True,
        "selection": "Entire existing 11-pair inventory, not the nine nonoverlapping pairs only",
        "source_raw_path": RAW_PATH, "source_raw_sha256": RAW_SHA256,
        "source": copy.deepcopy(source["source"]), "pairs": pairs,
        "semantic_group_pair_counts": dict(Counter(p["semantic_group"] for p in pairs)),
        "clean_warning_counts": dict(Counter(p["clean_review"]["warning_kind"] for p in pairs)),
        "common_overlap": {"path": COMMON_PATH, "sha256": sha256(common_raw),
                           "shared_source_pairs": 2, "shared_raw_traps": 2,
                           "shared_case_lineage_ids": 4, "pairs": overlaps},
        "interpretation_limit": LIMITATION,
    }


def build_inputs(root=ROOT):
    """Return proposed cohort/config text and four jobs; no local or queue writes."""
    cohort = make_cohort(root)
    cohort_text = json_text(cohort)
    cohort_sha = sha256(cohort_text.encode("utf-8"))
    files, additions = {COHORT_PATH: cohort_text}, []
    for size in ("27b", "9b"):
        primary = f"{PREFIX}_{size}_4096"
        for retry in (False, True):
            name = f"{PREFIX}_{size}_8192_retry" if retry else primary
            probe = {"cohort_path": COHORT_PATH, "include_numeric_controls": False,
                     "evaluation_role": ROLE, "additional_cases_path": RAW_PATH,
                     "raw_source_checksum_guard_only": True,
                     "additional_cases_are_evaluated": False}
            if retry:
                probe["case_selection_path"] = (
                    f"experiments/assets/overnight_generated/{primary}_truncated_cases.json")
            provenance = {"cohort_path": COHORT_PATH, "cohort_sha256": cohort_sha,
                          "additional_cases_path": RAW_PATH, "additional_cases_sha256": RAW_SHA256,
                          "evaluation_role": ROLE, "raw_source_checksum_guard_only": True}
            diagnostic = {
                "known_development": True, "independent_generalization": False,
                "feature_selection_allowed": False, "automatic_sae_discovery_gate_allowed": False,
                "clean_feature_contrast_pure_trap_claim": False, "source_pair_count": 11,
                "source_case_count": 22, "structural_family_count": 3,
                "clean_contains_solution_hints": True, "common_shared_source_pairs": 2,
                "common_exact_submitted_duplicate_pairs": sum(
                    p["exact_duplicate_submitted_pair"] for p in cohort["common_overlap"]["pairs"]),
                "conditional_budget_followup": retry, "pool_retry_as_new_cases": False,
                "preserve_original_denominator": True, "interpretation_limit": LIMITATION,
            }
            if retry:
                diagnostic["retry_source_run_name"] = primary
            config = {
                "run": {"name": name, "job": "cohort_reasoning_behavior", "resume": True},
                "model": {"id": "Qwen/Qwen3.5-" + size.upper(), "dtype": "auto",
                          "device_map": "auto"},
                "generation": {"do_sample": False, "num_beams": 1, "seeds": [42],
                               "enable_thinking": True if retry else [False, True],
                               "max_new_tokens": 8192 if retry else 4096,
                               "non_thinking_max_new_tokens": 64,
                               "thinking_max_new_tokens": 8192 if retry else 4096,
                               "system_prompt": SYSTEM},
                "probe": probe, "provenance": provenance, "diagnostic": diagnostic,
                "colab": {"gpu": "G4"},
                "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                           "output_root": "/content/mindscopex_artifacts"},
            }
            relative = "experiments/configs/" + name + ".toml"
            files[relative] = render_toml(config)
            condition = ({"job": primary, "relative_path": "analysis.json",
                          "json_key": "signals.reasoning_truncated_cases", "op": ">", "value": 0}
                         if retry else None)
            entry = job(name, relative, LIMITATION, dependencies=[primary] if retry else (),
                        when=condition)
            entry["analysis"].insert(0, {
                "argv": ["{python}", "scripts/append_greedy_hagendorff_clean_gate_20261006.py",
                         "--audit-run", "{run_dir}"], "timeout_seconds": 120})
            entry.update(evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
                         known_development=True, independent_generalization=False,
                         feature_selection_allowed=False,
                         automatic_sae_discovery_gate_allowed=False,
                         clean_feature_contrast_pure_trap_claim=False,
                         expected_pair_count=11, expected_primary_cases=22,
                         expected_response_count=None if retry else 44,
                         conditional_budget_followup=retry, structural_family_count=3)
            additions.append(entry)
    return files, additions


def _collected(run_dir):
    names = ("config_snapshot.json", "runtime.json", "summary.json", "progress.json",
             "baselines.json", "cohort.json", "checkpoint_manifest.json", "case_selection.json")
    receipt = json.loads((run_dir / "collection_receipt.json").read_bytes())
    archive = (run_dir / "artifacts.zip").read_bytes()
    if (receipt.get("scope") != "full" or not receipt.get("transport")
            or receipt.get("archive_sha256") != sha256(archive)
            or receipt.get("archive_bytes") != len(archive)
            or receipt.get("not_collected_from_full_manifest") != []
            or receipt.get("remote_file_manifest_available") is not True):
        raise ValueError("Complete collected archive provenance is required")
    values = {}
    with zipfile.ZipFile(run_dir / "artifacts.zip") as collected_zip:
        for name in names:
            content = (run_dir / "artifacts" / name).read_bytes()
            recorded = receipt.get("json_files", {}).get(name, {})
            if (recorded.get("sha256") != sha256(content) or recorded.get("size") != len(content)
                    or collected_zip.read(name) != content):
                raise ValueError("Collected artifact SHA/size/member mismatch: " + name)
            values[name] = json.loads(content)
    return values


def audit_run(run_dir, *, root=ROOT):
    """Read-only denominator, original-source and exact-budget-follow-up audit."""
    root, run_dir = Path(root), Path(run_dir)
    config = tomllib.loads((run_dir / "config.toml").read_text(encoding="utf-8"))
    files, jobs = build_inputs(root)
    identifier = config.get("run", {}).get("name")
    entry = next((item for item in jobs if item["id"] == identifier), None)
    if entry is None or not typed_equal(config, tomllib.loads(files[entry["config"]])):
        raise ValueError("Submitted configuration differs from the frozen diagnostic")
    validate_provenance_assets(config, root)
    values = _collected(run_dir)
    if not typed_equal(values["config_snapshot.json"], config):
        raise ValueError("Actual config snapshot differs from submitted configuration")
    cohort = json.loads(files[COHORT_PATH])
    if not typed_equal(values["cohort.json"], cohort):
        raise ValueError("Actual original cohort differs from frozen full inventory")
    with zipfile.ZipFile(run_dir / "source.zip") as archive:
        for path, expected in ((RAW_PATH, RAW_SHA256),
                               (COHORT_PATH, config["provenance"]["cohort_sha256"])):
            if sha256(archive.read(path)) != expected:
                raise ValueError("Submitted source archive differs from frozen asset: " + path)
    gen, runtime = config["generation"], values["runtime.json"]
    policy = {"do_sample": False, "num_beams": 1, "decoding": "greedy",
              "temperature": None, "sampling_parameters": None}
    modes = [True] if entry["conditional_budget_followup"] else [False, True]
    if (runtime.get("model_id") != config["model"]["id"]
            or not typed_equal(runtime.get("seeds"), [42])
            or not typed_equal(runtime.get("modes"), modes)
            or type(runtime.get("max_new_tokens")) is not int
            or runtime["max_new_tokens"] != gen["max_new_tokens"]
            or not typed_equal(runtime.get("effective_generation_policy"), policy)):
        raise ValueError("Actual model/modes/seeds/greedy policy differs")
    cases = {p[c]["case_id"]: p[c] for p in cohort["pairs"] for c in ("trap", "clean")}
    keys = {(identifier, mode, 42) for identifier in cases for mode in modes}
    if entry["conditional_budget_followup"]:
        asset = json.loads((root / config["probe"]["case_selection_path"]).read_bytes())
        source_name = config["diagnostic"]["retry_source_run_name"]
        if (asset.get("source_run_name") != source_name
                or asset.get("source_model_id") != config["model"]["id"]
                or not typed_equal(asset.get("effective_generation_policy"), policy)):
            raise ValueError("Retry asset is not from the exact source model/run/policy")
        source_dir = run_directory(root, asset.get("source_run"))
        source_config = tomllib.loads((source_dir / "config.toml").read_text(encoding="utf-8"))
        if (source_config.get("run", {}).get("name") != source_name
                or source_config.get("diagnostic", {}).get("conditional_budget_followup")
                is not False):
            raise ValueError("Retry requires a distinct primary source, not a retry chain")
        audit_run(source_dir, root=root)
        source_rows = _collected(source_dir)["baselines.json"]
        exact = [{"case_id": row["case_id"], "enable_thinking": True, "seed": 42}
                 for row in source_rows if row["enable_thinking"] and row["hit_max_tokens"]]
        attempts = asset.get("attempt_keys")
        if not exact or not isinstance(attempts, list) or not attempts or any(
            not isinstance(row, dict)
            or set(row) != {"case_id", "enable_thinking", "seed"}
            or not isinstance(row["case_id"], str) or not row["case_id"]
            or type(row["enable_thinking"]) is not bool or row["enable_thinking"] is not True
            or type(row["seed"]) is not int or row["seed"] != 42
            for row in attempts
        ):
            raise ValueError("Retry requires typed exact ON case/seed keys")
        expected_keys = {(row["case_id"], True, 42) for row in exact}
        attempt_keys = {(row["case_id"], row["enable_thinking"], row["seed"])
                        for row in attempts}
        if len(attempt_keys) != len(attempts) or attempt_keys != expected_keys:
            raise ValueError("Retry attempt keys differ from exact primary length-limit attempts")
        if asset.get("case_ids") != sorted({row["case_id"] for row in exact}):
            raise ValueError("Retry case IDs differ from exact truncated attempt set")
        keys = expected_keys
    manifest = values["checkpoint_manifest.json"]
    identity = manifest["identity"]
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if manifest.get("sha256") != sha256(encoded.encode("utf-8")):
        raise ValueError("Actual checkpoint identity digest is inconsistent")
    if not typed_equal(identity.get("attempt_keys"), [list(key) for key in sorted(keys)]):
        raise ValueError("Actual checkpoint attempts differ from expected inventory")
    settings = identity.get("settings", {})
    if (settings.get("system_prompt") != SYSTEM
            or not typed_equal(settings.get("model"), config["model"])
            or not typed_equal(settings.get("seeds"), [42])
            or not typed_equal(settings.get("modes"), modes)
            or not typed_equal(settings.get("effective_generation_policy"), policy)
            or not typed_equal(settings.get("budgets"), {
                str(mode): gen["thinking_max_new_tokens" if mode
                               else "non_thinking_max_new_tokens"] for mode in modes})):
        raise ValueError("Actual checkpoint system/model/budgets/greedy policy differs")
    selected = values["case_selection.json"]
    if not typed_equal(selected.get("selected_attempt_keys"), identity["attempt_keys"]):
        raise ValueError("Actual selected attempt ledger differs from checkpoint inventory")
    identity_cases = identity.get("cases", [])
    if (not isinstance(identity_cases, list)
            or len(identity_cases) != len({key[0] for key in keys})
            or {row.get("case_id") for row in identity_cases} != {key[0] for key in keys}):
        raise ValueError("Actual checkpoint case inventory differs from expected selection")
    for row in identity_cases:
        case = cases[row["case_id"]]
        if (any(row.get(field) != case[field]
                for field in ("prompt", "correct_answer", "lure_answer"))
                or row.get("metadata", {}).get("known_development") is not True
                or row.get("metadata", {}).get("evaluation_role") != ROLE):
            raise ValueError("Actual checkpoint prompt/labels/development role differs")
    rows, seen = values["baselines.json"], set()
    if not isinstance(rows, list):
        raise ValueError("Actual baselines must be a response ledger")
    for row in rows:
        if (type(row.get("enable_thinking")) is not bool or type(row.get("seed")) is not int
                or type(row.get("hit_max_tokens")) is not bool
                or type(row.get("generation_attempts")) is not int
                or row["generation_attempts"] != 1):
            raise ValueError("Typed mode/seed/length flag required")
        key = (row.get("case_id"), row["enable_thinking"], row["seed"])
        if key not in keys or key in seen:
            raise ValueError("Unknown or duplicate completed response key")
        case = cases[key[0]]
        expected = {k: case[k] for k in ("prompt", "correct_answer", "lure_answer", "condition")}
        expected.update(model_id=config["model"]["id"], known_development=True,
                        evaluation_role=ROLE, token_budget=gen[
                            "thinking_max_new_tokens" if key[1] else "non_thinking_max_new_tokens"],
                        effective_generation_policy=policy)
        if any(not typed_equal(row.get(k), v) for k, v in expected.items()):
            raise ValueError("Actual response differs from frozen question/label/policy identity")
        if (type(row.get("output_tokens")) is not int
                or not 0 <= row["output_tokens"] <= expected["token_budget"]
                or type(row.get("valid_complete_answer")) is not bool
                or row.get("scoring_status") not in {
                    "completed", "truncated", "invalid_protocol", "invalid_format"}):
            raise ValueError("Response budget/completion/scoring fields are malformed")
        seen.add(key)
    summary, progress = values["summary.json"], values["progress.json"]
    if (seen != keys or type(summary.get("n_baselines")) is not int
            or summary["n_baselines"] != len(keys) or progress.get("stage") != "complete"
            or type(progress.get("completed")) is not int
            or type(progress.get("total")) is not int
            or progress["completed"] != len(keys) or progress["total"] != len(keys)
            or not typed_equal(summary.get("effective_generation_policy"), policy)):
        raise ValueError("Complete response denominator/progress/policy is not verified")
    return {"verified": True, "run_name": identifier, "evaluation_role": ROLE,
            "response_count": len(rows), "source_pair_count": 11, "structural_family_count": 3,
            "source_raw_sha256": RAW_SHA256, "independent_generalization": False,
            "clean_feature_contrast_pure_trap_claim": False}


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, additions = build_inputs(root)
    for relative, text in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != text.encode("utf-8"):
            raise ValueError("Refusing a changed frozen clarification input: " + relative)
    proposed = append_only(plan, additions)
    for relative, text in files.items():
        path = root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
    # Dynamic retry assets are generated later. Fixed cohort and RAW are checked now.
    for entry in additions:
        validate_provenance_assets(tomllib.loads(files[entry["config"]]), root)
    validate_plan(proposed, root)
    if queue_path.read_bytes() != before:
        raise ValueError("Queue changed during preparation; rebuild from its latest snapshot")
    if apply:
        atomic_json(queue_path, proposed)
    return {"applied": apply, "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(proposed["jobs"]), "new_jobs": additions,
            "primary_jobs": 2, "conditional_retry_jobs": 2, "primary_responses": 88,
            "source_pairs": 11, "source_cases": 22, "structural_families": 3,
            "shared_common_source_pairs": 2, "cohort_sha256": additions[0]["provenance"][
                "cohort_sha256"], "interpretation_limit": LIMITATION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "experiments/queues/greedy_20261006.json")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    args = parser.parse_args()
    if args.audit_run is not None and args.apply:
        parser.error("Read-only audit cannot append a queue")
    result = (audit_run(args.audit_run) if args.audit_run is not None
              else prepare(args.queue, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
