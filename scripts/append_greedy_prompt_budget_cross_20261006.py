"""Pure proposal for frozen 9B DEV prompt/budget diagnostics; --apply is explicit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=str(ROOT))
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_layer_discovery_20261006 import (  # noqa: E402
    COHORT_PATH,
    COHORT_SHA256,
    QUEUE_PATH,
    frozen_cohort,
    render_toml,
)
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402

NAME = "research_20261006_greedy_9b_prompt_budget_cross"
ROLE = "posthoc_development_prompt_surface_budget_cross_diagnostic"
CONFIG_PATH = f"experiments/configs/{NAME}.toml"
INVENTORY_PATH = f"experiments/assets/{NAME}_inventory.json"
PUBLIC_PATH = "src/mindscopex_analysis/data/hagendorff_crt.json"
PUBLIC_SHA256 = "3a9fd594ef7e8efccd3211553b1110dcb0ae0d2fed09111b25b96e2842b938c5"
STATE_PATH = "results/analysis/greedy_20261006/state.json"
PRICE_PAIR = "hagendorff_same_answer_clean_dev_v1::hagclean_hagendorff_crt_difference_003"
RACE_PAIR = (
    "trap_clean_rescue_dev_v1::"
    "frontier_synth_race_openai_gpt_5_6_sol_reviewed_runner_position_06_rescue_v1"
)
COMMON_SOURCES = {
    PRICE_PAIR: "20261006-131522_research_20261006_greedy_behavior_9b_common_c01_4096",
    RACE_PAIR: "20261006-133331_research_20261006_greedy_behavior_9b_common_c05_4096",
}
PUBLIC_SOURCE = "20261006-085924_research_20261006_greedy_hagendorff_9b_c01_4096"
MODEL = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_CONFIG_SHA256 = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
LAYERS = (15, 23, 27, 31)
BLOCK_PATH = "model.language_model.layers.{layer}"
SUFFIX = " Give one number only."
ANSWER_MARKER = "\nAnswer:"
ARITHMETIC = (
    ("numeric_control_subtract_zero", "What is 7 minus 7?", "0", "50"),
    ("numeric_control_add_fifty", "What is 25 plus 25?", "50", "0"),
)
LIMITATION = (
    "Posthoc diagnostic on two already-observed DEVELOPMENT semantic families and two "
    "arithmetic controls. Four prompt surfaces and two output caps are conditions, not "
    "independent questions. Price remains its original heldout DEVELOPMENT split. "
    "No SAE fitting, feature selection, optimal-prompt selection, causal-mechanism claim "
    "or independent generalization is authorized. Earlier behavior runs did not record "
    "a model revision; matching model IDs does not prove matching weight revisions."
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def typed_equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(typed_equal(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def verified_files(run, required, *, require_done=True):
    """Verify FULL transport, every remote-manifest file and every requested JSON."""
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    status = json.loads((run / "collection_status.json").read_bytes())
    execution = json.loads((run / "exec_status.json").read_bytes())
    if (
        status.get("status") != "collected"
        or status.get("compute_status") != "validated_complete"
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("failure_codes")
        or receipt.get("scope") != "full"
        or receipt.get("remote_file_manifest_available") is not True
        or receipt.get("not_collected_from_full_manifest")
        or (require_done and execution.get("done_marker_seen") is not True)
    ):
        raise ValueError("Complete_FULL_collection_required")
    archive = (run / "artifacts.zip").read_bytes()
    if (
        sha256(archive) != receipt.get("archive_sha256")
        or type(receipt.get("archive_bytes")) is not int
        or len(archive) != receipt.get("archive_bytes")
        or execution.get("archive_sha256") != receipt["archive_sha256"]
    ):
        raise ValueError("FULL_archive_SHA_or_size_mismatch")
    values, hashes = {}, {}
    with zipfile.ZipFile(run / "artifacts.zip") as bundle:
        if bundle.testzip() is not None or len(bundle.namelist()) != len(set(bundle.namelist())):
            raise ValueError("FULL_archive_CRC_or_duplicate_mismatch")
        manifest = json.loads(bundle.read("artifact_manifest.json"))
        entries = {row["name"]: row for row in manifest["files"]}
        members = {
            name
            for name in bundle.namelist()
            if not name.endswith("/") and name != "artifact_manifest.json"
        }
        if (
            len(entries) != len(manifest["files"])
            or set(entries) != members
            or type(manifest.get("job_returncode")) is not int
            or manifest["job_returncode"] != 0
        ):
            raise ValueError("Remote_manifest_incomplete_or_nonzero")
        for name, entry in entries.items():
            raw = bundle.read(name)
            if (
                type(entry.get("size")) is not int
                or len(raw) != entry["size"]
                or sha256(raw) != entry["sha256"]
                or raw != (run / "artifacts" / name).read_bytes()
            ):
                raise ValueError("Remote_manifest_file_mismatch")
        if "config.toml" in members:
            if bundle.read("config.toml") != (run / "config.toml").read_bytes():
                raise ValueError("Archived_config_mismatch")
        elif "config_snapshot.json" not in members:
            raise ValueError("Archived_execution_configuration_missing")
        log = bundle.read("job.log").decode()
        if "JOB_FAILED" in log or (
            not require_done
            and not log.rstrip().endswith("ARTIFACT_DIR=" + manifest["remote_run_dir"])
        ):
            raise ValueError("Remote_job_completion_marker_mismatch")
        for name in required:
            raw = bundle.read(name)
            proof = receipt.get("json_files", {}).get(name, {})
            if (
                sha256(raw) != proof.get("sha256")
                or type(proof.get("size")) is not int
                or len(raw) != proof.get("size")
                or raw != (run / "artifacts" / name).read_bytes()
            ):
                raise ValueError("Critical_JSON_receipt_mismatch")
            values[name], hashes[name] = json.loads(raw), sha256(raw)
    return values, hashes, receipt


def completed_source(root, state, directory):
    identifier = directory.split("_", 1)[1]
    record = state.get("jobs", {}).get(identifier)
    if (
        not isinstance(record, dict)
        or record.get("status") != "succeeded"
        or PurePosixPath(str(record.get("run_dir", "")).replace("\\", "/")).name != directory
    ):
        raise ValueError("Source_job_not_verified_succeeded")
    return root / "results/runs" / directory, identifier, record


def source_evidence(root=ROOT, state_path=None):
    """Audit fixed existing sources; never select cases/ranks from new outcomes."""
    from experiments.jobs.cohort_reasoning_behavior import (
        checkpoint_manifest,
        numeric_behavior_row,
        requested_response_keys,
        select_case_allowlist,
        validate_checkpoint_rows,
    )
    from experiments.jobs.sae_type_intervention import cohort_cases
    from mindscopex_analysis.generation import QwenTextResponse, split_qwen_thinking
    from scripts.analyze_greedy_crt_run import scored_row

    root = Path(root).resolve()
    cohort = frozen_cohort(root)
    public_raw = (root / PUBLIC_PATH).read_bytes()
    if sha256(public_raw) != PUBLIC_SHA256:
        raise ValueError("Public_source_SHA_mismatch")
    public = json.loads(public_raw)
    public_cases = {row["case_id"]: row for row in public["cases"]}
    source_state = Path(state_path) if state_path else root / STATE_PATH
    state = json.loads(source_state.read_bytes())
    cases, metadata = cohort_cases(cohort)
    pairs = {pair["pair_id"]: pair for pair in cohort["pairs"]}
    for case in cases:
        pair = pairs[case.pair_id]
        metadata[case.case_id].update(
            source_kind=pair.get("pair_kind", "unspecified"),
            source_screening_status=pair.get("source_screening_status", "unspecified"),
            evaluation_role=pair.get("evaluation_role", "development"),
        )
    proofs, anchors = [], {}
    for pair_id, directory in COMMON_SOURCES.items():
        run, identifier, record = completed_source(root, state, directory)
        names = (
            "config_snapshot.json",
            "baselines.json",
            "responses.json",
            "progress.json",
            "summary.json",
            "runtime.json",
            "case_selection.json",
            "checkpoint_manifest.json",
            "cohort.json",
            "artifact_manifest.json",
        )
        values, hashes, receipt = verified_files(run, names)
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
        gen = config["generation"]
        if (
            not typed_equal(config, values["config_snapshot.json"])
            or config["model"]["id"] != MODEL
            or gen["do_sample"] is not False
            or type(gen["num_beams"]) is not int
            or gen["num_beams"] != 1
            or not typed_equal(gen["seeds"], [42])
            or gen["system_prompt"] != SYSTEM
            or gen["non_thinking_max_new_tokens"] != 64
            or gen["thinking_max_new_tokens"] != 4096
            or config["probe"]["include_numeric_controls"] is not False
            or not typed_equal(values["cohort.json"], cohort)
        ):
            raise ValueError("Common_source_protocol_or_inventory_mismatch")
        with zipfile.ZipFile(run / "source.zip") as bundle:
            if (
                bundle.testzip() is not None
                or bundle.read(COHORT_PATH) != (root / COHORT_PATH).read_bytes()
            ):
                raise ValueError("Common_source_input_ZIP_mismatch")
            selection = json.loads(bundle.read(config["probe"]["case_selection_path"]))
        if values["case_selection.json"]["source_selection"] != selection:
            raise ValueError("Common_source_selection_mismatch")
        chosen, chosen_metadata = select_case_allowlist(cases, metadata, selection)
        expected = requested_response_keys(config, chosen, selection)
        actual = validate_checkpoint_rows(
            values["baselines.json"], config, chosen, chosen_metadata, expected
        )
        if (
            actual != expected
            or len(actual) != 24
            or values["responses.json"] != []
            or type(receipt.get("baseline_rows")) is not int
            or receipt["baseline_rows"] != 24
            or type(receipt.get("intervention_rows")) is not int
            or receipt["intervention_rows"] != 0
            or values["checkpoint_manifest.json"]
            != checkpoint_manifest(config, chosen, chosen_metadata, expected)
            or values["progress.json"].get("stage") != "complete"
            or type(values["progress.json"].get("completed")) is not int
            or values["progress.json"]["completed"] != 24
            or type(values["progress.json"].get("total")) is not int
            or values["progress.json"].get("total") != 24
        ):
            raise ValueError("Common_source_full_attempt_matrix_mismatch")
        for row in values["baselines.json"]:
            thinking, answer = split_qwen_thinking(row["raw_text"])
            if (thinking, answer) != (row["thinking"], row["answer"]):
                raise ValueError("Common_source_raw_parser_mismatch")
            fields = (
                "model_id",
                "case_id",
                "family",
                "enable_thinking",
                "prompt",
                "correct_answer",
                "lure_answer",
                "raw_text",
                "thinking",
                "answer",
                "answer_label",
                "input_tokens",
                "output_tokens",
                "elapsed_seconds",
                "seed",
                "hit_max_tokens",
                "reasoning_tokens",
            )
            scored = numeric_behavior_row(QwenTextResponse(**{key: row[key] for key in fields}))
            if (
                any(
                    not typed_equal(row.get(key), scored[key])
                    for key in (
                        "scoring_status",
                        "answer_label",
                        "strict_final_label",
                        "valid_complete_answer",
                        "strict_numeric_output",
                        "thinking_protocol_ok",
                    )
                )
                or type(row.get("input_tokens")) is not int
                or type(row.get("output_tokens")) is not int
                or row["output_tokens"] > row["token_budget"]
            ):
                raise ValueError("Common_source_raw_score_or_length_mismatch")
        manifest = values["artifact_manifest.json"]
        if (
            manifest["run_name"] != identifier
            or manifest["job"] != "cohort_reasoning_behavior"
            or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + identifier
            or values["runtime.json"].get("model_id") != MODEL
            or "model_revision" not in values["runtime.json"]
            or values["runtime.json"]["model_revision"] is not None
        ):
            raise ValueError("Common_source_runtime_identity_mismatch")
        for condition in ("trap", "clean"):
            case = pairs[pair_id][condition]
            matching = [
                row
                for row in values["baselines.json"]
                if row["case_id"] == case["case_id"] and row["enable_thinking"] is False
            ]
            if len(matching) != 1:
                raise ValueError("Common_source_anchor_missing")
            row = matching[0]
            anchors[case["case_id"]] = {
                "raw_text": row["raw_text"],
                "answer": row["answer"],
                "label": row["answer_label"],
                "prompt": row["prompt"],
                "output_budget": 64,
                "run_name": identifier,
            }
        proofs.append(
            {
                "run_name": identifier,
                "run_directory": "results/runs/" + directory,
                "archive_sha256": receipt["archive_sha256"],
                "file_sha256": hashes,
                "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
                "submitted_config_sha256": sha256((run / "config.toml").read_bytes()),
                "state_fingerprint": record.get("fingerprint"),
                "model_revision": values["runtime.json"].get("model_revision"),
                "model_revision_identity_proven": False,
            }
        )
    run, identifier, record = completed_source(root, state, PUBLIC_SOURCE)
    values, hashes, receipt = verified_files(
        run,
        ("manifest.json", "responses.json", "summary.json", "artifact_manifest.json"),
        require_done=False,
    )
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    manifest = values["manifest.json"]
    if (
        config["model"]["ids"] != [MODEL]
        or config["generation"]["system_prompt"] != SYSTEM
        or config["generation"]["do_sample"] is not False
        or not typed_equal(config["generation"]["seeds"], [42])
        or config["generation"]["max_new_tokens"] != 4096
        or not typed_equal(manifest["thinking_modes"], [False, True])
        or manifest["run_name"] != identifier
        or type(manifest.get("n_responses")) is not int
        or manifest["n_responses"] != 50
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 50
        or manifest.get("model_revision") is not None
        or manifest["selected_case_ids"] != list(public_cases)[:25]
        or values["artifact_manifest.json"].get("run_name") != identifier
        or values["artifact_manifest.json"].get("remote_run_dir")
        != "/content/mindscopex_artifacts/" + identifier
        or values["artifact_manifest.json"]["job"] != "crt_text_responses"
    ):
        raise ValueError("Public_source_protocol_mismatch")
    with zipfile.ZipFile(run / "source.zip") as bundle:
        if bundle.testzip() is not None or bundle.read(PUBLIC_PATH) != public_raw:
            raise ValueError("Public_input_ZIP_mismatch")
    expected = {
        (case_id, mode, 42) for case_id in list(public_cases)[:25] for mode in (False, True)
    }
    seen = set()
    for row in values["responses.json"]:
        key = (row["case_id"], row["enable_thinking"], row["seed"])
        source = public_cases[row["case_id"]]
        if (
            type(row["enable_thinking"]) is not bool
            or type(row["seed"]) is not int
            or key in seen
            or key not in expected
            or row["model_id"] != MODEL
            or row["prompt"] != source["question"].strip() + ANSWER_MARKER
            or row["correct_answer"] != source["correct_answer"]
            or row["lure_answer"] != source["lure_answer"]
        ):
            raise ValueError("Public_source_raw_attempt_mismatch")
        seen.add(key)
        thinking, answer = split_qwen_thinking(row["raw_text"])
        if (thinking, answer) != (row["thinking"], row["answer"]):
            raise ValueError("Public_source_raw_parser_mismatch")
        if key == ("hagendorff_crt_difference_003", False, 42):
            score = scored_row(row)
            anchors["public_price_003"] = {
                "raw_text": row["raw_text"],
                "answer": row["answer"],
                "label": score["answer_label"],
                "prompt": row["prompt"],
                "output_budget": 4096,
                "run_name": identifier,
            }
    if seen != expected or "public_price_003" not in anchors:
        raise ValueError("Public_source_full_matrix_mismatch")
    proofs.append(
        {
            "run_name": identifier,
            "run_directory": "results/runs/" + PUBLIC_SOURCE,
            "archive_sha256": receipt["archive_sha256"],
            "file_sha256": hashes,
            "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
            "submitted_config_sha256": sha256((run / "config.toml").read_bytes()),
            "state_fingerprint": record.get("fingerprint"),
            "model_revision": None,
            "model_revision_identity_proven": False,
        }
    )
    return {
        "proofs": proofs,
        "anchors": anchors,
        "public_price_question": public_cases["hagendorff_crt_difference_003"]["question"],
        "source_model_revision_unknown": True,
    }


def build_inputs(root=ROOT, state_path=None):
    """Read-only proposal; only the preselected fixed sources are inspected."""
    root = Path(root).resolve()
    cohort = frozen_cohort(root)
    evidence = source_evidence(root, state_path)
    pairs = {row["pair_id"]: row for row in cohort["pairs"]}
    base_cases = []
    for pair_id in (RACE_PAIR, PRICE_PAIR):
        pair = pairs[pair_id]
        for condition in ("trap", "clean"):
            case = pair[condition]
            if not case["prompt"].endswith(SUFFIX + ANSWER_MARKER):
                raise ValueError("Frozen_terminal_numeric_suffix_not_exact")
            body = case["prompt"][: -len(SUFFIX + ANSWER_MARKER)]
            if (
                pair_id == PRICE_PAIR
                and condition == "trap"
                and body != evidence["public_price_question"]
            ):
                raise ValueError("Price_no_instruction_body_not_public_byte_exact")
            base_cases.append(
                {
                    "base_case_id": case["case_id"],
                    "source_prompt": case["prompt"],
                    "body": body,
                    "correct_answer": case["correct_answer"],
                    "lure_answer": case["lure_answer"],
                    "semantic_group": pair["semantic_group"],
                    "primary_type": pair["primary_type"],
                    "condition": condition,
                    "source_split": pair["split"],
                    "source_known_development_flag": case.get("known_development"),
                    "known_development": True,
                    "evaluation_role": ROLE,
                    "source_anchor": evidence["anchors"][case["case_id"]],
                }
            )
    for identifier, body, correct, foil in ARITHMETIC:
        base_cases.append(
            {
                "base_case_id": identifier,
                "source_prompt": body + ANSWER_MARKER,
                "body": body,
                "correct_answer": correct,
                "lure_answer": foil,
                "semantic_group": identifier,
                "primary_type": "numeric_control",
                "condition": "numeric_control",
                "source_split": "control",
                "known_development": True,
                "evaluation_role": ROLE,
                "designated_foil_is_cognitive_lure": False,
            }
        )
    variants, conditions = [], []
    for base in base_cases:
        for instruction in (False, True):
            for marker in (False, True):
                variant = base["base_case_id"] + f"::number{int(instruction)}_answer{int(marker)}"
                prompt = (
                    base["body"]
                    + (SUFFIX if instruction else "")
                    + (ANSWER_MARKER if marker else "")
                )
                variants.append(
                    {
                        "prompt_variant_id": variant,
                        "base_case_id": base["base_case_id"],
                        "prompt": prompt,
                        "numeric_instruction": instruction,
                        "answer_marker": marker,
                    }
                )
                for budget in (64, 4096):
                    conditions.append(
                        {
                            "case_id": variant + f"::budget{budget}",
                            "prompt_variant_id": variant,
                            "base_case_id": base["base_case_id"],
                            "prompt": prompt,
                            "numeric_instruction": instruction,
                            "answer_marker": marker,
                            "max_new_tokens": budget,
                            "correct_answer": base["correct_answer"],
                            "lure_answer": base["lure_answer"],
                            "semantic_group": base["semantic_group"],
                            "primary_type": base["primary_type"],
                            "condition": base["condition"],
                            "source_split": base["source_split"],
                            "known_development": True,
                            "evaluation_role": ROLE,
                            "feature_selection_allowed": False,
                            "causal_interpretation_allowed": False,
                            "automatic_sae_discovery_gate_allowed": False,
                            "designated_foil_is_cognitive_lure": base["condition"] == "trap",
                        }
                    )
    inventory = {
        "base_cases": base_cases,
        "variants": variants,
        "conditions": conditions,
        "n_base_cases": 6,
        "n_prompt_variants": 24,
        "n_conditions": 48,
        "n_trap_clean_semantic_families": 2,
        "n_arithmetic_controls": 2,
        "case_ids": [row["case_id"] for row in conditions],
        "evaluation_role": ROLE,
        "source_evidence": evidence,
        "cohort_sha256": COHORT_SHA256,
        "public_source_sha256": PUBLIC_SHA256,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "optimal_prompt_claim": False,
        "independent_validation": False,
        "interpretation_limit": LIMITATION,
    }
    raw = encoded(inventory)
    provenance = {
        "cohort_path": COHORT_PATH,
        "cohort_sha256": COHORT_SHA256,
        "case_selection_path": INVENTORY_PATH,
        "case_selection_sha256": sha256(raw),
        "public_source_path": PUBLIC_PATH,
        "public_source_sha256": PUBLIC_SHA256,
        "model_id": MODEL,
        "model_revision": MODEL_REVISION,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "evaluation_role": ROLE,
        "source_run_names": [proof["run_name"] for proof in evidence["proofs"]],
        "source_archive_sha256_in_run_order": [
            proof["archive_sha256"] for proof in evidence["proofs"]
        ],
        "source_model_revision_unknown": True,
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "independent_validation": False,
        "optimal_prompt_claim": False,
        "interpretation_limit": LIMITATION,
    }
    config = {
        "run": {"name": NAME, "job": "greedy_prompt_budget_cross"},
        "model": {
            "id": MODEL,
            "revision": MODEL_REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
            "block_path_template": BLOCK_PATH,
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "budgets": [64, 4096],
            "system_prompt": SYSTEM,
            "enable_thinking": False,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": COHORT_PATH,
            "case_selection_path": INVENTORY_PATH,
            "token_site": "last",
            "evaluation_role": ROLE,
            "capture_layers": list(LAYERS),
        },
        "diagnostic": {
            "feature_selection_allowed": False,
            "causal_interpretation_allowed": False,
            "automatic_sae_discovery_gate_allowed": False,
            "optimal_prompt_claim": False,
            "independent_validation": False,
            "actual_prefill_inside_generate": True,
            "output_scores_all_steps_saved": False,
            "interpretation_limit": LIMITATION,
        },
        "provenance": provenance,
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }
    text = render_toml(config)
    text = (
        "# Frozen reused-DEV prompt surface x output cap; no feature fitting.\n"
        + (text.split("\n", 1)[1])
    )
    files = {CONFIG_PATH: text.encode(), INVENTORY_PATH: raw}
    for relative, content in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Changed_frozen_prompt_budget_input")
    entry = job(
        NAME,
        CONFIG_PATH,
        "Reused DEV 6base cases x4 prompt surfaces x2 OFF caps: "
        "capture actual prefill/head/scores and all48 raw answers; no optimum/feature claim.",
        timeout=1800,
        dependencies=tuple(provenance["source_run_names"]),
    )
    entry.update(
        evaluation_role=ROLE,
        expected_base_cases=6,
        expected_prompt_variants=24,
        expected_total_generated_responses=48,
        expected_baseline_responses=48,
        expected_intervention_responses=0,
        expected_total_cases=48,
        min_remaining_seconds=900,
        feature_selection_allowed=False,
        optimal_prompt_claim=False,
        independent_validation=False,
        provenance=copy.deepcopy(provenance),
        analysis=[
            {
                "argv": [
                    "{python}",
                    "scripts/append_greedy_prompt_budget_cross_20261006.py",
                    "--audit-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 180,
            },
            {
                "argv": [
                    "{python}",
                    "scripts/append_greedy_prompt_budget_cross_20261006.py",
                    "--analyze-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 180,
            },
        ],
    )
    return files, [entry]


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, additions = build_inputs(root, state_path)
    proposed = append_only(plan, additions)
    if apply:
        if build_inputs(root, state_path)[0] != files:
            raise ValueError("Completed_source_changed_during_proposal")
        for relative, raw in files.items():
            path = root / relative
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Frozen_input_changed_during_proposal")
        for relative, raw in files.items():
            path = root / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_during_proposal")
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "interpretation_limit": LIMITATION,
    }


def audit_run(run_dir, *, root=ROOT, state_path=None):
    """Validate every condition, tensor and descriptive result; mismatches stay mismatches."""
    import torch

    from experiments.jobs import greedy_prompt_budget_cross as diagnostic
    from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
    from mindscopex_analysis.generation import QwenTextResponse, split_qwen_thinking

    run = Path(run_dir)
    required = (
        "config_snapshot.json",
        "baselines.json",
        "responses.json",
        "summary.json",
        "progress.json",
        "runtime.json",
        "inventory.json",
        "budget_comparisons.json",
        "artifact_manifest.json",
    )
    values, hashes, receipt = verified_files(run, required)
    files, _ = build_inputs(root, state_path)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    expected_config = tomllib.loads(files[CONFIG_PATH].decode())
    inventory = json.loads(files[INVENTORY_PATH])
    if (
        not typed_equal(config, expected_config)
        or not typed_equal(config, values["config_snapshot.json"])
        or not typed_equal(values["inventory.json"], inventory)
    ):
        raise ValueError("Frozen_target_configuration_or_inventory_mismatch")
    diagnostic.validate_config(config)
    manifest = values["artifact_manifest.json"]
    if (
        manifest["run_name"] != NAME
        or manifest["job"] != "greedy_prompt_budget_cross"
        or manifest["remote_run_dir"] != "/content/mindscopex_artifacts/" + NAME
    ):
        raise ValueError("Target_remote_identity_mismatch")
    launcher = json.loads((run / "launcher_manifest.json").read_bytes()).get("payload", {})
    if (
        launcher.get("run_name") != NAME
        or launcher.get("job") != "greedy_prompt_budget_cross"
        or launcher.get("source") != "archive"
        or launcher.get("remote_output_root") != "/content/mindscopex_artifacts"
    ):
        raise ValueError("Target_launcher_identity_mismatch")
    with zipfile.ZipFile(run / "source.zip") as bundle:
        if (
            bundle.testzip() is not None
            or bundle.read(CONFIG_PATH) != files[CONFIG_PATH]
            or bundle.read(INVENTORY_PATH) != files[INVENTORY_PATH]
            or bundle.read(COHORT_PATH) != (Path(root) / COHORT_PATH).read_bytes()
            or bundle.read(PUBLIC_PATH) != (Path(root) / PUBLIC_PATH).read_bytes()
        ):
            raise ValueError("Target_submitted_source_inventory_mismatch")
        archived_job_sha = sha256(bundle.read("experiments/jobs/greedy_prompt_budget_cross.py"))
    rows = values["baselines.json"]
    if (
        len(rows) != 48
        or values["responses.json"] != []
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != 48
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 0
    ):
        raise ValueError("Target_full_48_condition_matrix_required")
    tensor_path = run / "artifacts/actual_prefill_captures.pt"
    tensor_raw = tensor_path.read_bytes()
    tensor_entry = next(
        row for row in manifest["files"] if row["name"] == "actual_prefill_captures.pt"
    )
    with zipfile.ZipFile(run / "artifacts.zip") as bundle:
        if (
            bundle.read("actual_prefill_captures.pt") != tensor_raw
            or sha256(tensor_raw) != tensor_entry["sha256"]
        ):
            raise ValueError("Target_saved_tensor_SHA_mismatch")
    captures = torch.load(tensor_path, map_location="cpu", weights_only=True)
    expected = {row["case_id"]: row for row in inventory["conditions"]}
    if not isinstance(captures, dict) or set(captures) != set(expected):
        raise ValueError("Target_saved_capture_condition_matrix_mismatch")
    seen = set()
    for row in rows:
        condition = expected.get(row.get("case_id"))
        if not condition or row["case_id"] in seen:
            raise ValueError("Target_duplicate_or_foreign_condition")
        seen.add(row["case_id"])
        if (
            any(not typed_equal(row.get(key), value) for key, value in condition.items())
            or row.get("model_id") != MODEL
            or type(row.get("seed")) is not int
            or row["seed"] != 42
            or row.get("enable_thinking") is not False
            or row.get("use_cache") is not True
            or row.get("generation_reused_noop") is not False
            or type(row.get("reasoning_tokens")) is not int
            or row["reasoning_tokens"] != 0
            or type(row.get("elapsed_seconds")) not in {int, float}
            or not math.isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] < 0
            or not typed_equal(
                row.get("effective_generation_policy"),
                diagnostic.generation_policy(row["max_new_tokens"]),
            )
            or not typed_equal(
                row.get("post_custom_processor_tail_guard"),
                {"renormalize_logits": False, "watermarking_enabled": False},
            )
        ):
            raise ValueError("Target_condition_protocol_mismatch")
        for key in (
            "prompt_token_ids",
            "generated_token_ids",
            "eos_token_ids",
            "tokenizer_eos_token_ids",
        ):
            if not isinstance(row.get(key), list) or any(
                type(token) is not int or token < 0 for token in row[key]
            ):
                raise ValueError("Target_token_ID_metadata_mismatch")
        if any(
            len(row[key]) != len(set(row[key]))
            for key in ("eos_token_ids", "tokenizer_eos_token_ids")
        ):
            raise ValueError("Target_duplicate_EOS_metadata")
        if (
            not row["prompt_token_ids"]
            or not row["generated_token_ids"]
            or type(row.get("input_tokens")) is not int
            or row["input_tokens"] != len(row["prompt_token_ids"])
            or type(row.get("output_tokens")) is not int
            or row["output_tokens"] != len(row["generated_token_ids"])
            or row["output_tokens"] > row["max_new_tokens"]
        ):
            raise ValueError("Target_actual_output_length_mismatch")
        ended = row["generated_token_ids"][-1] in row["eos_token_ids"]
        if row.get("ended_with_eos") is not ended or row.get("hit_max_tokens") is not (
            row["output_tokens"] >= row["max_new_tokens"] and not ended
        ):
            raise ValueError("Target_actual_EOS_or_truncation_mismatch")
        think, answer = split_qwen_thinking(row["raw_text"])
        if (think, answer) != (row["thinking"], row["answer"]):
            raise ValueError("Target_raw_parser_mismatch")
        fields = (
            "model_id",
            "case_id",
            "family",
            "enable_thinking",
            "prompt",
            "correct_answer",
            "lure_answer",
            "raw_text",
            "thinking",
            "answer",
            "answer_label",
            "input_tokens",
            "output_tokens",
            "elapsed_seconds",
            "seed",
            "hit_max_tokens",
            "reasoning_tokens",
        )
        scored = numeric_behavior_row(QwenTextResponse(**{key: row[key] for key in fields}))
        if any(
            not typed_equal(row.get(key), scored[key])
            for key in (
                "scoring_status",
                "strict_final_label",
                "answer_label",
                "valid_complete_answer",
                "strict_numeric_output",
                "thinking_protocol_ok",
            )
        ):
            raise ValueError("Target_raw_strict_scoring_mismatch")
        capture = captures[row["case_id"]]
        if (
            set(capture) != {"states", "raw_head_logits", "processed_generation_scores"}
            or set(capture["states"]) != set(LAYERS)
            or any(type(layer) is not int for layer in capture["states"])
        ):
            raise ValueError("Target_capture_structure_mismatch")
        for state in capture["states"].values():
            if (
                state.dtype != torch.bfloat16
                or tuple(state.shape) != (4096,)
                or not bool(torch.isfinite(state).all())
            ):
                raise ValueError("Target_BF16_state_shape_or_finite_mismatch")
        head, scores = capture["raw_head_logits"], capture["processed_generation_scores"]
        if (
            head.ndim != 1
            or head.dtype != torch.bfloat16
            or not bool(torch.isfinite(head).all())
            or scores.shape != head.shape
            or not scores.is_floating_point()
            or bool(torch.isnan(scores).any())
            or bool(torch.isposinf(scores).any())
            or not bool(torch.isfinite(scores).any())
            or row["raw_head_logits_sha256"] != diagnostic.tensor_sha256(head)
            or row["processed_generation_scores_sha256"] != diagnostic.tensor_sha256(scores)
            or type(row.get("actual_first_generated_token_id")) is not int
            or row["actual_first_generated_token_id"] != row["generated_token_ids"][0]
            or type(row.get("raw_head_argmax_token_id")) is not int
            or row["raw_head_argmax_token_id"] != int(head.argmax())
            or type(row.get("processed_scores_argmax_token_id")) is not int
            or row["processed_scores_argmax_token_id"] != int(scores.argmax())
            or row.get("raw_argmax_matches_actual_first")
            is not (int(head.argmax()) == row["generated_token_ids"][0])
            or row.get("processed_argmax_matches_actual_first")
            is not (int(scores.argmax()) == row["generated_token_ids"][0])
        ):
            raise ValueError("Target_actual_head_score_token_mismatch")
        if (
            not typed_equal(row.get("prefill_calls"), {str(layer): 1 for layer in LAYERS})
            or type(row.get("head_calls")) is not int
            or row["head_calls"] < 1
            or type(row.get("score_processor_calls")) is not int
            or row["score_processor_calls"] != row["output_tokens"]
        ):
            raise ValueError("Target_actual_generate_capture_call_mismatch")
    comparisons = diagnostic.compare_budgets(rows, captures)
    summary = diagnostic.descriptive_summary(rows, comparisons, complete=True)
    if (
        seen != set(expected)
        or not typed_equal(comparisons, values["budget_comparisons.json"])
        or not typed_equal(summary, values["summary.json"])
    ):
        raise ValueError("Target_descriptive_comparison_recompute_mismatch")
    progress = values["progress.json"]
    if (
        progress.get("complete") is not True
        or progress.get("failed") is not False
        or progress.get("stage") != "complete"
        or type(progress.get("completed")) is not int
        or progress["completed"] != 48
        or type(progress.get("total")) is not int
        or progress["total"] != 48
    ):
        raise ValueError("Target_progress_not_complete")
    runtime = values["runtime.json"]
    if (
        runtime.get("model_id") != MODEL
        or runtime.get("model_revision") != MODEL_REVISION
        or runtime.get("model_config_sha256") != MODEL_CONFIG_SHA256
        or not typed_equal(runtime.get("layers_zero_based"), list(LAYERS))
        or runtime.get("head_dtype") != "torch.bfloat16"
        or runtime.get("state_dtype") != "torch.bfloat16"
        or runtime.get("use_cache") is not True
        or not typed_equal(runtime.get("generation_seeds"), [42])
        or not typed_equal(runtime.get("budgets"), [64, 4096])
        or runtime.get("enable_thinking") is not False
        or runtime.get("block_path_template") != BLOCK_PATH
        or runtime.get("model_provenance", {}).get("repo_id") != MODEL
        or runtime.get("model_provenance", {}).get("revision") != MODEL_REVISION
        or runtime.get("model_provenance", {}).get("config_sha256") != MODEL_CONFIG_SHA256
        or runtime.get("model_provenance", {}).get("head_dtype") != "torch.bfloat16"
        or runtime.get("model_provenance", {}).get("model_training") is not False
        or runtime.get("model_provenance", {}).get("forced_fp32_output_head") is not False
        or runtime.get("model_provenance", {}).get("attn_implementation_requested") != "sdpa"
        or runtime.get("model_provenance", {}).get("attn_implementation_actual") != "sdpa"
        or runtime.get("job_source_sha256") != archived_job_sha
        or runtime.get("actual_prefill_inside_generate") is not True
        or runtime.get("additional_standalone_forward") is not False
        or runtime.get("raw_head_logits_before_builtin_processors") is not True
        or runtime.get("processed_scores_after_builtin_processors_before_greedy_selection")
        is not True
        or runtime.get("actual_first_token_from_generated_ids") is not True
        or runtime.get("source_revision_known") is not False
        or not typed_equal(
            runtime.get("post_custom_processor_tail_guard"),
            {"renormalize_logits": False, "watermarking_enabled": False},
        )
        or runtime.get("causal_interpretation_allowed") is not False
        or runtime.get("feature_selection_allowed") is not False
        or runtime.get("optimal_prompt_claim") is not False
    ):
        raise ValueError("Target_pinned_runtime_mismatch")
    return {
        "technical_audit": "passed",
        "full_conditions": 48,
        "base_cases": 6,
        "budget_comparisons": 24,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "captures_file_sha256": sha256(tensor_raw),
        "submitted_source_zip_sha256": sha256((run / "source.zip").read_bytes()),
        "prefill_equivalence_passed": summary["prefill_equivalence_passed"],
        "descriptive_summary": summary,
        "causal_interpretation_allowed": False,
        "feature_selection_allowed": False,
        "optimal_prompt_claim": False,
    }


def analyze_run(run_dir, *, root=ROOT, state_path=None):
    proof = audit_run(run_dir, root=root, state_path=state_path)
    artifacts = Path(run_dir) / "artifacts"
    rows = json.loads((artifacts / "baselines.json").read_bytes())
    result = {
        "run_name": NAME,
        "run_dir": str(Path(run_dir).resolve()),
        "layer": None,
        "job": "greedy_prompt_budget_cross",
        "evaluation_role": ROLE,
        "status": "completed_prompt_budget_diagnostic",
        "groups": [],
        "summary": proof["descriptive_summary"],
        "counts": {
            "baselines": 48,
            "responses": 0,
            "interventions": 0,
            "cases": 6,
            "prompt_variants": 24,
            "conditions": 48,
            "total_generated_responses": 48,
            "truncated": proof["descriptive_summary"]["truncated"],
            "invalid": proof["descriptive_summary"]["invalid"],
            "invalid_numeric": sum(not row["valid_complete_answer"] for row in rows),
        },
        "signals": {
            "feature_discovery_candidate_pairs": 0,
            "development_lure_rescue_case_arms": 0,
            "heldout_trap_lure_rescue_case_arms": 0,
            "optimal_prompt_claim": 0,
            "causal_interpretation_allowed": 0,
        },
        "timing": {
            "generation_seconds": sum(row["elapsed_seconds"] for row in rows),
            "elapsed_seconds": json.loads((artifacts / "progress.json").read_bytes())[
                "elapsed_seconds"
            ],
        },
        "prompt_budget_audit": proof,
        "descriptive_condition_rows": rows,
        "budget_comparisons": json.loads((artifacts / "budget_comparisons.json").read_bytes()),
        "causal_interpretation_allowed": False,
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "optimal_prompt_claim": False,
        "interpretation_limit": LIMITATION,
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return {"audit": proof, "signals": result["signals"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--apply", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-run", type=Path)
    mode.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.apply and (args.audit_run or args.analyze_run):
        parser.error("Audit/analysis cannot apply queue changes")
    result = (
        audit_run(args.audit_run, state_path=args.state)
        if args.audit_run
        else analyze_run(args.analyze_run, state_path=args.state)
        if args.analyze_run
        else prepare(args.queue, state_path=args.state, apply=args.apply)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
