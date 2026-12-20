"""Prepare exploratory transfers from verified DEV discovery banks; apply explicitly."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    COHORT_PATH,
    FROZEN,
    QUEUE_PATH,
    append_only,
    frozen_cohort,
    save_new_config,
)
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402

STATE_PATH = "results/analysis/greedy_20261006/state.json"
ROLE = "exploratory_fresh_transfer_from_development"
SOURCE_IDS = {
    layer: f"research_20261006_greedy_new_types_l{layer}_discovery"
    for layer in (47, 55)
}
TEMPLATES = {
    layer: f"experiments/configs/research_20261006_greedy_fresh_l{layer}_transfer.toml"
    for layer in (47, 55)
}
VERIFIED_FILES = (
    "config_snapshot.json",
    "selected_features.json",
    "summary.json",
    "runtime.json",
    "baselines.json",
    "responses.json",
    "identity_audit.json",
    "original_cohort.json",
)
SAE_WIDTH = 81920  # The exact W80K SAE used by these two source configurations.


class SourceUnavailable(Exception):
    """A prerequisite has not yet completed, or no usable bank was discovered."""


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def run_directory(root, value):
    """Resolve local or WSL saved run paths, never an arbitrary external directory."""
    if not isinstance(value, str) or not value:
        raise ValueError("Source run directory is missing")
    normalized = value.replace("\\", "/")
    if ".." in PurePosixPath(normalized).parts:
        raise ValueError("Source run directory cannot contain traversal")
    candidate = Path(value)
    runs = (root / "results/runs").resolve()
    if not candidate.is_absolute() or not candidate.is_dir():
        candidate = runs / PurePosixPath(normalized).name
    candidate = candidate.resolve()
    if candidate.parent != runs:
        raise ValueError("Source run must be directly inside this workspace's results/runs")
    if not candidate.is_dir():
        raise SourceUnavailable("source_run_not_collected")
    return candidate


def verified_artifacts(run_dir):
    path = run_dir / "collection_receipt.json"
    if not path.is_file():
        raise SourceUnavailable("collection_receipt_missing")
    receipt_bytes = path.read_bytes()
    receipt = json.loads(receipt_bytes)
    if (
        not receipt.get("transport")
        or not receipt.get("scope")
        or not re.fullmatch(r"[0-9a-f]{64}", receipt.get("archive_sha256", ""))
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] <= 0
    ):
        raise ValueError("Source collection receipt lacks verified archive provenance")
    values, digests = {}, {}
    for name in VERIFIED_FILES:
        recorded = receipt.get("json_files", {}).get(name)
        artifact = run_dir / "artifacts" / name
        if not isinstance(recorded, dict) or not artifact.is_file():
            raise SourceUnavailable("verified_source_artifact_missing:" + name)
        content = artifact.read_bytes()
        digest = sha256(content)
        if recorded.get("sha256") != digest or recorded.get("size") != len(content):
            raise ValueError("Collected source artifact SHA/size mismatch: " + name)
        values[name] = json.loads(content)
        digests[name] = digest
    return values, digests, receipt, sha256(receipt_bytes)


def check_selections(selections):
    """Keep every source selection, including empty types; never rerank or prune."""
    if not isinstance(selections, dict) or not selections:
        raise SourceUnavailable("discovered_bank_empty")
    nonempty = 0
    for name, selection in selections.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(selection, dict)
            or selection.get("source_type", name) != name
            or not isinstance(selection.get("members"), list)
        ):
            raise ValueError("Invalid discovered source selection")
        ids = []
        for member in selection["members"]:
            feature = member.get("feature_id") if isinstance(member, dict) else None
            if type(feature) is not int or not 0 <= feature < SAE_WIDTH:
                raise ValueError("Discovered feature ID outside the exact W80K SAE")
            ids.append(feature)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate discovered feature IDs")
        nonempty += bool(ids)
    if not nonempty:
        raise SourceUnavailable("discovered_bank_empty")
    return nonempty


def verified_source(root, layer, plan, state):
    identifier = SOURCE_IDS[layer]
    source_job = next((entry for entry in plan["jobs"] if entry["id"] == identifier), None)
    prior = state.get("jobs", {}).get(identifier)
    if source_job is None:
        raise SourceUnavailable("source_job_not_in_queue")
    if not prior or prior.get("status") != "succeeded":
        raise SourceUnavailable("source_job_not_succeeded")
    if prior.get("fingerprint") != fingerprint(source_job):
        raise ValueError("Succeeded source job fingerprint differs from the immutable queue")
    run_dir = run_directory(root, prior.get("run_dir"))
    artifacts, digests, receipt, receipt_sha = verified_artifacts(run_dir)
    submitted_path = run_dir / "config.toml"
    if not submitted_path.is_file():
        raise SourceUnavailable("submitted_source_config_missing")
    submitted_bytes = submitted_path.read_bytes()
    submitted = tomllib.loads(submitted_bytes.decode("utf-8"))
    configured = tomllib.loads((root / source_job["config"]).read_text(encoding="utf-8"))
    snapshot = copy.deepcopy(artifacts["config_snapshot.json"])
    snapshot_policy = snapshot.pop("effective_generation_policy", None)
    snapshot_operation = snapshot.pop("sae_operation", None)
    if snapshot != submitted or submitted != configured:
        raise ValueError("Collected/submitted/current source configurations disagree")
    if (
        submitted["run"] != {"name": identifier, "job": "sae_type_intervention"}
        or submitted["model"]["id"] != "Qwen/Qwen3.5-27B"
        or submitted["model"]["layer"] != layer
        or submitted["sae"].get("feature_bank_path")
        or submitted["sae"].get("external_features_path")
        or submitted["probe"].get("evaluation_role") != "development"
    ):
        raise ValueError("Expected an unfrozen-bank DEVELOPMENT source discovery")
    summary = artifacts["summary.json"]
    runtime = artifacts["runtime.json"]
    policy = runtime.get("effective_generation_policy", {})
    if (
        policy.get("do_sample") is not False
        or policy.get("num_beams") != 1
        or policy.get("generation_seeds") != [SEED]
        or policy != snapshot_policy
        or policy != summary.get("effective_generation_policy")
        or policy.get("model_training") is not False
        or snapshot_operation != "suppress"
        or runtime.get("sae_operation") != "suppress"
        or submitted["generation"].get("do_sample") is not False
        or submitted["generation"].get("seeds") != [SEED]
        or runtime.get("model_id") != submitted["model"]["id"]
        or runtime.get("layer_zero_based") != layer
        or summary.get("selection_mode") != "discovery"
        or summary.get("identity_mismatches") != 0
        or artifacts["identity_audit.json"].get("mismatches") != 0
        or artifacts["identity_audit.json"].get("all_cases_all_seeds") is not True
        or artifacts["identity_audit.json"].get("n") != summary.get("n_baselines")
    ):
        raise ValueError("Source runtime does not verify greedy discovery and identity")
    for name, count_key, receipt_key in (
        ("baselines.json", "n_baselines", "baseline_rows"),
        ("responses.json", "n_interventions", "intervention_rows"),
    ):
        if (
            not isinstance(artifacts[name], list)
            or len(artifacts[name]) != summary.get(count_key)
            or len(artifacts[name]) != receipt.get(receipt_key)
        ):
            raise ValueError("Source completed artifact counts disagree")
    analysis_path = run_dir / "analysis.json"
    if not analysis_path.is_file():
        raise SourceUnavailable("source_analysis_missing")
    analysis_bytes = analysis_path.read_bytes()
    analysis = json.loads(analysis_bytes)
    selections = artifacts["selected_features.json"]
    if (
        analysis.get("run_name") != identifier
        or analysis.get("job") != "sae_type_intervention"
        or analysis.get("layer") != layer
        or analysis.get("feature_sets") != selections
        or summary.get("selections") != selections
        or analysis.get("feature_bank_sha256")
        != sha256(json.dumps(selections, sort_keys=True).encode())
        or analysis.get("counts", {}).get("baselines") != summary["n_baselines"]
        or analysis.get("counts", {}).get("interventions") != summary["n_interventions"]
    ):
        raise ValueError("Analyzed source features/run/counts disagree with collected artifacts")
    nonempty = check_selections(selections)
    bank_path = (
        "experiments/assets/overnight_generated/" + identifier + "_feature_bank.json"
    )
    bank_file = root / bank_path
    if not bank_file.is_file():
        raise SourceUnavailable("generated_feature_bank_missing")
    bank_bytes = bank_file.read_bytes()
    bank = json.loads(bank_bytes)
    if (
        bank.get("model_id") != submitted["model"]["id"]
        or bank.get("layer") != layer
        or bank.get("sae_repo_id") != submitted["sae"]["repo_id"]
        or bank.get("selections") != selections
        or run_directory(root, bank.get("source_run")) != run_dir
        or run_directory(root, analysis.get("run_dir")) != run_dir
    ):
        raise ValueError("Generated feature bank differs from its verified source discovery")
    source = {
        "source_job_id": identifier,
        "source_run_directory": run_dir.relative_to(root).as_posix(),
        "source_run_name": identifier,
        "source_job_fingerprint": fingerprint(source_job),
        "source_config_sha256": sha256(submitted_bytes),
        "source_collection_receipt_sha256": receipt_sha,
        "source_archive_sha256": receipt["archive_sha256"],
        "source_selected_features_sha256": digests["selected_features.json"],
        "source_summary_sha256": digests["summary.json"],
        "source_runtime_sha256": digests["runtime.json"],
        "source_cohort_sha256": digests["original_cohort.json"],
        "source_analysis_sha256": sha256(analysis_bytes),
        "source_discovery_system_prompt": submitted["generation"]["system_prompt"],
        "source_min_group_support": submitted["sae"]["min_group_support"],
        "source_top_n_per_type": submitted["sae"]["top_n_per_type"],
        "source_feature_sets_nonempty": nonempty,
        "source_decoding": "greedy",
        "source_generation_seed": SEED,
        "feature_bank_path": bank_path,
        "feature_bank_sha256": sha256(bank_bytes),
    }
    return source, submitted


def build_jobs(root, plan, state):
    root = Path(root).resolve()
    _, cohort_sha = frozen_cohort(root)
    additions, skipped = [], []
    for layer in (47, 55):
        try:
            source, submitted = verified_source(root, layer, plan, state)
        except SourceUnavailable as exc:
            skipped.append({"source_job_id": SOURCE_IDS[layer], "reason": str(exc)})
            continue
        config = tomllib.loads((root / TEMPLATES[layer]).read_text(encoding="utf-8"))
        if (
            config["model"] != submitted["model"]
            or config["sae"]["repo_id"] != submitted["sae"]["repo_id"]
        ):
            raise ValueError("Fresh template and source model/SAE coordinates disagree")
        name = f"research_20261006_greedy_discovered_l{layer}_fresh_transfer"
        config["run"] = {"name": name, "job": "sae_type_intervention"}
        config["generation"] = {
            "do_sample": False, "num_beams": 1, "seeds": [SEED],
            "system_prompt": SYSTEM, "max_new_tokens": 64,
        }
        config["probe"] = {
            "cohort_path": COHORT_PATH, "additional_cases_path": COHORT_PATH,
            "include_numeric_controls": True, "include_transfer_probes": False,
            "evaluate_discovery": False, "discovery_requires_behavior": False,
            "token_site": "last", "evaluation_role": ROLE,
        }
        for key in ("top_n_per_type", "min_group_support", "external_features_path"):
            config["sae"].pop(key, None)
        config["sae"].update(
            feature_bank_path=source["feature_bank_path"], fractions=[0.25, 0.5, 1.0],
            random_seeds=[19101, 19102, 19103], random_match_attempts=64,
            operation="suppress",
        )
        provenance = {
            **source,
            "cohort_path": COHORT_PATH, "cohort_sha256": cohort_sha,
            "additional_cases_path": COHORT_PATH, "additional_cases_sha256": cohort_sha,
            "freeze_status": FROZEN, "evaluation_role": ROLE,
            "feature_selection_allowed": False, "feature_reranking_allowed": False,
            "fresh_outcomes_read_for_selection": False,
            "same_system_prompt_all_target_conditions": True,
            "source_target_system_prompt_identical":
                source["source_discovery_system_prompt"] == SYSTEM,
            "prompt_transfer_limitation": (
                "DEV discovery used its archived system prompt; target uses the main behavior "
                "prompt. A changed system prompt is an additional transfer condition."
            ),
            "interpretation_limit": (
                "Exploratory transfer from DEVELOPMENT-selected features with group support "
                "as low as one; not a confirmed four-type mechanism or independent final test. "
                "Retain all frozen fresh cases without outcome-based selection or reranking."
            ),
        }
        config["provenance"] = provenance
        entry = job(
            name, save_new_config(root, name, config),
            "Exploratory transfer of every verified DEV-discovered feature selection to "
            "all frozen 24 paired, 12 counterfactual and 6 arithmetic cases; no fresh refit.",
            timeout=7200, dependencies=[SOURCE_IDS[layer]],
        )
        entry.update(
            evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
            expected_pair_cases=24, expected_counterfactual_cases=12,
            expected_arithmetic_cases=6, expected_total_cases=42,
            feature_selection_allowed=False, feature_reranking_allowed=False,
        )
        additions.append(entry)
    return additions, skipped


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root = Path(root).resolve()
    queue_path = Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before = queue_path.read_bytes()
    plan = json.loads(before)
    if not state_path.is_file():
        return {"applied": False, "added_job_ids": [], "new_jobs": [],
                "skipped": [{"reason": "source_state_missing"}],
                "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(plan["jobs"])}
    state_before = state_path.read_bytes()
    state = json.loads(state_before)
    if state.get("deadline") != plan["deadline"]:
        raise ValueError("Source state/queue deadlines disagree")
    additions, skipped = build_jobs(root, plan, state)
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != before or state_path.read_bytes() != state_before:
        raise ValueError("Queue/state changed during preparation; retry the latest snapshot")
    if apply and additions:
        atomic_json(queue_path, updated)
    return {
        "applied": bool(apply and additions), "queue_path": str(queue_path),
        "state_path": str(state_path), "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(updated["jobs"]),
        "added_job_ids": [entry["id"] for entry in additions],
        "new_jobs": additions, "skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--apply", action="store_true", help="Explicitly append verified jobs")
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, state_path=args.state, apply=args.apply),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
