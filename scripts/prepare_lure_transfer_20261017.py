"""Prepare one frozen development cohort and honest archived-parent metadata.

No model calls, Colab operations, credential access, or scientific audit occurs
here. Existing source experiments remain read-only. A controller MUST freshly
audit each archived FULL run before using it to fit or dispatch an intervention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts import prepare_jlens_transfer_followup_20261010 as builder  # noqa: E402

MODELS = tuple("Qwen/Qwen3.5-" + size for size in ("2B", "9B", "27B", "35B-A3B"))
SOURCE_STATE = "results/analysis/jlens_followup_20261010/state.json"
ASSETS = "experiments/assets/jlens_followup_20261010/transfer_20261017"
DATASET_PATH = ASSETS + "/development_r03.json"
PROVENANCE_PATH = ASSETS + "/preparation_provenance.json"
CONTROLS_PATH = "experiments/assets/jlens_followup_20261010/positive_controls_v1.json"
FIT_FLAGS = (
    "feature_selection_allowed",
    "hyperparameter_selection_allowed",
    "steering_direction_fit_allowed",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def immutable_json(path, value):
    """Write derived JSON once; equivalent re-use never rewrites frozen bytes."""
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError("Refusing_to_replace_frozen_transfer_asset")
    else:
        atomic_json(path, value)
    return path


def source_path(raw, root=ROOT):
    """Map recorded WSL/Windows workspace paths without accepting escapes."""
    root = Path(root).resolve()
    text = str(raw).replace("\\", "/")
    for prefix in ("/mnt/d/dev/colab/", "D:/dev/colab/", "d:/dev/colab/"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root / "results/runs"):
        raise ValueError("Source_run_must_stay_inside_workspace_results_runs")
    return candidate


def validate_cohort(value):
    rows = value.get("cases", [])
    if len(rows) != 172 or len({row["case_id"] for row in rows}) != 172:
        raise ValueError("Expected_172_unique_development_cases")
    if len({row["question"] for row in rows}) != 172:
        raise ValueError("Duplicate_development_questions")
    if any(row.get("split") not in {"DISC", "VALID"} for row in rows):
        raise ValueError("FINAL_TEST_or_unknown_split_forbidden")
    counts = dict(Counter(row["split"] for row in rows))
    if counts != {"DISC": 100, "VALID": 72}:
        raise ValueError("Unexpected_development_split_counts")
    types = defaultdict(lambda: {"DISC": set(), "VALID": set()})
    ordinary_counts = Counter()
    for row in rows:
        ordinary = row.get("condition") == "ordinary"
        if ordinary:
            if any(row.get(flag, False) is not False for flag in FIT_FLAGS):
                raise ValueError("Ordinary_controls_must_never_fit_or_select")
            ordinary_counts[row["primary_type"]] += 1
        else:
            types[row["primary_type"]][row["split"]].add(row["semantic_lineage"])
        if row["split"] == "VALID" and any(
            row.get(flag, False) is not False for flag in FIT_FLAGS
        ):
            raise ValueError("VALID_fit_or_selection_forbidden")
    metadata = {}
    for kind in ("premise", "relation", "role"):
        disc, valid = types[kind]["DISC"], types[kind]["VALID"]
        if len(disc) < 2 or len(valid) < 2 or not disc.isdisjoint(valid):
            raise ValueError("Each_type_requires_disjoint_DISC_VALID_mechanisms")
        metadata[kind] = {
            "DISC_mechanisms": sorted(disc),
            "VALID_mechanisms": sorted(valid),
            "disjoint_mechanisms": True,
            "ordinary_control_cases": ordinary_counts[kind],
        }
    return {
        "n_cases": len(rows),
        "split_counts": counts,
        "n_case_groups": len({row["pair_id"] for row in rows}),
        "ordinary_control_cases": sum(ordinary_counts.values()),
        "type_split_metadata": metadata,
        "FINAL_TEST_present": False,
        "new_number_or_name_variants_are_not_new_mechanisms": True,
    }


def summarize_eligible(parent):
    """Count unique DISC scenarios, never layer conditions or clean styles."""
    lookup = {row["case_id"]: row for row in parent.get("behavior", [])}
    by_type = defaultdict(lambda: {"pair_ids": set(), "families": set()})
    for pair in parent.get("eligible_pairs", []):
        trap = lookup.get(pair["trap"])
        clean = lookup.get(pair["clean"])
        if (
            trap is None
            or clean is None
            or trap.get("split") != "DISC"
            or clean.get("split") != "DISC"
            or trap.get("condition") != "trap"
            or clean.get("condition") != "clean"
            or pair.get("completed_ON_solvability_verified") is not True
        ):
            raise ValueError("Archived_eligible_pair_requires_DISC_and_completed_ON")
        kind = trap["primary_type"]
        if pair.get("primary_type") != kind:
            raise ValueError("Archived_pair_type_disagrees_with_case")
        by_type[kind]["pair_ids"].add(pair["pair_id"])
        by_type[kind]["families"].add(trap["semantic_lineage"])
    return {
        kind: {
            "scenario_count": len(values["pair_ids"]),
            "mechanism_family_count": len(values["families"]),
            "families": sorted(values["families"]),
            "pair_ids": sorted(values["pair_ids"]),
        }
        for kind, values in sorted(by_type.items())
    }


def source_parents(root=ROOT):
    root = Path(root).resolve()
    state = read(root / SOURCE_STATE)
    parents = {}
    for model in MODELS:
        slug = model.rsplit("-", 1)[-1].lower()
        if model.endswith("35B-A3B"):
            slug = "35ba3b"
        job_id = f"research_20261010_jfollow_r02_clean_screen_{slug}"
        saved = state["jobs"][job_id]
        if saved.get("status") != "succeeded":
            raise ValueError("All_four_archived_clean_parents_must_have_success_state")
        run = source_path(saved["run_dir"], root)
        path = run / "artifacts/followup.json"
        value = read(path)
        if (
            value.get("model_id") != model
            or value.get("phase") != "clean_screen"
            or value.get("complete") is not True
            or value.get("status") != "completed_followup"
            or value.get("FINAL_TEST_opened") is not False
        ):
            raise ValueError("Archived_clean_parent_identity_or_completion_mismatch")
        eligible = summarize_eligible(value)
        parents[model] = {
            "job_id": job_id,
            "phase": "clean_screen",
            "source_run_dir": run.relative_to(root).as_posix(),
            "path": path.relative_to(root).as_posix(),
            "sha256": sha(path),
            "source_archive_sha256": sha(run / "artifacts.zip"),
            "dataset_sha256": value["dataset_sha256"],
            "eligible_count": sum(row["scenario_count"] for row in eligible.values()),
            "eligible_by_type": eligible,
            "state_status": saved["status"],
            "cpu_audited": False,
            "audit_status": "not_run_by_preparation_helper_controller_must_freshly_audit",
        }
    if len({value["dataset_sha256"] for value in parents.values()}) != 1:
        raise ValueError("Archived_four_model_cohorts_do_not_match")
    return parents


def select_direction_layers(parents, *, num_layers=32, max_layers=2):
    """Rank DISC-only donor repairs; this is not a J-Lens importance ranking."""
    if type(num_layers) is not int or num_layers < 2 or not 1 <= max_layers <= 2:
        raise ValueError("Positive_model_layer_count_and_at_most_two_sites_required")
    scenarios = defaultdict(set)
    for item in parents:
        value = item if isinstance(item, dict) else read(item)
        if value.get("phase") != "causal_screen":
            raise ValueError("Direction_layers_require_archived_causal_screen")
        lookup = {row["case_id"]: row for row in value.get("behavior", [])}
        for row in value.get("interventions", []):
            if not (
                row.get("arm") == "clean_to_trap_donor"
                and row.get("region") == "last_prefill"
                and row.get("repair") is True
            ):
                continue
            split = row.get("split", lookup.get(row.get("case_id"), {}).get("split"))
            if split != "DISC":
                raise ValueError("Direction_layer_selection_must_not_read_VALID_repairs")
            layer = row.get("layer")
            context = row.get("context")
            if type(layer) is not int or not 0 <= layer < num_layers or not context:
                raise ValueError("Repair_requires_valid_layer_and_scenario_context")
            scenarios[layer].add(str(context))
    ranking = sorted(scenarios, key=lambda layer: (-len(scenarios[layer]), layer))
    fallback = sorted({max(0, num_layers // 2 - 1), max(0, 3 * num_layers // 4 - 1)})
    return {
        "layers": (ranking or fallback)[:max_layers],
        "selection_rule": "DISC_unique_scenario_clean_donor_last_prefill_repairs"
        if ranking
        else "prespecified_mid_late_fallback_not_causal_importance",
        "ranking": [
            {"layer": layer, "unique_repaired_scenarios": len(scenarios[layer])}
            for layer in ranking
        ],
        "used_VALID": False,
        "is_JLens_importance_ranking": False,
        "cpu_audited": False,
    }


def prepare_assets(root=ROOT):
    root = Path(root).resolve()
    cohort = builder.build_round(3)
    details = validate_cohort(cohort)
    parents = source_parents(root)
    controls = root / CONTROLS_PATH
    if not controls.is_file():
        raise ValueError("Frozen_positive_controls_missing")
    dataset = immutable_json(root / DATASET_PATH, cohort)
    metadata = {
        **details,
        "dataset_path": DATASET_PATH,
        "dataset_sha256": sha(dataset),
        "controls_path": CONTROLS_PATH,
        "controls_sha256": sha(controls),
        "source_state_path": SOURCE_STATE,
        "source_state_sha256": sha(root / SOURCE_STATE),
        "source_parents": parents,
        "models": list(MODELS),
        "all_four_models_same_cohort": True,
        "round_index": 3,
        "provenance_path": PROVENANCE_PATH,
        "builder_path": "scripts/prepare_jlens_transfer_followup_20261010.py",
        "builder_sha256": sha(Path(builder.__file__)),
        "cohort_scope": "new_surface_instances_of_previously_seen_development_mechanisms",
        "external_validation": False,
        "independent_final_test": False,
        "cpu_audited": False,
        "requires_fresh_FULL_native_audit_before_parent_use": True,
        "Colab_operations_performed": False,
    }
    immutable_json(root / PROVENANCE_PATH, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(prepare_assets(), ensure_ascii=False))


if __name__ == "__main__":
    main()
