from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tomllib

import pytest

from scripts import append_greedy_fresh_transfer_20261006 as builder

ORIGINAL_IDS = {
    f"research_20261006_greedy_behavior_{size}_common_c{chunk:02d}_{budget}"
    for size in ("27b", "9b")
    for chunk in range(1, 6)
    for budget in ("4096", "8192_retry")
} | {
    f"research_20261006_greedy_hagendorff_9b_c{chunk:02d}_{budget}"
    for chunk in range(1, 7)
    for budget in ("4096", "8192_retry")
} | {
    "research_20261006_greedy_" + suffix
    for suffix in (
        "l47_anchor", "l55_anchor", "l47_type_matrix", "l55_type_matrix",
        "l47_premise_decompose", "l55_top24_decompose",
        "new_types_l47_discovery", "new_types_l55_discovery",
    )
}


@pytest.fixture
def workspace(tmp_path):
    source = builder.ROOT
    queue = json.loads((source / builder.QUEUE_PATH).read_text(encoding="utf-8"))
    # Select original identities, not positions: live priorities may be reordered.
    # Preserve the supplied plan's relative order and never mutate the live queue.
    queue["jobs"] = [entry for entry in queue["jobs"] if entry["id"] in ORIGINAL_IDS]
    assert len(ORIGINAL_IDS) == len(queue["jobs"]) == 40
    assert {entry["id"] for entry in queue["jobs"]} == ORIGINAL_IDS
    for entry in queue["jobs"]:
        destination = tmp_path / entry["config"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / entry["config"], destination)
    for relative in [builder.COHORT_PATH, *builder.TEMPLATES.values()]:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    for template in builder.TEMPLATES.values():
        config = tomllib.loads((tmp_path / template).read_text(encoding="utf-8"))
        relative = config["sae"]["feature_bank_path"]
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    queue_path = tmp_path / builder.QUEUE_PATH
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return tmp_path, queue_path, queue


def test_default_prepares_four_configs_but_never_changes_live_queue(workspace):
    root, path, original = workspace
    before = path.read_bytes()
    result = builder.prepare(path, root=root)
    assert result["applied"] is False
    assert result["previous_jobs"] == 40 and result["resulting_jobs"] == 44
    assert len(result["new_jobs"]) == 4
    assert path.read_bytes() == before
    assert json.loads(path.read_text()) == original
    asset_sha = hashlib.sha256((root / builder.COHORT_PATH).read_bytes()).hexdigest()
    for entry in result["new_jobs"]:
        config = tomllib.loads((root / entry["config"]).read_text())
        assert entry["evaluation_role"] == builder.ROLE
        assert config["probe"]["evaluation_role"] == builder.ROLE
        assert config["generation"]["system_prompt"] == builder.SYSTEM
        assert config["generation"]["do_sample"] is False
        assert config["generation"]["num_beams"] == 1
        assert config["generation"]["seeds"] == [builder.SEED]
        assert config["provenance"] == entry["provenance"]
        assert config["provenance"]["cohort_sha256"] == asset_sha
        assert config["provenance"]["feature_selection_allowed"] is False
        assert "case_selection_path" not in config["probe"]


def test_behavior_inventory_both_modes_and_fixed_complete_denominator(workspace):
    root, _, _ = workspace
    entries = builder.build_jobs(root)
    behavior = entries[:2]
    assert [entry["id"] for entry in behavior] == [
        "research_20261006_greedy_fresh_behavior_27b_4096",
        "research_20261006_greedy_fresh_behavior_9b_4096",
    ]
    for entry in behavior:
        config = tomllib.loads((root / entry["config"]).read_text())
        assert entry["expected_pair_cases"] == 24
        assert entry["expected_response_count"] == 48
        assert config["generation"]["enable_thinking"] == [False, True]
        assert config["generation"]["non_thinking_max_new_tokens"] == 64
        assert config["generation"]["thinking_max_new_tokens"] == 4096
        assert config["probe"]["include_numeric_controls"] is False
        assert "depends_on" not in entry and "when" not in entry


def test_sae_uses_old_frozen_ids_and_all_fresh_pairs_counterfactuals_and_arithmetic(workspace):
    root, _, _ = workspace
    entries = builder.build_jobs(root)[2:]
    for entry, layer in zip(entries, (47, 55), strict=True):
        config = tomllib.loads((root / entry["config"]).read_text())
        source = tomllib.loads((root / builder.TEMPLATES[layer]).read_text())
        assert config["sae"]["feature_bank_path"] == source["sae"]["feature_bank_path"]
        assert config["sae"]["fractions"] == [0.25, 0.5, 1.0]
        assert config["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert config["probe"]["cohort_path"] == config["probe"]["additional_cases_path"]
        assert config["probe"]["include_transfer_probes"] is False
        assert config["probe"]["include_numeric_controls"] is True
        assert config["probe"]["evaluate_discovery"] is False
        assert config["probe"]["discovery_requires_behavior"] is False
        assert "top_n_per_type" not in config["sae"]
        assert "min_group_support" not in config["sae"]
        assert entry["expected_total_cases"] == 42
        bank_bytes = (root / config["sae"]["feature_bank_path"]).read_bytes()
        bank_sha = hashlib.sha256(bank_bytes).hexdigest()
        assert config["provenance"]["feature_bank_sha256"] == bank_sha
        assert config["model"]["layer"] == layer
        assert "depends_on" not in entry and "when" not in entry


def test_apply_appends_only_and_is_idempotent(workspace):
    root, path, original = workspace
    builder.prepare(path, root=root, apply=True)
    updated = json.loads(path.read_text())
    assert updated["jobs"][:40] == original["jobs"]
    assert {k: v for k, v in updated.items() if k != "jobs"} == {
        k: v for k, v in original.items() if k != "jobs"
    }
    assert len(updated["jobs"]) == 44
    builder.prepare(path, root=root, apply=True)
    assert json.loads(path.read_text()) == updated


@pytest.mark.parametrize("kind", ["unfrozen", "selection", "dev", "missing_cf", "wrong_swap"])
def test_rejects_unsafe_or_unreviewed_inventory_before_queue_change(workspace, kind):
    root, path, _ = workspace
    asset_path = root / builder.COHORT_PATH
    asset = json.loads(asset_path.read_text())
    if kind == "unfrozen":
        asset["freeze_status"] = "pending"
    elif kind == "selection":
        asset["feature_selection_allowed"] = True
    elif kind == "dev":
        asset["pairs"][0]["evaluation_role"] = "development"
    elif kind == "missing_cf":
        asset["cases"].pop()
    else:
        asset["cases"][0]["correct_answer"] = "17"
    asset_path.write_text(json.dumps(asset), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        builder.prepare(path, root=root, apply=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("source", ["cohort", "bank"])
def test_same_job_names_cannot_silently_use_new_source_sha(workspace, source):
    root, path, _ = workspace
    builder.prepare(path, root=root)
    if source == "cohort":
        source_path = root / builder.COHORT_PATH
    else:
        template = tomllib.loads((root / builder.TEMPLATES[47]).read_text())
        source_path = root / template["sae"]["feature_bank_path"]
    data = json.loads(source_path.read_text())
    data["audit_revision"] = "changed_without_new_job_name"
    source_path.write_text(json.dumps(data), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="same job name"):
        builder.prepare(path, root=root, apply=True)
    assert path.read_bytes() == before


def test_append_only_refuses_changes_to_existing_job_definition():
    original = {"deadline": "immutable", "jobs": [{"id": "same", "config": "old"}]}
    preserved = copy.deepcopy(original)
    with pytest.raises(ValueError, match="no live mutation"):
        builder.append_only(original, [{"id": "same", "config": "new"}])
    assert original == preserved
