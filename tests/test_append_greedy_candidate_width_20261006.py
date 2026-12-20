from __future__ import annotations

import copy
import json
import tomllib
from unittest import mock

import pytest
import torch

from experiments.jobs.sae_type_intervention import discover_type_features, validated_feature_bank
from experiments.runners.config import validate_provenance_assets
from scripts import append_greedy_candidate_width_20261006 as builder


def ranking(kind, count):
    return {
        "source_type": kind, "n_discovery_groups": 1, "n_discovery_pairs": 1,
        "discovery_groups": [kind + "_source_family"], "require_behavior": True,
        "min_group_support": 1, "top_n": 81920, "n_eligible_features": count,
        "members": [{"feature_id": i, "positive_group_support": 1, "n_discovery_groups": 1,
                     "mean_group_contrast": float(count - i), "decoder_norm": 1.0,
                     "selection_score": float(count - i)} for i in range(count)],
    }


def source_reply(root, layer, plan, state):
    count = 22 if layer == 47 else 26
    ranks = {"premise": ranking("premise", 42), "role": ranking("role", count)}
    for kind in ("familiar", "relation"):
        ranks[kind] = ranking(kind, 0)
    system = builder.LEGACY_SYSTEM if layer in (47, 55) else builder.discovery.SYSTEM
    config = {
        "model": {"id": builder.discovery.MODEL, "layer": layer,
                  "dtype": "auto", "device_map": "auto"},
        "generation": {"system_prompt": system, "max_new_tokens": 64,
                       "do_sample": False, "num_beams": 1, "seeds": [42]},
    }
    source = {
        "source_job_id": builder.SOURCE_IDS[layer], "source_system_protocol": (
            "legacy" if layer in (47, 55) else "main"
        ), "source_discovery_system_prompt": system,
        "source_archive_sha256": "a" * 64, "source_top6_order_and_scores_verified": True,
    }
    return config, ranks, source


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / builder.discovery.COHORT_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((builder.ROOT / builder.discovery.COHORT_PATH).read_bytes())
    existing = tmp_path / "experiments/configs/existing.toml"
    existing.parent.mkdir(parents=True)
    existing.write_text('[run]\nname="existing"\n', encoding="utf-8")
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00", "session_prefix": "width-test",
        "sessions": ["width-test-a"],
        "jobs": [{"id": "existing", "config": "experiments/configs/existing.toml"}],
    }
    for layer in builder.LAYERS:
        identifier = builder.SOURCE_IDS[layer]
        relative = "experiments/configs/" + identifier + ".toml"
        (tmp_path / relative).write_text('[run]\nname="' + identifier + '"\n', encoding="utf-8")
        plan["jobs"].append({"id": identifier, "config": relative})
    state = {"deadline": plan["deadline"], "jobs": {
        builder.SOURCE_IDS[layer]: {
            "status": "succeeded", "fingerprint": f"layer-{layer}",
            "config": "experiments/configs/" + builder.SOURCE_IDS[layer] + ".toml",
            "run_dir": f"results/runs/layer-{layer}", "finished_at": "2026-10-06T01:00:00Z",
        } for layer in builder.LAYERS
    }}
    queue, state_path = tmp_path / "queue.json", tmp_path / "state.json"
    queue.write_text(json.dumps(plan), encoding="utf-8")
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return tmp_path, queue, state_path, plan, state


def test_prefixes_never_repeat6_pad_or_use_independent_all_positive_as_prefix48_fallback():
    ranks = {"premise": ranking("premise", 42), "role": ranking("role", 22)}
    original = copy.deepcopy(ranks)
    selections, skipped = builder.prefix_selections(ranks)
    assert set(selections) == {
        "premise__positive_prefix_12", "premise__positive_prefix_24", "role__positive_prefix_12",
        "premise__all_positive_42", "role__all_positive_22",
    }
    assert {(r["source_type"], r["requested_prefix"], r["available_positive_features"])
            for r in skipped} == {("premise", 48, 42), ("role", 24, 22), ("role", 48, 22)}
    for key, selection in selections.items():
        width = int(key.rsplit("_", 1)[1])
        kind = selection["parent_type"]
        assert selection["members"] == ranks[kind]["members"][:width]
        assert selection["candidate_width"] == selection["top_n"] == width
        assert selection["source_top_n"] == 6
        assert width != 6 and len(selection["members"]) == width
        if "__all_positive_" in key:
            assert selection["members"] == ranks[kind]["members"]
            assert selection["selection_kind"] == (
                "prespecified_all_positive_source_development"
            )
            assert selection["all_positive_not_prefix_fallback"] is True
        else:
            assert selection["selection_kind"] == "prespecified_original_positive_rank_prefix"
    assert ranks == original
    large, deduplicated = builder.prefix_selections({"premise": ranking("premise", 48),
                                                    "role": ranking("role", 0)})
    assert len(large["premise__positive_prefix_48"]["members"]) == 48
    assert "premise__all_positive_48" not in large
    assert any(r.get("duplicate_bank") == "premise__positive_prefix_48"
               and r.get("requested_rule") == "all_positive" for r in deduplicated)
    assert any(r["source_type"] == "role" and r.get("requested_rule") == "all_positive"
               and r["reason"] == "empty_or_existing_top6_bank_not_repeated"
               for r in deduplicated)
    close = {"premise": ranking("premise", 24), "role": ranking("role", 0)}
    close["premise"]["members"][12]["selection_score"] = (
        close["premise"]["members"][11]["selection_score"] * (1 - 1e-6)
    )
    safe, uncertain = builder.prefix_selections(close)
    assert "premise__positive_prefix_12" not in safe
    assert any(r["reason"] == "prefix_boundary_within_fp32_norm_tolerance" for r in uncertain)


@pytest.mark.parametrize("count", [0, 1, 5, 6, 12, 24, 48])
def test_all_positive_does_not_repeat_empty_top6_or_supported_equal_width_prefix(count):
    selections, skipped = builder.prefix_selections(
        {"premise": ranking("premise", count), "role": ranking("role", 0)}
    )
    assert not any("__all_positive_" in key for key in selections)
    skip = next(r for r in skipped if r["source_type"] == "premise"
                and r.get("requested_rule") == "all_positive")
    assert skip["available_positive_features"] == count
    if count <= 6:
        assert skip["reason"] == "empty_or_existing_top6_bank_not_repeated"
    else:
        assert skip["duplicate_bank"] == f"premise__positive_prefix_{count}"


def test_all_positive_rule_can_apply_without_any_supported_width_prefix():
    ranks = {"premise": ranking("premise", 11), "role": ranking("role", 7)}
    selections, skipped = builder.prefix_selections(ranks)
    assert set(selections) == {"premise__all_positive_11", "role__all_positive_7"}
    assert all(r["reason"] == "insufficient_positive_rank_no_padding_or_fullset_substitute"
               for r in skipped)
    assert all(r["requested_prefix"] in builder.PREFIXES for r in skipped)


def test_source_gate_and_whole_rank_reconstruction_excludes_heldout_and_negative_contrast():
    pairs = []
    sparse, baselines = {}, []
    for name, split, kind, lure in (
        ("cat", "discovery", "premise", True),
        ("race", "discovery", "role", True),
        ("rejected", "discovery", "premise", False),
        ("heldout", "heldout", "premise", True),
    ):
        pairs.append({"pair_id": name, "primary_type": kind, "semantic_group": name,
                      "split": split, "trap": {"case_id": name + "_trap"},
                      "clean": {"case_id": name + "_clean"}})
        sparse[name + "_trap"] = {i: float(20 - i) for i in range(12)}
        sparse[name + "_clean"] = {0: 21.0, 1: -1.0}
        if name in {"heldout", "rejected"}:
            sparse[name + "_trap"][99] = 1000.0
        baselines.extend([
            {"case_id": name + "_trap", "answer_label": "lure" if lure else "correct"},
            {"case_id": name + "_clean", "answer_label": "correct"},
        ])
    columns = {i: torch.tensor([1.0, 0.0]) for i in [*range(12), 99]}
    inventory = builder.behavior_inventory(pairs, baselines)
    original = discover_type_features(pairs, sparse, builder.ColumnDecoder(columns), inventory,
                                      top_n=6, min_group_support=1, require_behavior=True)
    ranks, verified = builder.reconstruct_rank(
        {"pairs": pairs}, baselines, sparse, columns, original
    )
    assert verified == inventory
    assert ranks["premise"]["discovery_groups"] == ["cat"]
    assert ranks["role"]["discovery_groups"] == ["race"]
    assert len(ranks["premise"]["members"]) == 11
    assert not {0, 99} & {m["feature_id"] for m in ranks["premise"]["members"]}
    assert ranks["premise"]["members"][:6] == original["premise"]["members"]
    altered = copy.deepcopy(original)
    altered["premise"]["members"][0]["selection_score"] += 0.01
    with pytest.raises(ValueError, match="score changed"):
        builder.reconstruct_rank({"pairs": pairs}, baselines, sparse, columns, altered)
    reordered = copy.deepcopy(original)
    reordered["role"]["members"].reverse()
    with pytest.raises(ValueError, match="ordering changed"):
        builder.reconstruct_rank({"pairs": pairs}, baselines, sparse, columns, reordered)
    del columns[1]
    with pytest.raises(ValueError, match="Missing archived decoder"):
        builder.reconstruct_rank({"pairs": pairs}, baselines, sparse, columns, original)


def test_pure_builder_preserves_source_system_all66_cases_and_candidate_controls(workspace):
    root, _, _, plan, state = workspace
    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        files, jobs, skipped = builder.build_inputs(root, plan, state)
    assert len(jobs) == 5 and len(files) == 15
    assert {j["id"] for j in jobs} == {
        f"research_20261006_greedy_candidate_width_l{layer}" for layer in builder.LAYERS
    }
    assert any(r["layer"] == 47 and r.get("requested_prefix") == 24 for r in skipped)
    for entry, layer in zip(jobs, builder.LAYERS, strict=True):
        cfg = tomllib.loads(files[entry["config"]])
        bank = json.loads(files[cfg["sae"]["feature_bank_path"]])
        selections = validated_feature_bank(bank, layer=layer, model_id=builder.discovery.MODEL,
                                           sae_repo_id=builder.discovery.SAE_REPO, width=81920)
        assert cfg["probe"]["cohort_path"] == builder.discovery.COHORT_PATH
        assert cfg["probe"]["evaluate_discovery"] is True
        assert cfg["probe"]["include_numeric_controls"] is True
        assert cfg["probe"]["include_transfer_probes"] is False
        assert "case_selection_path" not in cfg["probe"]
        assert "additional_cases_path" not in cfg["probe"]
        assert cfg["generation"] == source_reply(root, layer, plan, state)[0]["generation"]
        assert cfg["sae"]["fractions"] == [0.5, 1.0]
        assert cfg["sae"]["random_seeds"] == [19101, 19102, 19103]
        assert cfg["sae"]["random_match_attempts"] == 64
        assert cfg["sae"]["operation"] == "suppress"
        assert entry["expected_main_case_arms"] == 66 * len(selections) * 2
        assert entry["expected_total_cases"] == 66 and entry["expected_pair_cases"] == 60
        assert entry["expected_counterfactual_cases"] == 0
        assert cfg["candidate_width"]["counterfactual_cases"] == 0
        assert cfg["candidate_width"]["source_top6_repeated"] is False
        assert cfg["candidate_width"]["all_positive_prespecified"] is True
        assert cfg["candidate_width"]["all_positive_not_prefix_fallback"] is True
        assert cfg["candidate_width"]["duplicate_banks_skipped"] is True
        assert bank["all_positive_prespecified"] is True
        assert bank["all_positive_not_prefix_fallback"] is True
        assert sum("__all_positive_" in key for key in selections) == 2
        assert cfg["candidate_width"]["prefix_effect_confounded_with_edit_norm"] is True
        assert cfg["provenance"]["fresh_outcomes_read_for_selection"] is False
        assert cfg["provenance"]["source_target_system_prompt_identical"] is True
        assert cfg["provenance"]["independent_final_test"] is False
        assert entry["depends_on"] == [builder.SOURCE_IDS[layer]]
        assert "when" not in entry
        assert not (root / entry["config"]).exists()


def test_pending63_and_uncollected_rank_source_are_skipped_not_replaced(workspace):
    root, _, _, plan, state = workspace

    def available(root, layer, plan, state):
        if layer == 63:
            raise builder.legacy.SourceUnavailable("source_job_not_succeeded")
        if layer == 55:
            raise builder.legacy.SourceUnavailable("whole_rank_decoder_columns_not_collected")
        return source_reply(root, layer, plan, state)

    with mock.patch.object(builder, "verified_source", side_effect=available):
        _, jobs, skipped = builder.build_inputs(root, plan, state)
    assert len(jobs) == 3
    assert any(r == {"layer": 63, "source_job_id": builder.SOURCE_IDS[63],
                     "reason": "source_job_not_succeeded"} for r in skipped)
    assert any(r.get("layer") == 55 and "not_collected" in r["reason"] for r in skipped)


def test_prepare_default_preserves_queue_and_state_and_apply_is_append_only(workspace):
    root, queue, state_path, plan, _ = workspace
    before, state_before = queue.read_bytes(), state_path.read_bytes()
    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        proposal = builder.prepare(queue, root=root, state_path=state_path)
    assert proposal["applied"] is False
    assert queue.read_bytes() == before and state_path.read_bytes() == state_before
    assert proposal["resulting_jobs"] == 11
    for entry in proposal["new_jobs"]:
        cfg = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        assert set(validate_provenance_assets(cfg, root)) == {"cohort", "feature_bank"}
    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        builder.prepare(queue, root=root, state_path=state_path, apply=True)
        builder.prepare(queue, root=root, state_path=state_path, apply=True)
    updated = json.loads(queue.read_bytes())
    assert len(updated["jobs"]) == 11 and updated["jobs"][:6] == plan["jobs"]
    assert {k: updated[k] for k in plan if k != "jobs"} == {
        k: plan[k] for k in plan if k != "jobs"
    }


def test_frozen_rank_or_bank_changes_never_overwrite_queue_or_inputs(workspace):
    root, queue, state_path, _, _ = workspace
    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        result = builder.prepare(queue, root=root, state_path=state_path)
    cfg = tomllib.loads((root / result["new_jobs"][0]["config"]).read_text(encoding="utf-8"))
    rank = root / cfg["provenance"]["source_full_rank_path"]
    rank.write_bytes(rank.read_bytes() + b" ")
    before = queue.read_bytes()
    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        with pytest.raises(ValueError, match="Changed frozen"):
            builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert queue.read_bytes() == before


def test_prepare_accepts_heartbeat_and_unrelated_job_updates(workspace):
    root, queue, state_path, _, state = workspace
    original_build = builder.build_inputs

    def building(root, plan, source_state):
        result = original_build(root, plan, source_state)
        updated = copy.deepcopy(state)
        updated["updated_at"] = "2026-10-06T02:30:00Z"
        updated["jobs"]["unrelated"] = {"status": "succeeded", "pid": 9876}
        state_path.write_text(json.dumps(updated), encoding="utf-8")
        return result

    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        with mock.patch.object(builder, "build_inputs", side_effect=building):
            result = builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert result["applied"] is True and len(json.loads(queue.read_bytes())["jobs"]) == 11


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("fingerprint", "changed"), ("config", "different.toml"),
    ("run_dir", "results/runs/different"), ("finished_at", "changed"),
])
def test_prepare_rejects_changed_completed_source_without_appending(workspace, field, value):
    root, queue, state_path, _, state = workspace
    before = queue.read_bytes()
    original_build = builder.build_inputs

    def building(root, plan, source_state):
        result = original_build(root, plan, source_state)
        updated = copy.deepcopy(state)
        updated["jobs"][builder.SOURCE_IDS[47]][field] = value
        state_path.write_text(json.dumps(updated), encoding="utf-8")
        return result

    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        with mock.patch.object(builder, "build_inputs", side_effect=building):
            with pytest.raises(ValueError, match="Completed source"):
                builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert queue.read_bytes() == before


def test_prepare_rejects_queue_change_without_overwriting_it(workspace):
    root, queue, state_path, plan, _ = workspace
    original_build = builder.build_inputs
    changed = {**plan, "external_update": True}

    def building(root, plan, source_state):
        result = original_build(root, plan, source_state)
        queue.write_text(json.dumps(changed), encoding="utf-8")
        return result

    with mock.patch.object(builder, "verified_source", side_effect=source_reply):
        with mock.patch.object(builder, "build_inputs", side_effect=building):
            with pytest.raises(ValueError, match="Queue changed"):
                builder.prepare(queue, root=root, state_path=state_path, apply=True)
    assert json.loads(queue.read_bytes()) == changed
