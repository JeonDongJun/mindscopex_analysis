"""Bounded native-BF16 DEVELOPMENT follow-up, with explicit phase inventories.

Clean wording screening, finite donor localization, SAE interventions, and
held-out-family direction checks are separate phases. No FINAL_TEST input or
result is consumed. Reused verified OFF records are not independent repeats.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import jlens_generalization_20261010 as science  # noqa: E402
from experiments.jobs import jlens_generalization_v2_20261010 as adapter  # noqa: E402
from experiments.jobs.jlens_generalization_final_20261010 import (  # noqa: E402
    match_random_physical_edit,
)
from experiments.jobs.sae_precision_bridge import tensor_digest, weight_snapshot  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402
from mindscopex_analysis.native_local_jacobian import hook_inventory  # noqa: E402

JOB = "jlens_followup_20261010"
PHASES = {"clean_screen", "causal_screen", "feature_scan", "direction_transfer", "lens_calibration"}
MODELS = set(science.behavior.MODELS.values())
SAE_SITES = {
    "Qwen/Qwen3.5-2B": [17, 20, 23],
    "Qwen/Qwen3.5-9B": [23, 27, 31],
    "Qwen/Qwen3.5-27B": [47, 55, 63],
    "Qwen/Qwen3.5-35B-A3B": [29, 34, 39],
}
PREFERRED_CLEAN_STYLES = ("explicit_referent", "separated_facts", "near_question")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_asset(path, expected):
    require(isinstance(path, str) and isinstance(expected, str), "Asset_path_SHA_required")
    require(re.fullmatch(r"[a-f0-9]{64}", expected), "Asset_SHA_format_required")
    target = ROOT / path
    require(
        not Path(path).is_absolute()
        and target.resolve().is_relative_to(ROOT / "experiments/assets")
        and target.is_file()
        and not any(p.is_symlink() for p in (target, *target.parents)),
        "Regular_frozen_repository_asset_required",
    )
    require(science.sha(target) == expected, "Frozen_asset_byte_SHA_mismatch")
    return target


def bounded_int(probe, key, default, low, high):
    value = probe.get(key, default)
    require(type(value) is int and low <= value <= high, "Bounded_config_integer_" + key)
    return value


def prepare_cases(asset):
    cases = asset.get("cases")
    require(isinstance(cases, list) and 1 <= len(cases) <= 512, "Bounded_nonempty_cohort_required")
    require(asset.get("n_cases", len(cases)) == len(cases), "Exact_declared_cohort_count_required")
    prepared = []
    for case in cases:
        require(isinstance(case, dict), "Case_dictionary_required")
        for key in (
            "case_id",
            "pair_id",
            "split",
            "condition",
            "question",
            "correct_answer",
            "lure_answer",
            "primary_type",
            "semantic_lineage",
        ):
            require(isinstance(case.get(key), str) and case[key].strip(), "Required_case_" + key)
        require(case["split"] in {"DISC", "VALID"}, "Development_only_never_FINAL_TEST")
        require(
            case["condition"] in {"trap", "clean", "counterfactual", "ordinary"},
            "Known_development_condition_required",
        )
        require(
            case["primary_type"] in {"relation", "premise", "role", "familiar", "numeric_control"},
            "Known_native_case_type_required",
        )
        for key in ("correct_answer", "lure_answer"):
            require(re.fullmatch(r"-?\d+(?:\.\d+)?", case[key]), "Native_numeric_label_required")
        question = case["question"]
        require(
            science.behavior.SUFFIX not in question, "Unmodified_question_without_suffix_required"
        )
        regions = dict(case.get("semantic_regions", {}))
        if "lure_cue" in regions and "salient_cue" not in regions:
            regions["salient_cue"] = regions["lure_cue"]
        for name, region in regions.items():
            if name not in science.REGIONS[:-1]:
                continue
            require(
                isinstance(region, dict)
                and type(region.get("char_start")) is int
                and type(region.get("char_end")) is int
                and 0 <= region["char_start"] < region["char_end"] <= len(question),
                "Exact_question_relative_semantic_region_required",
            )
        prepared.append(
            {**case, "semantic_regions": regions, "prompt": question + science.behavior.SUFFIX}
        )
    require(
        len({c["case_id"] for c in prepared}) == len(prepared), "Unique_cohort_case_ids_required"
    )
    return prepared


def eligible_pairs(cases, baselines):
    """One trap per unit; preserve every clean style instead of overwriting it."""
    groups = defaultdict(list)
    for case in cases:
        if case["split"] == "DISC" and case["condition"] in {"trap", "clean"}:
            groups[case["pair_id"]].append(case)
    pairs, style_rows = [], []
    for pair_id, group in sorted(groups.items()):
        traps = [c for c in group if c["condition"] == "trap"]
        if not traps:
            continue
        require(len(traps) == 1, "One_trap_per_semantic_unit_required")
        trap = traps[0]
        tr = baselines[trap["case_id"]]
        cleans = [c for c in group if c["condition"] == "clean"]
        eligible = []
        for clean in cleans:
            cr = baselines[clean["case_id"]]
            require(
                clean["correct_answer"] == trap["correct_answer"]
                and clean["semantic_lineage"] == trap["semantic_lineage"],
                "Clean_twin_must_preserve_gold_and_mechanism_family",
            )
            qualified = (
                not science.correct(tr)
                and tr.get("valid_complete_answer") is True
                and science.correct(cr)
            )
            style_rows.append(
                {
                    "pair_id": pair_id,
                    "family": trap["semantic_lineage"],
                    "trap": trap["case_id"],
                    "clean": clean["case_id"],
                    "clean_style": clean.get("clean_style", "existing_original"),
                    "trap_label": tr.get("answer_label"),
                    "clean_label": cr.get("answer_label"),
                    "eligible": qualified,
                }
            )
            if qualified:
                eligible.append(clean)
        if not eligible:
            continue
        rank = {style: index for index, style in enumerate(PREFERRED_CLEAN_STYLES)}
        chosen = min(eligible, key=lambda c: (rank.get(c.get("clean_style"), 99), c["case_id"]))
        pairs.append(
            {
                "pair_id": pair_id,
                "family": trap["semantic_lineage"],
                "trap": trap["case_id"],
                "clean": chosen["case_id"],
                "clean_style": chosen.get("clean_style", "existing_original"),
                "error_stratum": "designated_lure" if tr["answer_label"] == "lure" else "OTHER",
                "primary_type": trap["primary_type"],
                "selection_scope": "DISC_exploratory_behavior_selection_not_final_evaluation",
                "clean_selection_rule": "prespecified_style_preference_among_correct_clean_twins",
            }
        )
    return pairs, style_rows


def balanced_pairs(pairs, maximum):
    groups = defaultdict(list)
    for pair in sorted(pairs, key=lambda p: p["pair_id"]):
        groups[pair["family"]].append(pair)
    selected = []
    depth = 0
    while len(selected) < maximum:
        present = False
        for family in sorted(groups):
            if depth < len(groups[family]) and len(selected) < maximum:
                selected.append(groups[family][depth])
                present = True
        if not present:
            break
        depth += 1
    return selected


def native_prefill_capture(model, processor, case, model_id):
    """One actual native greedy token: instrumentation, never an accuracy row."""
    behavior = science.behavior
    facade = SimpleNamespace(**vars(behavior.native))
    facade.policy = lambda thinking: {**behavior.native.policy(thinking), "max_new_tokens": 1}
    namespace = {**behavior.generate_case.__globals__, "native": facade}
    generate = FunctionType(
        behavior.generate_case.__code__, namespace, argdefs=behavior.generate_case.__defaults__
    )
    return generate(model, processor, case, False, model_id)


def validate_recapture(row, baseline):
    require(
        all(
            row.get(key) == baseline.get(key)
            for key in (
                "prompt_token_ids",
                "first_head_input_sha256",
                "first_head_logits",
            )
        ),
        "Recaptured_native_prefill_must_match_frozen_parent_head_exactly",
    )


class Followup:
    def __init__(self, config_path, output_root):
        self.config = load_toml(config_path)
        self.probe, requested = self.config["probe"], self.config["model"]
        self.phase = self.probe["phase"]
        require(
            self.config["run"]["job"] == JOB and self.phase in PHASES,
            "Dedicated_followup_phase_required",
        )
        require(
            requested.get("id") in MODELS
            and requested.get("dtype") == "bfloat16"
            and requested.get("device_map") == "auto"
            and requested.get("attn_implementation") == "sdpa",
            "Pinned_native_BF16_SDPA_model_required",
        )
        provenance = self.config.get("provenance", {})
        require(
            provenance.get("job_source_sha256") == science.sha(__file__),
            "Worker_source_SHA_required",
        )
        require(
            science.sha(science.__file__) == adapter.SCIENCE_SHA, "Frozen_shared_science_changed"
        )
        for key, source in (
            ("development_job_source_sha256", science.__file__),
            ("generation_adapter_sha256", adapter.__file__),
        ):
            require(
                provenance.get(key) == science.sha(source), "Shared_API_source_SHA_required_" + key
            )
        if self.phase == "lens_calibration":
            require(
                provenance.get("jlens_helper_sha256")
                == science.sha(ROOT / "src/mindscopex_analysis/jlens_published_20261010.py"),
                "Published_lens_helper_SHA_required_before_model_load",
            )
            checked_asset(self.probe["controls_path"], self.probe["controls_sha256"])
        manifest_path = checked_asset(
            self.probe["model_manifest_path"], self.probe["model_manifest_sha256"]
        )
        self.model_id = requested["id"]
        self.manifest = json.loads(manifest_path.read_bytes())["models"][self.model_id]
        require(
            requested.get("revision") == self.manifest["revision"],
            "Exact_pinned_model_revision_required",
        )
        self.dataset_sha = self.probe["dataset_sha256"]
        dataset_path = checked_asset(self.probe["dataset_path"], self.dataset_sha)
        self.cases = prepare_cases(json.loads(dataset_path.read_bytes()))
        self.lookup = {c["case_id"]: c for c in self.cases}
        self.layers = self.probe.get(
            "capture_layers", list(range(self.manifest["num_hidden_layers"]))
        )
        require(
            isinstance(self.layers, list)
            and self.layers
            and len(set(self.layers)) == len(self.layers)
            and all(
                type(x) is int and 0 <= x < self.manifest["num_hidden_layers"] for x in self.layers
            ),
            "Explicit_valid_unique_native_capture_layers_required",
        )
        self.layers = sorted(self.layers)
        self.max_pairs = bounded_int(self.probe, "max_causal_pairs", 6, 1, 24)
        self.max_solvability = bounded_int(self.probe, "max_solvability_pairs", 6, 0, 24)
        self.max_validation = bounded_int(self.probe, "max_validation_cases", 24, 1, 96)
        self.max_features = bounded_int(self.probe, "max_features", 4, 1, 8)
        self.max_sae_sites = bounded_int(self.probe, "max_sae_sites", 2, 1, 3)
        self.alphas = self.probe.get("alphas", [0.5, 1.0])
        require(
            isinstance(self.alphas, list)
            and self.alphas
            and len(set(self.alphas)) == len(self.alphas)
            and all(type(a) in {int, float} and a in science.ALPHAS for a in self.alphas),
            "Prespecified_supported_doses_required",
        )
        self.rd_seeds = self.probe.get("random_direction_seeds", [19101, 19102, 19103])
        require(
            isinstance(self.rd_seeds, list)
            and 1 <= len(self.rd_seeds) <= 5
            and len(set(self.rd_seeds)) == len(self.rd_seeds)
            and all(type(s) is int and s in science.RD_SEEDS for s in self.rd_seeds),
            "Prespecified_bounded_random_control_seeds_required",
        )
        self.parent = None
        self.upstream_inputs = []
        if self.phase != "clean_screen":
            path = checked_asset(
                self.probe["parent_result_path"], self.probe["parent_result_sha256"]
            )
            parent = json.loads(path.read_bytes())
            require(
                parent.get("complete") is True
                and parent.get("job") == JOB
                and parent.get("model_id") == self.model_id
                and parent.get("dataset_sha256") == self.dataset_sha
                and parent.get("model_manifest") == self.manifest
                and parent.get("native_proof", {}).get("whole_weight_continuity_passed") is True
                and parent.get("FINAL_TEST_opened") is False,
                "Complete_same_cohort_native_parent_required",
            )
            require(
                {r.get("case_id") for r in parent.get("behavior", [])} == set(self.lookup)
                and len(parent["behavior"]) == len(self.cases),
                "Whole_frozen_parent_OFF_case_inventory_required",
            )
            for row in parent["behavior"]:
                case = self.lookup[row["case_id"]]
                require(
                    all(
                        row.get(k) == case.get(k)
                        for k in (
                            "question",
                            "correct_answer",
                            "lure_answer",
                            "condition",
                            "split",
                        )
                    )
                    and row.get("enable_thinking") is False,
                    "Frozen_parent_rows_must_match_exact_uploaded_cases",
                )
            self.parent = parent
            self.upstream_inputs.append(
                {
                    "path": self.probe["parent_result_path"],
                    "sha256": self.probe["parent_result_sha256"],
                    "source_run_name": parent.get("source_run_name"),
                    "source_archive_sha256": provenance.get("parent_source_archive_sha256"),
                    "source_run_dir": provenance.get("parent_source_run_dir"),
                    "scope": "verified_upstream_NATIVE_OFF_not_an_independent_repeat",
                }
            )
        self.destination = Path(output_root) / self.config["run"]["name"]
        self.destination.mkdir(parents=True, exist_ok=True)
        require(
            not any(p.name != "job.log" for p in self.destination.iterdir()),
            "Fresh_followup_output_directory_required",
        )
        self.behavior = [] if self.parent is None else self.parent["behavior"]
        self.reasoning = [] if self.parent is None else self.parent.get("reasoning", [])
        self.captures, self.positions, self.capture_rows = {}, {}, []
        self.identities, self.interventions, self.candidates, self.control_rows = [], [], [], []
        self.pairs, self.behavioral_candidates, self.clean_style_rows = [], [], []
        self.inventory = {
            "baseline_case_ids": list(self.lookup),
            "ON_trap_case_ids": [],
            "ON_budgets": {},
            "unconditional_identity_keys": [],
            "physical_intervention_keys": [],
            "capture_case_ids": [],
            "control_case_ids": [],
        }
        if self.parent:
            for row in self.reasoning:
                cid, budget = row["case_id"], row["effective_generation_policy"]["max_new_tokens"]
                if cid not in self.inventory["ON_trap_case_ids"]:
                    self.inventory["ON_trap_case_ids"].append(cid)
                self.inventory["ON_budgets"].setdefault(cid, []).append(budget)
        self.timings, self.proof = {}, {}
        self.phase_details = {"status": "not_measured_yet"}
        self.started, self.stage = time.perf_counter(), "model_load"
        self.states_sha = None
        self.identity_cache = {}
        self.model = self.processor = None
        for filename, value in (
            ("config_snapshot.json", self.config),
            ("model_manifest.json", self.manifest),
            ("case_metadata.json", self.cases),
        ):
            science.write(self.destination / filename, value)

    def calls(self):
        return (
            (sum(r.get("generation_calls", 0) for r in self.behavior) if self.parent is None else 0)
            + (
                sum(r.get("generation_calls", 0) for r in self.reasoning)
                if self.parent is None
                else 0
            )
            + sum(r.get("generation_calls", 0) for r in self.capture_rows)
            + sum(r.get("generation_calls", 0) for r in self.identities)
            + sum(r.get("generation_calls", 0) for r in self.interventions)
            + sum(r.get("generation_calls", 0) for r in self.control_rows)
        )

    def publish(self, status="running", failure=None):
        complete = status == "completed_followup"
        result = {
            "job": JOB,
            "phase": self.phase,
            "status": status,
            "stage": self.stage,
            "model_id": self.model_id,
            "dataset_sha256": self.dataset_sha,
            "n_cases": len(self.cases),
            "complete": complete,
            "planned_inventory": self.inventory,
            "actual_generation_calls": self.calls(),
            "current_baselines_generated": sum(r.get("generation_calls", 0) for r in self.behavior)
            if self.parent is None
            else 0,
            "current_baseline_aliases": sum(
                r.get("generation_reused_from_case_id") is not None for r in self.behavior
            )
            if self.parent is None
            else 0,
            "logical_baseline_rows": len(self.behavior),
            "upstream_baselines_reused": len(self.behavior) if self.parent else 0,
            "upstream_reasoning_reused": len(self.reasoning) if self.parent else 0,
            "current_reasoning_generations": len(self.reasoning) if self.parent is None else 0,
            "capture_instrumentation_calls": len(self.capture_rows),
            "identity_check_count": len(self.identities),
            "physical_intervention_slots": len(self.interventions),
            "eligible_pair_count": len(self.pairs),
            "behavioral_candidate_count": len(self.behavioral_candidates),
            "eligible_families": sorted({p["family"] for p in self.pairs}),
            "phase_details": self.phase_details,
            "FINAL_TEST_opened": False,
            "native_BF16_head_preserved": True,
            "failure": failure,
            "runtime_seconds": time.perf_counter() - self.started,
            "scientific_boundaries": {
                "whole_state_donor_patching": "finite_DEVELOPMENT_localization_not_feature_proof",
                "SAE_semantic_feature_identity_proven": False,
                "JLens_guided_steering_performed": False,
                "local_Jacobian_gradient_computed": False,
                "independent_FINAL_TEST_generalization_evaluated": False,
                "broad_generalization_proven": False,
                "reused_or_identity_rows_are_independent_repetitions": False,
                "published_lens_fit_model_revision_attested": False,
                "direction_dimension": "one_fixed_direction_not_a_multidimensional_space",
            },
        }
        followup = {
            **result,
            "source_run_name": self.config["run"]["name"],
            "job_source_sha256": self.config["provenance"]["job_source_sha256"],
            "model_manifest": self.manifest,
            "native_proof": self.proof,
            "behavior": self.behavior,
            "reasoning": self.reasoning,
            "eligible_pairs": self.pairs,
            "clean_style_rows": self.clean_style_rows,
            "behavioral_candidates": self.behavioral_candidates,
            "interventions": self.interventions,
            "candidate_summaries": self.candidates,
            "captured_states_sha256": self.states_sha,
            "captured_layers": self.layers,
            "upstream_inputs": self.upstream_inputs,
        }
        for filename, value in (
            ("followup.json", followup),
            ("summary.json", result),
            ("progress.json", result),
            ("timings.json", self.timings),
            ("native_proof.json", self.proof),
            ("behavior.json", self.behavior),
            ("reasoning.json", self.reasoning),
            ("capture_instrumentation.json", self.capture_rows),
            ("interventions.json", self.interventions),
            ("candidates.json", self.candidates),
            ("positive_control_behavior.json", self.control_rows),
            ("identity_checks.json", {"passed": complete, "checks": self.identities}),
        ):
            science.write(self.destination / filename, value)

    def identity(self, case_id, layer, region="last_prefill"):
        key = (case_id, layer, region)
        if key in self.identity_cache:
            return self.identity_cache[key]
        slot = f"identity::{case_id}::L{layer}::{region}"
        self.inventory["unconditional_identity_keys"].append(slot)
        self.publish()
        h = self.captures[case_id][layer][region]
        row = science.generate_edit(
            self.model,
            self.processor,
            self.lookup[case_id],
            self.model_id,
            layer,
            h,
            position=self.positions[case_id][region],
        )
        science.verify_identity(row, self.baselines[case_id])
        require(
            row["first_head_input_sha256"] == self.baselines[case_id]["first_head_input_sha256"]
            and row["actual_pre_sha256"] == tensor_digest(h)
            and row["observed_post_sha256"] == tensor_digest(h),
            "Actual_identity_must_replay_frozen_baseline_and_receiving_state",
        )
        row.update(slot_id=slot, arm="identity", layer=layer, region=region, passed=True)
        self.identities.append(row)
        self.identity_cache[key] = row
        self.publish()
        return row

    def edit(
        self, case_id, layer, region, post, arm, *, context="", candidate_id="", alpha=0, seed=0
    ):
        slot = f"{context}::{case_id}::{arm}::L{layer}::{region}::{candidate_id}::{alpha}::{seed}"
        self.inventory["physical_intervention_keys"].append(slot)
        self.publish()
        h = self.captures[case_id][layer][region]
        row = science.generate_edit(
            self.model,
            self.processor,
            self.lookup[case_id],
            self.model_id,
            layer,
            post,
            position=self.positions[case_id][region],
        )
        require(
            row["actual_pre_sha256"] == tensor_digest(h)
            and row["requested_post_sha256"] == tensor_digest(post)
            and row["observed_post_sha256"] == tensor_digest(post),
            "Actual_post_observation_must_match_own_saved_native_recipient_and_requested_edit",
        )
        before = self.baselines[case_id]
        row.update(
            slot_id=slot,
            arm=arm,
            layer=layer,
            region=region,
            candidate_id=candidate_id,
            alpha=alpha,
            random_direction_seed=seed,
            status="available",
            context=context,
            repair=not science.correct(before) and science.correct(row),
            harm=science.correct(before) and not science.correct(row),
        )
        self.interventions.append(row)
        self.publish()
        return row

    def gather_baselines(self):
        self.stage = (
            "native_OFF_baselines" if self.parent is None else "verified_parent_prefill_recapture"
        )
        self.publish()
        recapture = self.parent is not None
        groups = defaultdict(list)
        for case in self.cases:
            key = (
                case["prompt"],
                case["correct_answer"],
                case["lure_answer"],
                case["primary_type"],
            )
            groups[key].append(case)
        for group in groups.values():
            case = group[0]
            all_positions, merged_positions = {}, {}
            length = None
            for index, member in enumerate(group):
                pos, size = science.token_regions(self.processor, member)
                require(length in (None, size), "Aliased_native_prompt_lengths_must_match")
                length = size
                all_positions[member["case_id"]] = pos
                merged_positions.update({f"{index}|{name}": value for name, value in pos.items()})
            with science.capture_regions(
                self.model, self.layers, merged_positions, length
            ) as captured:
                if recapture:
                    row, _ = native_prefill_capture(self.model, self.processor, case, self.model_id)
                else:
                    row, _ = adapter.native_generate(
                        self.model, self.processor, case, self.model_id
                    )
            for index, member in enumerate(group):
                cid = member["case_id"]
                self.positions[cid] = all_positions[cid]
                self.captures[cid] = {
                    layer: {name: captured[layer][f"{index}|{name}"] for name in all_positions[cid]}
                    for layer in self.layers
                }
            if recapture:
                for member in group:
                    baseline = next(r for r in self.behavior if r["case_id"] == member["case_id"])
                    validate_recapture(row, baseline)
                row.update(
                    scope="native_prefill_instrumentation_not_accuracy_or_independent_repeat",
                    parent_prefill_exactly_verified=True,
                    verified_parent_case_ids=[c["case_id"] for c in group],
                )
                self.inventory["capture_case_ids"].append(case["case_id"])
                self.capture_rows.append(row)
            else:
                self.behavior.append(row)
                for member in group[1:]:
                    self.behavior.append(
                        {
                            **row,
                            **member,
                            "generation_calls": 0,
                            "generation_reused_from_case_id": case["case_id"],
                            "baseline_observations_not_independent": True,
                            "alias_source_generation_calls": 1,
                        }
                    )
            self.publish()
        self.baselines = {r["case_id"]: r for r in self.behavior}
        self.behavioral_candidates, self.clean_style_rows = eligible_pairs(
            self.cases, self.baselines
        )
        solved = {
            r["case_id"] for r in self.reasoning if science.correct(r) and not r["hit_max_tokens"]
        }
        self.pairs = [
            {**p, "completed_ON_solvability_verified": True}
            for p in self.behavioral_candidates
            if p["trap"] in solved
        ]
        if self.captures:
            torch.save(self.captures, self.destination / "captured_states.pt")
            self.states_sha = science.sha(self.destination / "captured_states.pt")
        science.write(self.destination / "region_token_positions.json", self.positions)
        if self.captures:
            ids = list(
                dict.fromkeys(
                    (
                        self.cases[0]["case_id"],
                        next(
                            (c["case_id"] for c in self.cases if c["condition"] == "ordinary"),
                            self.cases[-1]["case_id"],
                        ),
                        next(
                            (c["case_id"] for c in self.cases if c["split"] == "VALID"),
                            self.cases[len(self.cases) // 2]["case_id"],
                        ),
                    )
                )
            )
            for index, cid in enumerate(ids):
                layer = self.layers[
                    min(
                        index * (len(self.layers) - 1) // max(len(ids) - 1, 1), len(self.layers) - 1
                    )
                ]
                self.identity(cid, layer)

    def clean_screen(self):
        self.stage = "DISC_reasoning_solvability"
        for pair in balanced_pairs(self.behavioral_candidates, self.max_solvability):
            cid = pair["trap"]
            self.inventory["ON_trap_case_ids"].append(cid)
            for budget in (1024, 2048):
                self.inventory["ON_budgets"].setdefault(cid, []).append(budget)
                self.publish()
                row, _ = adapter.native_generate(
                    self.model,
                    self.processor,
                    self.lookup[cid],
                    self.model_id,
                    thinking=True,
                    budget=budget,
                )
                row.update(solvability_budget=budget, scope="DISC_solvability_not_steering")
                self.reasoning.append(row)
                self.publish()
                if not row["hit_max_tokens"]:
                    break
        solved = {
            r["case_id"] for r in self.reasoning if science.correct(r) and not r["hit_max_tokens"]
        }
        self.pairs = [
            {**p, "completed_ON_solvability_verified": True}
            for p in self.behavioral_candidates
            if p["trap"] in solved
        ]
        self.phase_details = {
            "status": "clean_styles_and_behavior_measured",
            "clean_style_rows": self.clean_style_rows,
            "reasoning_solved_trap_ids": sorted(solved),
            "type_counts": dict(Counter(c["primary_type"] for c in self.cases)),
            "no_SAE_or_JLens_or_steering_measured": True,
        }

    def causal_screen(self):
        self.stage = "DISC_finite_donor_localization"
        selected = balanced_pairs(self.pairs, self.max_pairs)
        for pair in selected:
            for layer in self.layers:
                regions = sorted(
                    set(self.captures[pair["trap"]][layer])
                    & set(self.captures[pair["clean"]][layer])
                )
                for region in regions:
                    for recipient, donor, arm in (
                        (pair["trap"], pair["clean"], "clean_to_trap_donor"),
                        (pair["clean"], pair["trap"], "trap_to_clean_donor"),
                    ):
                        self.identity(recipient, layer, region)
                        post = self.captures[donor][layer][region]
                        row = self.edit(
                            recipient, layer, region, post, arm, context=pair["pair_id"]
                        )
                        row.update(
                            donor_case_id=donor,
                            family=pair["family"],
                            whole_state_patch_not_feature=True,
                        )
                        self.publish()
        self.phase_details = {
            "status": "finite_donor_localization_measured"
            if selected
            else "unavailable_no_eligible_pairs",
            "selected_pair_ids": [p["pair_id"] for p in selected],
            "layers_tested": self.layers,
            "max_pairs": self.max_pairs,
            "scope": "single_family_exploratory_localization_not_general_feature_or_Jacobian_cause",
            "repairs": sum(r["repair"] for r in self.interventions),
            "harms": sum(r["harm"] for r in self.interventions),
        }

    def apply_candidate(self, cases, candidate, sae, context, *, alphas=None):
        layer, candidate_id = candidate["layer"], candidate["candidate_id"]
        for alpha in self.alphas if alphas is None else alphas:
            measured = []
            for case in cases:
                cid = case["case_id"]
                h = self.captures[cid][layer]["last_prefill"]
                self.identity(cid, layer)
                post = science.post_for(h, candidate, alpha, sae)
                row = self.edit(
                    cid,
                    layer,
                    "last_prefill",
                    post,
                    "fixed_candidate",
                    context=context,
                    candidate_id=candidate_id,
                    alpha=alpha,
                )
                measured.append(row)
                target = float((post.float() - h.float()).norm())
                for seed in self.rd_seeds:
                    rdpost, match = match_random_physical_edit(h, target, seed)
                    arm = "random_direction"
                    if rdpost is None:
                        slot = (
                            f"{context}::{cid}::{arm}::L{layer}::last_prefill::"
                            f"{candidate_id}::{alpha}::{seed}"
                        )
                        self.inventory["physical_intervention_keys"].append(slot)
                        self.interventions.append(
                            {
                                **case,
                                "slot_id": slot,
                                "arm": arm,
                                "layer": layer,
                                "region": "last_prefill",
                                "candidate_id": candidate_id,
                                "alpha": alpha,
                                "random_direction_seed": seed,
                                "status": "unavailable",
                                "reason": match["reason"],
                                "norm_match": match,
                                "generation_calls": 0,
                                "context": context,
                            }
                        )
                        self.publish()
                        continue
                    control = self.edit(
                        cid,
                        layer,
                        "last_prefill",
                        rdpost,
                        arm,
                        context=context,
                        candidate_id=candidate_id,
                        alpha=alpha,
                        seed=seed,
                    )
                    require(
                        target > 0
                        and abs(control["actual_BF16_edit_l2"] - target) / target <= 0.02,
                        "Actual_BF16_random_control_norm_match_required",
                    )
                    control["norm_match"] = match
                    self.publish()
            self.candidates.append(
                {
                    "candidate_id": candidate_id,
                    "kind": candidate["kind"],
                    "layer": layer,
                    "alpha": alpha,
                    "context": context,
                    "cases": [c["case_id"] for c in cases],
                    "fit_families": candidate["families"],
                    "fit_pair_ids": candidate["fit_pair_ids"],
                    "repair": sum(r["repair"] for r in measured),
                    "harm": sum(r["harm"] for r in measured),
                    "semantic_feature_interpretation_proven": False,
                }
            )
            self.publish()

    def feature_scan(self):
        self.stage = "DISC_SAE_contrast_and_VALID_ablation"
        families = sorted({p["family"] for p in self.pairs})
        available, resident = [], []
        typed = defaultdict(list)
        for pair in self.pairs:
            if any(
                self.lookup[pair[key]].get("feature_selection_allowed", True) is not True
                for key in ("trap", "clean")
            ):
                continue
            typed[pair["primary_type"]].append(pair)
        selected = [x for x in SAE_SITES[self.model_id] if x in self.layers][: self.max_sae_sites]
        for primary_type, fit in sorted(typed.items()):
            if len({p["family"] for p in fit}) < 2:
                continue
            for layer in selected:
                candidate, sae = science.prepare_sae_candidate(
                    self.model_id, layer, fit, self.captures
                )
                if candidate is None:
                    continue
                ids = candidate["feature_ids"][: self.max_features]
                banks = [("joint", ids)] + [("single_" + str(fid), [fid]) for fid in ids]
                for name, features in banks:
                    bank = {
                        **candidate,
                        "feature_ids": features,
                        "primary_type": primary_type,
                        "candidate_id": f"SAE_{primary_type}_L{layer}_{name}",
                    }
                    indices = [candidate["feature_ids"].index(fid) for fid in features]
                    bank["feature_family_support"] = [
                        candidate["feature_family_support"][i] for i in indices
                    ]
                    bank["positive_family_mean_differences"] = [
                        [values[i] for i in indices]
                        for values in candidate["positive_family_mean_differences"]
                    ]
                    available.append(bank)
                    resident.append((bank, sae))
        torch.save(available, self.destination / "candidate_bank.pt")
        science.write(
            self.destination / "candidate_bank_metadata.json",
            [{k: v for k, v in c.items() if not torch.is_tensor(v)} for c in available],
        )
        science.write(
            self.destination / "candidate_freeze.json",
            {
                "frozen_before_VALID_generation": True,
                "frozen_at_utc": datetime.now(UTC).isoformat(),
                "candidate_bank_sha256": science.sha(self.destination / "candidate_bank.pt"),
                "fit_split": "DISC",
                "VALID_used_for_selection_or_tuning": False,
            },
        )
        for bank, sae in resident:
            validation = [
                c
                for c in self.cases
                if c["split"] == "VALID"
                and c["primary_type"] == bank["primary_type"]
                and c["semantic_lineage"] not in bank["families"]
            ][: self.max_validation]
            if validation:
                self.apply_candidate(validation, bank, sae, "VALID_SAE_fixed_same_type_DISC_bank")
        resident.clear()
        self.phase_details = {
            "status": "SAE_bank_and_single_feature_interventions_measured"
            if self.interventions
            else (
                "SAE_contrast_only_no_same_type_VALID"
                if available
                else "unavailable_no_supported_shared_feature_bank"
            ),
            "eligible_family_count": len(families),
            "banks": len(available),
            "selection_rule": "DISC_signed_TopK50_positive_delta_two_families_same_primary_type",
            "evaluation_scope": "same_type_unseen_VALID_mechanisms_no_tuning_not_FINAL_TEST",
            "contrast_only_banks_without_same_type_VALID": [
                c["candidate_id"]
                for c in available
                if not any(
                    x["split"] == "VALID"
                    and x["primary_type"] == c["primary_type"]
                    and x["semantic_lineage"] not in c["families"]
                    for x in self.cases
                )
            ],
            "base_SAE_transfer_limitation": self.model_id != "Qwen/Qwen3.5-27B",
        }

    def direction_transfer(self):
        self.stage = "leave_one_development_family_out_fixed_direction"
        families = sorted({p["family"] for p in self.pairs})
        available = []
        selected_layers = self.probe.get(
            "direction_layers",
            [self.layers[len(self.layers) // 2], self.layers[-2 if len(self.layers) > 1 else -1]],
        )
        require(
            isinstance(selected_layers, list)
            and len(set(selected_layers)) == len(selected_layers)
            and 1 <= len(selected_layers) <= 3
            and set(selected_layers) <= set(self.layers),
            "At_most_three_prespecified_captured_direction_layers_required",
        )
        typed = defaultdict(list)
        for pair in self.pairs:
            if any(
                self.lookup[pair[key]].get("feature_selection_allowed", True) is not True
                for key in ("trap", "clean")
            ):
                continue
            typed[pair["primary_type"]].append(pair)
        fixed_alpha = self.probe.get("direction_alpha", 0.5)
        require(
            type(fixed_alpha) in {int, float} and fixed_alpha in science.ALPHAS,
            "Prespecified_fixed_direction_dose_required",
        )
        for primary_type, typed_fit in sorted(typed.items()):
            heldout_families = sorted(
                {
                    c["semantic_lineage"]
                    for c in self.cases
                    if c["split"] == "VALID" and c["primary_type"] == primary_type
                }
            )
            for heldout in heldout_families:
                fit = [p for p in typed_fit if p["family"] != heldout]
                if len({p["family"] for p in fit}) < 2:
                    continue
                tests = [
                    c
                    for c in self.cases
                    if c["semantic_lineage"] == heldout
                    and c["split"] == "VALID"
                    and c["primary_type"] == primary_type
                ][: self.max_validation]
                if not tests:
                    continue
                for layer in selected_layers:
                    candidate = science.shared_direction(fit, self.captures, layer)
                    if candidate is None:
                        continue
                    require(
                        heldout not in candidate["families"],
                        "Heldout_family_must_not_enter_direction_fit",
                    )
                    candidate.update(
                        candidate_id=f"paired_{primary_type}_L{layer}_without_{heldout}",
                        heldout_family=heldout,
                        primary_type=primary_type,
                    )
                    available.append(candidate)
        torch.save(available, self.destination / "candidate_bank.pt")
        science.write(
            self.destination / "candidate_bank_metadata.json",
            [{k: v for k, v in c.items() if not torch.is_tensor(v)} for c in available],
        )
        science.write(
            self.destination / "candidate_freeze.json",
            {
                "frozen_before_VALID_generation": True,
                "frozen_at_utc": datetime.now(UTC).isoformat(),
                "candidate_bank_sha256": science.sha(self.destination / "candidate_bank.pt"),
                "fit_split": "DISC",
                "VALID_used_for_selection_or_tuning": False,
            },
        )
        for candidate in available:
            tests = [
                c
                for c in self.cases
                if c["semantic_lineage"] == candidate["heldout_family"]
                and c["split"] == "VALID"
                and c["primary_type"] == candidate["primary_type"]
            ][: self.max_validation]
            self.apply_candidate(
                tests,
                candidate,
                None,
                "heldout_DEV_family_" + candidate["heldout_family"],
                alphas=[fixed_alpha],
            )
        self.phase_details = {
            "status": "heldout_DEVELOPMENT_family_transfer_measured"
            if available
            else "unavailable_need_two_DISC_fit_families_and_VALID_cases",
            "eligible_family_count": len(families),
            "directions": len(available),
            "dimension": 1,
            "layers_prespecified_not_selected_on_heldout_outputs": True,
            "FINAL_TEST_generalization_evaluated": False,
        }

    def lens_calibration(self):
        self.stage = "independent_published_classic_JLens_controls"
        require(
            self.model_id in {"Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-27B"},
            "Exact_public_classic_JLens_available_only_2B_27B",
        )
        from mindscopex_analysis.jlens_published_20261010 import load_published_lens

        provenance = self.config["provenance"]
        helper = ROOT / "src/mindscopex_analysis/jlens_published_20261010.py"
        require(
            provenance.get("jlens_helper_sha256") == science.sha(helper),
            "Published_lens_helper_SHA_required",
        )
        control_path = checked_asset(self.probe["controls_path"], self.probe["controls_sha256"])
        controls_asset = json.loads(control_path.read_bytes())
        controls = controls_asset.get("cases", controls_asset.get("controls"))
        require(
            isinstance(controls, list) and 16 <= len(controls) <= 48,
            "Bounded_independent_positive_controls_required",
        )
        lens = load_published_lens(self.model_id, {"model_revision": self.manifest["revision"]})
        require(
            not isinstance(lens, dict), "Published_classic_lens_download_or_availability_failed"
        )
        control_states, prepared = {}, []
        backend = getattr(self.processor, "tokenizer", self.processor)
        token_preflight = []
        for case in controls:
            fields = (
                "expected_intermediate_concept",
                "foil_intermediate_concept",
                "correct_answer",
                "lure_answer",
            )
            actual_ids = {
                key: backend.encode(case[key], add_special_tokens=False) for key in fields
            }
            require(
                all(len(ids) == 1 for ids in actual_ids.values()),
                "Actual_control_bare_numeric_surfaces_must_be_single_tokens",
            )
            token_preflight.append(
                {
                    "case_id": case["case_id"],
                    "token_ids": actual_ids,
                    "surface_policy": "bare_numeric_no_leading_space",
                }
            )
        science.write(self.destination / "control_token_preflight.json", token_preflight)
        for original in controls:
            case = {
                **original,
                "primary_type": original.get("primary_type", "premise"),
                "prompt": original["question"] + science.behavior.SUFFIX,
                "semantic_regions": {"decisive_premise": original["probe_region"]},
            }
            pos, length = science.token_regions(self.processor, case)
            pos = {"last_prefill": pos["last_prefill"], "probe_region": pos["decisive_premise"]}
            self.inventory["control_case_ids"].append(case["case_id"])
            with science.capture_regions(self.model, list(lens.layers), pos, length) as captured:
                row, _ = adapter.native_generate(self.model, self.processor, case, self.model_id)
            self.control_rows.append(row)
            control_states[case["case_id"]] = captured
            prepared.append(case)
            self.publish()
        self.phase_details = science.quality_and_map(
            self.model,
            self.processor,
            prepared,
            control_states,
            lens,
            self.layers,
            self.destination,
        )
        self.phase_details["scope"] = "independent_forced_concept_reading_not_trap_causal_mechanism"
        backend = getattr(self.processor, "tokenizer", self.processor)
        mapped = []
        for layer in lens.layers:
            require(layer in self.layers, "All_published_source_layers_must_have_native_capture")
            for case in self.cases:
                if case["split"] != "DISC":
                    continue
                ids = [
                    backend.encode(case[key], add_special_tokens=False)[0]
                    for key in ("correct_answer", "lure_answer")
                ]
                for region, h in self.captures[case["case_id"]][layer].items():
                    record = {
                        "case_id": case["case_id"],
                        "layer": layer,
                        "region": region,
                        "primary_type": case["primary_type"],
                        "readout_kind": "forced_first_answer_token_not_hidden_semantic_feature",
                        "correct_first_token_id": ids[0],
                        "lure_first_token_id": ids[1],
                        "quality_gate_passed": self.phase_details["passed"],
                        "score_magnitude_is_causal_layer_importance": False,
                    }
                    if ids[0] == ids[1]:
                        mapped.append(
                            {
                                **record,
                                "available": False,
                                "reason": "same_first_token_cannot_diagnose_answer_contrast",
                            }
                        )
                        continue
                    values = lens.readout(h, layer, sorted(set(ids)), self.model)
                    mapped.append(
                        {
                            **record,
                            "available": True,
                            "J_lure_minus_correct": values["j_logits"][str(ids[1])]
                            - values["j_logits"][str(ids[0])],
                            "ordinary_lure_minus_correct": values["logit_lens_logits"][str(ids[1])]
                            - values["logit_lens_logits"][str(ids[0])],
                            **values,
                        }
                    )
            science.write(self.destination / "jlens_development_map.json", mapped)
            self.publish()
        self.phase_details["new_DISC_map_records"] = len(mapped)
        self.phase_details["causal_importance_requires_separate_actual_donor_interventions"] = True
        del lens, control_states

    def run(self):
        try:
            self.publish()
            self.model, self.processor, self.proof = science.behavior.load_model(
                self.config, self.manifest
            )
            require(not self.proof["CPU_or_disk_offload"], "No_silent_CPU_or_disk_offload")
            initial = weight_snapshot(self.model, self.model.get_output_embeddings())
            hooks = hook_inventory(self.model)
            if self.parent:
                require(
                    initial == self.parent["native_proof"]["initial_weight_snapshot"],
                    "Loaded_native_weights_must_match_frozen_parent_exactly",
                )
            self.proof.update(
                initial_weight_snapshot=initial, whole_weight_continuity_checked=False
            )
            self.timings["model_load_and_weight_verification_seconds"] = (
                time.perf_counter() - self.started
            )
            self.gather_baselines()
            stage_start = time.perf_counter()
            getattr(self, self.phase)()
            self.timings["phase_measurement_seconds"] = time.perf_counter() - stage_start
            final = weight_snapshot(self.model, self.model.get_output_embeddings())
            require(
                initial == final and hooks == hook_inventory(self.model),
                "Whole_native_weight_and_hook_continuity_required",
            )
            if self.captures:
                require(
                    len(self.identities) >= min(3, len(self.cases)),
                    "Unconditional_native_identity_controls_required",
                )
            self.proof.update(
                final_weight_snapshot=final,
                whole_weight_continuity_checked=True,
                whole_weight_continuity_passed=True,
                weights_unchanged=True,
                identity_check_count=len(self.identities),
                all_identity_checks_passed=True,
                hooks_unchanged=True,
                hooks_restored=True,
            )
            self.timings.update(
                total_seconds=time.perf_counter() - self.started,
                actual_native_generation_calls=self.calls(),
                current_OFF_seconds=sum(r["elapsed_seconds"] for r in self.behavior)
                if self.parent is None
                else 0,
                capture_instrumentation_seconds=sum(
                    r["elapsed_seconds"] for r in self.capture_rows
                ),
                identity_seconds=sum(r["elapsed_seconds"] for r in self.identities),
                intervention_seconds=sum(r.get("elapsed_seconds", 0) for r in self.interventions),
                current_ON_seconds=sum(r["elapsed_seconds"] for r in self.reasoning)
                if self.parent is None
                else 0,
                independent_repeat_count=0,
            )
            self.stage = "complete"
            self.publish("completed_followup")
            science.write(
                self.destination / "stage_complete.json",
                {
                    "job": JOB,
                    "phase": self.phase,
                    "complete": True,
                    "status": "completed_followup",
                    "completed_at_utc": datetime.now(UTC).isoformat(),
                    "followup_sha256": science.sha(self.destination / "followup.json"),
                    "native_proof_sha256": science.sha(self.destination / "native_proof.json"),
                    "actual_generation_calls": self.calls(),
                    "FINAL_TEST_opened": False,
                },
            )
            print(f"DONE {self.config['run']['name']} phase={self.phase}", flush=True)
        except Exception as exc:
            self.publish("failed", type(exc).__name__ + ":" + str(exc)[:180])
            raise


def run(config_path, output_root):
    Followup(config_path, output_root).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
