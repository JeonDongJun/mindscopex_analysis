"""Native DISC localization, signed SAE sets and prospectively frozen confirmation.

Full clean states are answer-aware localization diagnostics, never a steering
policy. DISC-only finite edits select one signed SAE set or one dense reference
direction. No trained J-Lens, gradient, circuit or universal-feature claim.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import jlens_followup_20261010 as prior  # noqa: E402
from experiments.jobs import jlens_generalization_20261010 as science  # noqa: E402
from experiments.jobs import jlens_generalization_v2_20261010 as adapter  # noqa: E402
from experiments.jobs.jlens_generalization_final_20261010 import (  # noqa: E402
    match_random_physical_edit,
)
from experiments.jobs.sae_precision_bridge import tensor_digest, weight_snapshot  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402
from mindscopex_analysis.native_local_jacobian import hook_inventory  # noqa: E402

JOB = "lure_mechanism_search_v2_20261024"
PHASES = {"mechanism_discovery", "mechanism_confirmation"}
RD_SEEDS = (19101, 19102, 19103)
PRIOR_SHA = "f9ff6b1cf8c829a2a69411bf27931edaeb211490bba0d35dc045b2a0d26f70ef"


def require(value, message):
    if not value:
        raise ValueError(message)


def checked_asset(path, expected):
    require(isinstance(path, str) and isinstance(expected, str), "Asset_path_and_SHA_required")
    require(re.fullmatch(r"[0-9a-f]{64}", expected), "Exact_SHA256_required")
    item = ROOT / path
    require(
        not Path(path).is_absolute()
        and item.resolve().is_relative_to(ROOT / "experiments/assets")
        and item.is_file()
        and not any(p.is_symlink() for p in (item, *item.parents)),
        "Regular_scoped_frozen_asset_required",
    )
    require(science.sha(item) == expected, "Frozen_asset_SHA_mismatch")
    return item


def prepare_cases(asset):
    cases = asset.get("cases") if isinstance(asset, dict) else asset
    require(isinstance(cases, list) and bool(cases), "Nonempty_case_inventory_required")
    prepared = []
    for case in cases:
        require(isinstance(case, dict), "Typed_case_required")
        for key in (
            "case_id",
            "pair_id",
            "question",
            "correct_answer",
            "lure_answer",
            "primary_type",
            "semantic_lineage",
            "condition",
            "split",
        ):
            require(isinstance(case.get(key), str) and case[key].strip(), "Case_field_" + key)
        require(case["split"] in {"DISC", "CONFIRM"}, "Only_DISC_and_CONFIRM_allowed")
        require(
            case["condition"] in {"trap", "clean", "counterfactual", "ordinary"},
            "Known_condition_required",
        )
        require(case["correct_answer"] != case["lure_answer"], "Distinct_gold_and_foil_required")
        require(
            all(
                re.fullmatch(r"-?\d+(?:\.\d+)?", case[k]) for k in ("correct_answer", "lure_answer")
            ),
            "Exact_numeric_endpoints_required",
        )
        question = case["question"]
        require(
            science.behavior.SUFFIX not in question, "Authored_question_without_suffix_required"
        )
        regions = dict(case.get("semantic_regions", {}))
        if "salient_cue" not in regions and "lure_cue" in regions:
            regions["salient_cue"] = regions["lure_cue"]
        for name in science.REGIONS[:-1]:
            if name not in regions:
                continue
            region = regions[name]
            start, end = region.get("char_start"), region.get("char_end")
            require(
                type(start) is int and type(end) is int and 0 <= start < end <= len(question),
                "Exact_semantic_character_span_required",
            )
            if "text" in region:
                require(question[start:end] == region["text"], "Semantic_span_text_mismatch")
        prepared.append(
            {**case, "semantic_regions": regions, "prompt": question + science.behavior.SUFFIX}
        )
    require(len({c["case_id"] for c in prepared}) == len(prepared), "Unique_case_IDs_required")
    disc = {c["semantic_lineage"] for c in prepared if c["split"] == "DISC"}
    for case in prepared:
        if case["split"] == "CONFIRM" and case["semantic_lineage"] in disc:
            require(
                case.get("known_rule_confirmation") is True
                and case.get("new_rule_relative_to_this_fit_dataset") is False,
                "DISC_rule_must_not_leak_into_CONFIRM_without_explicit_known_rule_control",
            )
    return prepared


def validate_bank(bank, manifest, layers):
    require(
        isinstance(bank, dict)
        and isinstance(bank.get("source_provenance"), dict)
        and bool(bank["source_provenance"]),
        "Historical_source_provenance_required",
    )
    require(
        bank.get("model_id") == manifest["id"]
        and bank.get("model_revision") == manifest["revision"],
        "Exact_bank_model_required",
    )
    require(
        isinstance(bank.get("expected_initial_weight_snapshot"), dict)
        and bool(bank["expected_initial_weight_snapshot"]),
        "Historical_weight_snapshot_required",
    )
    directions = bank.get("directions")
    require(
        isinstance(directions, list) and len(directions) == len(layers),
        "One_frozen_direction_per_requested_layer_required",
    )
    require({x.get("layer") for x in directions} == set(layers), "Frozen_direction_layers_mismatch")
    for entry in directions:
        direction = entry.get("direction")
        require(
            torch.is_tensor(direction)
            and direction.dtype == torch.float32
            and direction.shape == (manifest["hidden_size"],)
            and bool(torch.isfinite(direction).all())
            and float(direction.norm()) > 0,
            "Finite_nonzero_FP32_frozen_direction_required",
        )
        require(
            len(set(entry.get("families", []))) >= 2
            and bool(entry.get("fit_pair_ids"))
            and isinstance(entry.get("fit_scope"), str),
            "Two_historical_fit_rules_required",
        )
    return directions


def verify_bank_manifest(metadata, bank, bank_sha):
    require(
        metadata.get("bank_sha256") == bank_sha
        and metadata.get("model_id") == bank["model_id"]
        and metadata.get("model_revision") == bank["model_revision"]
        and metadata.get("source_provenance") == bank["source_provenance"]
        and metadata.get("expected_initial_weight_snapshot")
        == bank["expected_initial_weight_snapshot"],
        "Pinned_bank_manifest_source_and_model_mismatch",
    )
    recorded = metadata.get("directions", [])
    require(len(recorded) == len(bank["directions"]), "Pinned_bank_manifest_direction_count")
    by_layer = {entry["layer"]: entry for entry in recorded}
    require(len(by_layer) == len(recorded), "Unique_manifest_direction_layers_required")
    for entry in bank["directions"]:
        claimed = by_layer.get(entry["layer"], {})
        vector = entry["direction"].contiguous()
        require(
            claimed.get("direction_sha256") == tensor_digest(vector)
            and claimed.get("shape") == list(vector.shape)
            and claimed.get("dtype") == str(vector.dtype)
            and claimed.get("direction_l2") == float(vector.norm())
            and all(
                claimed.get(k) == entry.get(k)
                for k in ("families", "fit_pair_ids", "fit_scope", "candidate_id")
            ),
            "Loaded_direction_must_match_actual_pinned_manifest_tensor_receipt",
        )


def match_fixed_physical_edit(h, direction, target_norm, *, tolerance=0.02, max_steps=80):
    """Find an actual BF16 edit along one fixed direction, not a dense random edit."""
    require(h.dtype == torch.bfloat16 and h.ndim == 1, "Native_BF16_anchor_required")
    require(
        direction.shape == h.shape and bool(torch.isfinite(direction).all()),
        "Finite_matched_direction_shape_required",
    )
    if target_norm <= 0 or float(direction.float().norm()) <= 0:
        return None, {"reason": "zero_target_or_direction", "target_norm": target_norm}
    h = h.detach().cpu().contiguous()
    unit = direction.detach().cpu().float()
    unit /= unit.norm()
    low, high = 0.0, float(target_norm)
    error, actual_norm = float("inf"), None
    bracketed = False
    for _ in range(max_steps):
        scale = (low + high) / 2 if bracketed else high
        post = (h.float() + scale * unit).to(torch.bfloat16).contiguous()
        norm = float((post.float() - h.float()).norm())
        relative = abs(norm - target_norm) / target_norm
        if relative < error:
            error, actual_norm = relative, norm
        if relative <= tolerance and norm > 0:
            return post, {
                "matched": True,
                "target_norm": target_norm,
                "actual_norm": norm,
                "relative_error": relative,
                "tolerance": tolerance,
                "method": "fixed_direction_BF16_scalar_search",
            }
        if norm < target_norm:
            low = scale
            if not bracketed:
                high *= 2
        else:
            high = scale
            bracketed = True
    return None, {
        "reason": "BF16_fixed_direction_norm_unavailable",
        "target_norm": target_norm,
        "best_relative_error": error,
        "best_actual_norm": actual_norm,
    }


def digit_one_direction(model, processor):
    tokenizer = getattr(processor, "tokenizer", processor)
    ids = []
    for number in range(1, 10):
        encoded = list(tokenizer.encode(str(number), add_special_tokens=False))
        require(
            len(encoded) == 1
            and tokenizer.decode(encoded, skip_special_tokens=False) == str(number),
            "Exact_single_token_digits_required_for_head_bias_control",
        )
        ids.append(encoded[0])
    weight = model.get_output_embeddings().weight
    selected = weight[torch.tensor(ids, device=weight.device)].detach().float().cpu()
    return selected[0] - selected[1:].mean(0), ids


def structural_pairs(cases):
    groups = defaultdict(dict)
    for case in cases:
        if case["split"] == "DISC":
            require(case["condition"] in {"trap", "clean"}, "DISC_structural_pair_only")
            require(case["condition"] not in groups[case["pair_id"]], "One_DISC_twin_per_condition")
            groups[case["pair_id"]][case["condition"]] = case
    pairs = []
    for pair_id, group in sorted(groups.items()):
        require(set(group) == {"trap", "clean"}, "Whole_structural_trap_clean_pair_required")
        trap, clean = group["trap"], group["clean"]
        require(
            trap["semantic_lineage"] == clean["semantic_lineage"]
            and trap["primary_type"] == clean["primary_type"]
            and trap["correct_answer"] == clean["correct_answer"],
            "Matched_DISC_twins_required",
        )
        pairs.append(
            {
                "pair_id": pair_id,
                "trap": trap["case_id"],
                "clean": clean["case_id"],
                "family": trap["semantic_lineage"],
                "primary_type": trap["primary_type"],
            }
        )
    return pairs


def sparse_encoding(sae, h):
    """Actual signed absolute-TopK50 encoding used by the published checkpoints."""
    device = sae.W_enc.device
    pre = sae.W_enc @ (h.to(device).float() - sae.b_dec) + sae.b_enc
    active = torch.argsort(pre.abs(), descending=True, stable=True)[:50]
    sparse = torch.zeros_like(pre)
    sparse[active] = pre[active]
    return sparse, active


def rank_sae_features(sae, pairs, states, layer, region):
    grouped = defaultdict(list)
    encoded = {}
    for pair in pairs:
        for key in ("trap", "clean"):
            cid = pair[key]
            if cid not in encoded:
                require(region in states[cid][layer], "DISC_semantic_region_must_be_captured")
                encoded[cid] = sparse_encoding(sae, states[cid][layer][region])[0].clamp_min(0)
        grouped[pair["family"]].append(encoded[pair["trap"]] - encoded[pair["clean"]])
    if len(grouped) < 2:
        return []
    families = sorted(grouped)
    means = torch.stack([torch.stack(grouped[f]).mean(0) for f in families])
    support, score = (means > 0).sum(0), means.mean(0)
    allowed = torch.where((support >= 2) & (score > 0))[0]
    order = allowed[torch.argsort(score[allowed], descending=True, stable=True)][:3]
    return [
        {
            "layer": layer,
            "region": region,
            "feature_id": int(fid),
            "score": float(score[fid]),
            "support_rule_count": int(support[fid]),
            "families": families,
            "family_mean_excess": means[:, fid].detach().cpu().tolist(),
            "fit_pair_ids": [p["pair_id"] for p in pairs],
            "selection": "DISC_outcome_independent_positive_excess_TopK50_support_at_least2_rules",
        }
        for fid in order.tolist()
    ]


def screen_score(candidate, measured, baselines):
    """Causal selection uses DISC finite ablations, never CONFIRM outcomes."""
    require(
        bool(measured) and all(r.get("split") == "DISC" for r in measured),
        "Only_actual_DISC_edits_may_rank_candidates",
    )
    require(
        len({r["case_id"] for r in measured}) == len(measured),
        "One_DISC_edit_per_case_and_candidate_required",
    )
    for row in measured:
        norm = row.get("actual_BF16_edit_l2")
        require(
            type(norm) in {int, float} and math.isfinite(norm) and norm >= 0,
            "Actual_finite_DISC_BF16_edit_norm_required",
        )
        require(
            type(row.get("edit_noop")) is bool and row["edit_noop"] == (norm == 0),
            "Actual_DISC_noop_flag_must_match_physical_norm",
        )
        if row["edit_noop"]:
            before = baselines[row["case_id"]]
            science.verify_identity(row, before)
            require(
                row.get("answer_label") == before.get("answer_label")
                and row.get("valid_complete_answer") == before.get("valid_complete_answer"),
                "Noop_DISC_generation_must_exactly_replay_baseline_not_count_as_causal_repair",
            )
    repairs = sum(
        not science.correct(baselines[r["case_id"]]) and science.correct(r) for r in measured
    )
    harms = sum(
        science.correct(baselines[r["case_id"]]) and not science.correct(r) for r in measured
    )
    trap_repairs = sum(
        r["condition"] == "trap"
        and not science.correct(baselines[r["case_id"]])
        and science.correct(r)
        for r in measured
    )
    clean_harms = sum(
        r["condition"] == "clean"
        and science.correct(baselines[r["case_id"]])
        and not science.correct(r)
        for r in measured
    )
    lure_repairs = sum(
        r["condition"] == "trap"
        and baselines[r["case_id"]].get("answer_label") == "lure"
        and science.correct(r)
        for r in measured
    )
    return {
        "candidate_id": candidate["candidate_id"],
        "layer": candidate["layer"],
        "feature_id": candidate["feature_id"],
        "contrast_score": candidate["score"],
        "DISC_cases": len(measured),
        "DISC_repairs": repairs,
        "DISC_harms": harms,
        "DISC_net_gain": repairs - harms,
        "DISC_trap_repairs": trap_repairs,
        "DISC_designated_lure_repairs": lure_repairs,
        "DISC_OTHER_repairs": trap_repairs - lure_repairs,
        "DISC_clean_harms": clean_harms,
        "eligible": trap_repairs >= 1 and repairs - harms > 0 and clean_harms == 0,
    }


def choose_screened_policy(screening):
    allowed = [r for r in screening if r["eligible"]]
    if not allowed:
        return None
    return sorted(
        allowed,
        key=lambda r: (
            -r["DISC_net_gain"],
            r["DISC_harms"],
            -r["contrast_score"],
            r["candidate_id"],
        ),
    )[0]


def positive_feature_frequencies(sae, cases, captures, layer):
    counts = torch.zeros(sae.W_enc.shape[0], dtype=torch.int64, device=sae.W_enc.device)
    for case in cases:
        require(case["split"] == "DISC", "Frequency_control_selection_must_use_DISC_only")
        encoded, _ = sparse_encoding(sae, captures[case["case_id"]][layer]["last_prefill"])
        counts += encoded > 0
    return counts.cpu()


def frequency_matched_control(counts, selected_id):
    require(
        counts.ndim == 1 and 0 <= selected_id < len(counts), "Actual_DISC_frequency_vector_required"
    )
    allowed = [i for i in range(len(counts)) if i != selected_id and int(counts[i]) > 0]
    if not allowed:
        return None, {"status": "unavailable", "reason": "no_other_positive_DISC_feature"}
    chosen = min(allowed, key=lambda i: (abs(int(counts[i]) - int(counts[selected_id])), i))
    return chosen, {
        "status": "available",
        "selected_feature_id": selected_id,
        "selected_positive_DISC_count": int(counts[selected_id]),
        "control_feature_id": chosen,
        "control_positive_DISC_count": int(counts[chosen]),
        "selection": "closest_positive_DISC_frequency_then_feature_ID_not_CONFIRM_outcome",
        "control_is_deterministically_frequency_matched_not_randomly_sampled": True,
    }


class LureFeatures:
    # These immutable helpers physically observe post-hook values and replay the
    # exact native full answer/head for identities. They are not mock receipts.
    identity = prior.Followup.identity
    edit = prior.Followup.edit

    def __init__(self, config_path, output_root):
        self.config = load_toml(config_path)
        self.probe = self.config["probe"]
        self.phase = self.probe["phase"]
        self.model_id = self.config["model"]["id"]
        require(self.config["run"]["job"] == JOB and self.phase in PHASES, "Dedicated_job_required")
        provenance = self.config["provenance"]
        for path, key in (
            (Path(__file__), "job_source_sha256"),
            (Path(science.__file__), "development_job_source_sha256"),
            (Path(adapter.__file__), "generation_adapter_sha256"),
            (
                ROOT / "experiments/jobs/jlens_generalization_final_20261010.py",
                "final_job_source_sha256",
            ),
        ):
            require(science.sha(path) == provenance.get(key), "Pinned_source_helper_SHA_" + key)
        require(science.sha(prior.__file__) == PRIOR_SHA, "Frozen_prefill_helper_changed")
        contract_sources = provenance.get("worker_contract_sources")
        require(
            isinstance(contract_sources, dict) and bool(contract_sources),
            "Explicit_worker_contract_source_inventory_required",
        )
        for relative, expected in contract_sources.items():
            target = ROOT / relative
            require(
                not Path(relative).is_absolute()
                and target.resolve().is_relative_to(ROOT)
                and target.is_file()
                and science.sha(target) == expected,
                "Pinned_worker_contract_helper_SHA_mismatch",
            )
        path = checked_asset(self.probe["model_manifest_path"], self.probe["model_manifest_sha256"])
        self.manifest = json.loads(path.read_bytes())["models"][self.model_id]
        requested = self.config["model"]
        require(
            requested.get("revision") == self.manifest["revision"]
            and requested.get("dtype") == "bfloat16"
            and requested.get("attn_implementation") == "sdpa",
            "Pinned_native_BF16_SDPA_required",
        )
        self.dataset_sha = self.probe["dataset_sha256"]
        dataset = checked_asset(self.probe["dataset_path"], self.dataset_sha)
        self.cases = prepare_cases(json.loads(dataset.read_bytes()))
        self.lookup = {c["case_id"]: c for c in self.cases}
        self.layers = self.probe["capture_layers"]
        self.direction_layers = self.probe["direction_layers"]
        self.sae_layers = self.probe.get("sae_layers", [])
        require(
            isinstance(self.layers, list)
            and self.layers
            and len(set(self.layers)) == len(self.layers)
            and all(
                type(x) is int and 0 <= x < self.manifest["num_hidden_layers"] for x in self.layers
            ),
            "Valid_captured_layer_inventory_required",
        )
        require(
            1 <= len(self.direction_layers) <= 3
            and len(set(self.direction_layers)) == len(self.direction_layers)
            and set(self.direction_layers).issubset(self.layers),
            "Prespecified_direction_sites_required",
        )
        self.bank_path = checked_asset(self.probe["bank_path"], self.probe["bank_sha256"])
        self.bank = torch.load(self.bank_path, map_location="cpu", weights_only=True)
        self.directions = validate_bank(self.bank, self.manifest, self.direction_layers)
        bank_metadata_path = checked_asset(
            self.probe["bank_manifest_path"], self.probe["bank_manifest_sha256"]
        )
        self.bank_manifest = json.loads(bank_metadata_path.read_bytes())
        verify_bank_manifest(self.bank_manifest, self.bank, self.probe["bank_sha256"])
        self.parent = None
        self.upstream_inputs = []
        self.destination = Path(output_root) / self.config["run"]["name"]
        self.destination.mkdir(parents=True, exist_ok=True)
        require(
            not any(p.name != "job.log" for p in self.destination.iterdir()),
            "Fresh_output_required",
        )
        self.behavior = [] if self.parent is None else self.parent["behavior"]
        self.reasoning = []
        self.capture_rows, self.interventions, self.identities, self.candidates = [], [], [], []
        self.candidate_metadata, self.captures, self.positions, self.identity_cache = [], {}, {}, {}
        self.baselines = {}
        self.inventory = {
            "baseline_case_ids": list(self.lookup),
            "capture_case_ids": [],
            "confirmation_case_ids": [c["case_id"] for c in self.cases if c["split"] == "CONFIRM"],
            "physical_intervention_keys": [],
            "unconditional_identity_keys": [],
        }
        self.inventory["confirmation_case_ids"] = [
            c["case_id"]
            for c in self.cases
            if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
        ]
        self.inventory["DISC_screen_case_ids"] = [
            c["case_id"] for c in self.cases if c["split"] == "DISC"
        ]
        self.inventory["candidate_screening_keys"] = []
        self.screening = []
        self.selected_policy = None
        self.fixed_policy = None
        if self.phase == "sae_confirmation":
            policy_path = checked_asset(
                self.probe["fixed_policy_path"], self.probe["fixed_policy_sha256"]
            )
            self.fixed_policy = json.loads(policy_path.read_bytes())
            require(
                self.fixed_policy.get("model_id") == self.model_id
                and self.fixed_policy.get("model_revision") == self.manifest["revision"]
                and isinstance(self.fixed_policy.get("source_provenance"), dict)
                and bool(self.fixed_policy["source_provenance"])
                and isinstance(self.fixed_policy.get("candidates"), list)
                and len(self.fixed_policy["candidates"]) == 1,
                "Exactly_one_source_attested_fixed_same_model_policy_required",
            )
            self.upstream_inputs.append(
                {
                    "kind": "fixed_policy_no_refit",
                    "path": self.probe["fixed_policy_path"],
                    "sha256": self.probe["fixed_policy_sha256"],
                    "source_provenance": self.fixed_policy["source_provenance"],
                }
            )
        self.proof, self.timings, self.phase_details = {}, {}, {}
        self.states_sha = None
        self.started = time.perf_counter()
        self.stage = "model_load"
        self.last_checkpoint = 0.0
        self.model = self.processor = None
        science.write(self.destination / "config_snapshot.json", self.config)
        science.write(self.destination / "case_metadata.json", self.cases)
        science.write(self.destination / "model_manifest.json", self.manifest)

    def calls(self):
        return (
            (0 if self.parent else sum(r.get("generation_calls", 0) for r in self.behavior))
            + sum(r.get("generation_calls", 0) for r in self.capture_rows)
            + sum(r.get("generation_calls", 0) for r in self.identities)
            + sum(r.get("generation_calls", 0) for r in self.interventions)
        )

    def publish(self, status="running", failure=None):
        complete = status == "completed_lure_features"
        summary = {
            "job": JOB,
            "phase": self.phase,
            "model_id": self.model_id,
            "source_run_name": self.config["run"]["name"],
            "status": status,
            "stage": self.stage,
            "complete": complete,
            "failure": failure,
            "dataset_sha256": self.dataset_sha,
            "n_cases": len(self.cases),
            "FINAL_TEST_opened": False,
            "JLens_guided_steering": False,
            "causal_feature_proven": False,
            "planned_inventory": self.inventory,
            "logical_baseline_rows": len(self.behavior),
            "current_baselines_generated": 0 if self.parent else len(self.behavior),
            "upstream_baselines_reused": len(self.behavior) if self.parent else 0,
            "capture_instrumentation_calls": len(self.capture_rows),
            "identity_check_count": len(self.identities),
            "physical_intervention_slots": len(self.interventions),
            "actual_generation_calls": self.calls(),
            "runtime_seconds": time.perf_counter() - self.started,
            "job_source_sha256": self.config["provenance"]["job_source_sha256"],
            "phase_details": self.phase_details,
            "captured_states_sha256": self.states_sha,
            "captured_layers": self.layers,
        }
        science.write(self.destination / "progress.json", summary)
        if complete or failure or time.perf_counter() - self.last_checkpoint >= 120:
            ledger = {
                **summary,
                "behavior": self.behavior,
                "reasoning": [],
                "interventions": self.interventions,
                "identity_checks": self.identities,
                "capture_instrumentation": self.capture_rows,
                "candidate_summaries": self.candidates,
                "candidate_metadata": self.candidate_metadata,
                "native_proof": self.proof,
                "timings": self.timings,
                "model_manifest": self.manifest,
                "upstream_inputs": self.upstream_inputs,
                "DISC_candidate_screening": self.screening,
                "selected_policy": self.selected_policy,
            }
            for filename, value in (
                ("results.json", ledger),
                ("summary.json", summary),
                ("behavior.json", self.behavior),
                ("interventions.json", self.interventions),
                (
                    "identity_checks.json",
                    {
                        "passed": bool(self.identities)
                        and all(r["passed"] for r in self.identities),
                        "checks": self.identities,
                    },
                ),
                ("capture_instrumentation.json", self.capture_rows),
                ("native_proof.json", self.proof),
                ("timings.json", self.timings),
                ("candidate_metadata.json", self.candidate_metadata),
                ("candidate_bank_metadata.json", self.candidate_metadata),
                ("DISC_candidate_screening.json", self.screening),
            ):
                science.write(self.destination / filename, value)
            self.last_checkpoint = time.perf_counter()

    def gather_baselines(self):
        self.stage = "native_OFF" if not self.parent else "verified_one_token_recapture"
        if self.parent:
            baseline = {r["case_id"]: r for r in self.behavior}
            require(
                len(baseline) == len(self.cases) == len(self.behavior)
                and set(baseline) == set(self.lookup),
                "Whole_parent_OFF_inventory_required",
            )
            for case in self.cases:
                row = baseline[case["case_id"]]
                require(
                    all(
                        row.get(k) == case.get(k)
                        for k in ("question", "correct_answer", "lure_answer", "split", "condition")
                    )
                    and row.get("enable_thinking") is False,
                    "Exact_parent_OFF_cases_required",
                )
        for case in self.cases:
            cid = case["case_id"]
            positions, length = science.token_regions(self.processor, case)
            with science.capture_regions(self.model, self.layers, positions, length) as states:
                if self.parent:
                    row, _ = prior.native_prefill_capture(
                        self.model, self.processor, case, self.model_id
                    )
                    prior.validate_recapture(row, baseline[cid])
                    row.update(
                        parent_prefill_exactly_verified=True,
                        scope="instrumentation_not_independent_accuracy_repeat",
                    )
                    self.capture_rows.append(row)
                    self.inventory["capture_case_ids"].append(cid)
                else:
                    row, _ = adapter.native_generate(
                        self.model, self.processor, case, self.model_id
                    )
                    self.behavior.append(row)
            self.positions[cid] = positions
            self.captures[cid] = states
            self.publish()
        self.baselines = {r["case_id"]: r for r in self.behavior}
        torch.save(self.captures, self.destination / "captured_states.pt")
        self.states_sha = science.sha(self.destination / "captured_states.pt")
        science.write(self.destination / "region_token_positions.json", self.positions)
        confirm = [c for c in self.cases if c["split"] == "CONFIRM"]
        ordinary = [c for c in confirm if c["condition"] == "ordinary"]
        controls = [
            self.cases[0],
            confirm[0] if confirm else self.cases[-1],
            ordinary[0] if ordinary else self.cases[-1],
        ]
        for index, case in enumerate(controls):
            layer = self.layers[min(index * (len(self.layers) - 1) // 2, len(self.layers) - 1)]
            self.identity(case["case_id"], layer)

    def unavailable(self, case, layer, region, candidate_id, arm, alpha, seed, match):
        slot = f"{candidate_id}::{case['case_id']}::{arm}::L{layer}::{region}::{alpha}::{seed}"
        self.inventory["physical_intervention_keys"].append(slot)
        self.interventions.append(
            {
                **case,
                "slot_id": slot,
                "status": "unavailable",
                "arm": arm,
                "layer": layer,
                "region": region,
                "candidate_id": candidate_id,
                "alpha": alpha,
                "random_direction_seed": seed,
                "generation_calls": 0,
                "norm_match": match,
                "reason": match.get("reason", "unavailable"),
            }
        )
        self.publish()

    def measure_controls(self, case, layer, region, candidate_id, target):
        cid = case["case_id"]
        h = self.captures[cid][layer][region]
        for seed in RD_SEEDS:
            post, match = match_random_physical_edit(h, target, seed)
            if post is None:
                self.unavailable(
                    case, layer, region, candidate_id, "random_direction", 1.0, seed, match
                )
                continue
            row = self.edit(
                cid,
                layer,
                region,
                post,
                "random_direction",
                context="CONFIRM",
                candidate_id=candidate_id,
                alpha=1.0,
                seed=seed,
            )
            require(
                target > 0 and abs(row["actual_BF16_edit_l2"] - target) / target <= 0.02,
                "Realized_BF16_random_control_norm_mismatch",
            )
            row["norm_match"] = match

    def causal_sae_discovery(self):
        self.stage = "DISC_structural_pool_then_actual_ablation"
        require(
            1 <= len(self.sae_layers) <= 2
            and len(set(self.sae_layers)) == len(self.sae_layers)
            and set(self.sae_layers).issubset(self.layers),
            "Prespecified_SAE_sites_required",
        )
        pairs = structural_pairs(self.cases)
        require(len({p["family"] for p in pairs}) >= 2, "Two_DISC_rule_minimum_required")
        require(
            len({p["primary_type"] for p in pairs}) == 1,
            "This_policy_must_fit_one_primary_type_not_pool_unrelated_types",
        )
        disc = [c for c in self.cases if c["split"] == "DISC"]
        resident, receipts = {}, []
        for layer in self.sae_layers:
            sae, receipt = self.load_sae(layer)
            resident[layer] = sae
            receipts.append(receipt)
            candidates = rank_sae_features(sae, pairs, self.captures, layer, "last_prefill")
            for candidate in candidates:
                candidate.update(
                    candidate_id=f"SAE_L{layer}_last_prefill_F{candidate['feature_id']}",
                    checkpoint=receipt,
                    selected=False,
                )
                self.candidate_metadata.append(candidate)
        require(len(self.candidate_metadata) <= 6, "At_most_six_prespecified_DISC_candidates")
        for candidate in self.candidate_metadata:
            layer, cid = candidate["layer"], candidate["candidate_id"]
            measured = []
            for case in disc:
                self.identity(case["case_id"], layer)
                post, coefficient, active = self.feature_post(
                    case["case_id"], candidate, resident[layer], sign=-1
                )
                row = self.edit(
                    case["case_id"],
                    layer,
                    "last_prefill",
                    post,
                    "DISC_SAE_suppression",
                    context="DISC",
                    candidate_id=cid,
                    alpha=1.0,
                )
                row.update(
                    feature_id=candidate["feature_id"],
                    feature_positive_coefficient=coefficient,
                    feature_in_actual_TopK=active,
                )
                self.inventory["candidate_screening_keys"].append(row["slot_id"])
                measured.append(row)
            score = screen_score(candidate, measured, self.baselines)
            self.screening.append(score)
            self.candidates.append({**score, "scope": "DISC_causal_screening"})
            self.publish()
        selected = choose_screened_policy(self.screening)
        candidate = None
        if selected:
            candidate = next(
                c for c in self.candidate_metadata if c["candidate_id"] == selected["candidate_id"]
            )
            candidate["selected"] = True
            counts = positive_feature_frequencies(
                resident[candidate["layer"]], disc, self.captures, candidate["layer"]
            )
            control, receipt = frequency_matched_control(counts, candidate["feature_id"])
            receipt["DISC_case_count"] = len(disc)
            candidate.update(
                control_feature_id=control,
                control_frequency_receipt=receipt,
                DISC_selection=selected,
            )
        self.freeze_policy(candidate, fit_scope="DISC_only_actual_ablation_no_ON_gate")
        self.phase_details = {
            "status": "DISC_selected_policy_CONFIRM_measured"
            if candidate
            else "NO_SUPPORTED_CAUSAL_CANDIDATE",
            "candidate_count": len(self.candidate_metadata),
            "selected_candidate_count": int(candidate is not None),
            "structural_DISC_pairs": len(pairs),
            "fit_rules": sorted({p["family"] for p in pairs}),
            "DISC_selection_rule": (
                "trap_repair_at_least1_net_positive_clean_harms0_then_net_harms_contrast"
            ),
            "checkpoint_receipts": receipts,
            "ON_gated": False,
            "confirmation_outputs_used_for_selection": False,
            "same_prefix_premise_region_excluded_from_candidate_search": True,
            "random_SAE_control": (
                "DISC_frequency_matched_decoder_actual_active_and_BF16_norm_matched"
            ),
            "feature_semantic_identity_proven": False,
        }
        if candidate:
            self.measure_policy(candidate, resident[candidate["layer"]])
        resident.clear()

    def sae_confirmation(self):
        self.stage = "fixed_policy_no_refit_confirmation"
        candidate = dict(self.fixed_policy["candidates"][0])
        require(
            candidate.get("region") == "last_prefill"
            and type(candidate.get("layer")) is int
            and candidate["layer"] in self.layers
            and type(candidate.get("feature_id")) is int,
            "Fixed_policy_feature_layer_region_required",
        )
        sae, receipt = self.load_sae(candidate["layer"])
        require(
            candidate.get("checkpoint") == receipt, "Fixed_SAE_checkpoint_must_match_exact_bytes"
        )
        require(0 <= candidate["feature_id"] < sae.W_enc.shape[0], "Fixed_feature_ID_in_checkpoint")
        control = candidate.get("control_feature_id")
        require(
            control is None
            or (
                type(control) is int
                and 0 <= control < sae.W_enc.shape[0]
                and control != candidate["feature_id"]
            ),
            "Fixed_frequency_control_ID_must_be_distinct_and_in_checkpoint",
        )
        candidate["selected"] = True
        self.candidate_metadata = [candidate]
        self.freeze_policy(candidate, fit_scope="source_attested_fixed_policy_no_refit")
        self.phase_details = {
            "status": "FIXED_SAE_POLICY_CONFIRM_measured",
            "candidate_count": 1,
            "selected_candidate_count": 1,
            "DISC_selection_performed": False,
            "checkpoint_receipts": [receipt],
            "fixed_policy_path": self.probe["fixed_policy_path"],
            "fixed_policy_sha256": self.probe["fixed_policy_sha256"],
            "source_provenance": self.fixed_policy["source_provenance"],
            "confirmation_outputs_used_for_selection": False,
            "feature_semantic_identity_proven": False,
        }
        self.measure_policy(candidate, sae)

    def load_sae(self, layer):
        from huggingface_hub import hf_hub_download

        from mindscopex_analysis.qwen_scope import QwenScopeSAE

        entry = science.sae_checkpoint_entry(self.model_id, layer)
        path = hf_hub_download(entry["repo_id"], entry["filename"], revision=entry["revision"])
        require(
            Path(path).stat().st_size == entry["file_bytes"]
            and science.sha(path) == entry["lfs_sha256"],
            "Published_SAE_exact_byte_SHA_required",
        )
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        sae = QwenScopeSAE(
            entry["repo_id"],
            layer,
            *(tensors[k].to("cuda") for k in ("W_enc", "W_dec", "b_enc", "b_dec")),
            50,
        )
        del tensors
        return sae, {
            "layer": layer,
            "repo_id": entry["repo_id"],
            "revision": entry["revision"],
            "checkpoint_sha256": entry["lfs_sha256"],
            "training_match": entry["training_match"],
        }

    def feature_post(self, case_id, candidate, sae, *, sign):
        h = self.captures[case_id][candidate["layer"]]["last_prefill"]
        encoded, active = sparse_encoding(sae, h)
        fid = candidate["feature_id"]
        coefficient = encoded[fid].clamp_min(0)
        delta = (sae.W_dec[:, fid] * coefficient).detach().float().cpu()
        return (
            (h.float() + sign * delta).to(torch.bfloat16).contiguous(),
            float(coefficient),
            bool((active == fid).any()),
        )

    def freeze_policy(self, candidate, *, fit_scope):
        science.write(self.destination / "DISC_candidate_screening.json", self.screening)
        science.write(self.destination / "candidate_metadata.json", self.candidate_metadata)
        self.selected_policy = {
            "model_id": self.model_id,
            "model_revision": self.manifest["revision"],
            "candidates": [] if candidate is None else [candidate],
            "source_provenance": {
                "source_run_name": self.config["run"]["name"],
                "dataset_sha256": self.dataset_sha,
                "job_source_sha256": self.config["provenance"]["job_source_sha256"],
                "source_phase": self.phase,
                "fit_scope": fit_scope,
                "initial_weight_snapshot": self.proof["initial_weight_snapshot"],
                "fixed_policy_sha256": self.probe.get("fixed_policy_sha256"),
                "confirmation_outputs_used_for_selection": False,
            },
        }
        science.write(self.destination / "selected_policy.json", self.selected_policy)
        science.write(
            self.destination / "candidate_freeze.json",
            {
                "phase": self.phase,
                "frozen_at_utc": datetime.now(UTC).isoformat(),
                "selected_policy_sha256": science.sha(self.destination / "selected_policy.json"),
                "candidate_metadata_sha256": science.sha(
                    self.destination / "candidate_metadata.json"
                ),
                "DISC_screening_sha256": science.sha(
                    self.destination / "DISC_candidate_screening.json"
                ),
                "selected_candidate_id": None if candidate is None else candidate["candidate_id"],
                "selected_candidate_count": int(candidate is not None),
                "fit_scope": fit_scope,
                "confirmation_outputs_used_for_selection": False,
                "frozen_before_confirmation_intervention_generation": True,
                "fixed_policy_input_path": self.probe.get("fixed_policy_path"),
                "fixed_policy_input_sha256": self.probe.get("fixed_policy_sha256"),
            },
        )

    def measure_policy(self, candidate, sae):
        self.stage = "frozen_SAE_CONFIRM_interventions"
        layer, cid = candidate["layer"], candidate["candidate_id"]
        targets = [self.lookup[key] for key in self.inventory["confirmation_case_ids"]]
        require(bool(targets), "Prespecified_CONFIRM_feature_subset_required")
        measured = []
        for case in targets:
            key = case["case_id"]
            self.identity(key, layer)
            post, coefficient, active = self.feature_post(key, candidate, sae, sign=-1)
            row = self.edit(
                key,
                layer,
                "last_prefill",
                post,
                "SAE_suppression",
                context="CONFIRM",
                candidate_id=cid,
                alpha=1.0,
            )
            row.update(
                feature_id=candidate["feature_id"],
                feature_positive_coefficient=coefficient,
                feature_in_actual_TopK=active,
            )
            measured.append(row)
            amplify, _, _ = self.feature_post(key, candidate, sae, sign=1)
            amp = self.edit(
                key,
                layer,
                "last_prefill",
                amplify,
                "SAE_amplification",
                context="CONFIRM",
                candidate_id=cid,
                alpha=-1.0,
            )
            amp.update(
                feature_id=candidate["feature_id"],
                feature_positive_coefficient=coefficient,
                feature_in_actual_TopK=active,
            )
            target = row["actual_BF16_edit_l2"]
            self.measure_controls(case, layer, "last_prefill", cid, target)
            h = self.captures[key][layer]["last_prefill"]
            control = candidate.get("control_feature_id")
            control_coefficient = 0.0
            match = {"reason": "frequency_control_not_available_or_inactive"}
            control_post = None
            if control is not None:
                encoding, _ = sparse_encoding(sae, h)
                control_coefficient = float(encoding[control].clamp_min(0))
                if control_coefficient > 0:
                    direction = -sae.W_dec[:, control].detach().float().cpu()
                    control_post, match = match_fixed_physical_edit(h, direction, target)
            if control_post is None:
                self.unavailable(
                    case, layer, "last_prefill", cid, "random_SAE_feature", 1.0, 0, match
                )
                control_row = self.interventions[-1]
            else:
                control_row = self.edit(
                    key,
                    layer,
                    "last_prefill",
                    control_post,
                    "random_SAE_feature",
                    context="CONFIRM",
                    candidate_id=cid,
                    alpha=1.0,
                )
                require(
                    target > 0
                    and abs(control_row["actual_BF16_edit_l2"] - target) / target <= 0.02,
                    "Realized_BF16_frequency_control_norm_mismatch",
                )
                control_row["norm_match"] = match
            control_row.update(
                feature_id=control,
                selected_feature_id=candidate["feature_id"],
                feature_positive_coefficient=control_coefficient,
                feature_in_actual_TopK=control_coefficient > 0,
                control_feature_id=control,
                control_feature_positive_coefficient=control_coefficient,
                control_frequency_receipt=candidate.get("control_frequency_receipt"),
            )
        self.candidates.append(
            {
                "candidate_id": cid,
                "scope": "CONFIRM_fixed_policy",
                "kind": "actual_positive_SAE_feature_ablation",
                "layer": layer,
                "cases": [c["case_id"] for c in targets],
                "repair": sum(r["repair"] for r in measured),
                "harm": sum(r["harm"] for r in measured),
            }
        )

    def run(self):
        try:
            self.publish()
            self.model, self.processor, self.proof = science.behavior.load_model(
                self.config, self.manifest
            )
            require(
                self.proof.get("CPU_or_disk_offload") is False
                and self.proof.get("head_dtype") == "torch.bfloat16",
                "Whole_native_GPU_BF16_required",
            )
            initial = weight_snapshot(self.model, self.model.get_output_embeddings())
            require(
                initial == self.bank["expected_initial_weight_snapshot"],
                "Loaded_weights_must_match_historical_bank_exactly",
            )
            if self.parent:
                require(
                    initial == self.parent["native_proof"]["initial_weight_snapshot"],
                    "Recapture_weights_must_match_same_cohort_parent",
                )
            hooks = hook_inventory(self.model)
            self.proof.update(initial_weight_snapshot=initial)
            self.timings["model_load_and_verification_seconds"] = time.perf_counter() - self.started
            science.write(
                self.destination / "historical_weight_binding.json",
                {
                    "bank_sha256": self.probe["bank_sha256"],
                    "historical_bank_not_used_as_intervention": True,
                    "source_provenance": self.bank["source_provenance"],
                },
            )
            start = time.perf_counter()
            self.gather_baselines()
            self.timings["baseline_or_recapture_seconds"] = time.perf_counter() - start
            start = time.perf_counter()
            getattr(self, self.phase)()
            self.timings["phase_measurement_seconds"] = time.perf_counter() - start
            final = weight_snapshot(self.model, self.model.get_output_embeddings())
            require(
                initial == final and hook_inventory(self.model) == hooks,
                "Native_whole_weight_and_hook_continuity_required",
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
                independent_repeat_count=0,
            )
            self.stage = "complete"
            self.publish("completed_lure_features")
            science.write(
                self.destination / "stage_complete.json",
                {
                    "job": JOB,
                    "phase": self.phase,
                    "complete": True,
                    "results_sha256": science.sha(self.destination / "results.json"),
                    "native_proof_sha256": science.sha(self.destination / "native_proof.json"),
                    "actual_generation_calls": self.calls(),
                    "FINAL_TEST_opened": False,
                },
            )
            print(f"DONE {self.config['run']['name']} phase={self.phase}", flush=True)
        except Exception as exc:
            self.publish("failed", type(exc).__name__ + ":" + str(exc)[:180])
            raise


REGIONS = ("last_prefill", "question_target", "decisive_premise")
DOSES = (0.25, 0.5, 1.0)
CONTROL_ALGORITHM = "recipient_signed_active_other_features_BF16_normmatch_v1"
FROZEN_V1_SHA = "1ca6d08aed9b36edcf85b46cfdddda470f928d3345c9198ec62b64a37910e1da"
WORLD_CONSTRUCTOR_SHA = "fa8eea89f452fad85f45beaf05f629ac8831df1c1f4528c5faea1c2c430330da"


def behavior_pairs(cases, baselines, limit=4):
    """Balanced DISC-only designated-lure/clean-correct pairs, without CONFIRM use."""
    require(type(limit) is int and 1 <= limit <= 6, "At_most_six_diagnostic_pairs")
    available = [
        p
        for p in structural_pairs(cases)
        if baselines[p["trap"]].get("answer_label") == "lure"
        and baselines[p["trap"]].get("valid_complete_answer") is True
        and science.correct(baselines[p["clean"]])
    ]
    family_counts, gold_counts, selected = defaultdict(int), defaultdict(int), []
    by_id = {c["case_id"]: c for c in cases}
    while available and len(selected) < limit:
        pair = min(
            available,
            key=lambda p: (
                family_counts[p["family"]],
                gold_counts[by_id[p["trap"]]["correct_answer"]],
                p["family"],
                by_id[p["trap"]]["correct_answer"],
                p["pair_id"],
            ),
        )
        available.remove(pair)
        family_counts[pair["family"]] += 1
        gold_counts[by_id[pair["trap"]]["correct_answer"]] += 1
        selected.append(pair)
    return selected


def signed_feature_pool(sae, pairs, states, layer, region, limit=24):
    """Rank removal of signed recipient contributions aligned with clean-state delta.

    Pool membership uses DISC behavior-gated pairs only. Negative TopK coefficients
    remain eligible; no requirement that one feature span two different families.
    This geometric rank is not a causal claim: all promoted policies are edited.
    """
    require(1 <= limit <= 64, "Bounded_candidate_feature_pool_required")
    scores = torch.zeros(sae.W_enc.shape[0], device=sae.W_enc.device)
    support = torch.zeros_like(scores)
    for pair in pairs:
        h = states[pair["trap"]][layer][region]
        clean = states[pair["clean"]][layer][region]
        z, _ = sparse_encoding(sae, h)
        delta = (h.float() - clean.float()).to(sae.W_dec.device)
        alignment = z * (sae.W_dec.float().T @ delta)
        scores += alignment / max(float(delta.norm()), 1e-12)
        support += alignment > 0
    if not pairs:
        return []
    scores /= len(pairs)
    allowed = torch.where((scores > 0) & (support > 0))[0]
    order = allowed[torch.argsort(scores[allowed], descending=True, stable=True)][:limit]
    return [
        {"feature_id": int(i), "score": float(scores[i]), "positive_pair_support": int(support[i])}
        for i in order.tolist()
    ]


def candidate_variants(pool, *, layer, region, pairs, direction):
    """Prespecified singleton/group/dose curriculum, plus a separately named dense reference."""
    sets = [[p["feature_id"]] for p in pool[:8]]
    for size in (4, 8, 16):
        if len(pool) >= size:
            group = [p["feature_id"] for p in pool[:size]]
            if group not in sets:
                sets.append(group)
    policies = []
    for ids in sets:
        for alpha in DOSES:
            key = f"SAE_L{layer}_{region}_F{'-'.join(map(str, ids))}_a{alpha}"
            policies.append(
                {
                    "candidate_id": key,
                    "kind": "sae_group",
                    "layer": layer,
                    "region": region,
                    "alpha": alpha,
                    "feature_ids": ids,
                    "signed_suppression": True,
                    "score": sum(p["score"] for p in pool if p["feature_id"] in ids),
                }
            )
    if direction is not None and float(direction.norm()) > 0:
        require(bool(torch.isfinite(direction).all()), "Finite_dense_DISC_direction_required")
        for alpha in DOSES:
            policies.append(
                {
                    "candidate_id": f"DENSE_L{layer}_{region}_a{alpha}",
                    "kind": "dense_direction",
                    "layer": layer,
                    "region": region,
                    "alpha": alpha,
                    "feature_ids": [],
                    "score": 0.0,
                    "direction": direction.float().tolist(),
                    "dense_direction_is_not_SAE_feature": True,
                }
            )
    for policy in policies:
        policy.update(
            families=sorted({p["family"] for p in pairs}),
            fit_pair_ids=[p["pair_id"] for p in pairs],
            selected=False,
            control_algorithm=CONTROL_ALGORITHM,
            selection="DISC_actual_finite_suppression_screen_then_full_DISC_promotion",
        )
    return policies


def policy_post(h, candidate, sae, *, reverse=False):
    require(h.dtype == torch.bfloat16, "Native_BF16_policy_anchor_required")
    alpha = candidate["alpha"]
    require(alpha in DOSES, "Frozen_prespecified_dose_required")
    if candidate["kind"] == "dense_direction":
        delta = torch.tensor(candidate["direction"], dtype=torch.float32)
        require(delta.shape == h.shape and bool(torch.isfinite(delta).all()), "Frozen_dense_shape")
        edit = alpha * delta
        receipt = {"actual_feature_ids": [], "signed_coefficients": []}
    else:
        require(candidate["kind"] == "sae_group" and sae is not None, "Known_policy_kind")
        z, active = sparse_encoding(sae, h)
        ids = candidate["feature_ids"]
        require(bool(ids) and len(set(ids)) == len(ids), "Unique_frozen_feature_set_required")
        coefficients = z[ids]
        # Signed sparse contribution removal, not positive-only ReLU suppression.
        edit = -alpha * (sae.W_dec[:, ids].float() @ coefficients.float()).detach().cpu()
        receipt = {
            "actual_feature_ids": [
                i for i in ids if bool((active == i).any()) and float(z[i]) != 0
            ],
            "signed_coefficients": coefficients.detach().cpu().tolist(),
            "selected_feature_ids": ids,
        }
    if reverse:
        edit = -edit
    post = (h.float() + edit).bfloat16().contiguous()
    return post, receipt


def active_other_control(h, sae, excluded, target_norm, *, width):
    """Outcome-blind, recipient-active signed SAE group; no inactive fixed sham ID."""
    z, active = sparse_encoding(sae, h)
    excluded = set(excluded)
    available = [i for i in active.tolist() if i not in excluded and float(z[i]) != 0]
    ids = available[: max(1, min(width, len(available)))]
    if not ids:
        return None, {"reason": "no_other_active_recipient_SAE_features", "actual_feature_ids": []}
    direction = -(sae.W_dec[:, ids].float() @ z[ids].float()).detach().cpu()
    post, receipt = match_fixed_physical_edit(h, direction, target_norm)
    return post, {
        **receipt,
        "control_algorithm": CONTROL_ALGORITHM,
        "actual_feature_ids": ids,
        "signed_coefficients": z[ids].detach().cpu().tolist(),
        "chosen_without_recipient_output_or_gold": True,
    }


def mechanism_screen_score(candidate, measured, baselines):
    # Reuse native finite/no-op identity checks; tighten discovery to designated lure.
    score = screen_score({**candidate, "feature_id": None}, measured, baselines)
    score.pop("feature_id")
    score.update(
        kind=candidate["kind"],
        region=candidate["region"],
        alpha=candidate["alpha"],
        feature_ids=candidate["feature_ids"],
        eligible=score["DISC_designated_lure_repairs"] >= 1
        and score["DISC_net_gain"] > 0
        and score["DISC_clean_harms"] == 0,
    )
    return score


class MechanismSearch(LureFeatures):
    def __init__(self, config_path, output_root):
        super().__init__(config_path, output_root)
        require(
            science.sha(ROOT / "experiments/jobs/lure_feature_iteration_v1.py") == FROZEN_V1_SHA,
            "Mechanically_copied_frozen_v1_contract_must_remain_unchanged",
        )
        require(
            len(self.sae_layers) == 3 and set(self.sae_layers).issubset(self.layers),
            "Three_prespecified_public_SAE_sites_required",
        )
        self.diagnostics = {"rows": [], "sites": [], "selected_behavior_pairs": []}
        self.inventory["diagnostic_intervention_keys"] = []
        self.inventory["screen_stages"] = {}
        self.screen_rows = {}
        self.feature_pool = []
        self.sae_cache = {}
        self.dataset_metadata = json.loads((ROOT / self.probe["dataset_path"]).read_bytes())
        self.training_rule = self.dataset_metadata.get("training_rule")
        require(
            isinstance(self.training_rule, str) and bool(self.training_rule),
            "Explicit_source_training_rule_required",
        )
        require(
            self.dataset_metadata.get("source_constructor_sha256") == WORLD_CONSTRUCTOR_SHA
            and science.sha(ROOT / "scripts/prepare_feature_iteration_dataset.py")
            == WORLD_CONSTRUCTOR_SHA,
            "Frozen_world_constructor_source_required",
        )
        require(
            science.sha(ROOT / "scripts/prepare_weekend_mechanism_dataset_20261024.py")
            == self.config["provenance"].get("iteration_dataset_builder_sha256"),
            "Frozen_mechanism_dataset_builder_source_required",
        )
        require(
            self.probe.get("mechanism_regions", list(REGIONS)) == list(REGIONS),
            "Three_prespecified_semantic_regions_required",
        )
        require(
            self.probe.get("single_features", 8) == 8
            and self.probe.get("group_sizes", [4, 8, 16]) == [4, 8, 16]
            and self.probe.get("sae_alphas", list(DOSES)) == list(DOSES),
            "Prespecified_single_group_and_dose_curriculum_required",
        )
        if self.phase == "mechanism_confirmation":
            path = checked_asset(self.probe["fixed_policy_path"], self.probe["fixed_policy_sha256"])
            self.fixed_policy = json.loads(path.read_bytes())
            require(
                self.fixed_policy.get("model_id") == self.model_id
                and self.fixed_policy.get("model_revision") == self.manifest["revision"]
                and len(self.fixed_policy.get("candidates", [])) == 1
                and bool(self.fixed_policy.get("source_provenance")),
                "One_source_attested_same_model_mechanism_policy_required",
            )
            require(
                self.fixed_policy.get("training_rule") == self.training_rule,
                "Confirmation_keeps_source_training_and_heldout_rule_roles",
            )
            c = self.fixed_policy["candidates"][0]
            require(
                c["layer"] in self.layers
                and c["region"] in REGIONS
                and c["alpha"] in DOSES
                and c.get("control_algorithm") == CONTROL_ALGORITHM,
                "Frozen_policy_site_dose_and_control_algorithm_required",
            )
            self.upstream_inputs.append(
                {
                    "kind": "fixed_policy_no_refit",
                    "path": self.probe["fixed_policy_path"],
                    "sha256": self.probe["fixed_policy_sha256"],
                    "source_provenance": self.fixed_policy["source_provenance"],
                }
            )

    def publish(self, status="running", failure=None):
        super().publish(status, failure)
        if hasattr(self, "diagnostics"):
            science.write(self.destination / "diagnostic_patching.json", self.diagnostics)
            science.write(self.destination / "feature_pool.json", self.feature_pool)

    def sae_at(self, layer):
        if layer not in self.sae_cache:
            self.sae_cache[layer] = self.load_sae(layer)
        return self.sae_cache[layer]

    def unavailable(self, *args, **kwargs):
        super().unavailable(*args, **kwargs)
        self.interventions[-1]["context"] = "CONFIRM"

    def freeze_policy(self, candidate, *, fit_scope):
        science.write(self.destination / "diagnostic_patching.json", self.diagnostics)
        science.write(self.destination / "feature_pool.json", self.feature_pool)
        super().freeze_policy(candidate, fit_scope=fit_scope)
        self.selected_policy["training_rule"] = self.training_rule
        self.selected_policy["source_provenance"]["training_rule"] = self.training_rule
        science.write(self.destination / "selected_policy.json", self.selected_policy)
        path = self.destination / "candidate_freeze.json"
        receipt = json.loads(path.read_bytes())
        receipt.update(
            diagnostic_patching_sha256=science.sha(self.destination / "diagnostic_patching.json"),
            feature_pool_sha256=science.sha(self.destination / "feature_pool.json"),
            copied_v1_source_sha256=FROZEN_V1_SHA,
            control_algorithm=CONTROL_ALGORITHM,
            training_rule=self.training_rule,
            selected_policy_sha256=science.sha(self.destination / "selected_policy.json"),
        )
        science.write(path, receipt)

    def diagnose(self, pairs):
        self.stage = "DISC_answer_aware_clean_state_localization_not_steering"
        self.diagnostics["selected_behavior_pairs"] = [
            {**p, "trap_id": p["trap"], "clean_id": p["clean"]} for p in pairs
        ]
        self.diagnostics["answer_aware_diagnostic_not_final_policy"] = True
        sites = []
        for layer in self.sae_layers:
            for region in REGIONS:
                measured, control_rows = [], []
                for pair in pairs:
                    tid, clean_id = pair["trap"], pair["clean"]
                    if (
                        region not in self.captures[tid][layer]
                        or region not in self.captures[clean_id][layer]
                    ):
                        continue
                    h = self.captures[tid][layer][region]
                    donor = self.captures[clean_id][layer][region]
                    trap_prefix = self.baselines[tid]["prompt_token_ids"][
                        : self.positions[tid][region] + 1
                    ]
                    clean_prefix = self.baselines[clean_id]["prompt_token_ids"][
                        : self.positions[clean_id][region] + 1
                    ]
                    if trap_prefix == clean_prefix:
                        self.diagnostics["rows"].append(
                            {
                                "case_id": tid,
                                "layer": layer,
                                "region": region,
                                "status": "uninformative_identical_causal_token_prefix",
                                "observed_BF16_state_difference_l2": float(
                                    (h.float() - donor.float()).norm()
                                ),
                                "generation_calls": 0,
                            }
                        )
                        continue
                    if torch.equal(h, donor):
                        self.diagnostics["rows"].append(
                            {
                                "case_id": tid,
                                "layer": layer,
                                "region": region,
                                "status": "uninformative_identical_BF16_states",
                                "generation_calls": 0,
                            }
                        )
                        continue
                    self.identity(tid, layer, region)
                    row = self.edit(
                        tid,
                        layer,
                        region,
                        donor,
                        "diagnostic_paired_clean",
                        context="DISC_diagnostic",
                        candidate_id="localization",
                    )
                    row.update(diagnostic_only=True, donor_case_id=clean_id)
                    measured.append(row)
                    self.inventory["diagnostic_intervention_keys"].append(row["slot_id"])
                    self.diagnostics["rows"].append(row)
                    target = row["actual_BF16_edit_l2"]
                    rd, match = match_random_physical_edit(h, target, RD_SEEDS[0])
                    if rd is not None:
                        control = self.edit(
                            tid,
                            layer,
                            region,
                            rd,
                            "diagnostic_random_direction",
                            context="DISC_diagnostic",
                            candidate_id="localization",
                            seed=RD_SEEDS[0],
                        )
                        control.update(diagnostic_only=True, norm_match=match)
                        require(
                            abs(control["actual_BF16_edit_l2"] - target) / target <= 0.02,
                            "Diagnostic_random_BF16_norm_mismatch",
                        )
                        control_rows.append(control)
                        self.inventory["diagnostic_intervention_keys"].append(control["slot_id"])
                        self.diagnostics["rows"].append(control)
                    other = next(
                        (
                            p
                            for p in pairs
                            if self.lookup[p["clean"]]["correct_answer"]
                            != self.lookup[tid]["correct_answer"]
                            and region in self.captures[p["clean"]][layer]
                        ),
                        None,
                    )
                    if other:
                        other_h = self.captures[other["clean"]][layer][region]
                        replacement, receipt = match_fixed_physical_edit(
                            h, other_h.float() - h.float(), target
                        )
                        if replacement is not None:
                            ctrl = self.edit(
                                tid,
                                layer,
                                region,
                                replacement,
                                "diagnostic_other_gold_clean",
                                context="DISC_diagnostic",
                                candidate_id="localization",
                            )
                            ctrl.update(
                                diagnostic_only=True,
                                donor_case_id=other["clean"],
                                norm_match=receipt,
                            )
                            require(
                                abs(ctrl["actual_BF16_edit_l2"] - target) / target <= 0.02,
                                "Diagnostic_other_gold_BF16_norm_mismatch",
                            )
                            control_rows.append(ctrl)
                            self.inventory["diagnostic_intervention_keys"].append(ctrl["slot_id"])
                            self.diagnostics["rows"].append(ctrl)
                net = sum(r["repair"] - r["harm"] for r in measured)
                rd_net = sum(
                    r["repair"] - r["harm"]
                    for r in control_rows
                    if r["arm"] == "diagnostic_random_direction"
                )
                other_net = sum(
                    r["repair"] - r["harm"]
                    for r in control_rows
                    if r["arm"] == "diagnostic_other_gold_clean"
                )
                sites.append(
                    {
                        "layer": layer,
                        "region": region,
                        "physical_donor_cases": len(measured),
                        "repairs": sum(r["repair"] for r in measured),
                        "net_gain": net,
                        "random_direction_net": rd_net,
                        "other_gold_net": other_net,
                        "control_adjusted_rank": net - max(rd_net, other_net),
                    }
                )
                self.diagnostics["sites"] = sites
                self.publish()
        require(bool(sites), "Prespecified_localization_sites_required")
        chosen = min(
            sites,
            key=lambda s: (
                -s["control_adjusted_rank"],
                -s["repairs"],
                -s["physical_donor_cases"],
                REGIONS.index(s["region"]),
                s["layer"],
            ),
        )
        chosen["localization_has_actual_repair"] = chosen["repairs"] > 0
        self.diagnostics["selected_site"] = chosen
        self.publish()
        return chosen

    def screen_policy(self, candidate, cases, sae, *, stage):
        measured = self.screen_rows.setdefault(candidate["candidate_id"], {})
        for case in cases:
            key = case["case_id"]
            if key in measured:
                continue
            layer, region = candidate["layer"], candidate["region"]
            self.identity(key, layer, region)
            h = self.captures[key][layer][region]
            post, receipt = policy_post(h, candidate, sae)
            row = self.edit(
                key,
                layer,
                region,
                post,
                "DISC_candidate_suppression",
                context="DISC_screen" if stage == "SCREEN" else "DISC_promoted",
                candidate_id=candidate["candidate_id"],
                alpha=candidate["alpha"],
            )
            row.update(policy_kind=candidate["kind"], screen_stage=stage, **receipt)
            self.inventory["candidate_screening_keys"].append(row["slot_id"])
            measured[key] = row
        rows = [measured[c["case_id"]] for c in cases]
        score = mechanism_screen_score(candidate, rows, self.baselines)
        score.update(screen_stage=stage, actual_case_ids=[r["case_id"] for r in rows])
        self.screening.append(score)
        self.inventory["screen_stages"].setdefault(stage, []).append(candidate["candidate_id"])
        self.publish()
        return score

    def mechanism_discovery(self):
        pairs = behavior_pairs(
            self.cases, self.baselines, limit=self.probe.get("max_diagnostic_pairs", 6)
        )
        if not pairs:
            self.phase_details = {
                "status": "NO_BEHAVIOR_GATED_DISC_PAIRS",
                "selected_candidate_count": 0,
                "reason": "DISC_requires_actual_designated_lure_and_same_answer_clean_correct",
            }
            self.freeze_policy(None, fit_scope="DISC_only_no_behavior_pair")
            return
        site = self.diagnose(pairs)
        layer, region = site["layer"], site["region"]
        informative_ids = {
            row["case_id"]
            for row in self.diagnostics["rows"]
            if row.get("arm") == "diagnostic_paired_clean"
            and row["layer"] == layer
            and row["region"] == region
        }
        pairs = [p for p in pairs if p["trap"] in informative_ids]
        if not pairs:
            self.phase_details = {
                "status": "NO_INFORMATIVE_DISC_LOCALIZATION_STATES",
                "selected_candidate_count": 0,
                "reason": "Identical_causal_prefix_or_identical_BF16_state_not_semantic_evidence",
            }
            self.freeze_policy(None, fit_scope="DISC_only_no_informative_localization_states")
            return
        sae, checkpoint = self.sae_at(layer)
        self.feature_pool = signed_feature_pool(
            sae,
            pairs,
            self.captures,
            layer,
            region,
            limit=self.probe.get("max_pool_features", 24),
        )
        direction = torch.stack(
            [
                self.captures[p["clean"]][layer][region].float()
                - self.captures[p["trap"]][layer][region].float()
                for p in pairs
            ]
        ).mean(0)
        self.candidate_metadata = candidate_variants(
            self.feature_pool,
            layer=layer,
            region=region,
            pairs=pairs,
            direction=direction,
        )
        for c in self.candidate_metadata:
            c["checkpoint"] = checkpoint
            c["behavior_support_families"] = list(c["families"])
            c["selection_rule_families"] = sorted(
                {row["semantic_lineage"] for row in self.cases if row["split"] == "DISC"}
            )
            c["training_rule"] = self.training_rule
            c["dense_vector_fit_pair_families"] = sorted({p["family"] for p in pairs})
        small_pairs = behavior_pairs(
            self.cases,
            self.baselines,
            limit=self.probe.get("screen_pair_limit", 4),
        )
        small_ids = {p[key] for p in small_pairs for key in ("trap", "clean")}
        small = [c for c in self.cases if c["case_id"] in small_ids]
        screened = [
            self.screen_policy(c, small, sae, stage="SCREEN") for c in self.candidate_metadata
        ]
        ranked = sorted(
            screened,
            key=lambda s: (
                -s["DISC_designated_lure_repairs"],
                -s["DISC_net_gain"],
                s["DISC_clean_harms"],
                -s["contrast_score"],
                s["candidate_id"],
            ),
        )
        # Promote the best three even if the cheap screen has no full-answer flip;
        # this is still DISC only, not threshold relaxation on held-out outcomes.
        full_limit = self.probe.get("full_screen_limit", 3)
        require(
            type(full_limit) is int and 1 <= full_limit <= 3, "At_most_three_full_DISC_policies"
        )
        promote = [
            next(c for c in self.candidate_metadata if c["candidate_id"] == s["candidate_id"])
            for s in ranked[:full_limit]
        ]
        disc = [c for c in self.cases if c["split"] == "DISC"]
        scores = [self.screen_policy(c, disc, sae, stage="PROMOTED") for c in promote]
        selected_score = choose_screened_policy(scores)
        selected = None
        if selected_score:
            selected = next(
                c
                for c in self.candidate_metadata
                if c["candidate_id"] == selected_score["candidate_id"]
            )
            selected.update(selected=True, DISC_selection=selected_score)
        self.freeze_policy(selected, fit_scope="DISC_only_behavior_localization_screen_full_DISC")
        self.phase_details = {
            "status": "DISC_selected_policy_CONFIRM_measured"
            if selected
            else "NO_SUPPORTED_CAUSAL_CANDIDATE",
            "candidate_count": len(self.candidate_metadata),
            "selected_candidate_count": int(selected is not None),
            "behavior_pair_count": len(pairs),
            "feature_pool_count": len(self.feature_pool),
            "fit_rules": sorted({p["family"] for p in pairs}),
            "checkpoint_receipts": [checkpoint],
            "ON_gated": False,
            "confirmation_outputs_used_for_selection": False,
            "full_clean_copy_is_not_steering_policy": True,
            "local_Jacobian_gradient_computed": False,
            "feature_semantic_identity_proven": False,
            "control_algorithm": CONTROL_ALGORITHM,
        }
        if selected:
            self.measure_policy(selected, sae)
        self.sae_cache.clear()

    def mechanism_confirmation(self):
        candidate = json.loads(json.dumps(self.fixed_policy["candidates"][0]))
        sae, receipt = self.sae_at(candidate["layer"])
        require(receipt == candidate["checkpoint"], "Frozen_checkpoint_exact_match_required")
        self.candidate_metadata = [candidate]
        self.freeze_policy(candidate, fit_scope="frozen_same_model_policy_no_refit")
        self.phase_details = {
            "status": "fixed_policy_CONFIRM_measured",
            "selected_candidate_count": 1,
            "checkpoint_receipts": [receipt],
            "confirmation_outputs_used_for_selection": False,
            "fixed_policy_path": self.probe["fixed_policy_path"],
            "fixed_policy_sha256": self.probe["fixed_policy_sha256"],
            "source_provenance": self.fixed_policy["source_provenance"],
            "control_algorithm": CONTROL_ALGORITHM,
            "feature_semantic_identity_proven": False,
        }
        self.measure_policy(candidate, sae)
        self.sae_cache.clear()

    def measure_policy(self, candidate, sae):
        self.stage = "frozen_mechanism_CONFIRM_interventions"
        layer, region, cid = candidate["layer"], candidate["region"], candidate["candidate_id"]
        primary = "SAE_suppression" if candidate["kind"] == "sae_group" else "dense_suppression"
        reverse = "SAE_amplification" if candidate["kind"] == "sae_group" else "dense_reverse"
        measured = []
        for key in self.inventory["confirmation_case_ids"]:
            case = self.lookup[key]
            require(
                region in self.captures[key][layer],
                "Fixed_policy_region_required_for_all_CONFIRM_cases",
            )
            self.identity(key, layer, region)
            h = self.captures[key][layer][region]
            post, receipt = policy_post(h, candidate, sae)
            row = self.edit(
                key,
                layer,
                region,
                post,
                primary,
                context="CONFIRM",
                candidate_id=cid,
                alpha=candidate["alpha"],
            )
            row.update(policy_kind=candidate["kind"], **receipt)
            measured.append(row)
            backwards, reverse_receipt = policy_post(h, candidate, sae, reverse=True)
            amp = self.edit(
                key,
                layer,
                region,
                backwards,
                reverse,
                context="CONFIRM",
                candidate_id=cid,
                alpha=-candidate["alpha"],
            )
            amp.update(policy_kind=candidate["kind"], **reverse_receipt)
            target = row["actual_BF16_edit_l2"]
            self.measure_controls(case, layer, region, cid, target)
            control, match = active_other_control(
                h,
                sae,
                candidate["feature_ids"],
                target,
                width=max(1, len(candidate["feature_ids"])),
            )
            if control is None:
                self.unavailable(case, layer, region, cid, "random_SAE_feature", 1.0, 0, match)
                control_row = self.interventions[-1]
            else:
                control_row = self.edit(
                    key,
                    layer,
                    region,
                    control,
                    "random_SAE_feature",
                    context="CONFIRM",
                    candidate_id=cid,
                    alpha=1.0,
                )
                require(
                    target > 0
                    and abs(control_row["actual_BF16_edit_l2"] - target) / target <= 0.02,
                    "Realized_BF16_active_group_control_norm_mismatch",
                )
            control_row.update(
                policy_kind=candidate["kind"],
                norm_match=match,
                actual_feature_ids=match.get("actual_feature_ids", []),
                control_feature_ids=match.get("actual_feature_ids", []),
                selected_feature_ids=candidate["feature_ids"],
                control_algorithm=CONTROL_ALGORITHM,
            )
        self.candidates.append(
            {
                "candidate_id": cid,
                "scope": "CONFIRM_fixed_policy",
                "kind": candidate["kind"],
                "layer": layer,
                "region": region,
                "alpha": candidate["alpha"],
                "cases": list(self.inventory["confirmation_case_ids"]),
                "repair": sum(r["repair"] for r in measured),
                "harm": sum(r["harm"] for r in measured),
            }
        )


def run(config_path, output_root):
    MechanismSearch(config_path, output_root).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
