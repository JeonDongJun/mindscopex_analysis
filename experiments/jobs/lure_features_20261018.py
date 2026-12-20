"""Answer-balanced frozen-direction confirmation and structural SAE discovery.

No J-Lens or gradient claim. Historical vectors are added, not projected out.
SAE candidates use DISC structural contrasts without ON/outcome selection; that
does not establish an intuition feature. Actual finite BF16 edits and whole
answer generation, including counterfactual harm, are the causal measurements.
"""

from __future__ import annotations

import argparse
import json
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

JOB = "lure_features_20261018"
PHASES = {"frozen_confirmation", "sae_discovery"}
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
    order = allowed[torch.argsort(score[allowed], descending=True, stable=True)][:2]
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
        if self.phase == "sae_discovery":
            path = checked_asset(
                self.probe["parent_result_path"], self.probe["parent_result_sha256"]
            )
            self.parent = json.loads(path.read_bytes())
            require(
                self.parent.get("complete") is True
                and self.parent.get("job") == JOB
                and self.parent.get("phase") == "frozen_confirmation"
                and self.parent.get("model_id") == self.model_id
                and self.parent.get("dataset_sha256") == self.dataset_sha
                and self.parent.get("FINAL_TEST_opened") is False,
                "Exact_completed_same_cohort_native_parent_required",
            )
            self.upstream_inputs.append(
                {
                    "path": self.probe["parent_result_path"],
                    "sha256": self.probe["parent_result_sha256"],
                    "source_provenance": provenance.get("parent_source_provenance", {}),
                    "source_run_dir": provenance.get("parent_source_run_dir"),
                    "source_archive_sha256": provenance.get("parent_source_archive_sha256"),
                }
            )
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
        if self.phase == "sae_discovery":
            self.inventory["confirmation_case_ids"] = [
                c["case_id"]
                for c in self.cases
                if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
            ]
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

    def frozen_confirmation(self):
        self.stage = "fixed_historical_confirmation"
        digit, ids = digit_one_direction(self.model, self.processor)
        science.write(
            self.destination / "digit1_control.json",
            {
                "digit_token_ids": ids,
                "direction_sha256": tensor_digest(digit.contiguous()),
                "selection": "W_digit1_minus_mean_W_digit2_to9_prespecified_not_gold_selected",
            },
        )
        for entry in self.directions:
            layer = entry["layer"]
            candidate_id = entry.get("candidate_id", f"historical_L{layer}")
            for case in self.cases:
                if case["split"] != "CONFIRM":
                    continue
                cid, region = case["case_id"], "last_prefill"
                h = self.captures[cid][layer][region]
                self.identity(cid, layer, region)
                post = (h.float() + 0.5 * entry["direction"]).to(torch.bfloat16).contiguous()
                row = self.edit(
                    cid,
                    layer,
                    region,
                    post,
                    "fixed_candidate",
                    context="CONFIRM",
                    candidate_id=candidate_id,
                    alpha=0.5,
                )
                target = row["actual_BF16_edit_l2"]
                reverse = (h.float() - 0.5 * entry["direction"]).to(torch.bfloat16).contiguous()
                self.edit(
                    cid,
                    layer,
                    region,
                    reverse,
                    "reverse_candidate",
                    context="CONFIRM",
                    candidate_id=candidate_id,
                    alpha=-0.5,
                )
                self.measure_controls(case, layer, region, candidate_id, target)
                head_post, match = match_fixed_physical_edit(h, digit, target)
                if head_post is None:
                    self.unavailable(
                        case, layer, region, candidate_id, "digit1_head_bias", 1.0, 0, match
                    )
                else:
                    head_row = self.edit(
                        cid,
                        layer,
                        region,
                        head_post,
                        "digit1_head_bias",
                        context="CONFIRM",
                        candidate_id=candidate_id,
                        alpha=1.0,
                    )
                    require(
                        target > 0
                        and abs(head_row["actual_BF16_edit_l2"] - target) / target <= 0.02,
                        "Realized_BF16_digit_control_norm_mismatch",
                    )
                    head_row["norm_match"] = match
        self.phase_details = {
            "status": "frozen_vector_confirmation_measured",
            "vector_addition_not_projection_ablation": True,
            "directions": len(self.directions),
            "feature_bank": False,
        }

    def sae_discovery(self):
        from huggingface_hub import hf_hub_download

        from mindscopex_analysis.qwen_scope import QwenScopeSAE

        self.stage = "DISC_structural_SAE_selection"
        require(
            1 <= len(self.sae_layers) <= 2
            and len(set(self.sae_layers)) == len(self.sae_layers)
            and set(self.sae_layers).issubset(self.layers),
            "Prespecified_SAE_sites_required",
        )
        pairs = structural_pairs(self.cases)
        require(
            len({p["family"] for p in pairs}) >= 2, "Two_distinct_structural_DISC_rules_required"
        )
        resident, candidate_pool, checkpoint_receipts = {}, [], []
        for layer in self.sae_layers:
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
            resident[layer] = sae
            checkpoint_receipts.append(
                {
                    "layer": layer,
                    "repo_id": entry["repo_id"],
                    "revision": entry["revision"],
                    "checkpoint_sha256": entry["lfs_sha256"],
                    "training_match": entry["training_match"],
                }
            )
            for region in ("decisive_premise", "last_prefill"):
                candidate_pool.extend(rank_sae_features(sae, pairs, self.captures, layer, region))
        self.candidate_metadata = sorted(
            candidate_pool, key=lambda c: (-c["score"], c["layer"], c["region"], c["feature_id"])
        )[:2]
        for candidate in self.candidate_metadata:
            candidate["candidate_id"] = (
                f"SAE_L{candidate['layer']}_{candidate['region']}_F{candidate['feature_id']}"
            )
        science.write(self.destination / "sae_checkpoint_receipts.json", checkpoint_receipts)
        science.write(self.destination / "candidate_metadata.json", self.candidate_metadata)
        science.write(
            self.destination / "candidate_freeze.json",
            {
                "phase": self.phase,
                "frozen_at_utc": datetime.now(UTC).isoformat(),
                "candidate_metadata_sha256": science.sha(
                    self.destination / "candidate_metadata.json"
                ),
                "frozen_before_confirmation_intervention_generation": True,
                "confirmation_baselines_inherited_not_used_for_selection": True,
                "fit_scope": "DISC_structural_pairs_not_ON_or_outcome_gated",
                "candidate_count": len(self.candidate_metadata),
            },
        )
        targets = [
            c for c in self.cases if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
        ]
        require(bool(targets), "Prespecified_feature_evaluation_inputs_required")
        self.stage = "frozen_SAE_suppression_amplification"
        for candidate in self.candidate_metadata:
            layer, region = candidate["layer"], candidate["region"]
            sae = resident[layer]
            candidate_id = candidate["candidate_id"]
            measured = []
            for case in targets:
                cid = case["case_id"]
                h = self.captures[cid][layer][region]
                self.identity(cid, layer, region)
                encoded, active = sparse_encoding(sae, h)
                fid = candidate["feature_id"]
                coefficient = encoded[fid].clamp_min(0)
                delta = (sae.W_dec[:, fid] * coefficient).detach().float().cpu()
                post = (h.float() - delta).to(torch.bfloat16).contiguous()
                row = self.edit(
                    cid,
                    layer,
                    region,
                    post,
                    "SAE_suppression",
                    context="CONFIRM",
                    candidate_id=candidate_id,
                    alpha=1.0,
                )
                row.update(
                    feature_id=fid,
                    feature_positive_coefficient=float(coefficient),
                    feature_in_actual_TopK=bool((active == fid).any()),
                )
                measured.append(row)
                amplify = (h.float() + delta).to(torch.bfloat16).contiguous()
                amp_row = self.edit(
                    cid,
                    layer,
                    region,
                    amplify,
                    "SAE_amplification",
                    context="CONFIRM",
                    candidate_id=candidate_id,
                    alpha=-1.0,
                )
                amp_row.update(
                    feature_id=fid,
                    feature_positive_coefficient=float(coefficient),
                    feature_in_actual_TopK=bool((active == fid).any()),
                )
                self.measure_controls(case, layer, region, candidate_id, row["actual_BF16_edit_l2"])
            self.candidates.append(
                {
                    **candidate,
                    "kind": "actual_positive_SAE_feature_ablation",
                    "repair": sum(r["repair"] for r in measured),
                    "harm": sum(r["harm"] for r in measured),
                    "cases": [c["case_id"] for c in targets],
                }
            )
        self.phase_details = {
            "status": "SAE_interventions_measured"
            if self.candidate_metadata
            else "unavailable_no_positive_shared_SAE_candidate",
            "candidate_count": len(self.candidate_metadata),
            "structural_DISC_pairs": len(pairs),
            "fit_rules": sorted({p["family"] for p in pairs}),
            "ON_gated": False,
            "behavior_outcome_gated": False,
            "checkpoint_receipts": checkpoint_receipts,
            "normal_and_counterfactual_evaluation_included": True,
            "random_SAE_feature_control": (
                "not_measured_dense_RD_only_no_equivalent_specificity_claim"
            ),
            "SAE_semantic_feature_identity_proven": False,
            "decisive_premise_same_prefix_is_causal_mask_negative_control": True,
        }
        resident.clear()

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
            # Historical bank is frozen and receipted before any new baseline output.
            self.candidate_metadata = [
                {
                    **{k: v for k, v in e.items() if not torch.is_tensor(v)},
                    "candidate_id": e.get("candidate_id", f"historical_L{e['layer']}"),
                    "direction_sha256": tensor_digest(e["direction"].contiguous()),
                    "direction_shape": list(e["direction"].shape),
                    "direction_l2": float(e["direction"].norm()),
                }
                for e in self.directions
            ]
            science.write(
                self.destination / "candidate_freeze.json",
                {
                    "phase": self.phase,
                    "frozen_at_utc": datetime.now(UTC).isoformat(),
                    "bank_sha256": self.probe["bank_sha256"],
                    "frozen_before_new_confirmation_outputs": True,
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


def run(config_path, output_root):
    LureFeatures(config_path, output_root).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
