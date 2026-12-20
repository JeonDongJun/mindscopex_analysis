"""Propose/audit one immutable head-only precision bridge; default writes nothing."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.sae_precision_bridge import (  # noqa: E402
    ARMS,
    LIMIT,
    MODEL,
    NAME,
    PHASES,
    POLICY,
    ROLE,
    planned_attempts,
    summarize_bridge,
    tensor_digest,
    validate_inputs,
)
from experiments.jobs.sae_type_intervention import adaptive_feature_edit  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    json_bytes,
    save_fixed,
    verified_payloads,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    append_only,
    remote_config,
    render_toml,
)
from scripts.append_greedy_hagendorff_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    SOURCE55,
    STATE_PATH,
    run_directory,
)
from scripts.append_greedy_output_sensitivity_20261006 import (  # noqa: E402
    SOURCE_RUN,
    frozen_source,
)
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

ASSET_PATH = "experiments/assets/greedy_20261006_precision_bridge_cases.json"
ANCHOR_PATH = "experiments/assets/greedy_20261006_precision_bridge_anchors.pt"
CONFIG_PATH = "experiments/configs/" + NAME + ".toml"
REQUIRED = (
    "config_snapshot.json", "original_cohort.json", "provenance_validation.json",
    "frozen_anchor_receipt.json", "runtime.json", "baselines.json", "responses.json",
    "response_ledger.json", "attempt_ledger.json", "phase_weight_snapshots.json",
    "prompt_token_ids.json", "summary.json", "progress.json", "artifact_manifest.json",
)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_frozen_anchor_bytes(root, recomputed):
    """Retain original bytes only for identical tensor/format members.

    Torch's serialization_id can differ across operating systems. It is not a
    model coordinate. Never alter source tensors, the original byte receipt, or
    any numerical audit guard to accommodate that transport-only difference.
    """
    root = Path(root)
    path = root / ANCHOR_PATH
    if not path.exists():
        return recomputed
    frozen = path.read_bytes()
    if frozen == recomputed:
        return frozen
    asset_path = root / ASSET_PATH
    if (not asset_path.is_file()
            or json.loads(asset_path.read_bytes()).get("anchor_sha256") != sha256(frozen)):
        raise ValueError("Canonical frozen anchor requires its original exact byte receipt")
    left = torch.load(io.BytesIO(frozen), map_location="cpu", weights_only=True)
    right = torch.load(io.BytesIO(recomputed), map_location="cpu", weights_only=True)
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("Canonical anchor inventory changed")
    if set(left) != {"states", "deltas"} or set(right) != {"states", "deltas"}:
        raise ValueError("Canonical anchor inventory changed")
    for section in ("states", "deltas"):
        if (not isinstance(left[section], dict) or not isinstance(right[section], dict)
                or not left[section] or set(left[section]) != set(right[section])):
            raise ValueError("Canonical anchor case inventory changed")
        for key, expected in right[section].items():
            value = left[section][key]
            if (not isinstance(value, torch.Tensor) or not isinstance(expected, torch.Tensor)
                    or value.dtype != expected.dtype or value.shape != expected.shape
                    or value.layout != expected.layout or not torch.equal(value, expected)
                    or tensor_digest(value) != tensor_digest(expected)):
                raise ValueError("Canonical anchor scientific coordinates changed")
    with zipfile.ZipFile(io.BytesIO(frozen)) as old, zipfile.ZipFile(io.BytesIO(recomputed)) as new:
        names = old.namelist()
        if (len(names) != len(set(names)) or set(names) != set(new.namelist())
                or len(names) != len(new.namelist()) or old.testzip() is not None
                or new.testzip() is not None or "archive/.data/serialization_id" not in names):
            raise ValueError("Canonical anchor serialization structure changed")
        for name in names:
            if name != "archive/.data/serialization_id" and old.read(name) != new.read(name):
                raise ValueError("Only Torch serialization_id may differ across platforms")
    return frozen


def archived_tensors(run, names, manifest):
    values, hashes = {}, {}
    files = {item["name"]: item for item in manifest["files"]}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        for name in names:
            raw = (run / "artifacts" / name).read_bytes()
            item = files.get(name, {})
            if (archive.namelist().count(name) != 1 or archive.read(name) != raw
                    or item.get("sha256") != sha256(raw)
                    or type(item.get("size")) is not int or item["size"] != len(raw)):
                raise ValueError("Frozen source tensor archive/remote hash receipt changed")
            hashes[name] = sha256(raw)
            values[name] = torch.load(run / "artifacts" / name,
                                      map_location="cpu", weights_only=True)
    return values, hashes


def source_inputs(root, plan, state):
    root = Path(root).resolve()
    entry = next((item for item in plan["jobs"] if item["id"] == SOURCE55), None)
    prior = state.get("jobs", {}).get(SOURCE55, {})
    run = (root / SOURCE_RUN).resolve()
    stored_path = run_directory(root, prior.get("run_dir"))
    if (entry is None or prior.get("status") != "succeeded"
            or prior.get("fingerprint") != fingerprint(entry)
            or prior.get("config") != entry["config"] or stored_path != run
            or (run / "config.toml").read_bytes() != (root / entry["config"]).read_bytes()):
        raise ValueError("The exact completed matched-main source must remain immutable")
    source = frozen_source(root)
    values, _, receipt = verified_payloads(run, (
        "baselines.json", "responses.json", "sparse_activations.json",
        "prompt_token_ids.json", "artifact_manifest.json"))
    tensors, tensor_hashes = archived_tensors(run, (
        "states.pt", "decoder_directions.pt", "edit_deltas.pt"), values["artifact_manifest.json"])
    members = [m["feature_id"] for m in source["bank"]["selections"]["cat24"]["members"]]
    anchors, cases = {"states": {}, "deltas": {}}, []
    for frozen in source["cases"]:
        cid = frozen["case_id"]
        h0 = tensors["states.pt"][cid]
        delta = tensors["edit_deltas.pt"].get(f"cat24:{cid}:1.0")
        if (not isinstance(h0, torch.Tensor) or h0.dtype != torch.bfloat16
                or h0.shape != (5120,) or not bool(torch.isfinite(h0).all())
                or not isinstance(delta, torch.Tensor) or delta.dtype != torch.float32
                or delta.shape != (5120,) or not bool(torch.isfinite(delta).all())
                or not torch.equal(h0.float(), torch.tensor(frozen["source_residual"]))):
            raise ValueError("Source h0/actual delta must be exact BF16/FP32 5120 coordinates")
        own = {int(fid): value for fid, value in values["sparse_activations.json"][cid].items()}
        recomputed, active = adaptive_feature_edit(
            h0, own, tensors["decoder_directions.pt"], members, 1.0)
        matches = [row for row in values["responses.json"] if row["case_id"] == cid
                   and row["source_type"] == "cat24" and row["arm"] == "suppress"
                   and row["fraction"] == 1.0]
        if len(matches) != 1:
            raise ValueError("The source requires one exact physical alpha1 cat24 arm per case")
        row = matches[0]
        replacement = (h0.float() + delta).to(torch.bfloat16)
        if (not torch.equal(recomputed, replacement)
                or not torch.equal(recomputed.float() - h0.float(), delta)
                or row["active_features"] != active or row["active_feature_count"] != len(active)
                or row["edit_l2"] != float(delta.norm())
                or row["valid_complete_answer"] is not True or row["hit_max_tokens"] is not False
                or row["thinking_protocol_ok"] is not True or row["reasoning_tokens"] != 0
                or not strict_numeric_output(row["raw_text"])
                or row["answer_label"] != "correct"
                or strict_numeric_label(row["raw_text"], frozen["correct_answer"],
                                        frozen["lure_answer"]) != "correct"):
            raise ValueError("Source physical edit/own-positive/correction receipt changed")
        anchors["states"][cid] = h0.clone().contiguous()
        anchors["deltas"][cid] = delta.clone().contiguous()
        cases.append({key: copy.deepcopy(value) for key, value in frozen.items()
                      if key != "source_residual"})
        cases[-1].update(source_fixed_raw_text=row["raw_text"], h0_sha256=tensor_digest(h0),
                         actual_delta_sha256=tensor_digest(delta),
                         replacement_sha256=tensor_digest(replacement),
                         source_active_feature_count=len(active),
                         source_actual_edit_l2=row["edit_l2"])
    stream = io.BytesIO()
    torch.save(anchors, stream)
    raw_anchor = canonical_frozen_anchor_bytes(root, stream.getvalue())
    asset = {"schema_version": 1, "evaluation_role": ROLE, "cases": cases, "pairs": [],
             "feature_selection_allowed": False, "automatic_sae_discovery_gate_allowed": False,
             "feature_reranking_allowed": False, "independent_generalization": False,
             "source_system_prompt": SYSTEM, "phases": list(PHASES), "arms": list(ARMS),
             "selection": source["bank"]["selections"]["cat24"],
             "anchor_sha256": sha256(raw_anchor), "source_provenance": {
                 "source_job_id": SOURCE55, "source_job_fingerprint": prior["fingerprint"],
                 "source_run_directory": SOURCE_RUN,
                 "source_config_sha256": source["config_sha256"],
                 "source_archive_sha256": receipt["archive_sha256"],
                 "source_submitted_archive_sha256": sha256((run / "source.zip").read_bytes()),
                 "source_collection_receipt_sha256": sha256(
                     (run / "collection_receipt.json").read_bytes()),
                 "source_file_sha256": {**source["source_file_sha256"], **tensor_hashes},
                 "source_decoder_sha256": source["decoder_sha256"],
                 "source_output_head_weight_hash_recorded": False}, "interpretation_limit": LIMIT}
    return asset, raw_anchor


def build_inputs(root, plan, state):
    asset, raw_anchor = source_inputs(root, plan, state)
    files = {ASSET_PATH: json_bytes(asset), ANCHOR_PATH: raw_anchor}
    config = {
        "run": {"name": NAME, "job": "sae_precision_bridge"},
        "model": {"id": MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {"system_prompt": SYSTEM, "seeds": [42], "do_sample": False,
                       "num_beams": 1, "max_new_tokens": 64},
        "probe": {"cohort_path": ASSET_PATH, "evaluation_role": ROLE,
                  "feature_selection_allowed": False},
        "precision_bridge": {"anchor_path": ANCHOR_PATH, "anchor_sha256": sha256(raw_anchor),
                             "phases": list(PHASES), "head_only": True,
                             "same_saved_physical_replacement": True, "SAE_reencoding": False},
        "provenance": {"cohort_path": ASSET_PATH, "cohort_sha256": sha256(files[ASSET_PATH]),
                       "evaluation_role": ROLE, "source_run_directory": SOURCE_RUN,
                       "source_archive_sha256": asset["source_provenance"]["source_archive_sha256"],
                       "feature_selection_allowed": False, "independent_generalization": False},
        **remote_config(),
    }
    validate_inputs(config, asset, torch.load(io.BytesIO(raw_anchor),
                                            map_location="cpu", weights_only=True))
    files[CONFIG_PATH] = render_toml(config).encode()
    entry = job(NAME, CONFIG_PATH, LIMIT, timeout=1800, dependencies=[SOURCE55])
    entry.update(evaluation_role=ROLE, expected_cases=4, expected_free_generation_attempts=36,
                 expected_baselines=12, expected_interventions=24, feature_selection_allowed=False,
                 precision_phases=list(PHASES), independent_generalization=False,
                 analysis=[{"argv": ["{python}",
                                     "scripts/append_greedy_precision_bridge_20261006.py",
                                     "--analyze-run", "{run_dir}"], "timeout_seconds": 180}])
    return files, [entry]


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Precision audit requires an existing repository run")
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / STATE_PATH).read_bytes())
    files, _ = build_inputs(root, plan, state)
    if (run / "config.toml").read_bytes() != files[CONFIG_PATH]:
        raise ValueError("The submitted precision bridge differs from its source-only recipe")
    config = tomllib.loads(files[CONFIG_PATH].decode())
    validate_provenance_assets(config, root)
    for relative, raw in files.items():
        if (root / relative).read_bytes() != raw:
            raise ValueError("Immutable precision bridge asset/config changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for relative, raw in files.items():
            if archive.namelist().count(relative) != 1 or archive.read(relative) != raw:
                raise ValueError("Actual uploaded precision bridge input/config differs")
    values, _, receipt = verified_payloads(run, REQUIRED)
    asset = json.loads(files[ASSET_PATH])
    if (values["config_snapshot.json"] != config or values["original_cohort.json"] != asset
            or values["frozen_anchor_receipt.json"] != {
                "path": ANCHOR_PATH, "sha256": sha256(files[ANCHOR_PATH]), "no_SAE_encoding": True}
            or values["runtime.json"].get("effective_generation_policy") != POLICY):
        raise ValueError("Actual precision metadata differs from the fixed protocol")
    manifest = values["artifact_manifest.json"]
    if (manifest.get("run_name") != NAME or manifest.get("job") != "sae_precision_bridge"
            or type(manifest.get("job_returncode")) is not int
            or manifest["job_returncode"] != 0):
        raise ValueError("Precision artifact job identity/returncode changed")
    tensors, _ = archived_tensors(run, ("captured_states.pt", "applied_states.pt"), manifest)
    captured = tensors["captured_states.pt"]
    applied = tensors["applied_states.pt"]
    anchors = torch.load(io.BytesIO(files[ANCHOR_PATH]), weights_only=True, map_location="cpu")
    replacements = validate_inputs(config, asset, anchors)
    originals = {c["case_id"]: c for c in asset["cases"]}
    rows = values["response_ledger.json"]
    runtime, summary = values["runtime.json"], values["summary.json"]
    if (runtime.get("evaluation_role") != ROLE
            or json_bytes(runtime.get("effective_generation_policy")) != json_bytes(POLICY)
            or type(summary.get("technical_completed")) is not bool
            or type(runtime.get("restoration", {}).get("passed")) is not bool):
        raise ValueError("Precision runtime/conclusion flags must be explicit protocol values")
    if rows or runtime.get("status") == "loaded":
        if (runtime.get("status") != "loaded" or runtime.get("model_id") != MODEL
                or type(runtime.get("layer_zero_based")) is not int
                or runtime["layer_zero_based"] != 55 or runtime.get("model_training") is not False
                or runtime.get("head_path") != "lm_head"
                or runtime.get("frozen_anchor_sha256") != sha256(files[ANCHOR_PATH])
                or runtime.get("source_output_head_weight_hash_recorded") is not False):
            raise ValueError("Actual resident model/head/frozen-anchor receipt changed")
    expected = {(r["phase"], r["case_id"], r["arm"]) for r in planned_attempts()}
    seen, source_exact = set(), True
    for row in rows:
        key = row["phase"], row["case_id"], row["arm"]
        if key not in expected or key in seen:
            raise ValueError("Unknown/duplicate free-generation precision bridge attempt")
        seen.add(key)
        case, h0 = originals[key[1]], anchors["states"][key[1]]
        capture_key = ":".join(key)
        current = captured.get(capture_key)
        if (not isinstance(current, torch.Tensor) or not current.is_floating_point()
                or current.shape != (5120,) or not bool(torch.isfinite(current).all())):
            raise ValueError("Completed precision attempt lacks its actual captured h0")
        exact = current.dtype == torch.bfloat16 and torch.equal(current, h0)
        post = applied.get(capture_key)
        if (not isinstance(post, torch.Tensor) or not post.is_floating_point()
                or post.shape != (5120,) or not bool(torch.isfinite(post).all())):
            raise ValueError("Completed precision attempt lacks actual applied post-hook state")
        expected_post = replacements[key[1]] if key[2] == "fixed_alpha1" else h0
        applied_exact = post.dtype == torch.bfloat16 and torch.equal(post, expected_post)
        observed_delta = post.float() - current.float()
        source_exact = source_exact and exact and applied_exact
        valid = (strict_numeric_output(row["raw_text"]) and not row["hit_max_tokens"]
                 and row["thinking_protocol_ok"] and row["reasoning_tokens"] == 0)
        logits = row["first_token_logits"]
        if (row.get("evaluation_role") != ROLE or row.get("known_development") is not True
                or json_bytes(row.get("effective_generation_policy")) != json_bytes(POLICY)
                or row.get("model_id") != MODEL or row.get("seed") != 42
                or type(row.get("seed")) is not int or row.get("enable_thinking") is not False
                or row.get("prompt") != case["prompt"]
                or row.get("condition") != case["condition"]
                or row.get("correct_answer") != case["correct_answer"]
                or row.get("lure_answer") != case["lure_answer"]
                or type(row.get("generation_attempts")) is not int
                or row["generation_attempts"] != 1
                or type(row.get("output_tokens")) is not int or not 0 <= row["output_tokens"] <= 64
                or type(row.get("hit_max_tokens")) is not bool
                or type(row.get("thinking_protocol_ok")) is not bool
                or type(row.get("reasoning_tokens")) is not int or row["reasoning_tokens"] < 0
                or row.get("valid_complete_answer") is not valid
                or row.get("answer_label") != strict_numeric_label(
                    row["raw_text"], case["correct_answer"], case["lure_answer"])
                or row.get("evaluation_label") != (strict_numeric_label(
                    row["raw_text"], case["correct_answer"], case["lure_answer"]) if valid else
                    "truncated" if row["hit_max_tokens"] else "invalid")
                or row.get("source_h0_bit_exact") is not exact
                or row.get("h0_sha256") != tensor_digest(current)
                or row.get("source_h0_max_abs_difference") != float((
                    current.float() - h0.float()).abs().max())
                or type(row.get("prefill_capture_count")) is not int
                or row["prefill_capture_count"] != 1
                or type(row.get("applied_prefill_capture_count")) is not int
                or row["applied_prefill_capture_count"] != 1
                or row.get("applied_state_bit_exact") is not applied_exact
                or row.get("observed_post_sha256") != tensor_digest(post)
                or row.get("observed_actual_delta_sha256") != tensor_digest(observed_delta)
                or row.get("observed_edit_l2") != float(observed_delta.norm())
                or values["prompt_token_ids.json"].get(f"{key[0]}:{key[1]}")
                != case["source_prompt_token_ids"]):
            raise ValueError("Completed precision row changed numeric/source identity")
        dtype = "torch.float32" if key[0] == "fp32_head" else "torch.bfloat16"
        if (row.get("head_dtype") != dtype or logits.get("head_logits_dtype") != dtype
                or type(logits.get("capture_count")) is not int or logits["capture_count"] != 1
                or type(logits.get("correct_first_token_id")) is not int
                or type(logits.get("lure_first_token_id")) is not int
                or type(logits.get("global_argmax_token_id")) is not int
                or logits["correct_first_token_id"] < 0 or logits["lure_first_token_id"] < 0
                or logits["global_argmax_token_id"] < 0
                or type(logits.get("global_argmax_tie_count")) is not int
                or logits["global_argmax_tie_count"] < 1
                or any(not isinstance(logits.get(field), (int, float))
                       or isinstance(logits[field], bool) or not math.isfinite(logits[field])
                       for field in ("correct_first_logit", "lure_first_logit", "global_max_logit"))
                or logits.get("target_first_tokens_tied") is not (
                    logits["correct_first_logit"] == logits["lure_first_logit"])
                or logits.get("lure_minus_correct_first_logit") != (
                    logits["lure_first_logit"] - logits["correct_first_logit"])
                or any(type(logits.get(field)) is not bool for field in (
                    "target_first_tokens_tied", "correct_first_is_global_max",
                    "lure_first_is_global_max"))
                or logits["correct_first_logit"] > logits["global_max_logit"]
                or logits["lure_first_logit"] > logits["global_max_logit"]
                or logits["correct_first_is_global_max"] is not (
                    logits["correct_first_logit"] == logits["global_max_logit"])
                or logits["lure_first_is_global_max"] is not (
                    logits["lure_first_logit"] == logits["global_max_logit"])
                or any((logits["global_argmax_token_id"] == logits[field])
                       and not logits[flag] for field, flag in (
                           ("correct_first_token_id", "correct_first_is_global_max"),
                           ("lure_first_token_id", "lure_first_is_global_max")))
                or any(logits[flag] and (logits["global_argmax_token_id"] > logits[field]
                       or logits["global_argmax_tie_count"] == 1
                       and logits["global_argmax_token_id"] != logits[field])
                       for field, flag in (
                           ("correct_first_token_id", "correct_first_is_global_max"),
                           ("lure_first_token_id", "lure_first_is_global_max")))
                or logits["correct_first_is_global_max"]
                and logits["lure_first_is_global_max"]
                and logits["correct_first_token_id"] != logits["lure_first_token_id"]
                and logits["global_argmax_tie_count"] < 2
                or any(values["runtime.json"].get("answer_first_token_ids", {}).get(
                    key[1], {}).get(field) != logits[field] for field in (
                        "correct_first_token_id", "lure_first_token_id"))):
            raise ValueError("First-token head-score/tie/precision receipt is malformed")
        delta = anchors["deltas"][key[1]]
        if (row["fraction"] != (1.0 if key[2] == "fixed_alpha1" else 0.0)
                or row["edit_l2"] != (float(delta.norm()) if key[2] == "fixed_alpha1" else 0.0)
                or row["actual_delta_sha256"] != (
                    case["actual_delta_sha256"] if key[2] == "fixed_alpha1" else None)
                or row["replacement_sha256"] != (
                    tensor_digest(replacements[key[1]]) if key[2] == "fixed_alpha1" else
                    case["h0_sha256"] if key[2] == "identity" else None)):
            raise ValueError("Precision arms changed the saved exact physical replacement")
    attempts = values["attempt_ledger.json"]
    if (len(attempts) != 36 or {(r["phase"], r["case_id"], r["arm"]) for r in attempts}
            != expected or any(r["status"] != ("completed" if (
                r["phase"], r["case_id"], r["arm"]) in seen else "not_run") for r in attempts)
            or set(captured) != {":".join(k) for k in seen}
            or set(applied) != {":".join(k) for k in seen}
            or values["baselines.json"] != [r for r in rows if r["arm"] == "baseline"]
            or values["responses.json"] != [r for r in rows if r["arm"] != "baseline"]):
        raise ValueError("Precision denominator/partial actual-state inventory is inconsistent")
    recomputed = summarize_bridge(rows, asset, technical_completed=summary["technical_completed"],
                                  source_identity=source_exact, restoration=runtime["restoration"])
    if any(summary.get(key) != value or isinstance(value, bool)
           and type(summary.get(key)) is not bool for key, value in recomputed.items()):
        raise ValueError("Precision conclusion differs from complete/replication/restore gates")
    snapshots = values["phase_weight_snapshots.json"]
    if summary["technical_completed"]:
        if (len(snapshots) != 3 or [s["phase"] for s in snapshots] != list(PHASES)
                or {k: v for k, v in snapshots[0].items() if k != "phase"}
                != {k: v for k, v in snapshots[2].items() if k != "phase"}
                or snapshots[1]["non_head_weights_sha256"]
                != snapshots[0]["non_head_weights_sha256"]
                or snapshots[1]["head_weight_as_bf16_sha256"]
                != snapshots[0]["head_weight_sha256"]
                or snapshots[1]["head_bias_as_bf16_sha256"] != snapshots[0]["head_bias_sha256"]
                or runtime["restoration"].get("snapshot")
                != {k: v for k, v in snapshots[0].items() if k != "phase"}
                or len(rows) != 36 or runtime.get("failure") is not None):
            raise ValueError("Completed head-only precision/whole-weight restore receipt changed")
    progress = values["progress.json"]
    if (type(progress.get("completed")) is not int or progress["completed"] != len(rows)
            or type(progress.get("total")) is not int or progress["total"] != 36
            or progress.get("stage") != ("complete" if summary["technical_completed"] else
                                         "technical_failure")):
        raise ValueError("Precision completion/progress denominator changed")
    return {"receipt_verified": True, "evaluation_role": ROLE,
            "source_archive_sha256": asset["source_provenance"]["source_archive_sha256"],
            "archive_sha256": receipt["archive_sha256"], **recomputed}


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    values, _, _ = verified_payloads(Path(run_dir), REQUIRED)
    rows = values["response_ledger.json"]
    result = {"run": NAME, "run_name": NAME,
              "run_dir": str(Path(run_dir).resolve()), "job": "sae_precision_bridge",
              "layer": 55, "status": proof["status"],
              "counts": {"baselines": sum(row["arm"] == "baseline" for row in rows),
                         "interventions": sum(row["arm"] != "baseline" for row in rows),
                         "truncated": sum(row["hit_max_tokens"] for row in rows),
                         "invalid_numeric": sum(not row["valid_complete_answer"] for row in rows)},
              "summary": values["summary.json"], "precision_bridge_audit": proof,
              "groups": [], "signals": {
                  "precision_causal_gate": int(proof["precision_causal_gate"]),
                  "candidate_features": 0},
              "precision_bridge_rows": rows,
              "interpretation_limit": LIMIT}
    atomic_json(Path(run_dir) / "analysis.json", result)
    return {"run": NAME, "status": proof["status"], "signals": result["signals"]}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if plan.get("deadline") != state.get("deadline"):
        raise ValueError("Queue/source deadline changed")
    files, additions = build_inputs(root, plan, state)
    proposed = append_only(plan, additions)
    if apply:
        for relative, raw in files.items():
            save_fixed(root / relative, raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during source-only precision preparation")
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        atomic_json(queue_path, proposed)
    return {"applied": apply, "proposed_files": len(files), "new_jobs": additions,
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(proposed["jobs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit-run", type=Path)
    group.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analysis cannot append the queue")
    value = (audit_run(args.audit_run) if args.audit_run else
             analyze_run(args.analyze_run) if args.analyze_run else
             prepare(args.queue, state_path=args.state, apply=args.apply))
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
