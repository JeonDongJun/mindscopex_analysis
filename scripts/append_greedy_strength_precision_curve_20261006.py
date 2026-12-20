"""Propose/audit one frozen strength-by-head-precision DEV curve; default writes zero files."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import re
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
from experiments.jobs.sae_strength_precision_curve import (  # noqa: E402
    AMPLITUDES,
    CASE_IDS,
    EXPECTED,
    LIMIT,
    MODEL,
    NAME,
    PHASES,
    POLICY,
    ROLE,
    SYSTEM,
    planned_attempts,
    summarize_curve,
    tensor_digest,
    typed_equal,
    validate_inputs,
)
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_precision_bridge_20261006 as bridge  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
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
    STATE_PATH,
    run_directory,
)
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

SOURCE_ID = "research_20261006_greedy_l55_precision_bridge_transport_retry"
SOURCE_RUN = "results/runs/20261006-144706_research_20261006_greedy_l55_precision_bridge"
SOURCE_ARCHIVE_SHA256 = "91b72c84643d9d861282fddebcf022cd6b530cdfd1ae9ecd99fc5a8094221022"
ASSET_PATH = "experiments/assets/greedy_20261006_strength_precision_curve_cases.json"
ANCHOR_PATH = "experiments/assets/greedy_20261006_strength_precision_curve_anchors.pt"
CONFIG_PATH = "experiments/configs/" + NAME + ".toml"
REQUIRED = bridge.REQUIRED


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def verify_full_bundle(run, required=REQUIRED):
    """Check every member, not only critical JSON, against remote SHA/CRC and local bytes."""
    values, hashes, receipt = verified_payloads(run, required)
    execution = json.loads((run / "exec_status.json").read_bytes())
    status = json.loads((run / "collection_status.json").read_bytes())
    if (
        type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("done_marker_seen") is not True
        or execution.get("failure_codes") != []
        or status.get("compute_status") != "validated_complete"
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != (run / "artifacts.zip").stat().st_size
    ):
        raise ValueError("Typed complete CLI/FULL receipt is required")
    manifest = values["artifact_manifest.json"]
    names, manifest_files = [], {}
    for item in manifest.get("files", []):
        name = item.get("name")
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in manifest_files
            or type(item.get("size")) is not int
            or item["size"] < 0
            or not isinstance(item.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None
        ):
            raise ValueError("Remote artifact member metadata is malformed or duplicated")
        names.append(name)
        manifest_files[name] = item
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        members = archive.namelist()
        if (
            len(members) != len(set(members))
            or archive.testzip() is not None
            or set(members) != set(names) | {"artifact_manifest.json"}
        ):
            raise ValueError("FULL archive must contain every remote member once, with valid CRC")
        for name in members:
            raw = (run / "artifacts" / name).read_bytes()
            if archive.read(name) != raw:
                raise ValueError("Unpacked artifact differs from its full archive")
            hashes[name] = sha256(raw)
            if name != "artifact_manifest.json":
                item = manifest_files[name]
                if item["sha256"] != hashes[name] or item["size"] != len(raw):
                    raise ValueError("Every remote artifact must match its actual SHA and length")
    if "job.log" not in hashes:
        raise ValueError("Genuine remote job log is required")
    return values, hashes, receipt


def source_inputs(root, plan, state):
    root = Path(root).resolve()
    entry = next((j for j in plan["jobs"] if j["id"] == SOURCE_ID), None)
    prior = state.get("jobs", {}).get(SOURCE_ID, {})
    run = (root / SOURCE_RUN).resolve()
    if (
        entry is None
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entry)
        or prior.get("config") != entry["config"]
        or run_directory(root, prior.get("run_dir")) != run
        or (run / "config.toml").read_bytes() != (root / entry["config"]).read_bytes()
    ):
        raise ValueError("The exact completed transport-retry source must remain frozen")
    source_proof = bridge.audit_run(run, root=root, plan=plan, state=state)
    if (
        source_proof.get("precision_causal_gate") is not True
        or source_proof.get("completed_free_generation_attempts") != 36
    ):
        raise ValueError("The completed source must pass every original precision bridge gate")
    values, hashes, receipt = verify_full_bundle(run)
    manifest = values["artifact_manifest.json"]
    if (
        receipt["archive_sha256"] != SOURCE_ARCHIVE_SHA256
        or manifest.get("run_name") != bridge.NAME
        or manifest.get("job") != "sae_precision_bridge"
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + bridge.NAME
        or values["progress.json"].get("stage") != "complete"
        or type(values["progress.json"].get("completed")) is not int
        or values["progress.json"]["completed"] != 36
        or type(values["progress.json"].get("total")) is not int
        or values["progress.json"]["total"] != 36
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != 12
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 24
    ):
        raise ValueError("Frozen full source archive/computation identity or denominator changed")
    log = (run / "artifacts/job.log").read_text(encoding="utf-8")
    if "JOB_FAILED" in log or not re.search(
        r"^DONE precision bridge: completed_protocol_matched_precision_diagnostic; "
        r"36/36 attempts$",
        log,
        re.MULTILINE,
    ):
        raise ValueError("Genuine successful remote source DONE is missing")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for name in (bridge.CONFIG_PATH, bridge.ASSET_PATH, bridge.ANCHOR_PATH):
            if (
                archive.namelist().count(name) != 1
                or archive.read(name) != (root / name).read_bytes()
            ):
                raise ValueError("Frozen source config/cohort/anchor differs from uploaded bytes")
        raw_anchor = archive.read(bridge.ANCHOR_PATH)
    original = values["original_cohort.json"]
    asset = copy.deepcopy(original)
    asset.update(
        evaluation_role=ROLE,
        amplitudes=list(AMPLITUDES),
        phases=list(PHASES),
        automatic_amplitude_selection=False,
        independent_generalization=False,
        source_weight_snapshots=copy.deepcopy(values["phase_weight_snapshots.json"]),
        source_bf16_replication=[
            {
                "case_id": r["case_id"],
                "arm": r["arm"],
                "raw_text": r["raw_text"],
                "first_token_logits": copy.deepcopy(r["first_token_logits"]),
            }
            for r in values["response_ledger.json"]
            if r["phase"] == "bf16_initial"
        ],
        source_output_head_weight_hash_recorded=True,
        anchor_sha256=sha256(raw_anchor),
        interpretation_limit=LIMIT,
        source_provenance={
            "source_job_id": SOURCE_ID,
            "source_job_fingerprint": prior["fingerprint"],
            "source_run_directory": SOURCE_RUN,
            "source_actual_run_name": bridge.NAME,
            "source_archive_sha256": receipt["archive_sha256"],
            "source_config_sha256": sha256((run / "config.toml").read_bytes()),
            "source_submitted_archive_sha256": sha256((run / "source.zip").read_bytes()),
            "source_collection_receipt_sha256": sha256(
                (run / "collection_receipt.json").read_bytes()
            ),
            "source_file_sha256": hashes,
            "source_head_and_trunk_parameter_hashes_recorded": True,
            "ancestor_source_provenance": original["source_provenance"],
            "zero_tolerance_source_weight_and_input_checks": True,
        },
    )
    return asset, raw_anchor


def build_inputs(root, plan, state):
    asset, raw_anchor = source_inputs(root, plan, state)
    # Key-order changes across processes must never alter an already registered input.
    raw_asset = encoded(asset)
    existing = Path(root) / ASSET_PATH
    if existing.exists():
        raw_existing = existing.read_bytes()
        if not typed_equal(json.loads(raw_existing), asset):
            raise ValueError("Existing frozen curve cohort/proof changed semantically")
        raw_asset = raw_existing
    files = {ASSET_PATH: raw_asset, ANCHOR_PATH: raw_anchor}
    config = {
        "run": {"name": NAME, "job": "sae_strength_precision_curve"},
        "model": {"id": MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {
            "system_prompt": SYSTEM,
            "seeds": [42],
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 64,
        },
        "probe": {
            "cohort_path": ASSET_PATH,
            "evaluation_role": ROLE,
            "feature_selection_allowed": False,
        },
        "strength_precision": {
            "anchor_path": ANCHOR_PATH,
            "anchor_sha256": sha256(raw_anchor),
            "amplitudes": list(AMPLITUDES),
            "phases": list(PHASES),
            "head_only": True,
            "same_saved_physical_replacement": True,
            "SAE_reencoding": False,
            "automatic_amplitude_selection": False,
        },
        "provenance": {
            "cohort_path": ASSET_PATH,
            "cohort_sha256": sha256(raw_asset),
            "evaluation_role": ROLE,
            "source_run_directory": SOURCE_RUN,
            "source_archive_sha256": asset["source_provenance"]["source_archive_sha256"],
            "feature_selection_allowed": False,
            "independent_generalization": False,
        },
        **remote_config(),
    }
    validate_inputs(
        config, asset, torch.load(io.BytesIO(raw_anchor), weights_only=True, map_location="cpu")
    )
    files[CONFIG_PATH] = render_toml(config).encode()
    addition = job(NAME, CONFIG_PATH, LIMIT, timeout=1800, dependencies=[SOURCE_ID])
    addition.update(
        evaluation_role=ROLE,
        min_remaining_seconds=600,
        expected_cases=4,
        expected_free_generation_attempts=EXPECTED,
        expected_baselines=12,
        expected_interventions=88,
        amplitudes=list(AMPLITUDES),
        precision_phases=list(PHASES),
        feature_selection_allowed=False,
        automatic_amplitude_selection=False,
        independent_generalization=False,
        analysis=[
            {
                "argv": [
                    "{python}",
                    "scripts/append_greedy_strength_precision_curve_20261006.py",
                    "--analyze-run",
                    "{run_dir}",
                ],
                "timeout_seconds": 300,
            }
        ],
    )
    return files, [addition]


def checked_logits(logits, expected_ids, head_dtype):
    required = {
        "correct_first_logit",
        "lure_first_logit",
        "lure_minus_correct_first_logit",
        "global_max_logit",
    }
    if (
        not isinstance(logits, dict)
        or any(type(logits.get(k)) is not float or not math.isfinite(logits[k]) for k in required)
        or any(
            type(logits.get(k)) is not int or logits[k] < 0
            for k in ("correct_first_token_id", "lure_first_token_id", "global_argmax_token_id")
        )
        or type(logits.get("global_argmax_tie_count")) is not int
        or logits["global_argmax_tie_count"] < 1
        or type(logits.get("capture_count")) is not int
        or logits["capture_count"] != 1
        or any(
            type(logits.get(k)) is not bool
            for k in (
                "target_first_tokens_tied",
                "correct_first_is_global_max",
                "lure_first_is_global_max",
            )
        )
        or logits.get("head_logits_dtype") != head_dtype
        or any(logits.get(k) != v for k, v in expected_ids.items())
    ):
        raise ValueError("Actual first-token head capture is malformed or not source aligned")
    a, b, maximum = (
        logits[k] for k in ("correct_first_logit", "lure_first_logit", "global_max_logit")
    )
    if (
        logits["lure_minus_correct_first_logit"] != b - a
        or maximum < max(a, b)
        or logits["target_first_tokens_tied"] != (a == b)
        or logits["correct_first_is_global_max"] != (a == maximum)
        or logits["lure_first_is_global_max"] != (b == maximum)
        or a == b == maximum
        and logits["correct_first_token_id"] != logits["lure_first_token_id"]
        and logits["global_argmax_tie_count"] < 2
    ):
        raise ValueError("First-token raw head logits/tie flags contradict one another")
    for field, value in (("correct_first_token_id", a), ("lure_first_token_id", b)):
        if logits[field] == logits["global_argmax_token_id"] and value != maximum:
            raise ValueError("Reported global argmax is not a global maximum")


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Curve audit requires an existing repository run")
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / STATE_PATH).read_bytes())
    files, _ = build_inputs(root, plan, state)
    config, asset = tomllib.loads(files[CONFIG_PATH].decode()), json.loads(files[ASSET_PATH])
    if (run / "config.toml").read_bytes() != files[CONFIG_PATH]:
        raise ValueError("Submitted curve config differs from its frozen source-only recipe")
    validate_provenance_assets(config, root)
    with zipfile.ZipFile(run / "source.zip") as source:
        for relative, raw in files.items():
            if (
                (root / relative).read_bytes() != raw
                or source.namelist().count(relative) != 1
                or source.read(relative) != raw
            ):
                raise ValueError("Uploaded/configured immutable curve input changed")
    values, _, receipt = verify_full_bundle(run)
    manifest, runtime = values["artifact_manifest.json"], values["runtime.json"]
    if (
        manifest.get("run_name") != NAME
        or manifest.get("job") != "sae_strength_precision_curve"
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + NAME
        or not typed_equal(values["config_snapshot.json"], config)
        or not typed_equal(values["original_cohort.json"], asset)
        or not typed_equal(
            values["frozen_anchor_receipt.json"],
            {"path": ANCHOR_PATH, "sha256": sha256(files[ANCHOR_PATH]), "no_SAE_encoding": True},
        )
        or runtime.get("evaluation_role") != ROLE
        or not typed_equal(runtime.get("effective_generation_policy"), POLICY)
    ):
        raise ValueError("Actual curve run, model protocol or anchor metadata changed")
    anchors = torch.load(io.BytesIO(files[ANCHOR_PATH]), weights_only=True, map_location="cpu")
    replacements = validate_inputs(config, asset, anchors)
    tensors, _ = bridge.archived_tensors(run, ("captured_states.pt", "applied_states.pt"), manifest)
    captured, applied = tensors["captured_states.pt"], tensors["applied_states.pt"]
    rows, summary = values["response_ledger.json"], values["summary.json"]
    if (
        not isinstance(rows, list)
        or type(summary.get("technical_completed")) is not bool
        or type(runtime.get("source_weight_identity_passed")) is not bool
        or type(runtime.get("restoration", {}).get("passed")) is not bool
    ):
        raise ValueError("Explicit typed scientific completion flags are required")
    expected = {(r["phase"], r["case_id"], r["arm"]): r for r in planned_attempts()}
    originals = {case["case_id"]: case for case in asset["cases"]}
    seen, source_exact = set(), True
    source_logits = {
        r["case_id"]: r["first_token_logits"]
        for r in asset["source_bf16_replication"]
        if r["arm"] == "baseline"
    }
    prompt_tokens = values["prompt_token_ids.json"]
    allowed_token_keys = {f"{phase}:{cid}" for phase in PHASES for cid in CASE_IDS}
    if not isinstance(prompt_tokens, dict) or not set(prompt_tokens).issubset(allowed_token_keys):
        raise ValueError("Actual prompt-token ledger contains unknown generation inputs")
    for key, actual in prompt_tokens.items():
        cid = next(cid for cid in CASE_IDS if key.endswith(":" + cid))
        if not typed_equal(actual, originals[cid]["source_prompt_token_ids"]):
            raise ValueError("Actual prompt-token IDs differ from the frozen source")
    for row in rows:
        key = (row["phase"], row["case_id"], row["arm"])
        if key not in expected or key in seen:
            raise ValueError("Unknown or duplicate actual curve generation condition")
        seen.add(key)
        if f"{key[0]}:{key[1]}" not in prompt_tokens:
            raise ValueError("Each completed response requires actual source prompt-token IDs")
        planned, original = expected[key], originals[key[1]]
        h0, source_delta = anchors["states"][key[1]], anchors["deltas"][key[1]]
        fraction, tensor_key = planned["fraction"], ":".join(key)
        pre, post = captured.get(tensor_key), applied.get(tensor_key)
        for tensor in (pre, post):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.bfloat16
                or tensor.shape != (5120,)
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("Actual pre/post-hook source tensors require finite BF165120")
        expected_post = replacements[key[1]][fraction] if fraction else h0
        exact, post_exact = torch.equal(pre, h0), torch.equal(post, expected_post)
        source_exact = source_exact and exact and post_exact
        delta = post.float() - pre.float()
        valid = bool(
            strict_numeric_output(row["raw_text"])
            and row["hit_max_tokens"] is False
            and row["thinking_protocol_ok"] is True
            and row["reasoning_tokens"] == 0
        )
        label = strict_numeric_label(
            row["raw_text"], original["correct_answer"], original["lure_answer"]
        )
        declared = {
            "evaluation_role": ROLE,
            "known_development": True,
            "model_id": MODEL,
            "seed": 42,
            "enable_thinking": False,
            "generation_attempts": 1,
            "prompt": original["prompt"],
            "condition": original["condition"],
            "correct_answer": original["correct_answer"],
            "lure_answer": original["lure_answer"],
            "effective_generation_policy": POLICY,
            "fraction": fraction,
            "valid_complete_answer": valid,
            "evaluation_label": label
            if valid
            else "truncated"
            if row["hit_max_tokens"]
            else "invalid",
            "source_h0_bit_exact": exact,
            "h0_sha256": tensor_digest(pre),
            "source_h0_max_abs_difference": float((pre.float() - h0.float()).abs().max()),
            "head_dtype": "torch.float32" if key[0] == "fp32_head" else "torch.bfloat16",
            "source_actual_delta_sha256": original["actual_delta_sha256"],
            "requested_delta_l2": float((fraction * source_delta).norm()),
            "edit_l2": float(delta.norm()),
            "actual_delta_sha256": tensor_digest(delta),
            "replacement_sha256": tensor_digest(expected_post),
            "prefill_capture_count": 1,
            "applied_prefill_capture_count": 1,
            "applied_state_bit_exact": post_exact,
            "observed_post_sha256": tensor_digest(post),
            "observed_actual_delta_sha256": tensor_digest(delta),
            "observed_edit_l2": float(delta.norm()),
        }
        if any(not typed_equal(row.get(k), value) for k, value in declared.items()):
            raise ValueError("Observed source/delta/answer/denominator condition metadata changed")
        if (
            type(row.get("thinking_protocol_ok")) is not bool
            or type(row.get("hit_max_tokens")) is not bool
            or type(row.get("reasoning_tokens")) is not int
            or row["reasoning_tokens"] < 0
            or type(row.get("output_tokens")) is not int
            or not 0 <= row["output_tokens"] <= 64
            or type(row.get("input_tokens")) is not int
            or row["input_tokens"] != len(original["source_prompt_token_ids"])
            or type(row.get("elapsed_seconds")) is not float
            or not math.isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] < 0
        ):
            raise ValueError("Output/protocol/timing fields must retain their actual typed values")
        ids = {
            k: source_logits[key[1]][k] for k in ("correct_first_token_id", "lure_first_token_id")
        }
        checked_logits(row.get("first_token_logits"), ids, declared["head_dtype"])
    if set(captured) != {":".join(key) for key in seen} or set(applied) != set(captured):
        raise ValueError("Actual tensor ledger must exactly cover the completed response ledger")
    if (
        not typed_equal(values["baselines.json"], [r for r in rows if r["arm"] == "baseline"])
        or not typed_equal(values["responses.json"], [r for r in rows if r["arm"] != "baseline"])
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != len(values["baselines.json"])
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != len(values["responses.json"])
    ):
        raise ValueError("Baseline/intervention partition or verified receipt denominator changed")
    attempts = planned_attempts()
    for attempt in attempts:
        if (attempt["phase"], attempt["case_id"], attempt["arm"]) in seen:
            attempt["status"] = "completed"
    if not typed_equal(values["attempt_ledger.json"], attempts):
        raise ValueError("All100 predeclared conditions must remain in the actual attempt ledger")
    snapshots = values["phase_weight_snapshots.json"]
    if (
        not isinstance(snapshots, list)
        or len(snapshots) > 3
        or [s.get("phase") for s in snapshots] != list(PHASES[: len(snapshots)])
    ):
        raise ValueError("The declared head-only phase ordering changed")
    weight_ok = typed_equal(
        runtime.get("loaded_initial_weight_snapshot"),
        {k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"},
    )
    weight_ok = weight_ok and all(
        typed_equal(current, source)
        for current, source in zip(snapshots, asset["source_weight_snapshots"], strict=False)
    )
    if runtime["source_weight_identity_passed"] != weight_ok:
        raise ValueError("Source head/trunk parameter identity flag contradicts actual snapshots")
    if rows or runtime.get("status") == "loaded":
        expected_runtime = {
            "status": "loaded",
            "model_id": MODEL,
            "layer_zero_based": 55,
            "model_training": False,
            "source_output_head_weight_hash_recorded": True,
            "head_path": "lm_head",
            "frozen_anchor_sha256": sha256(files[ANCHOR_PATH]),
            "answer_first_token_ids": {
                cid: {
                    k: source_logits[cid][k]
                    for k in ("correct_first_token_id", "lure_first_token_id")
                }
                for cid in CASE_IDS
            },
        }
        if any(not typed_equal(runtime.get(k), v) for k, v in expected_runtime.items()):
            raise ValueError("Actual resident model/prompt/head identity changed")
    if summary["technical_completed"] and (
        len(rows) != EXPECTED
        or len(snapshots) != 3
        or runtime.get("failure") is not None
        or runtime.get("restoration", {}).get("passed") is not True
    ):
        raise ValueError("A partial or failed technical execution cannot be reported completed")
    if runtime["restoration"].get("passed") is True:
        if not typed_equal(
            runtime["restoration"].get("snapshot"), runtime.get("loaded_initial_weight_snapshot")
        ):
            raise ValueError("Whole-parameter BF16 restoration must be byte-exact")
    recomputed = summarize_curve(
        rows,
        asset,
        technical_completed=summary["technical_completed"],
        source_identity=source_exact,
        source_weights=weight_ok,
        restoration=runtime["restoration"],
    )
    if any(not typed_equal(summary.get(k), v) for k, v in recomputed.items()):
        raise ValueError("Scientific gates/counts must be recomputed from the full ledger")
    progress = values["progress.json"]
    if (
        type(progress.get("completed")) is not int
        or progress["completed"] != len(rows)
        or type(progress.get("total")) is not int
        or progress["total"] != EXPECTED
        or progress.get("stage")
        != ("complete" if summary["technical_completed"] else "technical_failure")
        or type(summary.get("elapsed_seconds")) is not float
        or not math.isfinite(summary["elapsed_seconds"])
        or summary["elapsed_seconds"] < 0
    ):
        raise ValueError("Actual elapsed time/completion matrix denominator changed")
    log = (run / "artifacts/job.log").read_text(encoding="utf-8")
    if "JOB_FAILED" in log or not re.search(
        rf"^DONE strength precision curve: {re.escape(summary['status'])}; "
        rf"{len(rows)}/100 attempts$",
        log,
        re.MULTILINE,
    ):
        raise ValueError("Genuine remote DONE status/count is missing")
    return {"receipt_verified": True, "archive_sha256": receipt["archive_sha256"], **recomputed}


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    values, _, _ = verified_payloads(Path(run_dir), REQUIRED)
    rows = values["response_ledger.json"]
    result = {
        "run": NAME,
        "run_name": NAME,
        "run_dir": str(Path(run_dir).resolve()),
        "job": "sae_strength_precision_curve",
        "layer": 55,
        "status": proof["status"],
        "summary": values["summary.json"],
        "strength_precision_audit": proof,
        "counts": {
            "baselines": proof["n_baselines"],
            "interventions": proof["n_interventions"],
            "truncated": proof["truncated"],
            "invalid_numeric": proof["invalid_complete_output"],
        },
        "groups": [],
        "signals": {
            "strength_precision_gate": int(proof["strength_precision_gate"]),
            "candidate_features": 0,
        },
        "strength_precision_curve_rows": rows,
        "interpretation_limit": LIMIT,
    }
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
            raise ValueError("Queue changed during frozen source preparation")
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
    }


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
    value = (
        audit_run(args.audit_run)
        if args.audit_run
        else analyze_run(args.analyze_run)
        if args.analyze_run
        else prepare(args.queue, state_path=args.state, apply=args.apply)
    )
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
