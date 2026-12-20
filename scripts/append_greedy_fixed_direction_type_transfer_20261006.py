"""Four frozen physical-direction transfer jobs; proposal/audit defaults are read-only."""

from __future__ import annotations

import argparse
import copy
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

from experiments.jobs import fixed_direction_type_transfer as transfer  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts import append_greedy_strength_precision_curve_20261006 as strength  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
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
from scripts.build_greedy_type_screen_20261006 import ASSET_PATH as RAW_PATH  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

SOURCE_ID = strength.NAME
SOURCE_RUN = "results/runs/20261006-151459_research_20261006_greedy_l55_strength_precision_curve"
SOURCE_ARCHIVE_SHA256 = "d561c39f22ab1dea8c749ad6ba0027fced0a1ef5a4d4ca32bcb53db684f86e06"
ASSET_PATH = "experiments/assets/greedy_20261006_fixed_direction_transfer_source.json"
ANCHOR_PATH = "experiments/assets/greedy_20261006_fixed_direction_transfer_anchors.pt"
JOB_PATH = "experiments/jobs/fixed_direction_type_transfer.py"
REQUIRED = set(strength.REQUIRED) | {
    "attempt_ledger.json",
    "response_ledger.json",
    "phase_weight_snapshots.json",
    "prompt_token_ids.json",
    "original_cohort.json",
    "raw_cohort.json",
    "norm_matches.json",
}
sha256 = strength.sha256
encoded = strength.encoded
typed_equal = transfer.typed_equal


def source_inputs(root, plan, state):
    root = Path(root).resolve()
    entry = next((j for j in plan["jobs"] if j["id"] == SOURCE_ID), None)
    prior = state.get("jobs", {}).get(SOURCE_ID, {})
    run = root / SOURCE_RUN
    if (
        entry is None
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entry)
        or prior.get("config") != entry["config"]
        or run_directory(root, prior.get("run_dir")) != run.resolve()
        or (run / "config.toml").read_bytes() != (root / entry["config"]).read_bytes()
    ):
        raise ValueError("Exact successful strength100 source/fingerprint/config changed")
    proof = strength.audit_run(run, root=root, plan=plan, state=state)
    if (
        proof.get("strength_precision_gate") is not True
        or type(proof.get("completed_free_generation_attempts")) is not int
        or proof["completed_free_generation_attempts"] != 100
    ):
        raise ValueError("All original 100-condition physical/source/precision gates required")
    values, hashes, receipt = strength.verify_full_bundle(run)
    if receipt["archive_sha256"] != SOURCE_ARCHIVE_SHA256:
        raise ValueError("Strength100 source archive was changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (strength.CONFIG_PATH, strength.ASSET_PATH, strength.ANCHOR_PATH):
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Source uploaded fixed inputs changed")
        anchors = archive.read(strength.ANCHOR_PATH)
    raw = (root / RAW_PATH).read_bytes()
    if sha256(raw) != transfer.ASSET_SHA:
        raise ValueError("All68 unmodified source questions required; no behavior-based selection")
    original = values["original_cohort.json"]
    anchor_values = torch.load(io.BytesIO(anchors), weights_only=True, map_location="cpu")
    asset = {
        "evaluation_role": transfer.ROLE,
        "source_system_prompt": transfer.SYSTEM,
        "source_transfer_case_id": transfer.CASE_IDS[0],
        "transfer_delta_sha256": transfer.tensor_digest(
            anchor_values["deltas"][transfer.CASE_IDS[0]]
        ),
        "transfer_delta_l2": float(anchor_values["deltas"][transfer.CASE_IDS[0]].norm()),
        "source_cases": copy.deepcopy(original["cases"]),
        "recipient_cases": transfer.inventory(json.loads(raw)),
        "raw_cohort_sha256": transfer.ASSET_SHA,
        "source_weight_snapshots": values["phase_weight_snapshots.json"],
        "source_bf16_replication": [
            {
                "case_id": r["case_id"],
                "arm": r["arm"],
                "raw_text": r["raw_text"],
                "first_token_logits": r["first_token_logits"],
            }
            for r in values["response_ledger.json"]
            if r["phase"] == "bf16_initial" and r["arm"] in transfer.SOURCE_ARMS
        ],
        "amplitudes": list(transfer.AMPLITUDES),
        "random_seeds": list(transfer.RD_SEEDS),
        "amplitude_selection_was_posthoc_to_source_curve": True,
        "automatic_amplitude_selection": False,
        "recipient_SAE_encoding": False,
        "independent_generalization": False,
        "n_new_cases": 68,
        "n_unique_inputs_with_shared_controls": 70,
        "n_recipient_conditions_across_jobs": 76,
        "maximum_generations_across_jobs": 2784,
        "shared_controls_per_job": 2,
        "shared_controls_are_independent_inputs": False,
        "source_restoration_uses_each_source_own_delta": True,
        "model_revision_metadata_not_assumed": True,
        "source_provenance": {
            "source_job_id": SOURCE_ID,
            "source_job_fingerprint": prior["fingerprint"],
            "source_run_directory": SOURCE_RUN,
            "source_archive_sha256": receipt["archive_sha256"],
            "source_submitted_archive_sha256": sha256((run / "source.zip").read_bytes()),
            "source_config_sha256": sha256((run / "config.toml").read_bytes()),
            "source_collection_receipt_sha256": sha256(
                (run / "collection_receipt.json").read_bytes()
            ),
            "source_file_sha256": hashes,
            "ancestor_source_provenance": original["source_provenance"],
            "no_9b_outputs_or_outcomes_read_for_selection": True,
        },
        "interpretation_limit": transfer.LIMIT,
    }
    return asset, anchors, raw


def build_inputs(root, plan, state):
    root = Path(root)
    asset, anchors_raw, raw = source_inputs(root, plan, state)
    raw_asset = encoded(asset)
    if (root / ASSET_PATH).exists():
        frozen = (root / ASSET_PATH).read_bytes()
        if not typed_equal(json.loads(frozen), asset):
            raise ValueError("Existing source proof changed semantically")
        raw_asset = frozen
    files = {ASSET_PATH: raw_asset, ANCHOR_PATH: anchors_raw}
    anchors = torch.load(io.BytesIO(anchors_raw), weights_only=True, map_location="cpu")
    additions = []
    for kind in transfer.TYPES:
        name = transfer.PREFIX + kind
        path = "experiments/configs/" + name + ".toml"
        config = {
            "run": {"name": name, "job": transfer.JOB},
            "model": {"id": transfer.MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
            "generation": {
                "system_prompt": transfer.SYSTEM,
                "seeds": [42],
                "do_sample": False,
                "num_beams": 1,
                "max_new_tokens": 64,
                "use_cache": True,
            },
            "probe": {
                "cohort_path": ASSET_PATH,
                "evaluation_role": transfer.ROLE,
                "feature_selection_allowed": False,
            },
            "transfer": {
                "primary_type": kind,
                "raw_cohort_path": RAW_PATH,
                "raw_cohort_sha256": transfer.ASSET_SHA,
                "anchor_path": ANCHOR_PATH,
                "anchor_sha256": sha256(anchors_raw),
                "amplitudes": list(transfer.AMPLITUDES),
                "random_seeds": list(transfer.RD_SEEDS),
                "SAE_reencoding": False,
                "automatic_amplitude_selection": False,
                "job_source_sha256": sha256((ROOT / JOB_PATH).read_bytes()),
            },
            "transfer_norm_search": transfer.SEARCH,
            "provenance": {
                "cohort_path": ASSET_PATH,
                "cohort_sha256": sha256(raw_asset),
                "evaluation_role": transfer.ROLE,
                "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
                "source_run_directory": SOURCE_RUN,
                "feature_selection_allowed": False,
                "independent_generalization": False,
            },
            **remote_config(),
        }
        cases = transfer.validate_inputs(config, asset, anchors, json.loads(raw))
        n = len(transfer.planned_attempts(cases))
        files[path] = render_toml(config).encode()
        addition = job(name, path, transfer.LIMIT, timeout=1800, dependencies=[SOURCE_ID])
        addition.update(
            evaluation_role=transfer.ROLE,
            min_remaining_seconds=600,
            primary_type=kind,
            expected_cases=len(cases),
            shared_numeric_controls=2,
            maximum_free_generation_attempts=n,
            expected_condition_ledger=n,
            expected_baselines=2 * len(cases) + 4,
            expected_interventions_max=n - (2 * len(cases) + 4),
            feature_selection_allowed=False,
            automatic_amplitude_selection=False,
            independent_generalization=False,
            analysis=[
                {
                    "argv": [
                        "{python}",
                        "scripts/append_greedy_fixed_direction_type_transfer_20261006.py",
                        "--analyze-run",
                        "{run_dir}",
                    ],
                    "timeout_seconds": 300,
                }
            ],
        )
        additions.append(addition)
    if sum(j["maximum_free_generation_attempts"] for j in additions) != 2784:
        raise ValueError(
            "68 new inputs plus two repeated shared controls/four restorations required"
        )
    return files, additions


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Audit requires existing repository run")
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / STATE_PATH).read_bytes())
    files, jobs = build_inputs(root, plan, state)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    name = config.get("run", {}).get("name")
    entry = next((j for j in jobs if j["id"] == name), None)
    if entry is None or (run / "config.toml").read_bytes() != files[entry["config"]]:
        raise ValueError("Submitted transfer config differs from frozen source-only recipe")
    validate_provenance_assets(config, root)
    with zipfile.ZipFile(run / "source.zip") as source:
        required = {
            ASSET_PATH: files[ASSET_PATH],
            ANCHOR_PATH: files[ANCHOR_PATH],
            RAW_PATH: (root / RAW_PATH).read_bytes(),
            entry["config"]: files[entry["config"]],
        }
        for path, raw in required.items():
            if (
                source.namelist().count(path) != 1
                or source.read(path) != raw
                or (root / path).read_bytes() != raw
            ):
                raise ValueError("Frozen uploaded cohort/anchor/config/raw corpus changed")
        if (
            source.namelist().count(JOB_PATH) != 1
            or sha256(source.read(JOB_PATH)) != config["transfer"]["job_source_sha256"]
        ):
            raise ValueError("Uploaded transfer job code differs from fixed config SHA")
    values, _hashes, receipt = strength.verify_full_bundle(run, REQUIRED)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != transfer.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
    ):
        raise ValueError("Actual remote job/run/returncode changed")
    asset = json.loads(files[ASSET_PATH])
    raw_cohort = json.loads((root / RAW_PATH).read_bytes())
    anchors = torch.load(io.BytesIO(files[ANCHOR_PATH]), weights_only=True, map_location="cpu")
    cases = transfer.validate_inputs(config, asset, anchors, raw_cohort)
    if any(
        not typed_equal(values.get(k), v)
        for k, v in (
            ("config_snapshot.json", config),
            ("original_cohort.json", asset),
            ("raw_cohort.json", raw_cohort),
        )
    ):
        raise ValueError("Actual source corpus/config snapshot changed")
    runtime, summary = values["runtime.json"], values["summary.json"]
    for k in ("technical_completed", "matrix_complete", "scientific_protocol_gate"):
        if type(summary.get(k)) is not bool:
            raise ValueError("Completion and scientific flags require strict booleans")
    if (
        type(runtime.get("source_weight_identity_passed")) is not bool
        or type(runtime.get("restoration", {}).get("passed")) is not bool
    ):
        raise ValueError("Typed weight/restoration flags required")
    tensors = {}
    for filename in (
        "captured_states.pt",
        "applied_states.pt",
        "recipient_states.pt",
        "frozen_posts.pt",
    ):
        if filename not in {f["name"] for f in manifest["files"]}:
            raise ValueError("Every actual physical-state ledger must be in the full manifest")
        tensors[filename] = torch.load(
            run / "artifacts" / filename, weights_only=True, map_location="cpu"
        )
        if not isinstance(tensors[filename], dict):
            raise ValueError("Physical-state ledger requires a mapping")
    captured, applied = tensors["captured_states.pt"], tensors["applied_states.pt"]
    h0s, posts = tensors["recipient_states.pt"], tensors["frozen_posts.pt"]
    expected = transfer.planned_attempts(cases)
    actual_attempts = values["attempt_ledger.json"]
    if not isinstance(actual_attempts, list) or len(actual_attempts) != len(expected):
        raise ValueError("Whole planned condition denominator must remain")
    for actual, frozen in zip(actual_attempts, expected, strict=True):
        if actual.get("status") not in ("completed", "unavailable", "not_run") or not typed_equal(
            {k: v for k, v in actual.items() if k != "status"},
            {k: v for k, v in frozen.items() if k != "status"},
        ):
            raise ValueError("Condition, ordering or declared scope changed")
    attempts = {transfer.condition_key(a): a for a in actual_attempts}
    rows = values["response_ledger.json"]
    if not isinstance(rows, list):
        raise ValueError("Actual generated response ledger must be a list")
    recipients = {c["case_id"]: c for c in cases}
    sources = {c["case_id"]: c for c in asset["source_cases"]}
    seen, physical, matched_keys = set(), True, set()
    matches = values["norm_matches.json"]
    if not isinstance(matches, dict):
        raise ValueError("Norm matches must be a mapping")
    delta = anchors["deltas"][transfer.CASE_IDS[0]]
    for cid, h0 in h0s.items():
        if cid not in recipients:
            raise ValueError("Unknown recipient frozen state")
        transfer.checked_vector(h0, torch.bfloat16)
    allowed_posts = {
        f"{a['case_id']}:{a['arm']}"
        for a in expected
        if a["scope"] == "recipient" and a["fraction"] > 0
    }
    if not set(posts).issubset(allowed_posts):
        raise ValueError("Unknown frozen recipient physical condition")
    for post in posts.values():
        transfer.checked_vector(post, torch.bfloat16)
    for key, match in matches.items():
        parsed = [
            a
            for a in expected
            if a["scope"] == "recipient"
            and a["random_seed"] is not None
            and f"{a['case_id']}:{a['arm']}" == key
        ]
        if len(parsed) != 2 or parsed[0]["case_id"] not in h0s:
            raise ValueError("Norm search belongs to an unknown/missing recipient")
        a = parsed[0]
        h0 = h0s[a["case_id"]]
        main = transfer.fixed_replacement(h0, delta, a["fraction"])
        target = float((main.float() - h0.float()).norm())
        recomputed, receipt_match = transfer.match_random_norm(h0, target, a["random_seed"])
        if (
            not typed_equal(match, receipt_match)
            or key not in posts
            or not torch.equal(posts[key], recomputed)
        ):
            raise ValueError("Outcome-free fixed-direction norm search or actual post changed")
        matched_keys.add(key)
    for row in rows:
        key = transfer.condition_key(row)
        if key in seen or key not in attempts or attempts[key]["status"] != "completed":
            raise ValueError("Unknown, duplicated or unavailable actual generation")
        seen.add(key)
        a = attempts[key]
        restoration = a["scope"] == "source_restoration"
        c = sources[a["case_id"]] if restoration else recipients[a["case_id"]]
        h0 = anchors["states"][c["case_id"]] if restoration else h0s.get(c["case_id"])
        transfer.checked_vector(h0, torch.bfloat16)
        pre, post = captured.get(key), applied.get(key)
        transfer.checked_vector(pre, torch.bfloat16)
        transfer.checked_vector(post, torch.bfloat16)
        if restoration:
            wanted = (
                transfer.fixed_replacement(h0, anchors["deltas"][c["case_id"]], 1.0)
                if a["fraction"]
                else h0
            )
        elif a["arm"] in ("baseline", "identity"):
            wanted = h0
        elif a["random_seed"] is None:
            wanted = transfer.fixed_replacement(h0, delta, a["fraction"])
            if not torch.equal(posts.get(f"{c['case_id']}:{a['arm']}"), wanted):
                raise ValueError("Physical MAIN direction must stay the single frozen source delta")
        else:
            norm_key = f"{c['case_id']}:{a['arm']}"
            if norm_key not in matched_keys or matches[norm_key]["available"] is not True:
                raise ValueError(
                    "Unavailable RD comparisons cannot generate or enter paired counts"
                )
            wanted = posts[norm_key]
        exact = torch.equal(pre, h0) and torch.equal(post, wanted)
        physical = physical and exact
        physical_delta = post.float() - pre.float()
        valid, label = transfer.score_label(row, c)
        declared = {
            **a,
            "status": "completed",
            "evaluation_role": transfer.ROLE,
            "primary_type": c.get("primary_type", "source_restoration"),
            "condition": c["condition"],
            "split": c.get("split", "source_development"),
            "pair_id": c.get("pair_id"),
            "template_id": c.get("template_id"),
            "semantic_group": c.get("semantic_group"),
            "known_development": True,
            "generation_attempts": 1,
            "model_id": transfer.MODEL,
            "seed": 42,
            "enable_thinking": False,
            "prompt": c["prompt"],
            "correct_answer": c["correct_answer"],
            "lure_answer": c["lure_answer"],
            "valid_complete_answer": valid,
            "evaluation_label": label,
            "designated_foil_is_behaviorally_validated_lure": False,
            "source_transfer_delta_sha256": asset["transfer_delta_sha256"],
            "h0_sha256": transfer.tensor_digest(pre),
            "observed_post_sha256": transfer.tensor_digest(post),
            "observed_actual_delta_sha256": transfer.tensor_digest(physical_delta),
            "observed_edit_l2": float(physical_delta.norm()),
            "requested_delta_l2": float(
                (a["fraction"] * (anchors["deltas"][c["case_id"]] if restoration else delta)).norm()
            )
            if a["random_seed"] is None
            else float(matches[f"{c['case_id']}:{a['arm']}"]["scale"]),
            "physical_state_bit_exact": exact,
            "prefill_capture_count": 1,
            "applied_prefill_capture_count": 1,
            "effective_generation_policy": transfer.POLICY,
            "head_dtype": "torch.float32" if a["phase"] == "fp32_head" else "torch.bfloat16",
        }
        if any(not typed_equal(row.get(k), v) for k, v in declared.items()):
            raise ValueError(
                "Raw score, physical edit, fixed conditions or identity declaration changed"
            )
        ids, generated, eos = (
            row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
        )
        if (
            not isinstance(ids, list)
            or not ids
            or not isinstance(generated, list)
            or not generated
            or any(type(t) is not int or t < 0 for t in ids + generated)
            or not isinstance(eos, list)
            or len(eos) != len(set(eos))
            or any(type(t) is not int or t < 0 for t in eos)
            or type(row.get("input_tokens")) is not int
            or row["input_tokens"] != len(ids)
            or type(row.get("output_tokens")) is not int
            or row["output_tokens"] != len(generated)
            or not 1 <= len(generated) <= 64
            or row.get("hit_max_tokens") is not (len(generated) >= 64 and generated[-1] not in eos)
            or type(row.get("thinking_protocol_ok")) is not bool
            or type(row.get("reasoning_tokens")) is not int
            or row["reasoning_tokens"] < 0
            or type(row.get("elapsed_seconds")) is not float
            or not math.isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] < 0
        ):
            raise ValueError("Actual generation tokens/protocol/termination/timing is malformed")
        if values["prompt_token_ids.json"].get(f"{a['phase']}:{c['case_id']}") != ids:
            raise ValueError("Actual prompt token ledger differs from generation")
        if (
            not restoration
            and values["prompt_token_ids.json"].get(f"{transfer.PHASES[0]}:{c['case_id']}") != ids
        ):
            raise ValueError(
                "Every precision/arm must keep the exact original recipient prompt IDs"
            )
        if (restoration or c["case_id"] == transfer.CASE_IDS[3]) and (
            ids != c["source_prompt_token_ids"]
            or not torch.equal(pre, anchors["states"][c["case_id"]])
        ):
            raise ValueError(
                "Shared original arithmetic/source restoration prompt and h0 must be exact"
            )
        first = runtime.get("answer_first_token_ids", {}).get(c["case_id"])
        if (
            not isinstance(first, list)
            or len(first) != 2
            or any(type(t) is not int or t < 0 for t in first)
        ):
            raise ValueError("Actual answer first-token metadata required")
        strength.checked_logits(
            row.get("first_token_logits"),
            dict(zip(("correct_first_token_id", "lure_first_token_id"), first, strict=True)),
            declared["head_dtype"],
        )
    if set(captured) != seen or set(applied) != seen:
        raise ValueError("Actual pre/post tensor ledger must exactly cover generated conditions")
    token_keys = {f"{r['phase']}:{r['case_id']}" for r in rows}
    if set(values["prompt_token_ids.json"]) != token_keys:
        raise ValueError("Prompt-token ledger must exactly cover actual generated cases/phases")
    for a in actual_attempts:
        key = transfer.condition_key(a)
        if (a["status"] == "completed") != (key in seen):
            raise ValueError("Generation status and actual responses disagree")
        if a["status"] == "unavailable":
            norm_key = f"{a['case_id']}:{a['arm']}"
            if a["random_seed"] is None or matches.get(norm_key, {}).get("available") is not False:
                raise ValueError("Only bounded norm-match failures may be unavailable")
    for label, predicate in (
        ("baselines.json", lambda r: r["arm"] == "baseline"),
        ("responses.json", lambda r: r["arm"] != "baseline"),
    ):
        if not typed_equal(values[label], [r for r in rows if predicate(r)]):
            raise ValueError("Actual baseline/intervention partition changed")
    if (
        type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != len(values["baselines.json"])
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != len(values["responses.json"])
    ):
        raise ValueError("Verified transport response denominators disagree")
    snapshots = values["phase_weight_snapshots.json"]
    weight_ok = typed_equal(
        runtime.get("loaded_initial_weight_snapshot"),
        {k: v for k, v in asset["source_weight_snapshots"][0].items() if k != "phase"},
    )
    weight_ok = weight_ok and all(
        typed_equal(a, b) for a, b in zip(snapshots, asset["source_weight_snapshots"], strict=False)
    )
    if len(snapshots) > 3 or [s.get("phase") for s in snapshots] != list(
        transfer.PHASES[: len(snapshots)]
    ):
        raise ValueError("Declared head phases/order changed")
    if runtime["source_weight_identity_passed"] != weight_ok:
        raise ValueError("Source weight flag contradicts actual snapshots")
    if runtime["restoration"]["passed"] and not typed_equal(
        runtime["restoration"].get("snapshot"), runtime.get("loaded_initial_weight_snapshot")
    ):
        raise ValueError("Whole-parameter final restoration must be exact")
    if rows and any(
        not typed_equal(runtime.get(k), v)
        for k, v in {
            "status": "loaded",
            "evaluation_role": transfer.ROLE,
            "model_id": transfer.MODEL,
            "layer_zero_based": 55,
            "model_training": False,
            "head_path": "lm_head",
            "no_SAE_loaded": True,
            "effective_generation_policy": transfer.POLICY,
        }.items()
    ):
        raise ValueError("Resident model/runtime policy changed")
    recomputed = transfer.summarize(
        rows,
        actual_attempts,
        asset,
        cases,
        technical_completed=summary["technical_completed"],
        physical_identity=physical,
        source_weights=weight_ok,
        snapshots=snapshots,
        restoration=runtime["restoration"],
    )
    if any(not typed_equal(summary.get(k), v) for k, v in recomputed.items()):
        raise ValueError("Scientific flags/counts must be independently recomputed")
    resolved = sum(a["status"] != "not_run" for a in actual_attempts)
    progress = values["progress.json"]
    if (
        type(progress.get("completed")) is not int
        or progress["completed"] != resolved
        or type(progress.get("total")) is not int
        or progress["total"] != len(expected)
        or type(progress.get("actual_generated")) is not int
        or progress["actual_generated"] != len(rows)
        or progress.get("stage")
        != ("complete" if summary["technical_completed"] else "technical_failure")
        or type(summary.get("elapsed_seconds")) is not float
        or not math.isfinite(summary["elapsed_seconds"])
        or summary["elapsed_seconds"] < 0
        or summary["technical_completed"]
        and (resolved != len(expected) or runtime.get("failure") is not None)
    ):
        raise ValueError("Partial/missing/failed execution cannot be promoted to complete")
    log = (run / "artifacts/job.log").read_text(encoding="utf8")
    if "JOB_FAILED" in log or not re.search(
        rf"^DONE fixed direction transfer: {re.escape(summary['status'])}; "
        rf"{len(rows)}/{len(expected)} "
        r"generated/planned conditions$",
        log,
        re.MULTILINE,
    ):
        raise ValueError("Genuine completed remote DONE and actual/planned counts required")
    return {"receipt_verified": True, "archive_sha256": receipt["archive_sha256"], **recomputed}


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    run = Path(run_dir)
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    baseline = {
        (r["phase"], r["case_id"]): r
        for r in rows
        if r["arm"] == "baseline" and r["scope"] == "recipient"
    }
    groups = []
    stratified = []
    actual_attempts = json.loads((run / "artifacts/attempt_ledger.json").read_bytes())
    config = json.loads((run / "artifacts/config_snapshot.json").read_bytes())
    asset = json.loads((run / "artifacts/original_cohort.json").read_bytes())
    raw_cohort = json.loads((run / "artifacts/raw_cohort.json").read_bytes())
    case_metadata = {
        c["case_id"]: c
        for c in transfer.recipient_cases(raw_cohort, asset, config["transfer"]["primary_type"])
    }
    arms = [
        "identity",
        *(transfer.main_arm(a) for a in transfer.AMPLITUDES),
        *(transfer.random_arm(a, s) for a in transfer.AMPLITUDES for s in transfer.RD_SEEDS),
    ]
    for phase in transfer.PHASES[:2]:
        for arm in arms:
            selected = [
                r
                for r in rows
                if r["phase"] == phase and r["arm"] == arm and r["scope"] == "recipient"
            ]
            planned = [
                a
                for a in actual_attempts
                if a["phase"] == phase and a["arm"] == arm and a["scope"] == "recipient"
            ]
            groups.append(
                {
                    "phase": phase,
                    "arm": arm,
                    "source_type": "archived_fixed_physical_delta",
                    "sae_operation": "direct_residual_addition",
                    "primary_type": rows[0]["primary_type"] if rows else None,
                    "planned_case_conditions": len(planned),
                    "n_case_conditions": len(selected),
                    "unavailable_random_conditions": sum(
                        a["status"] == "unavailable" for a in planned
                    ),
                    "not_run_conditions": sum(a["status"] == "not_run" for a in planned),
                    "physical_noop_actual_conditions": sum(
                        r["observed_edit_l2"] == 0 for r in selected
                    ),
                    "correct": sum(r["evaluation_label"] == "correct" for r in selected),
                    "designated_foil": sum(r["evaluation_label"] == "lure" for r in selected),
                    "designated_foil_to_correct": sum(
                        baseline[(phase, r["case_id"])]["evaluation_label"] == "lure"
                        and r["evaluation_label"] == "correct"
                        for r in selected
                    ),
                    "other_to_correct": sum(
                        baseline[(phase, r["case_id"])]["evaluation_label"] == "other"
                        and r["evaluation_label"] == "correct"
                        for r in selected
                    ),
                    "correct_to_noncorrect": sum(
                        baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                        and r["evaluation_label"] != "correct"
                        for r in selected
                    ),
                    "invalid_or_truncated": sum(not r["valid_complete_answer"] for r in selected),
                    "shared_numeric_control_conditions": sum(
                        r["primary_type"] == "shared_numeric_control" for r in selected
                    ),
                    "shared_numeric_correct_to_noncorrect": sum(
                        r["primary_type"] == "shared_numeric_control"
                        and baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                        and r["evaluation_label"] != "correct"
                        for r in selected
                    ),
                }
            )
            categories = sorted(
                {
                    (
                        case_metadata[a["case_id"]]["primary_type"],
                        case_metadata[a["case_id"]]["condition"],
                        case_metadata[a["case_id"]]["split"],
                    )
                    for a in planned
                }
            )
            for kind, condition, split in categories:
                subset = [
                    r
                    for r in selected
                    if (r["primary_type"], r["condition"], r["split"]) == (kind, condition, split)
                ]
                planned_subset = [
                    a
                    for a in planned
                    if (
                        case_metadata[a["case_id"]]["primary_type"],
                        case_metadata[a["case_id"]]["condition"],
                        case_metadata[a["case_id"]]["split"],
                    )
                    == (kind, condition, split)
                ]
                stratified.append(
                    {
                        "phase": phase,
                        "arm": arm,
                        "primary_type": kind,
                        "condition": condition,
                        "split": split,
                        "n_planned_case_conditions": len(planned_subset),
                        "unavailable_random_conditions": sum(
                            a["status"] == "unavailable" for a in planned_subset
                        ),
                        "not_run_conditions": sum(a["status"] == "not_run" for a in planned_subset),
                        "n_actual_generated_case_conditions": len(subset),
                        "n_unique_cases": len({r["case_id"] for r in subset}),
                        "baseline_correct": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                            for r in subset
                        ),
                        "correct": sum(r["evaluation_label"] == "correct" for r in subset),
                        "designated_foil_to_correct": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "lure"
                            and r["evaluation_label"] == "correct"
                            for r in subset
                        ),
                        "other_to_correct": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "other"
                            and r["evaluation_label"] == "correct"
                            for r in subset
                        ),
                        "correct_to_correct": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                            and r["evaluation_label"] == "correct"
                            for r in subset
                        ),
                        "correct_to_noncorrect": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                            and r["evaluation_label"] != "correct"
                            for r in subset
                        ),
                        "correct_to_designated_foil": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                            and r["evaluation_label"] == "lure"
                            for r in subset
                        ),
                        "correct_to_other": sum(
                            baseline[(phase, r["case_id"])]["evaluation_label"] == "correct"
                            and r["evaluation_label"] == "other"
                            for r in subset
                        ),
                        "invalid": sum(r["evaluation_label"] == "invalid" for r in subset),
                        "truncated": sum(r["evaluation_label"] == "truncated" for r in subset),
                    }
                )
    name = json.loads((run / "artifacts/config_snapshot.json").read_bytes())["run"]["name"]
    result = {
        "run": name,
        "run_name": name,
        "run_dir": str(run.resolve()),
        "job": transfer.JOB,
        "layer": 55,
        "status": proof["status"],
        "summary": proof,
        "fixed_direction_transfer_audit": proof,
        "fixed_direction_transfer_groups": groups,
        "fixed_direction_transfer_stratified_groups": stratified,
        "fixed_direction_transfer_case_rows": [
            {
                k: r[k]
                for k in (
                    "case_id",
                    "phase",
                    "arm",
                    "fraction",
                    "scope",
                    "primary_type",
                    "condition",
                    "split",
                    "semantic_group",
                    "prompt",
                    "raw_text",
                    "evaluation_label",
                    "valid_complete_answer",
                    "observed_edit_l2",
                )
            }
            for r in rows
        ],
        "first_token_gap_is_not_full_answer_probability": True,
        "groups": groups,
        "counts": {
            "baselines": proof["n_baselines"],
            "interventions": proof["n_interventions"],
            "unavailable_random_conditions": proof["unavailable_random_conditions"],
            "truncated": proof["truncated"],
            "invalid_numeric": proof["invalid_numeric"],
            "invalid_or_truncated": proof["invalid_numeric"],
            "invalid_not_truncated": sum(r["evaluation_label"] == "invalid" for r in rows),
        },
        "counts_definition": "invalid_numeric aliases invalid_or_truncated; "
        "do not add truncated twice. "
        "Unavailable norm controls are planned conditions, not invalid model answers.",
        "signals": {
            "scientific_protocol_gate": int(proof["scientific_protocol_gate"]),
            "candidate_features": 0,
        },
        "interpretation_limit": transfer.LIMIT,
    }
    atomic_json(run / "analysis.json", result)
    return {"run": name, "status": proof["status"], "signals": result["signals"]}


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
        for j in additions:
            validate_provenance_assets(tomllib.loads(files[j["config"]].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during preparation")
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
        parser.error("Audit/analysis cannot append queue")
    value = (
        audit_run(args.audit_run)
        if args.audit_run
        else analyze_run(args.analyze_run)
        if (args.analyze_run)
        else prepare(args.queue, state_path=args.state, apply=args.apply)
    )
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
