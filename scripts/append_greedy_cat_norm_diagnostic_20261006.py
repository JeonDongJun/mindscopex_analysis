"""Prepare four DEV norm diagnostics; only --apply appends the live queue.

The fractions are exact ratios of archived, verified alpha=1 edit norms. They
are predictions: quantization and downstream effects require a post-run gate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

SOURCE = (
    "results/runs/20261006-093654_"
    "research_20261006_greedy_l55_top24_decompose"
)
ROLE = "exploratory_development_norm_diagnostic"
ASSET_PREFIX = "experiments/assets/greedy_20261006_cat_norm"
PREFIX = "research_20261006_greedy_cat_norm"
REFERENCE = "cat24__leave_out_80014"
TOLERANCE = 0.01
REQUIRED = (
    "baselines.json", "responses.json", "group_summary.json", "summary.json",
    "config_snapshot.json", "feature_bank_source.json", "selected_features.json",
    "original_cohort.json", "case_selection.json", "prompt_token_ids.json",
)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def resolve(root: Path, path: str | Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else root / path).resolve()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def verified_payloads(run: Path, required, *, allowed_scopes=("full",)):
    """Check the on-disk archive and unpacked files against both receipts."""
    receipt = read_json(run / "collection_receipt.json")
    status = read_json(run / "collection_status.json")
    execution = read_json(run / "exec_status.json")
    if (status.get("status") != "collected"
            or status.get("compute_status") != "validated_complete"
            or execution.get("returncode") != 0
            or execution.get("failure_codes")
            or not execution.get("done_marker_seen")
            or receipt.get("scope") not in allowed_scopes):
        raise ValueError(
            "Run must have complete computation and verified permitted collection scope"
        )
    archive = (run / "artifacts.zip").read_bytes()
    if (sha256(archive) != receipt.get("archive_sha256")
            or len(archive) != receipt.get("archive_bytes")
            or execution.get("archive_sha256") != receipt.get("archive_sha256")):
        raise ValueError("Source ZIP SHA/size differs from computation or collection receipt")
    with zipfile.ZipFile(run / "artifacts.zip") as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Source ZIP CRC failed")
        names = set(bundle.namelist())
        content, hashes = {}, {}
        for name in required:
            raw = (run / "artifacts" / name).read_bytes()
            info = receipt.get("json_files", {}).get(name, {})
            if (name not in names or bundle.read(name) != raw
                    or sha256(raw) != info.get("sha256")
                    or len(raw) != info.get("size")):
                raise ValueError(f"Source file lacks matching verified receipt: {name}")
            content[name], hashes[name] = json.loads(raw), sha256(raw)
    return content, hashes, receipt


def verified_source(root=ROOT, source_run=SOURCE):
    """Reject uncollected, changed, incomplete, or incomparable source data."""
    root = Path(root).resolve()
    run = resolve(root, source_run)
    content, hashes, receipt = verified_payloads(run, REQUIRED)
    baselines, rows = content["baselines.json"], content["responses.json"]
    if (len(baselines) != receipt.get("baseline_rows")
            or len(rows) != receipt.get("intervention_rows")):
        raise ValueError("Source response counts differ from receipt")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    snapshot = copy.deepcopy(content["config_snapshot.json"])
    policy = snapshot.pop("effective_generation_policy", {})
    snapshot_operation = snapshot.pop("sae_operation", "suppress")
    if (config != snapshot or policy.get("do_sample") is not False
            or policy.get("num_beams") != 1 or snapshot_operation != "suppress"):
        raise ValueError("Source TOML differs from archived execution config")
    if (config["model"].get("id") != "Qwen/Qwen3.5-27B"
            or config["model"].get("layer") != 55
            or config["generation"].get("seeds") != [42]
            or config["generation"].get("do_sample") is not False
            or config["generation"].get("num_beams") != 1
            or config["sae"].get("operation", "suppress") != "suppress"):
        raise ValueError("Source must retain L55 27B greedy seed42 suppression")
    source_bank_path = resolve(root, config["sae"]["feature_bank_path"])
    source_bank_bytes = source_bank_path.read_bytes()
    bank = json.loads(source_bank_bytes)
    archived_bank = content["feature_bank_source.json"]
    if (resolve(root, archived_bank["path"]) != source_bank_path
            or bank != archived_bank["bank"]
            or bank["selections"] != content["selected_features.json"]):
        raise ValueError("Frozen source bank differs from archived selected features")
    selection = content["case_selection.json"]
    ids = selection["selection"]["case_ids"]
    if (len(ids) != 11 or len(set(ids)) != 11
            or selection["selected_case_ids"] != ids
            or {r["case_id"] for r in baselines} != set(ids)):
        raise ValueError("Source must preserve its exact 11-case development inventory")
    traps = [r for r in baselines if r.get("condition") == "trap"]
    if (len(traps) != 1 or traps[0].get("semantic_group") != "already_dead_cat"
            or traps[0].get("evaluation_label") != "lure"
            or traps[0].get("answer") != "50"
            or traps[0].get("correct_answer") != "0"):
        raise ValueError("Expected the single known development dead-cat source case")
    cat = traps[0]
    if any(r.get("seed") != 42 or r.get("enable_thinking") is not False
           or not r.get("valid_complete_answer") for r in baselines):
        raise ValueError("Source baselines must be valid, non-thinking, and seed42")

    def norm_row(source_type):
        matching = [r for r in rows if r["case_id"] == cat["case_id"]
                    and r["source_type"] == source_type and r["arm"] == "suppress"
                    and r["fraction"] == 1.0 and r.get("seed") == 42]
        if len(matching) != 1:
            raise ValueError(f"Missing unique alpha=1 source norm: {source_type}")
        row = matching[0]
        norm = row.get("edit_l2")
        if (not isinstance(norm, (float, int)) or not math.isfinite(norm) or norm <= 0
                or not row.get("valid_complete_answer") or row.get("reasoning_tokens") != 0):
            raise ValueError("Source norm row must be finite, complete, and non-thinking")
        groups = [g for g in content["group_summary.json"]["per_case"]
                  if g["case_id"] == cat["case_id"] and g["source_type"] == source_type
                  and g["arm"] == "suppress" and g["fraction"] == 1.0]
        if (len(groups) != 1 or groups[0]["n"] != 1
                or groups[0]["edit_l2"] != norm
                or groups[0]["active_feature_count"] != row["active_feature_count"]
                or groups[0]["correct"] != int(row["evaluation_label"] == "correct")):
            raise ValueError("Source group matrix does not agree with raw norm row")
        return row

    members = bank["selections"]["cat24"]["members"]
    member_ids = [m["feature_id"] for m in members]
    if len(member_ids) != 24 or len(set(member_ids)) != 24 or 80014 not in member_ids[:8]:
        raise ValueError("Expected original ordered 24-feature bank with 80014 in top8")
    ordered_other_ids = [fid for fid in member_ids[:8] if fid != 80014][:3]
    sources = ["cat24"] + [f"cat24__leave_out_{fid}" for fid in ordered_other_ids]
    reference = norm_row(REFERENCE)
    if reference["active_feature_count"] != 23 or reference["answer"] != "50":
        raise ValueError("LOO80014 reference must remove 23 active features and retain lure50")
    full = norm_row("cat24")
    if full["active_feature_count"] != 24 or full["answer"] != "0":
        raise ValueError("Full24 source must remove 24 active features and answer0")
    diagnostics = []
    for source_type in [REFERENCE] + sources:
        selection_ids = [m["feature_id"] for m in bank["selections"][source_type]["members"]]
        expected_ids = member_ids if source_type == "cat24" else [
            fid for fid in member_ids if fid != int(source_type.rsplit("_", 1)[1])
        ]
        if selection_ids != expected_ids:
            raise ValueError("LOO bank membership/order differs from exact single exclusion")
    for source_type in sources:
        row = norm_row(source_type)
        alpha = reference["edit_l2"] / row["edit_l2"]
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("Diagnostic fraction must be bounded 0 < alpha <= 1")
        if source_type != "cat24" and row["active_feature_count"] != 23:
            raise ValueError("Composition LOO conditions must match reference active count23")
        diagnostics.append({"source_type": source_type, "fraction": alpha,
                            "source_alpha1_edit_l2": row["edit_l2"],
                            "source_active_count": row["active_feature_count"],
                            "reference_edit_l2": reference["edit_l2"],
                            "reference_active_count": 23,
                            "count_matched": row["active_feature_count"] == 23})
    return {"run": run, "config": config, "bank": bank, "content": content,
            "cat_case_id": cat["case_id"], "diagnostics": diagnostics,
            "source_file_sha256": hashes, "source_bank_sha256": sha256(source_bank_bytes),
            "archive_sha256": receipt["archive_sha256"]}


def save_fixed(path: Path, content: bytes):
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Refusing to overwrite changed frozen input: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def json_bytes(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def render_toml(config):
    chunks = ["# Known DEV norm diagnostic; four conditions are not four independent cases.\n"]
    for section, values in config.items():
        chunks.append(f"[{section}]\n")
        for key, value in values.items():
            if value is None or isinstance(value, dict):
                raise ValueError("Only flat TOML values are supported")
            chunks.append(key + " = " + json.dumps(value, ensure_ascii=False) + "\n")
        chunks.append("\n")
    rendered = "".join(chunks)
    if tomllib.loads(rendered) != config:
        raise ValueError("Generated TOML does not round-trip exactly")
    return rendered.encode("utf-8")


def make_jobs(root=ROOT, source_run=SOURCE):
    root = Path(root).resolve()
    data = verified_source(root, source_run)
    content = data["content"]
    cohort_path, selection_path, audit_path = (
        ASSET_PREFIX + suffix for suffix in ("_cohort.json", "_cases.json", "_source_audit.json")
    )
    audit = {"evaluation_role": ROLE, "feature_selection_allowed": False,
             "independent_generalization": False, "independent_target_cases": 1,
             "new_target_response_conditions": 4, "source_run": str(source_run),
             "source_archive_sha256": data["archive_sha256"],
             "source_bank_sha256": data["source_bank_sha256"],
             "source_file_sha256": data["source_file_sha256"],
             "case_id": data["cat_case_id"], "reference_source_type": REFERENCE,
             "reference_fraction": 1.0, "diagnostics": data["diagnostics"],
             "post_edit_relative_norm_tolerance": TOLERANCE,
             "limitation": (
                 "Outcome-informed single-family DEV diagnostic, not new independent questions. "
                 "Full24 vs reference23 differs in count; only LOO23 compositions count-match. "
                 "Fractions predict norm before quantization. No effect interpretation unless "
                 "actual recipient edit norm is within 1% and prompt/baseline identity passes."
             )}
    save_fixed(root / cohort_path, json_bytes(content["original_cohort.json"]))
    save_fixed(root / selection_path, json_bytes(content["case_selection.json"]["selection"]))
    save_fixed(root / audit_path, json_bytes(audit))
    jobs = []
    for diagnostic in data["diagnostics"]:
        source_type = diagnostic["source_type"]
        suffix = "full24" if source_type == "cat24" else "loo" + source_type.rsplit("_", 1)[1]
        name = PREFIX + "_" + suffix
        bank_path = ASSET_PREFIX + "_" + suffix + "_bank.json"
        bank = copy.deepcopy(data["bank"])
        bank.update(evaluation_role=ROLE, feature_selection_allowed=False,
                    independent_generalization=False)
        bank["selections"] = {source_type: copy.deepcopy(bank["selections"][source_type])}
        save_fixed(root / bank_path, json_bytes(bank))
        config = copy.deepcopy(data["config"])
        config["run"]["name"] = name
        config["sae"].update(feature_bank_path=bank_path, operation="suppress",
                             fractions=[diagnostic["fraction"]])
        config["probe"].update(cohort_path=cohort_path, case_selection_path=selection_path,
                               evaluation_role=ROLE)
        config["provenance"] = {
            "cohort_path": cohort_path, "cohort_sha256": sha256((root / cohort_path).read_bytes()),
            "feature_bank_path": bank_path,
            "feature_bank_sha256": sha256((root / bank_path).read_bytes()),
            "case_selection_path": selection_path,
            "case_selection_sha256": sha256((root / selection_path).read_bytes()),
            "source_audit_path": audit_path,
            "source_audit_sha256": sha256((root / audit_path).read_bytes()),
            "feature_selection_allowed": False, "independent_generalization": False,
            "same_legacy_system_prompt": True, "source_archive_sha256": data["archive_sha256"],
        }
        config["norm_diagnostic"] = {
            **diagnostic, "case_id": data["cat_case_id"], "reference_source_type": REFERENCE,
            "reference_fraction": 1.0, "relative_norm_tolerance": TOLERANCE,
            "source_run": str(source_run), "source_audit_path": audit_path,
            "reference_is_existing_development_response": True,
            "interpret_only_after_post_edit_norm_validation": True,
        }
        path = "experiments/configs/" + name + ".toml"
        save_fixed(root / path, render_toml(config))
        entry = job(name, path,
                    "Single known DEV cat: compare archived LOO80014 strength against "
                    "full24 or prespecified first-three LOO23 compositions; not generalization.",
                    timeout=1800)
        entry.update(evaluation_role=ROLE, feature_selection_allowed=False,
                     independent_generalization=False, expected_total_cases=11,
                     independent_target_cases=1, norm_diagnostic=copy.deepcopy(diagnostic),
                     provenance=copy.deepcopy(config["provenance"]))
        entry["analysis"].insert(0, {
            "argv": ["{python}", "scripts/append_greedy_cat_norm_diagnostic_20261006.py",
                     "--audit-run", "{run_dir}"], "timeout_seconds": 120,
        })
        jobs.append(entry)
    return jobs


def audit_run(run_dir, root=ROOT):
    """Read-only post-run interpretation gate; do not rescore or edit raw rows."""
    root, run = Path(root).resolve(), resolve(Path(root).resolve(), run_dir)
    content, _, _ = verified_payloads(
        run, ("config_snapshot.json", "baselines.json", "responses.json", "prompt_token_ids.json",
              "feature_bank_source.json", "identity_audit.json"),
        allowed_scopes=("full", "critical_json"),
    )
    config = content["config_snapshot.json"]
    spec = config["norm_diagnostic"]
    path = resolve(root, spec["source_audit_path"])
    if sha256(path.read_bytes()) != config["provenance"]["source_audit_sha256"]:
        raise ValueError("Frozen norm audit SHA changed")
    frozen = read_json(path)
    source = verified_source(root, spec["source_run"])
    if (source["archive_sha256"] != frozen["source_archive_sha256"]
            or source["source_file_sha256"] != frozen["source_file_sha256"]
            or source["source_bank_sha256"] != frozen["source_bank_sha256"]):
        raise ValueError("Audited source differs from prespecified frozen input")
    validate_provenance_assets(config, root)
    if (config["model"] != source["config"]["model"]
            or config["sae"].get("repo_id") != source["config"]["sae"].get("repo_id")
            or config["sae"].get("operation") != "suppress"):
        raise ValueError("Target model/layer/SAE/operation differs from source")
    expected_bank = copy.deepcopy(source["bank"])
    expected_bank.update(evaluation_role=ROLE, feature_selection_allowed=False,
                         independent_generalization=False)
    expected_bank["selections"] = {
        spec["source_type"]: copy.deepcopy(expected_bank["selections"][spec["source_type"]])
    }
    actual_bank = content["feature_bank_source.json"]
    if (actual_bank.get("bank") != expected_bank
            or resolve(root, actual_bank["path"])
            != resolve(root, config["sae"]["feature_bank_path"])):
        raise ValueError("Actual target bank composition differs from frozen condition")
    identity = content["identity_audit.json"]
    if (identity.get("n") != 11 or identity.get("mismatches") != 0
            or identity.get("all_cases_all_seeds") is not True):
        raise ValueError("Target all-case identity audit did not pass")
    expected = [d for d in frozen["diagnostics"] if d["source_type"] == spec["source_type"]]
    if len(expected) != 1 or any(spec.get(k) != v for k, v in expected[0].items()):
        raise ValueError("Runtime norm specification differs from frozen diagnostic")
    if (config["sae"].get("fractions") != [spec["fraction"]]
            or spec.get("relative_norm_tolerance") != TOLERANCE
            or spec.get("case_id") != frozen["case_id"]):
        raise ValueError("Runtime dose/case/tolerance differs from prespecified diagnostic")
    baselines = content["baselines.json"]
    previous = {r["case_id"]: r for r in source["content"]["baselines.json"]}
    if len(baselines) != 11 or {r["case_id"] for r in baselines} != set(previous):
        raise ValueError("Diagnostic must retain all 11 prespecified source cases")
    if config["generation"] != source["config"]["generation"]:
        raise ValueError("Generation prompt/policy differs from source")
    tokens = content["prompt_token_ids.json"]
    old_tokens = source["content"]["prompt_token_ids.json"]
    for row in baselines:
        old = previous[row["case_id"]]
        if any(row.get(k) != old.get(k) for k in
               ["prompt", "input_tokens", "raw_text", "evaluation_label", "seed"]):
            raise ValueError("Baseline prompt/output identity differs from archived source")
        if tokens.get(row["case_id"]) != old_tokens.get(row["case_id"]):
            raise ValueError("Actual prompt token IDs differ from source")
    rows = content["responses.json"]
    matches = [r for r in rows if r["case_id"] == spec["case_id"]
               and r["source_type"] == spec["source_type"] and r["arm"] == "suppress"]
    if (len(matches) != 1 or matches[0].get("fraction") != spec["fraction"]
            or matches[0].get("seed") != 42):
        raise ValueError("Expected exactly one main target condition at frozen fraction/seed")
    row = matches[0]
    ids = [item["feature_id"] for item in row.get("active_features", [])]
    expected_ids = [item["feature_id"] for item in
                    expected_bank["selections"][spec["source_type"]]["members"]]
    if (len(ids) != len(expected_ids) or set(ids) != set(expected_ids)
            or row.get("layer") != 55 or row.get("sae_operation", "suppress") != "suppress"):
        raise ValueError("Actual target active feature IDs/layer/operation differ from condition")
    actual, target = row["edit_l2"], spec["reference_edit_l2"]
    if not isinstance(actual, (int, float)) or not math.isfinite(actual) or actual <= 0:
        raise ValueError("Actual main edit norm is not positive and finite")
    relative = abs(actual - target) / target
    count_ok = row["active_feature_count"] == spec["source_active_count"]
    completion_ok = (row.get("valid_complete_answer") is True
                     and row.get("reasoning_tokens") == 0
                     and row.get("enable_thinking") is False
                     and not row.get("hit_max_tokens", False)
                     and row.get("input_tokens") == previous[spec["case_id"]]["input_tokens"])
    norm_ok = relative <= spec["relative_norm_tolerance"] and count_ok
    passed = norm_ok and completion_ok
    return {"evaluation_role": ROLE, "case_id": spec["case_id"],
            "source_type": spec["source_type"], "fraction": spec["fraction"],
            "actual_edit_l2": actual, "reference_edit_l2": target,
            "relative_norm_gap": relative, "active_count": row["active_feature_count"],
            "count_preserved": count_ok, "count_matched_to_reference": spec["count_matched"],
            "norm_gate_passed": norm_ok, "completion_gate_passed": completion_ok,
            "effect_interpretation_allowed": passed,
            "answer": row.get("answer") if passed else None,
            "interpretation_limit": frozen["limitation"]}


def prepare(queue_path, *, root=ROOT, source_run=SOURCE, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    original = queue_path.read_bytes()
    plan = json.loads(original)
    additions = make_jobs(root, source_run)
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != original:
        raise ValueError("Queue changed during preparation; no concurrent overwrite allowed")
    if apply:
        atomic_json(queue_path, updated)
    return {"applied": apply, "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(updated["jobs"]), "new_jobs": additions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "experiments/queues/greedy_20261006.json")
    parser.add_argument("--source-run", default=SOURCE)
    parser.add_argument("--audit-run", type=Path)
    args = parser.parse_args()
    if args.audit_run:
        if args.apply:
            parser.error("--audit-run is read-only and cannot be combined with --apply")
        result = audit_run(args.audit_run)
        print(json.dumps(result, ensure_ascii=False))
        if not result["effect_interpretation_allowed"]:
            raise SystemExit(2)
    else:
        print(json.dumps(prepare(args.queue, source_run=args.source_run, apply=args.apply),
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
