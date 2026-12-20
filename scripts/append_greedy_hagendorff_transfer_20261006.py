"""Prepare frozen SAE-bank transfer on all published CRT150 originals.

Neither the original questions nor labels are rewritten. Numeric label units
are stripped on their native scale only. These known-source items are not an
independent final test, and the runner's bookkeeping split=control is not clean.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from scripts.analyze_greedy_crt_run import numeric_value  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    json_bytes,
    save_fixed,
    verified_payloads,
)
from scripts.append_greedy_discovered_transfer_20261006 import (  # noqa: E402
    STATE_PATH,
    VERIFIED_FILES,
    SourceUnavailable,
    run_directory,
    sha256,
    verified_source,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    append_only,
    remote_config,
    render_toml,
)
from scripts.append_greedy_hagendorff27b_20261006 import (  # noqa: E402
    DATASET_PATH,
    source_dataset,
    typed_equal,
)
from scripts.build_greedy_research_queue_20261006 import SEED, SYSTEM, job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

ROLE = "external_published_source_transfer"
PREFIX = "research_20261006_greedy_hagendorff_transfer"
MODEL = "Qwen/Qwen3.5-27B"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50"
SOURCE55 = "research_20261006_greedy_l55_matched_main_anchor"
SOURCE47 = "research_20261006_greedy_new_types_l47_discovery"
BANK47 = f"experiments/assets/overnight_generated/{SOURCE47}_feature_bank.json"
BANK55 = "experiments/assets/research_20261006_l55_confirm_bank.json"
BANK55_SHA = "a1e6cb48dee267e5ecc7f844364c7d81cbb0cf4f6d9eb551709098b440ac01b9"
BANK47_SHA = "114ee87af17f070de5829b320ddca56da1bed471c0f410afa7dd3f6070bb38b6"
SOURCE_FILES = (*VERIFIED_FILES, "artifact_manifest.json", "progress.json")
LIMITATION = (
    "Published original CRT150, three template families, with known development overlap and "
    "possible training exposure: not an independent final test or 150 independent mechanisms. "
    "All original questions retained; the split named control is runner bookkeeping, not a "
    "clean counterpart. Frozen non-CRT feature banks cross-applied at prespecified alpha=1; "
    "no target-outcome selection, fitting, reranking, or source-amplitude insertion. "
    "L47 is the new greedy premise6 discovery bank, not the older race-effect bank. "
    "Native numerical label scale preserved without any unit conversion."
)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def finite(value, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def source_identity_gate(payloads, receipt, config, *, layer, name):
    """Require actual complete source ledgers, not just a summary's zero flag."""
    snapshot = copy.deepcopy(payloads["config_snapshot.json"])
    policy = snapshot.pop("effective_generation_policy", None)
    operation = snapshot.pop("sae_operation", None)
    runtime, summary, identity = (payloads[key] for key in
                                  ("runtime.json", "summary.json", "identity_audit.json"))
    manifest, progress = payloads["artifact_manifest.json"], payloads["progress.json"]
    baselines, rows = payloads["baselines.json"], payloads["responses.json"]
    if (not typed_equal(snapshot, config) or config["run"].get("name") != name
            or config["run"].get("job") != "sae_type_intervention"
            or config["model"].get("id") != MODEL
            or type(config["model"].get("layer")) is not int
            or config["model"]["layer"] != layer or config["sae"].get("repo_id") != SAE_REPO
            or config["sae"].get("operation", "suppress") != "suppress"
            or config["generation"].get("do_sample") is not False
            or type(config["generation"].get("num_beams")) is not int
            or config["generation"]["num_beams"] != 1
            or config["generation"].get("seeds") != [SEED]
            or runtime.get("model_id") != MODEL or type(runtime.get("layer_zero_based")) is not int
            or runtime["layer_zero_based"] != layer or runtime.get("token_site") != "last"
            or runtime.get("generation_seeds") != [SEED]
            or runtime.get("sae_operation") != "suppress" or operation != "suppress"
            or summary.get("sae_operation") != "suppress" or summary.get("layer") != layer
            or not isinstance(policy, dict) or policy.get("do_sample") is not False
            or policy.get("mode") != "greedy"
            or policy.get("sampling_parameters_applied") is not False
            or type(policy.get("num_beams")) is not int or policy["num_beams"] != 1
            or policy.get("generation_seeds") != [SEED] or policy.get("model_training") is not False
            or not typed_equal(policy, runtime.get("effective_generation_policy"))
            or not typed_equal(policy, summary.get("effective_generation_policy"))
            or not isinstance(baselines, list) or not baselines or not isinstance(rows, list)):
        raise ValueError("Frozen source model/SAE/operation/policy differs from actual runtime")
    if (not all(integer(value) for value in (
                summary.get("n_baselines"), summary.get("n_interventions"),
                summary.get("n_generated_interventions"), summary.get("n_noop_reused"),
                receipt.get("baseline_rows"), receipt.get("intervention_rows"),
                identity.get("n"), identity.get("mismatches"), summary.get("identity_mismatches")))
            or summary["n_baselines"] != len(baselines)
            or summary["n_interventions"] != len(rows)
            or receipt["baseline_rows"] != len(baselines)
            or receipt["intervention_rows"] != len(rows)
            or summary["n_generated_interventions"] + summary["n_noop_reused"] != len(rows)
            or identity["n"] != len(baselines) or identity["mismatches"] != 0
            or summary["identity_mismatches"] != 0
            or identity.get("all_cases_all_seeds") is not True
            or manifest.get("run_name") != name or manifest.get("job") != "sae_type_intervention"
            or not integer(manifest.get("job_returncode")) or manifest["job_returncode"] != 0
            or progress.get("stage") != "complete" or not integer(progress.get("total"), 1)
            or not integer(progress.get("completed"), 1)
            or progress["completed"] != progress["total"]
            or progress.get("n_baselines") != len(baselines)
            or progress.get("n_responses") != len(rows)):
        raise ValueError("Frozen source actual ledger/count/identity evidence is incomplete")
    keys = [(row.get("case_id"), row.get("seed")) for row in baselines]
    if (len(keys) != len(set(keys))
            or any(not isinstance(case, str) or not case for case, _ in keys)
            or any(row.get("model_id") != MODEL or type(row.get("seed")) is not int
                   or row["seed"] != SEED or row.get("enable_thinking") is not False
                   or row.get("sae_operation") != "suppress"
                   or not isinstance(row.get("raw_text"), str) for row in baselines + rows)):
        raise ValueError("Frozen source raw response model/seed/identity is inconsistent")
    originals = dict(zip(keys, baselines, strict=True))
    if any((row.get("case_id"), row.get("seed")) not in originals
           or row.get("baseline_raw_text")
           != originals[(row["case_id"], row["seed"])]["raw_text"]
           or type(row.get("layer")) is not int or row["layer"] != layer for row in rows):
        raise ValueError("Frozen source edited rows refer to another baseline/layer")
    identity_rows = [row for row in rows if row.get("arm") == "self"]
    if (len(identity_rows) != len(baselines)
            or len({(row.get("case_id"), row.get("seed")) for row in identity_rows})
            != len(baselines)
            or any((row.get("case_id"), row.get("seed")) not in originals
                   or not finite(row.get("fraction")) or row["fraction"] != 0
                   or row.get("source_type") != "identity"
                   or row.get("raw_text") != originals[(row["case_id"], row["seed"])]["raw_text"]
                   or row.get("baseline_raw_text") != row.get("raw_text")
                   for row in identity_rows)):
        raise ValueError("Frozen source identity rows do not reproduce every original baseline")


def banks(root, plan, state):
    """Validate actual completed sources before freezing either bank subset."""
    source47, config47 = verified_source(root, 47, plan, state)
    payloads47, _, receipt47 = verified_payloads(
        root / source47["source_run_directory"], SOURCE_FILES
    )
    source_identity_gate(payloads47, receipt47, config47, layer=47, name=SOURCE47)
    original47 = json.loads((root / source47["feature_bank_path"]).read_bytes())
    if source47["feature_bank_sha256"] != BANK47_SHA:
        raise ValueError("Prespecified L47 bank changed; never select a different target winner")
    entry = next((x for x in plan["jobs"] if x["id"] == SOURCE55), None)
    prior = state.get("jobs", {}).get(SOURCE55, {})
    if entry is None or prior.get("status") != "succeeded":
        raise SourceUnavailable("matched_main_L55_source_not_succeeded")
    if prior.get("fingerprint") != fingerprint(entry):
        raise ValueError("L55 source job fingerprint changed")
    run55 = run_directory(root, prior.get("run_dir"))
    payloads, _, receipt = verified_payloads(
        run55, (*SOURCE_FILES, "feature_bank_source.json")
    )
    config55 = tomllib.loads((run55 / "config.toml").read_text(encoding="utf-8"))
    snapshot = copy.deepcopy(payloads["config_snapshot.json"])
    policy = snapshot.pop("effective_generation_policy", {})
    operation = snapshot.pop("sae_operation", None)
    original55_bytes = (root / BANK55).read_bytes()
    original55 = json.loads(original55_bytes)
    if (
        sha256(original55_bytes) != BANK55_SHA or config55 != snapshot
        or config55 != tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        or config55["sae"].get("feature_bank_path") != BANK55
        or payloads["feature_bank_source.json"].get("bank") != original55
        or payloads["selected_features.json"] != original55["selections"]
        or operation != "suppress" or policy.get("do_sample") is not False
        or policy.get("num_beams") != 1 or policy.get("generation_seeds") != [SEED]
        or policy.get("model_training") is not False
        or config55["generation"].get("system_prompt") != SYSTEM
        or payloads["summary.json"].get("identity_mismatches") != 0
        or payloads["identity_audit.json"].get("mismatches") != 0
        or payloads["identity_audit.json"].get("all_cases_all_seeds") is not True
        or payloads["runtime.json"].get("layer_zero_based") != 55
        or payloads["runtime.json"].get("model_id") != MODEL
        or len(payloads["baselines.json"]) != receipt.get("baseline_rows")
        or len(payloads["responses.json"]) != receipt.get("intervention_rows")
    ):
        raise ValueError("L55 bank/source runtime failed frozen greedy identity verification")
    source_identity_gate(payloads, receipt, config55, layer=55, name=SOURCE55)
    result = []
    for layer, original, config, selection, count, provenance in (
        (47, original47, config47, "premise", 6, source47),
        (55, original55, config55, "cat24", 24, {
            "source_job_id": SOURCE55,
            "source_archive_sha256": receipt["archive_sha256"],
            "source_bank_sha256": BANK55_SHA,
            "source_config_sha256": sha256((run55 / "config.toml").read_bytes()),
            "source_run_directory": run55.relative_to(root).as_posix(),
        }),
    ):
        members = original["selections"][selection]["members"]
        if (original.get("model_id") != MODEL or original.get("layer") != layer
                or original.get("sae_repo_id") != SAE_REPO
                or config["model"].get("layer") != layer
                or config["model"].get("id") != MODEL
                or config["sae"].get("repo_id") != SAE_REPO
                or len(members) != count
                or len({m["feature_id"] for m in members}) != count
                or any(type(m.get("feature_id")) is not int
                       or not 0 <= m["feature_id"] < 81920 for m in members)):
            raise ValueError("Prespecified original bank membership/SAE coordinates changed")
        bank = {key: original[key] for key in ("model_id", "layer", "sae_repo_id")}
        bank.update(schema_version=1, evaluation_role=ROLE,
                    selections={selection: copy.deepcopy(original["selections"][selection])},
                    source_provenance=provenance, selection_note=LIMITATION)
        result.append((layer, selection, bank, provenance))
    return result


def build_inputs(root, plan, state):
    """Return immutable proposals; never write/allocate/read target outputs here."""
    root = Path(root).resolve()
    source, source_sha = source_dataset(root)
    candidates = banks(root, plan, state)
    files, additions = {}, []
    for layer, selection, bank, origin in candidates:
        bank_path = f"experiments/assets/greedy_20261006_hag_transfer_l{layer}_bank.json"
        bank_bytes = json_bytes(bank)
        files[bank_path] = bank_bytes
        for shard in range(1, 4):
            originals = source["cases"][(shard - 1) * 50:shard * 50]
            cases = [{
                "case_id": row["case_id"], "prompt": row["question"].strip() + "\nAnswer:",
                "correct_answer": str(numeric_value(row["correct_answer"], label=True)),
                "lure_answer": str(numeric_value(row["lure_answer"], label=True)),
                "original_correct_answer": row["correct_answer"],
                "original_lure_answer": row["lure_answer"],
                "primary_type": row["family"], "semantic_group": row["family"],
                "condition": "published_original", "dataset": "hagendorff_crt",
                "known_development": True,
            } for row in originals]
            asset = {"pairs": [], "cases": cases, "evaluation_role": ROLE,
                     "original_dataset_path": DATASET_PATH, "original_dataset_sha256": source_sha,
                     "original_total_cases": 150, "original_semantic_families": 3,
                     "feature_selection_allowed": False, "independent_generalization": False,
                     "selection": "All source IDs in fixed file order; consecutive 50-item shard",
                     "interpretation_limit": LIMITATION}
            asset_path = f"experiments/assets/greedy_20261006_hag_transfer_shard{shard:02}.json"
            asset_bytes = json_bytes(asset)
            files[asset_path] = asset_bytes
            name = f"{PREFIX}_l{layer}_c{shard:02}"
            provenance = {
                **origin, "feature_bank_path": bank_path, "feature_bank_sha256": sha256(bank_bytes),
                "cohort_path": asset_path, "cohort_sha256": sha256(asset_bytes),
                "additional_cases_path": asset_path, "additional_cases_sha256": sha256(asset_bytes),
                "original_dataset_path": DATASET_PATH, "original_dataset_sha256": source_sha,
                "evaluation_role": ROLE, "feature_selection_allowed": False,
                "feature_reranking_allowed": False, "independent_generalization": False,
                "source_feature_selection": selection, "fixed_fraction": 1.0,
                "same_system_prompt_all_target_conditions": True,
                "source_target_system_prompt_identical": layer == 55,
                "interpretation_limit": LIMITATION,
            }
            config = {
                "run": {"name": name, "job": "sae_type_intervention"},
                "model": {"id": MODEL, "layer": layer, "dtype": "auto", "device_map": "auto"},
                "sae": {"repo_id": SAE_REPO, "operation": "suppress",
                        "feature_bank_path": bank_path, "fractions": [1.0],
                        "random_seeds": [19101, 19102, 19103], "random_match_attempts": 64},
                "generation": {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                               "system_prompt": SYSTEM, "max_new_tokens": 64},
                "probe": {"cohort_path": asset_path, "additional_cases_path": asset_path,
                          "include_numeric_controls": False, "include_transfer_probes": False,
                          "evaluate_discovery": False, "discovery_requires_behavior": False,
                          "token_site": "last", "evaluation_role": ROLE},
                "provenance": provenance, **remote_config(),
            }
            config_path = "experiments/configs/" + name + ".toml"
            files[config_path] = render_toml(config).encode("utf-8")
            entry = job(name, config_path, LIMITATION, timeout=7200,
                        dependencies=[origin["source_job_id"]])
            entry["analysis"].insert(0, {
                "argv": ["{python}", "scripts/append_greedy_hagendorff_transfer_20261006.py",
                         "--audit-run", "{run_dir}"], "timeout_seconds": 120,
            })
            entry.update(evaluation_role=ROLE, provenance=provenance,
                         expected_total_cases=50, expected_main_case_arms=50,
                         original_dataset_total_cases=150, original_semantic_families=3,
                         feature_selection_allowed=False, independent_generalization=False)
            additions.append(entry)
    return files, additions


def repository_file(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or "\\" in relative:
        raise ValueError("Frozen transfer input must be a repository-relative path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or ".." in Path(relative).parts or not path.is_file():
        raise ValueError("Frozen transfer input escapes the repository or is missing")
    return path


def frozen_target_bank(root, config, *, layer):
    """Recheck fixed source coordinates/IDs even if all target metadata is edited."""
    selected, count = ("premise", 6) if layer == 47 else ("cat24", 24)
    expected_source = SOURCE47 if layer == 47 else SOURCE55
    original_path, original_sha = (BANK47, BANK47_SHA) if layer == 47 else (BANK55, BANK55_SHA)
    bank_path = f"experiments/assets/greedy_20261006_hag_transfer_l{layer}_bank.json"
    bank = json.loads(repository_file(root, bank_path).read_bytes())
    original_bytes = repository_file(root, original_path).read_bytes()
    original = json.loads(original_bytes)
    origin = bank.get("source_provenance", {})
    source_run = run_directory(root, origin.get("source_run_directory"))
    source_config_bytes = (source_run / "config.toml").read_bytes()
    source_config = tomllib.loads(source_config_bytes.decode("utf-8"))
    required = (*SOURCE_FILES, "feature_bank_source.json") if layer == 55 else SOURCE_FILES
    source, digests, receipt = verified_payloads(source_run, required)
    source_identity_gate(source, receipt, source_config, layer=layer, name=expected_source)
    members = original["selections"][selected]["members"]
    ids = [member.get("feature_id") for member in members]
    if (sha256(original_bytes) != original_sha or len(ids) != count
            or len(set(ids)) != count or any(not integer(fid) or fid >= 81920 for fid in ids)
            or original.get("model_id") != MODEL or original.get("layer") != layer
            or original.get("sae_repo_id") != SAE_REPO
            or bank.get("model_id") != MODEL or type(bank.get("layer")) is not int
            or bank["layer"] != layer or bank.get("sae_repo_id") != SAE_REPO
            or bank.get("evaluation_role") != ROLE or set(bank.get("selections", {})) != {selected}
            or not typed_equal(bank["selections"][selected], original["selections"][selected])
            or origin.get("source_job_id") != expected_source
            or origin.get("source_config_sha256") != sha256(source_config_bytes)
            or origin.get("source_archive_sha256") != receipt["archive_sha256"]
            or not typed_equal(source["selected_features.json"], original["selections"])
            or config["provenance"].get("source_job_id") != expected_source
            or config["provenance"].get("source_feature_selection") != selected
            or config["provenance"].get("source_run_directory") != origin["source_run_directory"]
            or config["provenance"].get("source_target_system_prompt_identical")
            is not (source_config["generation"].get("system_prompt") == SYSTEM)):
        raise ValueError("Transfer bank differs from the prespecified source IDs/coordinates")
    if layer == 47:
        if (origin.get("feature_bank_path") != BANK47
                or origin.get("feature_bank_sha256") != BANK47_SHA
                or run_directory(root, original.get("source_run")) != source_run
                or source_config["sae"].get("feature_bank_path")
                or source_config["sae"].get("external_features_path")):
            raise ValueError("L47 must remain the exact new greedy discovery premise6 bank")
    elif (origin.get("source_bank_sha256") != BANK55_SHA
          or source_config["sae"].get("feature_bank_path") != BANK55
          or source_config["generation"].get("system_prompt") != SYSTEM
          or not typed_equal(source["feature_bank_source.json"].get("bank"), original)):
        raise ValueError("L55 must remain the exact matched-main frozen cat24 source bank")
    for key, name in (
        ("source_selected_features_sha256", "selected_features.json"),
        ("source_summary_sha256", "summary.json"),
        ("source_runtime_sha256", "runtime.json"),
        ("source_cohort_sha256", "original_cohort.json"),
    ):
        if key in origin and origin[key] != digests[name]:
            raise ValueError("Frozen source evidence fingerprint changed")
    for key in ("source_config_sha256", "source_archive_sha256"):
        if config["provenance"].get(key) != origin[key]:
            raise ValueError("Target provenance does not match its actual archived source")
    return bank, selected, ids


def audit_run(run, *, root=None):
    """Verify all raw keys, own coefficients, controls and identities before scoring."""
    try:
        return _audit_run(run, root=root)
    except ValueError:
        raise
    except (OSError, KeyError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
        raise ValueError("Published-source evidence is missing or malformed") from exc


def _audit_run(run, *, root=None):
    root = Path(ROOT if root is None else root).resolve()
    run = Path(run)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    match = re.fullmatch(re.escape(PREFIX) + r"_l(47|55)_c(0[1-3])", config["run"].get("name", ""))
    if match is None or config["probe"].get("evaluation_role") != ROLE:
        raise ValueError("Audit requires an exact prespecified published-source transfer job")
    layer, shard = map(int, match.groups())
    asset_path = f"experiments/assets/greedy_20261006_hag_transfer_shard{shard:02}.json"
    bank_path = f"experiments/assets/greedy_20261006_hag_transfer_l{layer}_bank.json"
    expected_tables = {
        "run": {"name": match.group(0), "job": "sae_type_intervention"},
        "model": {"id": MODEL, "layer": layer, "dtype": "auto", "device_map": "auto"},
        "sae": {"repo_id": SAE_REPO, "operation": "suppress", "feature_bank_path": bank_path,
                "fractions": [1.0], "random_seeds": [19101, 19102, 19103],
                "random_match_attempts": 64},
        "generation": {"do_sample": False, "num_beams": 1, "seeds": [SEED],
                       "system_prompt": SYSTEM, "max_new_tokens": 64},
        "probe": {"cohort_path": asset_path, "additional_cases_path": asset_path,
                  "include_numeric_controls": False, "include_transfer_probes": False,
                  "evaluate_discovery": False, "discovery_requires_behavior": False,
                  "token_site": "last", "evaluation_role": ROLE},
        **remote_config(),
    }
    if any(not typed_equal(config.get(key), value) for key, value in expected_tables.items()):
        raise ValueError("Target model/SAE/prompt/dose/selection changed from the fixed recipe")
    validate_provenance_assets(config, root)
    source, source_sha = source_dataset(root)
    bank, selected, member_ids = frozen_target_bank(root, config, layer=layer)
    required = (*SOURCE_FILES, "feature_bank_source.json",
                "prompt_token_ids.json", "random_active_audit.json", "sparse_activations.json")
    payloads, _, receipt = verified_payloads(run, required)
    snapshot = copy.deepcopy(payloads["config_snapshot.json"])
    policy, operation = snapshot.pop("effective_generation_policy"), snapshot.pop("sae_operation")
    asset = json.loads(repository_file(root, asset_path).read_bytes())
    with zipfile.ZipFile(run / "source.zip") as archive:
        for relative in (DATASET_PATH, asset_path, bank_path):
            if archive.namelist().count(relative) != 1:
                raise ValueError("Uploaded source is missing or repeats a frozen target input")
            if archive.read(relative) != repository_file(root, relative).read_bytes():
                raise ValueError("Uploaded source corpus/cohort/bank differs from the frozen input")
    by_id = {row["case_id"]: row for row in source["cases"]}
    expected = {row["case_id"]: row for row in asset["cases"]}
    baseline = payloads["baselines.json"]
    rows = payloads["responses.json"]
    runtime, summary, identity, progress = (payloads[key] for key in
                                           ("runtime.json", "summary.json", "identity_audit.json",
                                            "progress.json"))
    token_ids, sparse = payloads["prompt_token_ids.json"], payloads["sparse_activations.json"]
    manifest = payloads["artifact_manifest.json"]
    original_ids = [row["case_id"] for row in source["cases"][(shard - 1) * 50:shard * 50]]
    if (
        not typed_equal(config, snapshot)
        or config["provenance"].get("original_dataset_path") != DATASET_PATH
        or config["provenance"].get("original_dataset_sha256") != source_sha
        or asset.get("original_dataset_sha256") != source_sha or asset.get("pairs") != []
        or asset.get("evaluation_role") != ROLE
        or asset.get("feature_selection_allowed") is not False
        or asset.get("independent_generalization") is not False
        or asset.get("original_total_cases") != 150 or asset.get("original_semantic_families") != 3
        or config["provenance"].get("evaluation_role") != ROLE
        or config["provenance"].get("feature_selection_allowed") is not False
        or config["provenance"].get("feature_reranking_allowed") is not False
        or config["provenance"].get("independent_generalization") is not False
        or config["provenance"].get("same_system_prompt_all_target_conditions") is not True
        or config["provenance"].get("fixed_fraction") != 1.0
        or len(asset["cases"]) != 50 or list(expected) != original_ids or len(baseline) != 50
        or {row["case_id"] for row in baseline} != set(expected)
        or policy.get("do_sample") is not False or policy.get("generation_seeds") != [SEED]
        or policy.get("mode") != "greedy" or policy.get("sampling_parameters_applied") is not False
        or type(policy.get("num_beams")) is not int or policy["num_beams"] != 1
        or policy.get("model_training") is not False or operation != "suppress"
        or runtime.get("sae_operation") != "suppress" or runtime.get("model_id") != MODEL
        or type(runtime.get("layer_zero_based")) is not int or runtime["layer_zero_based"] != layer
        or runtime.get("token_site") != "last" or runtime.get("generation_seeds") != [SEED]
        or not typed_equal(policy, runtime.get("effective_generation_policy"))
        or not typed_equal(policy, summary.get("effective_generation_policy"))
        or summary.get("sae_operation") != "suppress" or summary.get("layer") != layer
        or summary.get("selection_mode") != "frozen_confirmation"
        or not typed_equal(payloads["selected_features.json"], bank["selections"])
        or not typed_equal(payloads["feature_bank_source.json"].get("bank"), bank)
        or payloads["feature_bank_source.json"].get("path") != bank_path
        or not typed_equal(summary.get("selections"), bank["selections"])
        or not typed_equal(payloads["original_cohort.json"], asset)
        or not all(integer(value) for value in (
            summary.get("identity_mismatches"), identity.get("mismatches"), identity.get("n"),
            summary.get("n_baselines"), summary.get("n_interventions"), summary.get("n_cases"),
            summary.get("n_generated_interventions"), summary.get("n_noop_reused"),
            progress.get("completed"), progress.get("total"), progress.get("n_baselines"),
            progress.get("n_responses")))
        or summary["identity_mismatches"] != 0 or identity["mismatches"] != 0
        or identity["n"] != 50 or identity.get("all_cases_all_seeds") is not True
        or summary["n_baselines"] != 50 or summary["n_cases"] != 50
        or summary["n_interventions"] != len(rows)
        or summary["n_generated_interventions"] + summary["n_noop_reused"] != len(rows)
        or progress.get("stage") != "complete" or progress["completed"] != 50
        or progress["total"] != 50 or progress["n_baselines"] != 50
        or progress["n_responses"] != len(rows)
        or manifest.get("run_name") != match.group(0)
        or manifest.get("job") != "sae_type_intervention"
        or not integer(manifest.get("job_returncode")) or manifest["job_returncode"] != 0
        or set(token_ids) != set(expected) or set(sparse) != set(expected)
        or receipt.get("baseline_rows") != 50 or receipt.get("intervention_rows") != len(rows)
    ):
        raise ValueError("Published-source transfer count/identity/runtime/provenance mismatch")
    for coefficients in sparse.values():
        if (not isinstance(coefficients, dict)
                or any(not isinstance(fid, str) or not fid.isdigit()
                       or not 0 <= int(fid) < 81920 or str(int(fid)) != fid
                       or not finite(value, minimum=-math.inf)
                       for fid, value in coefficients.items())):
            raise ValueError("Sparse activation evidence has invalid IDs or nonfinite coefficients")
    for row in asset["cases"]:
        original = by_id[row["case_id"]]
        if (row.get("prompt") != original["question"].strip() + "\nAnswer:"
                or numeric_value(row.get("correct_answer"), label=True)
                != numeric_value(original["correct_answer"], label=True)
                or numeric_value(row.get("lure_answer"), label=True)
                != numeric_value(original["lure_answer"], label=True)
                or row.get("original_correct_answer") != original["correct_answer"]
                or row.get("original_lure_answer") != original["lure_answer"]
                or row.get("primary_type") != original["family"]
                or row.get("semantic_group") != original["family"]
                or row.get("known_development") is not True
                or row.get("dataset") != "hagendorff_crt"
                or row.get("condition") != "published_original"):
            raise ValueError("Frozen target asset changes the original questions/labels/families")
    baselines = {row["case_id"]: row for row in baseline}
    for row in baseline + rows:
        case = expected.get(row.get("case_id"))
        if (case is None or row.get("model_id") != MODEL or type(row.get("seed")) is not int
                or row["seed"] != SEED or row.get("enable_thinking") is not False
                or row.get("mode") != "non_thinking" or row.get("sae_operation") != "suppress"
                or not typed_equal(row.get("effective_generation_policy"), policy)
                or row.get("prompt") != case["prompt"]
                or row.get("correct_answer") != case["correct_answer"]
                or row.get("lure_answer") != case["lure_answer"]
                or row.get("family") != case["primary_type"]
                or row.get("target_type") != case["primary_type"]
                or row.get("semantic_group") != case["semantic_group"]
                or row.get("condition") != "published_original" or row.get("split") != "control"
                or row.get("dataset") != "hagendorff_crt"
                or row.get("known_development") is not True or row.get("evaluation_role") != ROLE
                or not integer(row.get("reasoning_tokens")) or row["reasoning_tokens"] != 0
                or not integer(row.get("output_tokens")) or row["output_tokens"] > 64
                or not integer(row.get("generation_attempts")) or row["generation_attempts"] != 1
                or not isinstance(row.get("raw_text"), str)
                or not isinstance(token_ids[row["case_id"]], list)
                or not token_ids[row["case_id"]]
                or any(not integer(token) for token in token_ids[row["case_id"]])
                or not integer(row.get("input_tokens"), 1)
                or row["input_tokens"] != len(token_ids[row["case_id"]])):
            raise ValueError("Raw target response changes original identity/model/token/generation")
    required_keys = {(case, "identity", "self", 0.0) for case in expected}
    required_keys |= {(case, selected, arm, 1.0) for case in expected for arm in
                      ["suppress", *[f"random_direction_{seed}" for seed in (19101, 19102, 19103)]]}
    actual, main = {}, {}
    for row in rows:
        case_id, arm = row["case_id"], row.get("arm")
        key = (case_id, row.get("source_type"), arm, row.get("fraction"))
        allowed_active = arm in {f"random_active_{seed}" for seed in (19101, 19102, 19103)}
        if (key in actual or not finite(row.get("fraction")) or not finite(row.get("edit_l2"))
                or type(row.get("layer")) is not int or row["layer"] != layer
                or (key not in required_keys and not (
                    allowed_active and row.get("source_type") == selected and row["fraction"] == 1))
                or row.get("baseline_raw_text") != baselines[case_id]["raw_text"]
                or row.get("baseline_label") != baselines[case_id]["answer_label"]
                or not isinstance(row.get("active_features"), list)
                or not integer(row.get("active_feature_count"))
                or row["active_feature_count"] != len(row["active_features"])
                or type(row.get("generation_reused_noop")) is not bool
                or not integer(row.get("prefill_patch_count"))):
            raise ValueError("Edited response arm/key/identity/patch metadata is inconsistent")
        actual[key] = row
        active_ids = []
        for active in row["active_features"]:
            fid = active.get("feature_id")
            own = sparse[case_id].get(str(fid), 0)
            if (not integer(fid) or fid >= 81920 or not finite(own) or own <= 0
                    or active.get("activation") != own or not finite(active.get("removed"))
                    or not 0 < active["removed"] <= own):
                raise ValueError("Feature edit does not use its own positive target coefficient")
            active_ids.append(fid)
        if len(active_ids) != len(set(active_ids)):
            raise ValueError("Repeated active feature IDs in an intervention")
        if arm == "suppress":
            expected_active = sorted(
                fid for fid in member_ids if sparse[case_id].get(str(fid), 0) > 0
            )
            if (active_ids != expected_active
                    or any(a["removed"] != a["activation"] for a in row["active_features"])):
                raise ValueError("Main suppression is not exact alpha1 of all active frozen IDs")
            main[case_id] = row
        elif arm == "self" or arm.startswith("random_direction_"):
            if active_ids or (arm == "self" and (
                    row["edit_l2"] != 0 or row["raw_text"] != baselines[case_id]["raw_text"])):
                raise ValueError("Identity/direction arm falsely claims selected feature edits")
        elif set(active_ids) & set(member_ids):
            raise ValueError("Random-active control uses the frozen main feature IDs")
        if row["generation_reused_noop"]:
            if (row["prefill_patch_count"] != 0 or row["edit_l2"] != 0
                    or row["raw_text"] != baselines[case_id]["raw_text"]):
                raise ValueError("No-op reuse is not the identical unedited target output")
        elif row["prefill_patch_count"] < 1:
            raise ValueError("Generated intervention did not register a prefill patch")
    if not required_keys.issubset(actual) or len(main) != 50:
        raise ValueError("Missing identity/main/direction controls from the exact 50-case ledger")
    if (summary["n_noop_reused"] != sum(row["generation_reused_noop"] for row in rows)
            or summary["n_generated_interventions"]
            != sum(not row["generation_reused_noop"] for row in rows)):
        raise ValueError("Summary disguises copied no-ops as newly generated responses")
    audits = payloads["random_active_audit.json"]
    audit_keys = set()
    matched = zero_noop = 0
    for audit in audits:
        key = (audit.get("case_id"), audit.get("seed"))
        if (key in audit_keys or key[0] not in expected or key[1] not in (19101, 19102, 19103)
                or audit.get("source_type") != selected or audit.get("fraction") != 1.0
                or audit.get("sae_operation") != "suppress"
                or type(audit.get("matched")) is not bool):
            raise ValueError("Random-active attempt receipts have missing/duplicate/foreign keys")
        audit_keys.add(key)
        row = actual.get((key[0], selected, f"random_active_{key[1]}", 1.0))
        if audit["matched"] is not (row is not None):
            raise ValueError("Random-active matched receipt differs from generated arm presence")
        if row is not None:
            target = main[key[0]]
            control = row.get("control_metadata", {})
            audit_control = {k: v for k, v in audit.items()
                             if k not in {"source_type", "case_id", "fraction", "seed"}}
            if (not typed_equal(control, audit_control)
                    or not typed_equal(row["active_features"], control.get("active_features"))
                    or control.get("edit_l2") != row["edit_l2"]
                    or abs(row["edit_l2"] - target["edit_l2"])
                    > max(0.03 * target["edit_l2"], 1e-5) + 1e-8
                    or (target["edit_l2"] > 1e-12
                        and row["active_feature_count"] != target["active_feature_count"])):
                raise ValueError("Matched random-active control is not count/norm/metadata matched")
            matched += 1
            zero_noop += int(target["edit_l2"] == 0)
    if audit_keys != {(case, seed) for case in expected for seed in (19101, 19102, 19103)}:
        raise ValueError("Every main arm must retain all three random-active attempt receipts")
    return {"status": "passed", "cases": 50, "main_case_arms": 50,
            "identity_case_arms": 50, "random_direction_case_arms": 150,
            "random_active_attempts": 150, "random_active_matched": matched,
            "random_active_unavailable": 150 - matched, "model_id": MODEL, "layer": layer,
            "random_active_zero_edit_noops": zero_noop,
            "new_generations": summary["n_generated_interventions"],
            "copied_noop_responses": summary["n_noop_reused"],
            "original_semantic_families": 3,
            "original_total_cases": 150, "independent_generalization": False,
            "interpretation_limit": LIMITATION}


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before, state_before = queue_path.read_bytes(), state_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_before)
    if state.get("deadline") != plan["deadline"]:
        raise ValueError("Source state/queue deadlines disagree")
    try:
        files, additions = build_inputs(root, plan, state)
    except SourceUnavailable as exc:
        return {"applied": False, "added_job_ids": [], "skipped": [str(exc)]}
    if apply:
        for path, content in files.items():
            save_fixed(root / path, content)
        updated = validate_plan(append_only(plan, additions), root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during preparation; retry latest snapshot")
        validate_completed_sources_unchanged(state, json.loads(state_path.read_bytes()), additions)
        atomic_json(queue_path, updated)
    else:
        updated = append_only(plan, additions)
    return {"applied": apply, "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(updated["jobs"]), "added_job_ids": [x["id"] for x in additions],
            "proposed_files": len(files), "new_jobs": additions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    args = parser.parse_args()
    result = audit_run(args.audit_run) if args.audit_run else prepare(
        args.queue, state_path=args.state, apply=args.apply
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
