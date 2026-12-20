"""Prepare CRT150 whole-denominator behavior; append jobs only with --apply.

Published original items are a known-source diagnostic, not an independent final
test. CRT's runner has one token cap per run, so OFF64 and ON4096 are separate.
Only the exact ON4096 length-limit attempts may receive a separate ON8192 retry.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tomllib
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.analyze_greedy_crt_run import numeric_value  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402

DATASET_PATH = "src/mindscopex_analysis/data/hagendorff_crt.json"
MODEL = "Qwen/Qwen3.5-27B"
PREFIX = "research_20261006_greedy_hagendorff_27b"
ROLE = "external_source_behavior_diagnostic"
FAMILIES = ("crt_difference", "crt_growth", "crt_rate")
LIMITATION = (
    "Original published CRT150: 150 items in three template families, not 150 independent "
    "families and not an unseen final test. Known development overlap and possible training "
    "exposure remain. Keep all 150 items in the original denominator; do not select cases by "
    "correctness. OFF64/ON4096 are primary; exact truncated ON8192 follow-ups are conditional "
    "and reported separately. Format/protocol/length failures are not completed answers."
)


def typed_equal(left, right):
    """Unlike Python dict equality, JSON does not equate False/0 or True/1."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def source_dataset(root):
    path = Path(root) / DATASET_PATH
    raw = path.read_bytes()
    source = json.loads(raw)
    cases = source.get("cases", [])
    if (source.get("dataset_id") != "hagendorff_crt" or len(cases) != 150
            or Counter(row["family"] for row in cases) != dict.fromkeys(FAMILIES, 50)
            or len({row["case_id"] for row in cases}) != 150):
        raise ValueError("Require the original full 150-item, three-by-50 CRT inventory")
    for row in cases:
        if (not isinstance(row.get("case_id"), str) or not row["case_id"]
                or not isinstance(row.get("question"), str) or not row["question"].strip()):
            raise ValueError("Original case identity/question is missing")
        correct, lure = (numeric_value(row.get(key), label=True)
                         for key in ("correct_answer", "lure_answer"))
        if correct is None or lure is None or correct == lure:
            raise ValueError("Original CRT requires distinct native-scale numerical labels")
    if path.read_bytes() != raw:
        raise ValueError("Original corpus changed while capturing its fingerprint")
    return source, hashlib.sha256(raw).hexdigest()


def render_toml(config):
    sections = ["# Original published CRT150 diagnostic; never claim an unseen final test.\n"]
    for name, values in config.items():
        sections.append("[" + name + "]\n")
        for key, value in values.items():
            if value is None or isinstance(value, dict):
                raise ValueError("Generated config requires flat non-null TOML tables")
            sections.append(key + " = " + json.dumps(value, ensure_ascii=False) + "\n")
        sections.append("\n")
    text = "".join(sections).rstrip() + "\n"
    if tomllib.loads(text) != config:
        raise ValueError("Generated TOML changes the prespecified experiment")
    return text


def build_inputs(root=ROOT):
    """Return proposed file bytes and 18 jobs without writing or running anything."""
    source, source_sha = source_dataset(root)
    files, additions = {}, []
    for shard in range(1, 7):
        cases = source["cases"][(shard - 1) * 25:shard * 25]
        ids = [row["case_id"] for row in cases]
        asset_path = f"experiments/assets/greedy_20261006_hagendorff27b_shard{shard:02}.json"
        asset = {
            "case_ids": ids, "source_model_id": MODEL, "evaluation_role": ROLE,
            "original_dataset_path": DATASET_PATH, "original_dataset_sha256": source_sha,
            "original_total_cases": 150, "original_semantic_families": 3,
            "family_counts": dict(Counter(row["family"] for row in cases)),
            "selection": "Original file order; fixed consecutive 25-item shard; no outcomes used",
            "known_development_overlap": True, "independent_generalization": False,
            "feature_selection_allowed": False, "limitation": LIMITATION,
        }
        content = json.dumps(asset, ensure_ascii=False, indent=2) + "\n"
        asset_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        files[asset_path] = content
        on_name = f"{PREFIX}_c{shard:02}_on4096"
        for mode, budget, retry in ((False, 64, False), (True, 4096, False),
                                    (True, 8192, True)):
            suffix = "on8192_retry" if retry else ("on4096" if mode else "off64")
            name = f"{PREFIX}_c{shard:02}_{suffix}"
            retry_path = f"experiments/assets/overnight_generated/{on_name}_truncated_cases.json"
            # cohort_path is the actual raw CRT file's integrity guard, not a
            # synthetic cohort replacement. The preset consumes that same file.
            probe = {"cohort_path": DATASET_PATH, "evaluation_role": ROLE,
                     "case_selection_path": retry_path if retry else asset_path}
            provenance = {"cohort_path": DATASET_PATH, "cohort_sha256": source_sha}
            if retry:
                probe["additional_cases_path"] = asset_path
                provenance.update(additional_cases_path=asset_path,
                                  additional_cases_sha256=asset_sha)
            else:
                provenance.update(case_selection_path=asset_path,
                                  case_selection_sha256=asset_sha)
            diagnostic = {
                "original_dataset_total_cases": 150, "original_semantic_families": 3,
                "original_dataset_families": list(FAMILIES), "shard_index": shard,
                "fixed_shard_case_count": 25, "fixed_shard_path": asset_path,
                "fixed_shard_sha256": asset_sha, "known_development_overlap": True,
                "independent_generalization": False, "feature_selection_allowed": False,
                "original_published_source": True, "conditional_budget_followup": retry,
                "pool_retry_as_new_cases": False, "preserve_original_denominator": True,
                "primary_off_max_new_tokens": 64, "primary_on_max_new_tokens": 4096,
                "raw_corpus_checksum_guard_only": True, "interpretation_limit": LIMITATION,
            }
            if retry:
                diagnostic["retry_source_run_name"] = on_name
            config = {
                "run": {"name": name, "job": "crt_text_responses"},
                "dataset": {"preset": "hagendorff_full", "case_ids": ids},
                "model": {"ids": [MODEL], "dtype": "auto", "device_map": "auto"},
                "generation": {
                    "protocol": "qwen_native", "do_sample": False, "num_beams": 1,
                    "seeds": [42], "thinking_modes": [mode], "output_mode": "free",
                    "max_new_tokens": budget, "max_retries": 0,
                    "retry_protocol_issues": False, "retry_both": False,
                    "system_prompt": SYSTEM,
                },
                "probe": probe, "provenance": provenance, "diagnostic": diagnostic,
                "colab": {"gpu": "G4"},
                "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                           "output_root": "/content/mindscopex_artifacts"},
            }
            relative = "experiments/configs/" + name + ".toml"
            files[relative] = render_toml(config)
            condition = ({"job": on_name, "relative_path": "analysis.json",
                          "json_key": "signals.reasoning_truncated_cases", "op": ">", "value": 0}
                         if retry else None)
            entry = job(
                name, relative, LIMITATION, timeout=10800 if mode else 1800,
                analyzer="analyze_greedy_crt_run.py",
                dependencies=[on_name] if retry else (), when=condition,
            )
            entry["analysis"].insert(0, {
                "argv": ["{python}", "scripts/append_greedy_hagendorff27b_20261006.py",
                         "--audit-run", "{run_dir}"], "timeout_seconds": 120,
            })
            entry.update(
                evaluation_role=ROLE, provenance=copy.deepcopy(provenance),
                original_dataset_total_cases=150, original_semantic_families=3,
                expected_primary_cases=25, expected_response_count=None if retry else 25,
                conditional_budget_followup=retry, original_published_source=True,
                known_development_overlap=True, independent_generalization=False,
                feature_selection_allowed=False, preserve_original_denominator=True,
            )
            additions.append(entry)
    return files, additions


def audit_run(run_dir, *, root=ROOT):
    """Read-only provenance/budget/inventory gate before the strict numeric adapter."""
    run, root = Path(run_dir), Path(root)
    artifacts = run / "artifacts"
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    archived = tomllib.loads((artifacts / "config.toml").read_text(encoding="utf-8"))
    if not typed_equal(config, archived):
        raise ValueError("Uploaded and archived CRT configs differ")
    validate_provenance_assets(config, root)
    source, source_sha = source_dataset(root)
    if source_sha != config["provenance"]["cohort_sha256"]:
        raise ValueError("Original corpus differs from the frozen run fingerprint")
    with zipfile.ZipFile(run / "source.zip") as archive:
        if hashlib.sha256(archive.read(DATASET_PATH)).hexdigest() != source_sha:
            raise ValueError("Uploaded source archive contains a different CRT corpus")
    frozen_files, frozen_jobs = build_inputs(root)
    entry = next((item for item in frozen_jobs if item["id"] == config["run"]["name"]), None)
    if entry is None:
        raise ValueError("Run is not a prespecified 27B original CRT condition")
    if not typed_equal(config, tomllib.loads(frozen_files[entry["config"]])):
        raise ValueError("Run config differs from the fixed corpus/budget/shard recipe")
    manifest = json.loads((artifacts / "manifest.json").read_bytes())
    rows = json.loads((artifacts / "responses.json").read_bytes())
    mode, budget = (config["generation"]["thinking_modes"][0],
                    config["generation"]["max_new_tokens"])
    shard_ids = config["dataset"]["case_ids"]
    selection_path = root / config["probe"]["case_selection_path"]
    selection = json.loads(selection_path.read_bytes())
    expected_ids = selection["case_ids"]
    retry = config["diagnostic"]["conditional_budget_followup"]
    if (not expected_ids or len(expected_ids) != len(set(expected_ids))
            or not set(expected_ids).issubset(shard_ids)
            or (not retry and expected_ids != shard_ids)):
        raise ValueError("CRT selected cases violate the fixed shard inventory")
    if retry:
        source_name = config["diagnostic"]["retry_source_run_name"]
        expected_keys = {(case, True, 42) for case in expected_ids}
        keys = {(r["case_id"], r["enable_thinking"], r["seed"])
                for r in selection.get("attempt_keys", [])}
        if (selection.get("source_run_name") != source_name
                or selection.get("source_model_id") != MODEL or keys != expected_keys
                or len(selection["attempt_keys"]) != len(expected_keys)
                or manifest.get("retry_source_run_name") != source_name):
            raise ValueError("ON8192 retry is not the exact named ON4096 source allowlist")
        previous_run = Path(selection["source_run"])
        previous_config = tomllib.loads((previous_run / "config.toml").read_text(encoding="utf-8"))
        if (previous_run.resolve() == run.resolve()
                or previous_config.get("run", {}).get("name") != source_name
                or previous_config.get("diagnostic", {}).get("conditional_budget_followup")
                is not False):
            raise ValueError("Retry source must be the distinct primary ON4096 run")
        previous = previous_run / "artifacts"
        previous_manifest = json.loads((previous / "manifest.json").read_bytes())
        previous_rows = json.loads((previous / "responses.json").read_bytes())
        truncated_ids = sorted(r["case_id"] for r in previous_rows if r["hit_max_tokens"])
        if (previous_manifest.get("run_name") != source_name
                or previous_manifest.get("model_ids") != [MODEL]
                or previous_manifest.get("thinking_modes") != [True]
                or previous_manifest.get("max_new_tokens") != 4096
                or previous_manifest.get("selected_case_ids") != shard_ids
                or previous_manifest.get("n_responses") != 25
                or len(previous_rows) != 25 or not previous_manifest.get("finished_at")
                or sorted(expected_ids) != truncated_ids):
            raise ValueError("Retry selection differs from complete fixed ON4096 truncations")
        # The previous run must itself pass the same immutable source/prompt/
        # model/greedy/inventory gate, not merely carry a matching filename.
        audit_run(previous_run, root=root)
    expected_policy = {"do_sample": False, "num_beams": 1, "decoding": "greedy",
                       "temperature": None, "sampling_parameters": None}
    if (manifest.get("run_name") != config["run"]["name"]
            or manifest.get("job") != "crt_text_responses"
            or manifest.get("dataset") != "hagendorff_crt"
            or manifest.get("model_ids") != [MODEL] or manifest.get("seeds") != [42]
            or manifest.get("thinking_modes") != [mode]
            or manifest.get("system_prompt") != SYSTEM
            or manifest.get("max_new_tokens") != budget or manifest.get("max_retries") != 0
            or not typed_equal(manifest.get("effective_generation_policy"), expected_policy)
            or type(manifest.get("max_retries")) is not int
            or manifest.get("selected_case_ids") != expected_ids
            or type(manifest.get("n_cases")) is not int
            or manifest["n_cases"] != len(expected_ids)
            or type(manifest.get("n_responses")) is not int
            or manifest.get("n_responses") != len(expected_ids)
            or len(rows) != len(expected_ids) or not manifest.get("finished_at")):
        raise ValueError("CRT runtime violates the fixed greedy mode/budget/inventory")
    original = {row["case_id"]: row for row in source["cases"]}
    keys = []
    for row in rows:
        case = original.get(row.get("case_id"))
        if (case is None or row.get("model_id") != MODEL or type(row.get("seed")) is not int
                or row["seed"] != 42 or row.get("enable_thinking") is not mode
                or row.get("mode") != ("thinking" if mode else "non_thinking")
                or row.get("family") != case["family"]
                or row.get("prompt") != case["question"].strip() + "\nAnswer:"
                or any(row.get(key, "").strip() != case[key].strip()
                       for key in ("correct_answer", "lure_answer"))
                or type(row.get("generation_attempts")) is not int
                or row["generation_attempts"] != 1
                or type(row.get("output_tokens")) is not int
                or not 0 <= row["output_tokens"] <= budget):
            raise ValueError("CRT raw response changes the frozen identity or generation budget")
        keys.append(row["case_id"])
    if len(keys) != len(set(keys)) or set(keys) != set(expected_ids):
        raise ValueError("CRT raw response inventory contains duplicates or missing items")
    return {"verified": True, "run_name": manifest["run_name"], "n_responses": len(rows),
            "original_dataset_total_cases": 150, "original_semantic_families": 3,
            "conditional_budget_followup": retry, "max_new_tokens": budget,
            "dataset_sha256": source_sha, "independent_generalization": False,
            "interpretation_limit": LIMITATION}


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root), Path(queue_path)
    original = queue_path.read_bytes()
    plan = json.loads(original)
    files, additions = build_inputs(root)
    # A changed target aborts before publishing any new asset/config.
    for relative, content in files.items():
        target = root / relative
        if target.exists() and target.read_bytes() != content.encode("utf-8"):
            raise ValueError("Refusing a changed frozen original-CRT input: " + relative)
    proposed = append_only(plan, additions)
    for relative, content in files.items():
        target = root / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
    for entry in additions:
        validate_provenance_assets(tomllib.loads(files[entry["config"]]), root)
    validate_plan(proposed, root)
    if queue_path.read_bytes() != original:
        raise ValueError("Queue changed during preparation; retry from its current snapshot")
    if apply:
        atomic_json(queue_path, proposed)
    return {"applied": apply, "previous_jobs": len(plan["jobs"]),
            "resulting_jobs": len(proposed["jobs"]), "new_jobs": additions,
            "primary_jobs": 12, "conditional_retry_jobs": 6,
            "original_total_cases": 150, "primary_responses": 300,
            "original_semantic_families": 3, "interpretation_limit": LIMITATION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "experiments/queues/greedy_20261006.json")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    args = parser.parse_args()
    if args.audit_run is not None and args.apply:
        parser.error("Read-only run audit cannot append a queue")
    result = (audit_run(args.audit_run) if args.audit_run is not None
              else prepare(args.queue, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.audit_run is not None and result.get("verified") is not True:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
