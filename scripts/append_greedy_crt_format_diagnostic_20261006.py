"""Prepare a separate conditional answer-format diagnosis; append only with --apply."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.analyze_greedy_crt_run import FORMAT_DIAGNOSTIC_ROLE, scored_row  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402

ASSET = "experiments/assets/greedy_20261006_crt_format_diagnostic_cases.json"
SOURCE = "results/runs/20261006-085924_research_20261006_greedy_hagendorff_9b_c01_4096"
RETRY = "results/runs/20261006-091323_research_20261006_greedy_hagendorff_9b_c01_8192_retry"
FAILED = tuple(f"hagendorff_crt_difference_{index:03}" for index in (2, 9, 13, 22, 23, 25))
CONTROLS = tuple(f"hagendorff_crt_difference_{index:03}" for index in (1, 4, 5, 8, 18, 21))
MODEL = "Qwen/Qwen3.5-9B"
SYSTEMS = {
    "equivalent_decimals": SYSTEM + (
        " Equivalent decimal representations are equally acceptable. "
        "Choose one representation once and finish after giving the final answer."
    ),
    "relaxed_instruction": "Solve the problem and give the final numerical answer.",
}


def render_toml(config):
    parts = ["# Exploratory conditional format-loop diagnosis; never pool with main CRT.\n"]
    for section, values in config.items():
        parts.append("[" + section + "]\n")
        parts.extend(key + " = " + json.dumps(value, ensure_ascii=False) + "\n"
                     for key, value in values.items())
        parts.append("\n")
    text = "".join(parts).rstrip() + "\n"
    if tomllib.loads(text) != config:
        raise ValueError("Generated TOML differs from the requested diagnostic")
    return text


def source_asset(root):
    """Fixed IDs verified against old results, never selected from the new runs."""
    sources = {}
    for name, relative in (("source", SOURCE), ("retry", RETRY)):
        path = root / relative / "artifacts/responses.json"
        payload = path.read_bytes()
        rows = json.loads(payload)
        keys = [(row["case_id"], row["enable_thinking"], row["seed"]) for row in rows]
        if len(keys) != len(set(keys)) or any(
            row["model_id"] != MODEL or row["seed"] != 42 for row in rows
        ):
            raise ValueError("Source result inventory/model/seed does not match")
        sources[name] = (rows, hashlib.sha256(payload).hexdigest())
    original = {(row["case_id"], row["enable_thinking"]): row for row in sources["source"][0]}
    retries = {row["case_id"]: row for row in sources["retry"][0]}
    if set(retries) != set(FAILED) or any(
        row["enable_thinking"] is not True or not row["hit_max_tokens"]
        or row["output_tokens"] != 8192 for row in retries.values()
    ):
        raise ValueError("Expected the fixed six ON8192 length-limit failures")
    for case_id in FAILED:
        row = original[(case_id, True)]
        if not row["hit_max_tokens"] or row["output_tokens"] != 4096:
            raise ValueError("A fixed failure was not an original ON4096 truncation")
        if scored_row(original[(case_id, False)])["answer_label"] != "correct":
            raise ValueError("A fixed failure was not already correct in original OFF")
    for case_id in CONTROLS:
        if scored_row(original[(case_id, True)])["answer_label"] != "correct":
            raise ValueError("A fixed control was not an original completed ON correct answer")
    return {
        "evaluation_role": FORMAT_DIAGNOSTIC_ROLE,
        "pool_with_main": False,
        "independent_generalization": False,
        "case_ids": list(FAILED + CONTROLS),
        "case_groups": {
            **dict.fromkeys(FAILED, "previous_loop_failure"),
            **dict.fromkeys(CONTROLS, "previous_completed_control"),
        },
        "source_model_id": MODEL,
        "diagnostic_source_run_name": Path(SOURCE).name.split("_", 1)[1],
        "diagnostic_retry_run_name": Path(RETRY).name.split("_", 1)[1],
        "source_response_sha256": sources["source"][1],
        "retry_response_sha256": sources["retry"][1],
        "selection": "Six fixed old ON loop failures plus six fixed old ON completed controls.",
        "limitation": (
            "One known CRT price-difference family; conditional exploratory selection. "
            "The failed cases already answered correctly with OFF. "
            "No fresh/general benchmark claim."
        ),
    }


def build_inputs(root=ROOT):
    """Pure file-content proposal; callers can publish with apply_patch or prepare()."""
    root = Path(root)
    asset = source_asset(root)
    content = (json.dumps(asset, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    sha = hashlib.sha256(content).hexdigest()
    files = {ASSET: content.decode("utf-8")}
    additions = []
    for variant, system in SYSTEMS.items():
        for mode, budget in ((True, 4096), (False, 64)):
            name = f"research_20261006_greedy_crt_format_{variant}_{'on' if mode else 'off'}"
            config = {
                "run": {"name": name, "job": "crt_text_responses"},
                "dataset": {"preset": "hagendorff_full"},
                "model": {"ids": [MODEL], "dtype": "auto", "device_map": "auto"},
                "generation": {
                    "protocol": "qwen_native", "do_sample": False, "num_beams": 1,
                    "seeds": [42], "thinking_modes": [mode], "output_mode": "free",
                    "max_new_tokens": budget, "max_retries": 0, "system_prompt": system,
                },
                "probe": {"case_selection_path": ASSET, "evaluation_role": FORMAT_DIAGNOSTIC_ROLE},
                "diagnostic": {
                    "system_variant": variant, "currency_auxiliary_scoring": True,
                    "pool_with_main": False, "independent_generalization": False,
                    "source_run_name": asset["diagnostic_source_run_name"],
                    "source_retry_run_name": asset["diagnostic_retry_run_name"],
                },
                "provenance": {"case_selection_path": ASSET, "case_selection_sha256": sha},
                "colab": {"gpu": "G4"},
                "remote": {
                    "source": "archive", "repo_dir": "/content/mindscopex_analysis",
                    "output_root": "/content/mindscopex_artifacts",
                },
            }
            path = "experiments/configs/" + name + ".toml"
            files[path] = render_toml(config)
            entry = job(
                name, path,
                "Exploratory answer-format/termination diagnosis only: six old ON loop failures "
                "and six fixed completed controls, no main/fresh pooling; strict score unchanged.",
                timeout=3600 if mode else 1800, analyzer="analyze_greedy_crt_run.py",
            )
            entry.update(
                evaluation_role=FORMAT_DIAGNOSTIC_ROLE, system_variant=variant,
                expected_total_cases=12, expected_response_count=12,
                pool_with_main=False, independent_generalization=False,
                provenance=config["provenance"],
            )
            additions.append(entry)
    return files, additions


def save_fixed(path, text):
    payload = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite a changed frozen diagnostic input: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root), Path(queue_path)
    original = queue_path.read_bytes()
    plan = json.loads(original)
    files, additions = build_inputs(root)
    # Verify every existing target before publishing any new inputs.
    for relative, text in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != text.encode("utf-8"):
            raise ValueError(f"Changed frozen diagnostic input: {path}")
    for relative, text in files.items():
        save_fixed(root / relative, text)
    for entry in additions:
        config = tomllib.loads((root / entry["config"]).read_text(encoding="utf-8"))
        validate_provenance_assets(config, root)
    updated = validate_plan(append_only(plan, additions), root)
    if queue_path.read_bytes() != original:
        raise ValueError("Queue changed during preparation; retry using the current snapshot")
    if apply:
        atomic_json(queue_path, updated)
    return {
        "applied": apply, "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(updated["jobs"]), "new_jobs": additions,
        "case_selection_sha256": additions[0]["provenance"]["case_selection_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queue", type=Path, default=ROOT / "experiments/queues/greedy_20261006.json"
    )
    parser.add_argument(
        "--apply", action="store_true", help="Explicit append; default prepares only"
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.queue, apply=args.apply), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
