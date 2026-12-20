"""Build a separate fixed-deadline greedy queue; never alter sampled results."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.runners.overnight_research import atomic_json, validate_plan

PREFIX = "research_20261006_greedy"
COHORT = "experiments/assets/research_20261006_common_dev_cohort.json"
SEED = 42
SYSTEM = (
    "Give the final answer as exactly one number. "
    "Do not include units, words, labels, or explanation in the final answer."
)


def quoted(value):
    return json.dumps(value, ensure_ascii=False)


def save_config(name, content):
    path = ROOT / "experiments/configs" / (name + ".toml")
    text = "# New greedy experiment. Earlier sampled runs are preserved.\n" + content
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Refusing to replace an existing different config: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path.relative_to(ROOT).as_posix()


def remote_tables():
    return (
        '\n[colab]\ngpu = "G4"\n\n[remote]\nsource = "archive"\n'
        'repo_dir = "/content/mindscopex_analysis"\n'
        'output_root = "/content/mindscopex_artifacts"\n'
    )


def job(
    name,
    config,
    question,
    *,
    timeout=10800,
    dependencies=(),
    analyzer="analyze_overnight_run.py",
    when=None,
):
    result = {
        "id": name,
        "config": config,
        "study_question": question,
        "timeout_seconds": timeout,
        "max_attempts": 1,
        "collection_timeout_seconds": 600,
        "max_collection_attempts": 3,
        "min_remaining_seconds": 1800 if timeout >= 10800 else 900,
        "evaluation_role": "development",
        "decoding": "greedy",
        "analysis": [
            {"argv": ["{python}", "scripts/" + analyzer, "{run_dir}"], "timeout_seconds": 300}
        ],
    }
    if dependencies:
        result["depends_on"] = list(dependencies)
    if when:
        result["when"] = when
    return result


def behavior(size, chunk, *, retry=False):
    base = f"{PREFIX}_behavior_{size}_common_c{chunk:02d}_4096"
    name = base.replace("_4096", "_8192_retry") if retry else base
    case_path = (
        f"experiments/assets/overnight_generated/{base}_truncated_cases.json"
        if retry
        else f"experiments/assets/research_20261006_common_dev_chunk{chunk:02d}.json"
    )
    content = f"""[run]
name = {quoted(name)}
job = "cohort_reasoning_behavior"
resume = true

[model]
id = "Qwen/Qwen3.5-{size.upper()}"
dtype = "auto"
device_map = "auto"

[generation]
do_sample = false
num_beams = 1
seeds = [{SEED}]
enable_thinking = {"true" if retry else "[false, true]"}
max_new_tokens = {8192 if retry else 4096}
non_thinking_max_new_tokens = 64
thinking_max_new_tokens = {8192 if retry else 4096}
system_prompt = {quoted(SYSTEM)}

[probe]
cohort_path = {quoted(COHORT)}
case_selection_path = {quoted(case_path)}
include_numeric_controls = false
""" + remote_tables()
    condition = (
        {
            "job": base,
            "relative_path": "analysis.json",
            "json_key": "signals.reasoning_truncated_cases",
            "op": ">",
            "value": 0,
        }
        if retry
        else None
    )
    return job(
        name,
        save_config(name, content),
        (
            "Fixed same-answer DEV pairs, OFF/ON greedy; "
            "exact truncated ON attempts only at larger budget."
        )
        if retry
        else (
            "All prespecified DEV pairs; OFF64/ON4096 greedy, complete/truncated/format separated."
        ),
        when=condition,
    )


def external(chunk, *, retry=False):
    source = json.loads(
        (ROOT / "src/mindscopex_analysis/data/hagendorff_crt.json").read_text(encoding="utf-8")
    )
    ids = [row["case_id"] for row in source["cases"]][25 * (chunk - 1) : 25 * chunk]
    base = f"{PREFIX}_hagendorff_9b_c{chunk:02d}_4096"
    name = base.replace("_4096", "_8192_retry") if retry else base
    selection = (
        (
            'case_selection_path = "experiments/assets/overnight_generated/'
            f'{base}_truncated_cases.json"'
        )
        if retry
        else "case_ids = " + quoted(ids)
    )
    content = f"""[run]
name = {quoted(name)}
job = "crt_text_responses"

[dataset]
preset = "hagendorff_full"
{selection}

[model]
ids = ["Qwen/Qwen3.5-9B"]
dtype = "auto"
device_map = "auto"

[generation]
protocol = "qwen_native"
do_sample = false
num_beams = 1
seeds = [{SEED}]
thinking_modes = {"[true]" if retry else "[false, true]"}
output_mode = "free"
max_new_tokens = {8192 if retry else 4096}
max_retries = 0
system_prompt = {quoted(SYSTEM)}
""" + remote_tables()
    condition = (
        {
            "job": base,
            "relative_path": "analysis.json",
            "json_key": "signals.reasoning_truncated_cases",
            "op": ">",
            "value": 0,
        }
        if retry
        else None
    )
    return job(
        name,
        save_config(name, content),
        (
            "External CRT150 fixed shard; native unconstrained numeric answers; "
            "no post-outcome question selection."
        ),
        analyzer="analyze_greedy_crt_run.py",
        when=condition,
    )


def sae(
    name_suffix,
    template,
    *,
    cohort_path=None,
    cases=None,
    bank=None,
    fractions=None,
    dependencies=(),
    when=None,
):
    name = PREFIX + "_" + name_suffix
    content = (ROOT / "experiments/configs" / template).read_text(encoding="utf-8")
    import re

    content = re.sub(r"^name = .*$", "name = " + quoted(name), content, flags=re.M)
    content = re.sub(
        r"^seeds = .*$", f"seeds = [{SEED}]\ndo_sample = false\nnum_beams = 1", content, flags=re.M
    )
    if fractions:
        content = re.sub(
            r"^fractions = .*$", "fractions = " + quoted(fractions), content, flags=re.M
        )
    if bank:
        content = re.sub(
            r"^feature_bank_path = .*$", "feature_bank_path = " + quoted(bank), content, flags=re.M
        )
    if cohort_path:
        content = re.sub(r"^cohort_path = .*\n", "", content, flags=re.M)
        content = content.replace(
            "[probe]\n", "[probe]\ncohort_path = " + quoted(cohort_path) + "\n"
        )
    if cases is False:
        content = re.sub(r"^case_selection_path = .*\n", "", content, flags=re.M)
    elif cases:
        content = re.sub(
            r"^case_selection_path = .*$",
            "case_selection_path = " + quoted(cases),
            content,
            flags=re.M,
        )
    return job(
        name,
        save_config(name, content),
        (
            "Frozen SAE IDs, own positive recipient coefficients, greedy; "
            "original-correct and matched random controls retained."
        ),
        timeout=7200,
        dependencies=dependencies,
        when=when,
    )


def build_plan():
    # First three jobs can run concurrently: behavior, external behavior, frozen causal anchor.
    jobs = [
        behavior("27b", 1),
        external(1),
        sae(
            "l47_anchor",
            "research_20261006_l47_group_confirmation.toml",
            fractions=[0.25, 0.5, 1.0],
        ),
    ]
    jobs.append(
        sae(
            "l55_anchor",
            "research_20261006_l55_group_confirmation.toml",
            fractions=[0.25, 0.5, 1.0],
        )
    )
    jobs.extend([behavior("27b", 1, retry=True), external(1, retry=True)])
    for chunk in range(2, 6):
        jobs.extend([behavior("27b", chunk), behavior("27b", chunk, retry=True)])
    jobs.extend(
        [
            sae(
                "l47_type_matrix",
                "research_20261006_l47_group_matrix.toml",
                cohort_path=COHORT,
                cases=False,
                fractions=[0.25, 0.5, 1.0],
            ),
            sae(
                "l55_type_matrix",
                "research_20261006_l55_group_matrix.toml",
                cohort_path=COHORT,
                cases=False,
                fractions=[0.25, 0.5, 1.0],
            ),
            sae(
                "l47_premise_decompose",
                "research_20261006_l47_premise_refinement.toml",
                fractions=[0.5, 1.0],
            ),
            sae(
                "l55_top24_decompose",
                "research_20261006_l55_top24_refinement.toml",
                fractions=[0.5, 1.0],
            ),
        ]
    )
    for chunk in range(2, 7):
        jobs.extend([external(chunk), external(chunk, retry=True)])
    for chunk in range(1, 6):
        jobs.extend([behavior("9b", chunk), behavior("9b", chunk, retry=True)])
    # New greedy discoveries are DEV-only, and frozen before confirmation, not final results.
    for layer in (47, 55):
        jobs.append(
            sae(
                f"new_types_l{layer}_discovery",
                f"research_20261006_new_types_l{layer}_discovery.toml",
                fractions=[0.5, 1.0],
            )
        )
    return validate_plan(
        {
            "deadline": "2026-10-06T23:00:00+09:00",
            "session_prefix": "greedy1006",
            "sessions": ["greedy1006-a", "greedy1006-b", "greedy1006-c"],
            "adopt_sessions": [],
            "cleanup_reserve_seconds": 300,
            "queue_extension_grace_seconds": 54000,
            "checkpoint_interval_seconds": 300,
            "session_retry_seconds": 600,
            "collection_retry_delay_seconds": 120,
            "remote_health_probes": True,
            "notion_page_id": "3f00df78-43fe-8137-a20b-c01e930af603",
            "evaluation_role": "development",
            "decoding": "greedy",
            "jobs": jobs,
        },
        ROOT,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "experiments/queues/greedy_20261006.json"
    )
    args = parser.parse_args()
    plan = build_plan()
    if args.output.exists() and json.loads(args.output.read_text(encoding="utf-8")) != plan:
        parser.error("Refusing to replace an existing different live queue")
    atomic_json(args.output, plan)
    print(
        json.dumps(
            {
                "plan": str(args.output),
                "jobs": len(plan["jobs"]),
                "first_jobs": [j["id"] for j in plan["jobs"][:3]],
                "deadline": plan["deadline"],
            }
        )
    )


if __name__ == "__main__":
    main()
