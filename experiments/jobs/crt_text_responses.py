"""Run CRT text-response experiments without opening a notebook."""
# ruff: noqa: E402,I001

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from experiments.runners.config import (  # noqa: E402
    bool_or_none_list,
    int_list,
    load_toml,
    run_name,
    table,
    validate_provenance_assets,
)
from mindscopex_analysis import (
    CRT_FINAL_ANSWER_SYSTEM_PROMPT,
    DEFAULT_QWEN_CHAT_MODEL_IDS,
    clear_device_cache,
    generate_crt_response_suite,
    load_qwen_text_generation_model,
    lure_dataset_cases,
    lure_dataset_info,
    recommended_dtype_name,
    save_crt_markdown_report,
    save_qwen_text_responses,
    summarize_crt_accuracy,
    summarize_crt_accuracy_by_family,
)  # noqa: E402
from mindscopex_analysis.generation import qwen_recommended_sampling_kwargs  # noqa: E402


# preset -> committed dataset id (data/<id>.json) and per-family cap. See docs/datasets.md.
RUN_PRESETS = {
    "pilot": {"dataset": "crt_pilot", "limit_per_family": None},
    "hagendorff_smoke": {"dataset": "hagendorff_crt", "limit_per_family": 3},
    "hagendorff_full": {"dataset": "hagendorff_crt", "limit_per_family": None},
    "verbal_crt": {"dataset": "verbal_crt", "limit_per_family": None},
    "crt7_classic": {"dataset": "crt7_classic", "limit_per_family": None},
    "crt2": {"dataset": "crt2", "limit_per_family": None},
    "yax_crt_isomorph": {"dataset": "yax_crt_isomorph", "limit_per_family": None},
    # Fresh synthetic CRT (same schema/families as hagendorff_crt; no pretraining exposure).
    "crt_fresh_v1": {"dataset": "crt_fresh_v1", "limit_per_family": None},
    "crt_fresh_v2": {"dataset": "crt_fresh_v2", "limit_per_family": None},
    # Goal-affordance traps (240 = 60 scenarios x 4 conditions; binary_choice scoring).
    "goal_affordance_traps_v1": {"dataset": "goal_affordance_traps_v1", "limit_per_family": None},
    # v2: stipulated-constraint traps built to survive past 9B. Same four-condition
    # schema; families are the design levers, not surface topics.
    "goal_affordance_traps_v2": {"dataset": "goal_affordance_traps_v2", "limit_per_family": None},
    "goal_affordance_traps_v2_micro": {
        "dataset": "goal_affordance_traps_v2_micro",
        "limit_per_family": None,
    },
    # v2.1: three immediacy-dose levels plus two validity controls per scenario.
    "goal_affordance_traps_v21": {
        "dataset": "goal_affordance_traps_v21",
        "limit_per_family": None,
    },
    # Canonical-answer traps: modified famous problems, memorized-answer lure.
    "canonical_traps_v1": {"dataset": "canonical_traps_v1", "limit_per_family": None},
    # Development-only clean twins for the selected canonical-trap seeds. The
    # confirmation wording is sealed before calibration results are inspected;
    # both files reuse the same semantic seeds and are not independent samples.
    "canonical_clean_twins_calibration_v1": {
        "dataset": "canonical_clean_twins_calibration_v1",
        "limit_per_family": None,
    },
    "canonical_clean_twins_confirmation_v1": {
        "dataset": "canonical_clean_twins_confirmation_v1",
        "limit_per_family": None,
    },
    "canonical_trap_candidates_calibration_v1": {
        "dataset": "canonical_trap_candidates_calibration_v1",
        "limit_per_family": None,
    },
    "canonical_trap_candidates_confirmation_v1": {
        "dataset": "canonical_trap_candidates_confirmation_v1",
        "limit_per_family": None,
    },
    "canonical_trap_microsearch_calibration_v1": {
        "dataset": "canonical_trap_microsearch_calibration_v1",
        "limit_per_family": None,
    },
    "canonical_trap_microsearch_confirmation_v1": {
        "dataset": "canonical_trap_microsearch_confirmation_v1",
        "limit_per_family": None,
    },
    # Development-selected synthetic trap/clean candidates. Use explicit
    # [dataset].case_ids for model-specific behavioral confirmation.
    "frontier_qwen_matched_candidates_v1": {
        "dataset": "frontier_qwen_matched_candidates_v1",
        "limit_per_family": None,
    },
    "frontier_qwen_matched_candidates_round2_v1": {
        "dataset": "frontier_qwen_matched_candidates_round2_v1",
        "limit_per_family": None,
    },
    "trap_clean_rescue_dev_v1": {
        "dataset": "trap_clean_rescue_dev_v1",
        "limit_per_family": None,
    },
    "trap_clean_rescue_ab_dev_v1": {
        "dataset": "trap_clean_rescue_ab_dev_v1",
        "limit_per_family": None,
    },
    "hagendorff_same_answer_clean_dev_v1": {
        "dataset": "hagendorff_same_answer_clean_dev_v1",
        "limit_per_family": None,
    },
    "trap_clean_structural_expansion_dev_v1": {
        "dataset": "trap_clean_structural_expansion_dev_v1",
        "limit_per_family": None,
    },
    "trap_clean_structural_expansion_dev_v2": {
        "dataset": "trap_clean_structural_expansion_dev_v2",
        "limit_per_family": None,
    },
    # Back-compat aliases for the pre-rename preset names.
    "nature_smoke": {"dataset": "hagendorff_crt", "limit_per_family": 3},
    "nature_full": {"dataset": "hagendorff_crt", "limit_per_family": None},
}

PROTOCOLS = {
    "qwen_native": {
        "do_sample": True,
        "system_prompt": CRT_FINAL_ANSWER_SYSTEM_PROMPT,
        "max_retries": 2,
        "retry_protocol_issues": True,
        "retry_both": True,
    },
    "deterministic_replication": {
        "do_sample": False,
        "system_prompt": "",
        "max_retries": 0,
        "retry_protocol_issues": False,
        "retry_both": False,
    },
}


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _git_value(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            [
                "git",
                "-c",
                "filter.nbstripout.clean=cat",
                "-c",
                "filter.nbstripout.smudge=cat",
                "-c",
                "filter.nbstripout.required=false",
                *args,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return path


def _resolve_model_ids(raw: Any) -> list[str]:
    if raw is None:
        return list(DEFAULT_QWEN_CHAT_MODEL_IDS)
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise TypeError("[model].ids must be a string or list of strings")
    if raw == ["default"]:
        return list(DEFAULT_QWEN_CHAT_MODEL_IDS)
    return raw


def _generation_policy(generation_cfg, protocol, seeds):
    """Resolve actual free-answer decoding without coercing string booleans."""
    do_sample = generation_cfg.get("do_sample", protocol["do_sample"])
    num_beams = generation_cfg.get("num_beams", 1)
    if type(do_sample) is not bool:
        raise ValueError("generation.do_sample must be an explicit boolean")
    if type(num_beams) is not int or num_beams != 1:
        raise ValueError("Only generation.num_beams = 1 is supported")
    if not do_sample and len(seeds) != 1:
        raise ValueError("Greedy decoding requires exactly one seed; repeats add no evidence")
    if "temperature" in generation_cfg and (
        type(generation_cfg["temperature"]) not in {int, float}
        or generation_cfg["temperature"] != (1.0 if do_sample else 0.0)
    ):
        raise ValueError("temperature is a declaration only: sampling=1.0, greedy=0.0")
    return {
        "do_sample": do_sample,
        "num_beams": num_beams,
        "decoding": "sampling" if do_sample else "greedy",
        "temperature": 1.0 if do_sample else None,
        "sampling_parameters": "qwen_recommended_mode_defaults" if do_sample else None,
    }


def _filter_cases_by_ids(cases: list[Any], raw_case_ids: Any) -> list[Any]:
    """Select cases in explicit config order after the broader dataset filters."""

    if raw_case_ids is None:
        return cases
    if not isinstance(raw_case_ids, list) or not all(
        isinstance(case_id, str) for case_id in raw_case_ids
    ):
        raise TypeError("[dataset].case_ids must be a list of strings")

    seen: set[str] = set()
    duplicates: list[str] = []
    for case_id in raw_case_ids:
        if case_id in seen and case_id not in duplicates:
            duplicates.append(case_id)
        seen.add(case_id)
    if duplicates:
        raise ValueError(f"[dataset].case_ids contains duplicate IDs: {duplicates}")

    by_id = {case.case_id: case for case in cases}
    unknown = [case_id for case_id in raw_case_ids if case_id not in by_id]
    if unknown:
        raise ValueError(
            "[dataset].case_ids contains IDs unavailable after the families/"
            f"limit_per_family filters: {unknown}"
        )
    return [by_id[case_id] for case_id in raw_case_ids]


def _load_cases(config: dict[str, Any]) -> tuple[list[Any], str, str, str]:
    dataset_cfg = table(config, "dataset")
    preset_name = str(dataset_cfg.get("preset", "hagendorff_smoke"))
    if preset_name not in RUN_PRESETS:
        raise ValueError(f"Unknown dataset preset: {preset_name!r}. Options: {sorted(RUN_PRESETS)}")

    preset = RUN_PRESETS[preset_name]
    dataset_name = preset["dataset"]
    families = dataset_cfg.get("families")
    limit_per_family = dataset_cfg.get("limit_per_family", preset["limit_per_family"])
    cases = lure_dataset_cases(
        dataset_name,
        families=tuple(families) if families else None,
        limit_per_family=limit_per_family,
    )
    cases = _filter_cases_by_ids(cases, dataset_cfg.get("case_ids"))
    selection = _case_selection(config)
    if selection is not None:
        cases = _filter_cases_by_ids(cases, selection.get("case_ids"))
        if not cases:
            raise ValueError("A case-selection retry requires at least one selected case")
    source = lure_dataset_info(dataset_name).source
    dataset_reference = source.get("doi") or source.get("project_url") or dataset_name
    return cases, preset_name, dataset_name, dataset_reference


def _case_selection(config):
    dataset_path = table(config, "dataset").get("case_selection_path")
    probe_path = table(config, "probe").get("case_selection_path")
    if dataset_path and probe_path and dataset_path != probe_path:
        raise ValueError("Conflicting dataset/probe case_selection_path values")
    raw_path = dataset_path or probe_path
    if not raw_path:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        path = ROOT / path
    selection = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict) or not isinstance(selection.get("case_ids"), list):
        raise ValueError("case_selection_path requires a case_ids list")
    return selection


def _validate_retry_selection(selection, cases, model_ids, thinking_modes, seeds):
    """An ON-only greedy retry must match the source's exact case/mode/seed keys."""
    if selection is None:
        return
    source_model = selection.get("source_model_id")
    if source_model is not None and model_ids != [source_model]:
        raise ValueError("Retry source model differs from configured model")
    if "attempt_keys" not in selection:
        return
    raw_keys = selection["attempt_keys"]
    if not isinstance(raw_keys, list) or not raw_keys:
        raise ValueError("Retry attempt_keys must be a nonempty list")
    keys = []
    for row in raw_keys:
        if (not isinstance(row, dict) or not isinstance(row.get("case_id"), str)
                or type(row.get("enable_thinking")) is not bool
                or type(row.get("seed")) is not int):
            raise ValueError("Retry keys require string case, boolean mode, integer seed")
        keys.append((row["case_id"], row["enable_thinking"], row["seed"]))
    wanted = {(case.case_id, mode, seed) for case in cases
              for mode in thinking_modes for seed in seeds}
    if len(keys) != len(set(keys)) or set(keys) != wanted:
        raise ValueError("Retry config must match exact allowlisted case/mode/seed keys")


def _save_figures(
    responses: list[Any],
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_crt_accuracy(responses)
    family_summary = summarize_crt_accuracy_by_family(responses)
    written: list[Path] = []

    if summary:
        labels = [f"{row['model']}\n{row['mode']}" for row in summary]
        accuracy = [row["accuracy"] for row in summary]
        lure_rate = [row["lure_rate"] for row in summary]
        width = max(7.0, len(labels) * 1.1)
        fig, ax = plt.subplots(figsize=(width, 4.5), constrained_layout=True)
        x_positions = range(len(labels))
        ax.bar([x - 0.18 for x in x_positions], accuracy, width=0.36, label="accuracy")
        ax.bar([x + 0.18 for x in x_positions], lure_rate, width=0.36, label="lure rate")
        ax.set_xticks(list(x_positions), labels, rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Rate")
        ax.legend()
        path = figures_dir / "headline_accuracy.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)

    if family_summary:
        labels = [f"{row['model']}\n{row['mode']}\n{row['family']}" for row in family_summary]
        lure_rate = [row["lure_rate"] for row in family_summary]
        width = max(8.0, len(labels) * 0.8)
        fig, ax = plt.subplots(figsize=(width, 4.8), constrained_layout=True)
        ax.bar(range(len(labels)), lure_rate, color="#8f5fbf")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Lure rate")
        path = figures_dir / "family_lure_rate.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)

    return written


def _save_response_checkpoint(responses: list[Any], output_json: Path) -> None:
    """Publish only complete JSON; interruption must not erase earlier answers."""
    temporary = output_json.with_name(output_json.name + ".checkpoint.tmp")
    save_qwen_text_responses(responses, temporary)
    temporary.replace(output_json)


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    provenance_validation = validate_provenance_assets(config, ROOT)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if provenance_validation:
        _write_json(run_dir / "provenance_validation.json", provenance_validation)

    dataset_cases, preset_name, dataset_name, dataset_reference = _load_cases(config)
    model_cfg = table(config, "model")
    generation_cfg = table(config, "generation")
    protocol_name = str(generation_cfg.get("protocol", "qwen_native"))
    if protocol_name not in PROTOCOLS:
        raise ValueError(f"Unknown generation protocol: {protocol_name!r}")
    protocol = {**PROTOCOLS[protocol_name], **generation_cfg.get("overrides", {})}

    model_ids = _resolve_model_ids(model_cfg.get("ids"))
    seeds = int_list(generation_cfg.get("seeds"), default=(42,))
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError("Unique nonempty generation seeds required")
    policy = _generation_policy(generation_cfg, protocol, seeds)
    thinking_modes = bool_or_none_list(
        generation_cfg.get("thinking_modes"),
        default=(False, True),
    )
    dtype = model_cfg.get("dtype", "auto")
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    max_new_tokens = int(generation_cfg.get("max_new_tokens", 4096))
    output_mode = str(generation_cfg.get("output_mode", "free"))
    if output_mode not in {"free", "binary_choice"}:
        raise ValueError(f"Unknown [generation].output_mode={output_mode!r}")
    constrained = output_mode == "binary_choice"
    do_sample = policy["do_sample"]
    if constrained and not do_sample:
        raise ValueError("Greedy decoding is supported only for free, unconstrained output")
    max_retries = int(generation_cfg.get(
        "max_retries", protocol["max_retries"] if do_sample else 0
    ))
    if not do_sample and max_retries != 0:
        raise ValueError("Greedy decoding requires max_retries = 0")
    retry_protocol_issues = bool(
        generation_cfg.get("retry_protocol_issues", protocol["retry_protocol_issues"])
    )
    retry_both = bool(generation_cfg.get("retry_both", protocol["retry_both"]))
    system_prompt = str(generation_cfg.get("system_prompt", protocol["system_prompt"]))
    evaluation_role = table(config, "probe").get("evaluation_role")
    if evaluation_role is not None and (
        not isinstance(evaluation_role, str) or not evaluation_role.strip()
    ):
        raise ValueError("Explicit evaluation_role must be a nonempty string")
    device_map = model_cfg.get("device_map", "auto")
    selection = _case_selection(config)
    _validate_retry_selection(selection, dataset_cases, model_ids, thinking_modes, seeds)

    output_json = run_dir / "responses.json"
    report_md = run_dir / "summary.md"
    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.json"
    family_summary_path = run_dir / "family_summary.json"
    config_copy = run_dir / "config.toml"
    shutil.copyfile(config_path, config_copy)

    manifest = {
        "run_name": name,
        "job": "crt_text_responses",
        "started_at": _timestamp(),
        "config_path": str(config_path),
        "output_dir": str(run_dir),
        "dataset": dataset_name,
        "dataset_preset": preset_name,
        "dataset_reference": dataset_reference,
        "n_cases": len(dataset_cases),
        "selected_case_ids": [case.case_id for case in dataset_cases],
        "case_selection_path": (table(config, "dataset").get("case_selection_path")
                                or table(config, "probe").get("case_selection_path")),
        "retry_source_run_name": selection.get("source_run_name") if selection else None,
        "model_ids": model_ids,
        "seeds": seeds,
        "thinking_modes": thinking_modes,
        "generation_protocol": protocol_name,
        "effective_generation_policy": policy if not constrained else {
            "decoding": "constrained_choice",
            "free_answer_policy_applies": False,
            "reasoning_decoding": "qwen_recommended_sampling_defaults",
            "final_choice_decoding": "prefix_constrained",
        },
        "sampling_parameters_by_mode": {
            str(mode): qwen_recommended_sampling_kwargs(mode) if do_sample else {}
            for mode in thinking_modes
        } if not constrained else {},
        "output_mode": output_mode,
        "max_new_tokens": max_new_tokens,
        "max_retries": max_retries,
        "response_checkpoint_interval": 1,
        "response_checkpoint_format": "atomic_replace_completed_responses",
        "dtype": dtype,
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "git_commit": _git_value(["rev-parse", "HEAD"]),
        "git_status": _git_value(["status", "--short"]),
    }
    if evaluation_role is not None:
        manifest.update(
            evaluation_role=evaluation_role,
            diagnostic_metadata=table(config, "diagnostic"),
            system_prompt=system_prompt,
        )
    _write_json(manifest_path, manifest)

    responses: list[Any] = []
    start = time.time()

    def _on_progress(done: int, total: int, response: Any) -> None:
        responses.append(response)
        short = response.model_id.rsplit("/", 1)[-1]
        print(
            f"[{done}/{total}] {short} {response.mode} {response.case_id} "
            f"-> {response.answer_label}/{response.evaluation_label}",
            flush=True,
        )
        _save_response_checkpoint(responses, output_json)

    for model_id in model_ids:
        model, tokenizer = load_qwen_text_generation_model(
            model_id,
            device_map=device_map,
            dtype=dtype,
        )
        try:
            for seed in seeds:
                print(f"Running {model_id} seed={seed} cases={len(dataset_cases)}", flush=True)
                generate_crt_response_suite(
                    model,
                    tokenizer,
                    dataset_cases,
                    model_id=model_id,
                    thinking_modes=thinking_modes,
                    use_chat_template=True,
                    system_prompt=system_prompt,
                    # The config is the experiment record.  In particular, reasoning-
                    # budget follow-ups on large models must not be silently reset to
                    # 2,048 tokens here.
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    generation_kwargs={"num_beams": policy["num_beams"]},
                    seed=seed,
                    max_retries=max_retries,
                    retry_protocol_issues=retry_protocol_issues,
                    retry_both=retry_both,
                    constrained=constrained,
                    progress_callback=_on_progress,
                )
                _save_response_checkpoint(responses, output_json)
                save_crt_markdown_report(
                    responses,
                    report_md,
                    dataset_name=f"{dataset_name}:{protocol_name}",
                    dataset_reference=dataset_reference,
                )
                _write_json(summary_path, summarize_crt_accuracy(responses))
                _write_json(family_summary_path, summarize_crt_accuracy_by_family(responses))
        finally:
            del model
            del tokenizer
            clear_device_cache()

    figure_paths = _save_figures(responses, run_dir / "figures")
    manifest.update(
        {
            "finished_at": _timestamp(),
            "elapsed_seconds": round(time.time() - start, 3),
            "n_responses": len(responses),
            "artifacts": {
                "responses": str(output_json),
                "summary_markdown": str(report_md),
                "summary_json": str(summary_path),
                "family_summary_json": str(family_summary_path),
                "figures": [str(path) for path in figure_paths],
            },
        }
    )
    _write_json(manifest_path, manifest)
    print(f"ARTIFACT_DIR={run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", default=Path("outputs/experiments"), type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
