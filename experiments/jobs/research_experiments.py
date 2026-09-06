"""Rigorous CRT lure-feature study as a Colab job.

Where the `notebooks/` explore one case at a time, this job runs the controlled
study: discover the lure feature on a *discovery split* of a real CRT dataset,
then apply it to *held-out* items, measured against a random-direction null and
read out both as teacher-forced margin and as constrained binary-choice accuracy.

Kinds:
    phenomenon          baseline lure margin over a dataset (establish the effect)
    discover            train-split localization + generalizing feature + null
    causal_heldout      apply the discovered feature to the held-out split (margin)
    control_specificity hostile vs matched-control margin delta (specificity)
    behavioral          constrained correct-vs-lure accuracy with/without feature steering
    study               all of the above (margin phase, then generation phase)

Datasets follow docs/datasets.md (default hagendorff_crt: 150 items, 3 families,
matched controls). See docs/study_design.md.
"""
# ruff: noqa: E402,I001

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.runners.config import load_toml, run_name, table
from mindscopex_analysis import (
    DEFAULT_ANALYSIS_PROFILE_KEY,
    aggregate_feature_effect,
    answer_logprob_margin,
    clear_device_cache,
    control_specificity_rows,
    default_sae_device,
    discover_generalizing_feature,
    dtype_from_name,
    evaluate_feature_null,
    family_balanced_subset,
    get_qwen35_analysis_profile,
    instruct_lure_cases,
    load_qwen_language_model,
    load_qwen_scope_sae,
    load_qwen_text_generation_model,
    lure_dataset_cases,
    null_summary,
    random_direction_null_for_feature,
    recommended_dtype_name,
    condition_twin_lookup,
    split_lure_cases,
    stratum_from_note,
    steer_generation_labels,
)

DEFAULT_STEER_COEFFICIENTS = (0.0, -2.0, -4.0, -8.0)

# Which model each kind needs: nnsight LM for margins, HF model for generation.
MARGIN_KINDS = (
    "phenomenon",
    "discover",
    "causal_heldout",
    "control_specificity",
    "condition_specificity",
)
GEN_KINDS = ("behavioral",)
FEATURE_KINDS = (
    "causal_heldout",
    "control_specificity",
    "condition_specificity",
    "behavioral",
)

META_KINDS: dict[str, tuple[str, ...]] = {
    "study": (
        "phenomenon",
        "discover",
        "control_specificity",
        "causal_heldout",
        "behavioral",
    ),
    # Margin-only study (skips free-generation) for large models where loading a
    # second HF generation model and decoding is impractical.
    "study_margin": (
        "phenomenon",
        "discover",
        "control_specificity",
        "causal_heldout",
    ),
    # Multi-condition sets (goal_affordance_traps) carry no matched control_prompt,
    # so specificity is tested by the counterfactual sign flip instead.
    "study_affordance": (
        "phenomenon",
        "discover",
        "causal_heldout",
        "condition_specificity",
    ),
}


# --------------------------------------------------------------------------- io


def _log(message: str) -> None:
    print(f"[study] {message}", flush=True)


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _git_value(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    return path


def _float_list(value: Any, default: Sequence[float]) -> list[float]:
    if value is None:
        return list(default)
    if not isinstance(value, list) or not all(isinstance(item, (int, float)) for item in value):
        raise TypeError(f"Expected a list of numbers, got {value!r}")
    return [float(item) for item in value]


def _int_list_or_none(value: Any) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        raise TypeError(f"Expected a list of ints, got {value!r}")
    return [int(item) for item in value]


def _safe_plot(fn: Callable[[], Any], path: Path) -> str | None:
    try:
        fn()
        return str(path)
    except Exception as exc:
        print(f"plot failed for {path.name}: {exc}", flush=True)
        return None


# ------------------------------------------------------------------- profile


def _resolve_env(config: dict[str, Any]) -> dict[str, Any]:
    model_cfg = table(config, "model")
    profile = get_qwen35_analysis_profile(
        str(model_cfg.get("profile", DEFAULT_ANALYSIS_PROFILE_KEY))
    )
    dtype = model_cfg.get("dtype", "auto")
    dtype = recommended_dtype_name() if dtype == "auto" else str(dtype)
    sae_device = model_cfg.get("sae_device", "auto")
    sae_device = default_sae_device() if sae_device == "auto" else str(sae_device)
    sae_dtype = model_cfg.get("sae_dtype", "auto")
    sae_dtype = dtype if sae_dtype == "auto" else str(sae_dtype)
    # Cap GPU memory so accelerate leaves headroom for activations and for
    # streaming CPU-offloaded weights during the forward pass. Without this,
    # device_map="auto" packs the GPU ~100% full and big models OOM mid-forward.
    max_memory = None
    gpu_gib = model_cfg.get("gpu_max_memory_gib")
    if gpu_gib is not None:
        cpu_gib = int(model_cfg.get("cpu_max_memory_gib", 100))
        max_memory = {0: f"{int(gpu_gib)}GiB", "cpu": f"{cpu_gib}GiB"}
    return {
        "profile": profile,
        "model_id": profile.analysis_model_id,
        "repo_id": profile.sae_repo_id,
        "dtype": dtype,
        "device_map": model_cfg.get("device_map", "auto"),
        "max_memory": max_memory,
        "sae_device": sae_device,
        "sae_dtype": sae_dtype,
    }


def _load_sae(env: dict[str, Any], layer: int) -> Any:
    return load_qwen_scope_sae(
        env["repo_id"],
        int(layer),
        device=env["sae_device"],
        dtype=dtype_from_name(env["sae_dtype"]),
    )


# ------------------------------------------------------------------- cases


def _load_splits(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = table(config, "data")
    dataset = str(data_cfg.get("dataset", "hagendorff_crt"))
    families = data_cfg.get("families") or None
    limit = data_cfg.get("limit_per_family", 0)
    limit = None if not limit else int(limit)
    cases = lure_dataset_cases(
        dataset,
        families=tuple(families) if families else None,
        limit_per_family=limit,
    )
    # Multi-condition sets (goal_affordance_traps) encode the condition as a case_id
    # suffix. Keep only the requested conditions so discovery is not diluted by the
    # controls -- the counterfactual condition even swaps correct/lure.
    conditions = data_cfg.get("conditions") or None
    if conditions:
        suffixes = tuple(f"_{name}" for name in conditions)
        cases = [case for case in cases if case.case_id.endswith(suffixes)]
        if not cases:
            raise ValueError(f"No {dataset!r} cases match conditions {list(conditions)}")
    if bool(data_cfg.get("instruction", True)):
        cases = instruct_lure_cases(cases)
    train_frac = float(data_cfg.get("train_frac", 0.6))
    split_seed = int(data_cfg.get("split_seed", 0))
    group_key = str(data_cfg.get("group_key", "pair_id"))
    assignment = str(data_cfg.get("split_assignment", "quantile"))

    # "family" keeps the historical stratum. "note:<key>" stratifies on a
    # measured field in the case note -- canonical_traps_v1 carries
    # `qwen27b_status`, so the held-out split can be guaranteed to contain
    # items where the phenomenon is present on the model under study rather
    # than leaving that to the hash.
    stratify_by = str(data_cfg.get("stratify_by", "family"))
    stratum_of = None
    stratify_by_family = True
    if stratify_by.startswith("note:"):
        stratum_of = stratum_from_note(stratify_by.split(":", 1)[1])
    elif stratify_by == "none":
        stratify_by_family = False
    elif stratify_by != "family":
        raise ValueError(
            f"[data].stratify_by must be 'family', 'none' or 'note:<key>'; got {stratify_by!r}"
        )

    train, test = split_lure_cases(
        cases,
        train_frac=train_frac,
        seed=split_seed,
        stratify_by_family=stratify_by_family,
        group_key=group_key,
        stratum_of=stratum_of,
        assignment=assignment,
    )
    strata = Counter((stratum_of(case) if stratum_of else case.family) for case in test)
    _log(
        f"split: train={len(train)} test={len(test)} "
        f"(group={group_key}, stratify={stratify_by}, {assignment}); "
        f"held-out strata={dict(sorted(strata.items()))}"
    )
    return {
        "dataset": dataset,
        "all": cases,
        "train": train,
        "test": test,
        "train_frac": train_frac,
        "split_seed": split_seed,
        "group_key": group_key,
        "stratify_by": stratify_by,
        "split_assignment": assignment,
    }


# ------------------------------------------------------------------- feature


def _pair_with_controls(
    cases: Sequence[Any],
    config: dict[str, Any],
    control_condition: str,
) -> tuple[list[Any], list[Any]]:
    """Pair each case with its same-scenario twin in ``control_condition``.

    Multi-condition sets encode the condition as a case_id suffix, so the twin is
    the same pair_id under a different suffix. Cases without a twin are dropped --
    a cue effect is undefined without the no-cue comparison.
    """

    data_cfg = table(config, "data")
    dataset = str(data_cfg.get("dataset", "hagendorff_crt"))
    everything = lure_dataset_cases(dataset)
    if bool(data_cfg.get("instruction", True)):
        everything = instruct_lure_cases(everything)
    by_id = {case.case_id: case for case in everything}

    conditions = data_cfg.get("conditions") or ()
    if not conditions:
        raise ValueError("[data].conditions is required to pair cases with control twins")

    paired: list[Any] = []
    controls: list[Any] = []
    dropped: list[str] = []
    for case in cases:
        suffix = next(
            (f"_{name}" for name in conditions if case.case_id.endswith(f"_{name}")),
            None,
        )
        if suffix is None:
            dropped.append(case.case_id)
            continue
        twin = by_id.get(f"{case.case_id[: -len(suffix)]}_{control_condition}")
        if twin is None:
            dropped.append(case.case_id)
            continue
        # The control must keep the case's answer mapping. The counterfactual twin
        # swaps correct and lure, so differencing against it ADDS the two magnitudes
        # instead of cancelling the shared baseline -- that is the specificity gate,
        # not a discovery control, and using it here would make the check circular.
        if twin.correct_answer != case.correct_answer or twin.lure_answer != case.lure_answer:
            raise ValueError(
                f"{control_condition!r} twin of {case.case_id!r} does not share its answer "
                "mapping; a discovery control must differ from the case only by the cue"
            )
        paired.append(case)
        controls.append(twin)
    if not paired:
        raise ValueError(f"no case had a {control_condition!r} twin; cannot score the cue effect")
    if dropped:
        _log(f"pairing: dropped {len(dropped)} case(s) with no {control_condition} twin")
    return paired, controls


def _null_rank_key(report: dict[str, Any]) -> tuple[float, float, float]:
    """Rank candidates by how well they survive the strict nulls, not by raw size.

    Selection-adjusted percentile first (it already folds in the search size), then
    the peer-feature percentile, then the effect. Missing percentiles sort last so a
    candidate with no peer pool can never win on a technicality.
    """

    def _value(key: str) -> float:
        value = report.get(key)
        return float(value) if value is not None else float("-inf")

    return (
        _value("selection_adjusted_percentile"),
        _value("peer_feature_percentile"),
        float(report.get("observed_mean_delta") or 0.0),
    )


def _discover_study_feature(
    lm: Any,
    train_cases: Sequence[Any],
    config: dict[str, Any],
    env: dict[str, Any],
) -> dict[str, Any]:
    # Validate the config before touching the model, so a misconfigured run fails in
    # a second rather than after loading a 27B checkpoint.
    dcfg = table(config, "discover")
    select_by = str(dcfg.get("select_by", "null_z"))
    if select_by not in {"null_z", "mean_delta", "selection_adjusted"}:
        raise ValueError(f"Unknown [discover].select_by={select_by!r}")
    objective = str(dcfg.get("objective", "hostile_margin"))
    if objective not in {"hostile_margin", "cue_effect"}:
        raise ValueError(f"Unknown [discover].objective={objective!r}")
    ncfg = table(config, "null")
    strong_null = bool(ncfg.get("selection_adjusted", select_by == "selection_adjusted"))
    if objective == "cue_effect" and not strong_null:
        # The cheap per-layer screen still scores the raw hostile margin, so without
        # the strong-null stage the cross-layer winner would be chosen on exactly the
        # statistic this objective exists to replace.
        raise ValueError(
            "[discover].objective='cue_effect' requires [null].selection_adjusted=true; "
            "the per-layer screen still ranks the raw hostile margin"
        )

    profile = env["profile"]
    layers = _int_list_or_none(dcfg.get("layers")) or list(profile.scan_layers)
    candidate_top_n = int(dcfg.get("candidate_top_n", 12))
    min_active_cases = int(dcfg.get("min_active_cases", 2))
    max_candidates = int(dcfg.get("max_candidates", 40))
    max_cases = int(dcfg.get("max_cases", 30))
    coefficient = float(dcfg.get("coefficient", 1.0))
    intervention_mode = str(dcfg.get("intervention_mode", "remove_activation"))
    null_samples = int(dcfg.get("null_samples", 32))
    null_seed = int(dcfg.get("null_seed", 0))
    null_cases = int(dcfg.get("null_cases", 6))
    # Strong-null stage: the per-layer null above is a cheap screen. This one scores
    # the surviving candidates against matched-norm peer features and corrects for
    # the size of the search, which is what the winner is actually reported on.
    control_condition = str(dcfg.get("control_condition", "neutral"))
    null_top_m = int(ncfg.get("top_m", 3))
    null_panel_cases = int(ncfg.get("panel_cases", null_cases))
    gaussian_draws = int(ncfg.get("gaussian_draws", 100))
    peer_draws = int(ncfg.get("peer_draws", 100))
    null_bootstrap = int(ncfg.get("bootstrap", 20000))

    discovery_pool = list(train_cases)
    subset_controls: list[Any] | None = None
    if objective == "cue_effect":
        # Pair first, then balance: pairing can drop items, and balancing a list that
        # later loses members returns neither the requested size nor the balance.
        discovery_pool, _ = _pair_with_controls(discovery_pool, config, control_condition)
    subset = family_balanced_subset(discovery_pool, max_cases=max_cases)
    if objective == "cue_effect":
        # Rank on what the cue added, not on the raw hostile margin: the hostile
        # margin also contains the model's baseline preference, and a feature that
        # only weakens that scores just as well while explaining nothing about the
        # trap. Pairing each item with its own no-cue twin cancels the shared part.
        subset, subset_controls = _pair_with_controls(subset, config, control_condition)
        _log(f"objective=cue_effect: {len(subset)} hostile/{control_condition} pairs")
    discovery_ids = {case.case_id for case in subset}
    localization: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_score = float("-inf")
    best_sae = None
    best_feature_rows: list[dict[str, Any]] = []

    for layer in layers:
        _log(f"discover: layer {int(layer)} on {len(subset)} train items")
        sae = _load_sae(env, int(layer))
        rows = discover_generalizing_feature(
            lm,
            subset,
            layer=int(layer),
            sae=sae,
            candidate_top_n=candidate_top_n,
            min_active_cases=min_active_cases,
            max_candidates=max_candidates,
            coefficient=coefficient,
            intervention_mode=intervention_mode,
            control_cases=subset_controls,
            progress=_log,
        )
        if not rows:
            del sae
            clear_device_cache()
            continue
        all_candidates.extend(rows)
        top = rows[0]
        # Null over several cases rather than one. random_direction_margin_deltas
        # seeds its own generator, so sample i is the *same* random direction for
        # every case (scaled to each case's matched norm); averaging column-wise
        # therefore gives the null distribution of the mean delta -- the statistic
        # we actually rank features by. A single-case null is far too noisy for that.
        # ...and it must not be scored on the DISCOVERY items. `top` was chosen to
        # maximise the delta over `subset`, so measuring it on a prefix of `subset`
        # reports its overfit maximum, while the random directions it is compared
        # against were never selected for anything. The z is inflated by exactly the
        # search, which is the bias the whole screen exists to control for. This is
        # the same defect that was fixed for the strong-null panel; the screen kept
        # it until it was caught by an audit of the run artifacts.
        screen_pool = [case for case in train_cases if case.case_id not in discovery_ids]
        if len(screen_pool) < max(1, null_cases):
            _log(
                f"screen null: only {len(screen_pool)} train items sit outside the discovery "
                "subset; falling back to the discovery items (screen_null_z is IN-SAMPLE "
                "and must not be quoted as evidence)"
            )
            screen_pool = list(subset)
            screen_in_sample = True
        else:
            screen_in_sample = False
        null_subset = family_balanced_subset(screen_pool, max_cases=max(1, null_cases))
        observed_deltas: list[float] = []
        null_by_case: list[list[float]] = []
        for case in null_subset:
            case_effect = aggregate_feature_effect(
                lm,
                [case],
                layer=int(layer),
                sae=sae,
                feature_id=int(top["feature_id"]),
                coefficient=coefficient,
                intervention_mode=intervention_mode,
            )
            case_row = case_effect["per_case"][0]
            observed_deltas.append(float(case_row["margin_delta"]))
            null_by_case.append(
                random_direction_null_for_feature(
                    lm,
                    case,
                    layer=int(layer),
                    sae=sae,
                    feature_id=int(top["feature_id"]),
                    feature_value=float(case_row["feature_value"]),
                    coefficient=coefficient,
                    n_samples=null_samples,
                    seed=null_seed,
                    baseline_margin=float(case_row["baseline_margin"]),
                )
            )
        observed_mean = sum(observed_deltas) / len(observed_deltas)
        draws = min(len(values) for values in null_by_case)
        null_means = [
            sum(values[index] for values in null_by_case) / len(null_by_case)
            for index in range(draws)
        ]
        summary = null_summary(observed_mean, null_means)
        # The screen always scores the RAW hostile margin on its own small subset, so
        # its columns are named apart from the objective's. Putting a cue effect and a
        # hostile-margin null z in one row under generic names reads as a failed null
        # when the two numbers simply measure different things.
        entry = {
            "layer": int(layer),
            "feature_id": int(top["feature_id"]),
            "objective": objective,
            "mean_margin_delta": top["mean_margin_delta"],
            "mean_hostile_delta": top.get("mean_hostile_delta"),
            "mean_control_delta": top.get("mean_control_delta"),
            "frac_positive": top["frac_positive"],
            "active_in_cases": top["active_in_cases"],
            "screen_n_cases": len(null_subset),
            # False is the honest case: the screen was scored on items the candidate
            # was NOT selected on. True means the fallback fired and the number is
            # selection-inflated -- a reader has to be able to tell them apart.
            "screen_in_sample": screen_in_sample,
            "screen_hostile_delta": observed_mean,
            "screen_null_mean": summary["null_mean"],
            "screen_null_z": summary["z"],
            "screen_null_percentile": summary["percentile"],
        }
        localization.append(entry)
        _log(
            f"discover: layer {int(layer)} feature {int(top['feature_id'])} "
            f"delta={top['mean_margin_delta']:+.4f} "
            f"screen_null_z="
            f"{'n/a' if entry['screen_null_z'] is None else format(entry['screen_null_z'], '+.2f')}"
        )
        # Selecting on raw mean delta picks whichever feature has the largest
        # outliers; ranking by null_z asks the question the study actually cares
        # about -- does this direction beat matched random directions?
        if select_by == "null_z":
            score = (
                float("-inf") if entry["screen_null_z"] is None else float(entry["screen_null_z"])
            )
        else:
            score = float(top["mean_margin_delta"])
        if best is None or score > best_score:
            if best_sae is not None:
                del best_sae
                clear_device_cache()
            best = {
                **top,
                "layer": int(layer),
                "screen_null_z": entry["screen_null_z"],
                "select_score": score,
            }
            best_score = score
            best_sae = sae
            best_feature_rows = rows
        else:
            del sae
            clear_device_cache()

    if best is None:
        raise RuntimeError("discovery found no candidate features on the train split")

    null_reports: list[dict[str, Any]] = []
    if strong_null and all_candidates:
        # The cheap per-layer screen ranks by mean delta, which favours whichever
        # candidate has the largest outliers. Re-score the survivors against peer
        # features that fire at the same site, and against the size of the search.
        eligible = all_candidates
        if objective == "cue_effect":
            # delta(hostile) - delta(control) is maximised just as well by damaging the
            # control, so require the hostile arm to move in the claimed direction
            # before a candidate may compete.
            eligible = [
                row for row in all_candidates if float(row.get("mean_hostile_delta") or 0.0) > 0.0
            ]
            _log(
                f"sign gate: {len(eligible)}/{len(all_candidates)} candidates raise the hostile arm"
            )
            if not eligible:
                raise RuntimeError(
                    "no candidate raised the hostile arm; a cue effect carried entirely by "
                    "the control arm is not evidence of a lure feature"
                )
        ranked = sorted(eligible, key=lambda r: -float(r["mean_margin_delta"]))[:null_top_m]
        # The panel must not be the discovery items. family_balanced_subset is a
        # deterministic round-robin from index 0, so a smaller call returns a PREFIX
        # of the larger one -- the "null" would otherwise be scored in-sample.
        panel_pool = [case for case in train_cases if case.case_id not in discovery_ids]
        if len(panel_pool) < null_panel_cases:
            _log(
                f"strong null: only {len(panel_pool)} train items sit outside the discovery "
                "subset; falling back to the full train split (panel overlaps discovery)"
            )
            panel_pool = list(train_cases)
        panel_controls: list[Any] | None = None
        if objective == "cue_effect":
            panel_pool, _ = _pair_with_controls(panel_pool, config, control_condition)
        panel = family_balanced_subset(panel_pool, max_cases=null_panel_cases)
        if objective == "cue_effect":
            panel, panel_controls = _pair_with_controls(panel, config, control_condition)
        selection_k = max(1, len(eligible))
        _log(
            f"strong null: {len(ranked)} candidates x {len(panel)} items "
            f"({gaussian_draws} gaussian + {peer_draws} peer draws, selection_k={selection_k})"
        )
        best_report: dict[str, Any] | None = None
        for rank, candidate in enumerate(ranked, start=1):
            layer = int(candidate["layer"])
            candidate_sae = _load_sae(env, layer)
            report = evaluate_feature_null(
                lm,
                panel,
                layer=layer,
                sae=candidate_sae,
                feature_id=int(candidate["feature_id"]),
                control_cases=panel_controls,
                gaussian_draws=gaussian_draws,
                peer_draws=peer_draws,
                selection_k=selection_k,
                bootstrap=null_bootstrap,
                seed=null_seed,
                coefficient=coefficient,
                intervention_mode=intervention_mode,
            )
            report["mean_margin_delta"] = float(candidate["mean_margin_delta"])
            report["frac_positive"] = float(candidate["frac_positive"])
            report["active_in_cases"] = int(candidate["active_in_cases"])
            null_reports.append(report)
            _log(
                f"strong null [{rank}/{len(ranked)}] L{layer} #{candidate['feature_id']}: "
                f"peer pct {report['peer_feature_percentile']} | "
                f"selection-adjusted p {report['selection_adjusted_p']}"
            )
            if best_report is None or _null_rank_key(report) > _null_rank_key(best_report):
                if best_sae is not None:
                    del best_sae
                    clear_device_cache()
                best_report = report
                best_sae = candidate_sae
                best = {
                    **candidate,
                    "layer": layer,
                    "peer_feature_percentile": report["peer_feature_percentile"],
                    "gaussian_percentile": report["gaussian_percentile"],
                    "selection_adjusted_percentile": report["selection_adjusted_percentile"],
                    "selection_adjusted_p": report["selection_adjusted_p"],
                    "select_score": _null_rank_key(report),
                }
            else:
                del candidate_sae
                clear_device_cache()

    return {
        "feature": best,
        "sae": best_sae,
        "localization": localization,
        "feature_rows": best_feature_rows,
        "candidates": all_candidates,
        "null_reports": null_reports,
        "coefficient": coefficient,
        "intervention_mode": intervention_mode,
        "objective": objective,
        "select_by": "selection_adjusted" if null_reports else select_by,
    }


def _ensure_feature(
    lm: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    if state.get("study_feature") is not None:
        return state["study_feature"]

    fcfg = table(config, "feature")
    feature_id = fcfg.get("feature_id")
    if feature_id is not None:
        layer = fcfg.get("layer")
        if layer is None:
            raise ValueError("[feature].feature_id requires [feature].layer")
        sae = _load_sae(env, int(layer))
        info = {
            "feature": {"feature_id": int(feature_id), "layer": int(layer)},
            "sae": sae,
            "coefficient": float(fcfg.get("coefficient", 1.0)),
            "intervention_mode": str(fcfg.get("intervention_mode", "remove_activation")),
            "localization": [],
            "feature_rows": [],
            "source": "pinned",
        }
        info.setdefault(
            "objective", str(table(config, "discover").get("objective", "hostile_margin"))
        )
        state["study_feature"] = info
        _write_json(
            run_dir / "study_feature.json", {"feature": info["feature"], "source": "pinned"}
        )
        return info

    info = _discover_study_feature(lm, splits["train"], config, env)
    info["source"] = "discovered"
    state["study_feature"] = info
    _write_json(
        run_dir / "study_feature.json",
        {"feature": info["feature"], "source": "discovered", "localization": info["localization"]},
    )
    return info


# --------------------------------------------------------------------- plots


def _plot_phenomenon(margins: Sequence[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.4), constrained_layout=True)
    ax.hist(list(margins), bins=20, color="#2a78d6", alpha=0.85)
    ax.axvline(0.0, color="#e34948", linewidth=1.2, label="lure = correct")
    ax.set_xlabel("baseline margin  logprob(lure) - logprob(correct)")
    ax.set_ylabel("items")
    ax.set_title("Baseline lure preference")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_localization(rows: Sequence[dict[str, Any]], path: Path) -> None:
    layers = [row["layer"] for row in rows]
    deltas = [row["mean_margin_delta"] for row in rows]
    nulls = [row["null_mean"] or 0.0 for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.4), constrained_layout=True)
    ax.plot(layers, deltas, color="#2a78d6", marker="o", label="feature mean margin_delta")
    ax.plot(
        layers, nulls, color="#898781", linestyle="--", marker=".", label="random-direction null"
    )
    ax.axhline(0.0, color="#c3c2b7", linewidth=1.0)
    ax.set_xlabel("layer")
    ax.set_ylabel("mean margin_delta (train)")
    ax.set_title("Layer localization vs null")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_behavioral(rows: Sequence[dict[str, Any]], path: Path) -> None:
    coeffs = [row["coefficient"] for row in rows]
    acc = [row["steered_accuracy"] for row in rows]
    lure = [row["steered_lure_rate"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.4), constrained_layout=True)
    ax.plot(coeffs, acc, color="#008300", marker="o", label="accuracy")
    ax.plot(coeffs, lure, color="#e34948", marker="o", label="lure rate")
    ax.set_xlabel("steering coefficient (negative suppresses lure feature)")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1)
    ax.set_title("Generation under feature steering")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------- kinds


def run_phenomenon(
    lm: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    cases = splits["all"]
    _log(f"phenomenon: baseline margins on {len(cases)} items")
    rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        margin = answer_logprob_margin(
            lm, case.prompt, correct_answer=case.correct_answer, lure_answer=case.lure_answer
        )
        if index % 25 == 0:
            _log(f"phenomenon: {index}/{len(cases)}")
        rows.append(
            {
                "case_id": case.case_id,
                "family": case.family,
                "baseline_margin": margin.margin,
                "baseline_mean_margin": margin.mean_margin,
                "lure_preferred": int(margin.margin > 0),
            }
        )
    n = len(rows)
    summary = {
        "dataset": splits["dataset"],
        "n_cases": n,
        "mean_margin": sum(r["baseline_margin"] for r in rows) / n if n else 0.0,
        "frac_lure_preferred": sum(r["lure_preferred"] for r in rows) / n if n else 0.0,
    }
    _write_csv(
        run_dir / "phenomenon.csv",
        rows,
        ["case_id", "family", "baseline_margin", "baseline_mean_margin", "lure_preferred"],
    )
    _write_json(run_dir / "phenomenon" / "summary.json", summary)
    png = _safe_plot(
        lambda: _plot_phenomenon([r["baseline_margin"] for r in rows], run_dir / "phenomenon.png"),
        run_dir / "phenomenon.png",
    )
    return {
        "kind": "phenomenon",
        "paper_csv": str(run_dir / "phenomenon.csv"),
        "png": png,
        **summary,
    }


def run_discover(
    lm: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    info = _discover_study_feature(lm, splits["train"], config, env)
    info["source"] = "discovered"
    state["study_feature"] = info
    localization = info["localization"]
    _write_csv(
        run_dir / "discover_localization.csv",
        localization,
        [
            "layer",
            "feature_id",
            "objective",
            "mean_margin_delta",
            "mean_hostile_delta",
            "mean_control_delta",
            "frac_positive",
            "active_in_cases",
            "screen_n_cases",
            "screen_in_sample",
            "screen_hostile_delta",
            "screen_null_mean",
            "screen_null_z",
            "screen_null_percentile",
        ],
    )
    # Candidates that went through the strong null carry its percentiles; the rest
    # are the cheap screen's ranking, with the null columns blank.
    null_by_key = {
        (int(report["layer"]), int(report["feature_id"])): report
        for report in info.get("null_reports", [])
    }
    candidate_rows: list[dict[str, Any]] = []
    for candidate in info.get("candidates") or info["feature_rows"]:
        report = null_by_key.get((int(candidate["layer"]), int(candidate["feature_id"])), {})
        candidate_rows.append({**candidate, **report})
    _write_csv(
        run_dir / "discover_features.csv",
        candidate_rows,
        [
            "feature_id",
            "layer",
            "mean_margin_delta",
            "std_margin_delta",
            "frac_positive",
            "active_in_cases",
            "n_cases",
            "observed_mean_delta",
            "gaussian_percentile",
            "peer_feature_percentile",
            "selection_adjusted_percentile",
            "selection_adjusted_p",
            "n_peers_matching_or_beating",
            "peer_pool_size",
        ],
    )
    if null_by_key:
        _write_json(run_dir / "discover" / "null_reports.json", info["null_reports"])
    _write_json(
        run_dir / "study_feature.json",
        {"feature": info["feature"], "source": "discovered", "localization": localization},
    )
    png = _safe_plot(
        lambda: _plot_localization(localization, run_dir / "discover_localization.png"),
        run_dir / "discover_localization.png",
    )
    return {
        "kind": "discover",
        "paper_csv": str(run_dir / "discover_localization.csv"),
        "png": png,
        "best_feature": info["feature"],
        "n_train": len(splits["train"]),
    }


def run_causal_heldout(
    lm: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    info = _ensure_feature(lm, splits, config, env, run_dir, state)
    feature = info["feature"]
    _log(f"causal_heldout: applying feature to {len(splits['test'])} held-out items")
    effect = aggregate_feature_effect(
        lm,
        splits["test"],
        layer=int(feature["layer"]),
        sae=info["sae"],
        feature_id=int(feature["feature_id"]),
        coefficient=float(info.get("coefficient", 1.0)),
        intervention_mode=str(info.get("intervention_mode", "remove_activation")),
    )
    per_case = effect.pop("per_case")
    columns = [
        "case_id",
        "family",
        "feature_value",
        "baseline_margin",
        "edited_margin",
        "margin_delta",
    ]

    # When discovery optimised the cue effect, reporting the raw hostile margin here
    # under the same key study_feature uses invites reading a cue effect against a
    # hostile margin. Score the control twins too and report the like-for-like number.
    objective = str(info.get("objective", "hostile_margin"))
    effect["objective"] = objective
    if objective == "cue_effect":
        control_condition = str(table(config, "discover").get("control_condition", "neutral"))
        paired, controls = _pair_with_controls(splits["test"], config, control_condition)
        control_effect = aggregate_feature_effect(
            lm,
            controls,
            layer=int(feature["layer"]),
            sae=info["sae"],
            feature_id=int(feature["feature_id"]),
            coefficient=float(info.get("coefficient", 1.0)),
            intervention_mode=str(info.get("intervention_mode", "remove_activation")),
        )
        control_rows = {
            case.case_id: row
            for case, row in zip(paired, control_effect.pop("per_case"), strict=True)
        }
        cue_effects: list[float] = []
        for row in per_case:
            control_row = control_rows.get(row["case_id"])
            if control_row is None:
                continue
            row["control_margin_delta"] = float(control_row["margin_delta"])
            row["cue_effect"] = float(row["margin_delta"]) - row["control_margin_delta"]
            cue_effects.append(row["cue_effect"])
        columns.extend(["control_margin_delta", "cue_effect"])
        effect["mean_control_delta"] = control_effect["mean_margin_delta"]
        effect["mean_cue_effect"] = sum(cue_effects) / len(cue_effects) if cue_effects else None
        effect["frac_cue_effect_positive"] = (
            sum(1 for value in cue_effects if value > 0) / len(cue_effects) if cue_effects else None
        )
        _log(
            f"causal_heldout: cue effect {effect['mean_cue_effect']:+.4f} "
            f"(hostile {effect['mean_margin_delta']:+.4f}, "
            f"control {effect['mean_control_delta']:+.4f})"
        )

    _write_csv(run_dir / "causal_heldout.csv", per_case, columns)
    _write_json(run_dir / "causal_heldout" / "summary.json", effect)
    return {
        "kind": "causal_heldout",
        "paper_csv": str(run_dir / "causal_heldout.csv"),
        "n_test": len(splits["test"]),
        "objective": objective,
        "mean_margin_delta": effect["mean_margin_delta"],
        "mean_cue_effect": effect.get("mean_cue_effect"),
        "frac_positive": effect["frac_positive"],
    }


def run_control_specificity(
    lm: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    info = _ensure_feature(lm, splits, config, env, run_dir, state)
    feature = info["feature"]
    _log(f"control_specificity: hostile vs control on {len(splits['test'])} items")
    rows = control_specificity_rows(
        lm,
        splits["test"],
        layer=int(feature["layer"]),
        sae=info["sae"],
        feature_id=int(feature["feature_id"]),
        coefficient=float(info.get("coefficient", 1.0)),
        intervention_mode=str(info.get("intervention_mode", "remove_activation")),
    )
    _write_csv(
        run_dir / "control_specificity.csv",
        rows,
        ["case_id", "family", "hostile_margin_delta", "control_margin_delta", "specificity_gap"],
    )
    n = len(rows)
    summary = {
        "n_cases": n,
        "mean_hostile_delta": sum(r["hostile_margin_delta"] for r in rows) / n if n else 0.0,
        "mean_control_delta": sum(r["control_margin_delta"] for r in rows) / n if n else 0.0,
        "mean_specificity_gap": sum(r["specificity_gap"] for r in rows) / n if n else 0.0,
    }
    _write_json(run_dir / "control_specificity" / "summary.json", summary)
    return {
        "kind": "control_specificity",
        "paper_csv": str(run_dir / "control_specificity.csv"),
        **summary,
    }


def run_condition_specificity(
    lm: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Sign-flip specificity for multi-condition sets (goal_affordance_traps).

    The counterfactual twin keeps the same surface cue but swaps which action is
    correct, so a genuine "prefer the intuitive/efficient action" feature must move
    the two margins in *opposite* directions: ablating it should lower the lure
    margin on hostile (delta > 0) and lower the correct margin on the twin
    (delta < 0). A direction that merely damages the model moves both the same way,
    so ``mean_sign_flip_gap`` separates a real lure feature from generic damage.
    """

    info = _ensure_feature(lm, splits, config, env, run_dir, state)
    feature = info["feature"]
    cfg = table(config, "condition_specificity")
    base_condition = str(cfg.get("base_condition", "hostile"))
    twin_condition = str(cfg.get("twin_condition", "counterfactual"))

    all_cases = lure_dataset_cases(splits["dataset"])
    if bool(table(config, "data").get("instruction", True)):
        all_cases = instruct_lure_cases(all_cases)

    neutral_condition = str(cfg.get("neutral_condition", "neutral"))
    suffix = f"_{base_condition}"
    find_twin = condition_twin_lookup(all_cases, twin_condition)
    find_neutral = condition_twin_lookup(all_cases, neutral_condition)
    base_cases: list[Any] = []
    twin_cases: list[Any] = []
    neutral_cases: list[Any] = []
    shared_twin: list[bool] = []
    dropped: list[str] = []
    for case in splits["test"]:
        if not case.case_id.endswith(suffix):
            continue
        pair_id = case.case_id[: -len(base_condition)]
        twin, twin_is_shared = find_twin(pair_id, case.family)
        neutral, _ = find_neutral(pair_id, case.family)
        if twin is None or neutral is None:
            dropped.append(case.case_id)
            continue
        base_cases.append(case)
        twin_cases.append(twin)
        neutral_cases.append(neutral)
        shared_twin.append(twin_is_shared)
    if not base_cases:
        raise ValueError(f"No {base_condition}/{twin_condition} pairs in the held-out split")
    if dropped:
        _log(f"condition_specificity: dropped {len(dropped)} case(s) with no twin: {dropped}")

    n_distinct_twins = len({case.case_id for case in twin_cases})
    _log(
        f"condition_specificity: {len(base_cases)} pairs x 3 conditions "
        f"({sum(shared_twin)} family-shared twins, {n_distinct_twins} distinct)"
    )
    shared: dict[str, Any] = {
        "layer": int(feature["layer"]),
        "sae": info["sae"],
        "feature_id": int(feature["feature_id"]),
        "coefficient": float(info.get("coefficient", 1.0)),
        "intervention_mode": str(info.get("intervention_mode", "remove_activation")),
    }
    base_effect = aggregate_feature_effect(lm, base_cases, **shared)
    twin_effect = aggregate_feature_effect(lm, twin_cases, **shared)
    neutral_effect = aggregate_feature_effect(lm, neutral_cases, **shared)

    rows: list[dict[str, Any]] = []
    flipped = 0
    triples = zip(
        base_effect["per_case"],
        twin_effect["per_case"],
        neutral_effect["per_case"],
        shared_twin,
        strict=True,
    )
    for base_row, twin_row, neutral_row, twin_is_shared in triples:
        base_delta = float(base_row["margin_delta"])
        twin_delta = float(twin_row["margin_delta"])
        neutral_delta = float(neutral_row["margin_delta"])
        is_flipped = base_delta > 0.0 > twin_delta
        flipped += int(is_flipped)
        rows.append(
            {
                "pair_id": base_row["case_id"][: -len(suffix)].rstrip("_"),
                "family": base_row["family"],
                "twin_is_family_shared": twin_is_shared,
                "base_margin_delta": base_delta,
                "twin_margin_delta": twin_delta,
                "neutral_margin_delta": neutral_delta,
                "sign_flip_gap": base_delta - twin_delta,
                # hostile and neutral share the same answers and the same correct
                # answer and differ only by the salient cue, so this isolates the
                # cue-driven part from any generic preference between the two
                # answer strings.
                "cue_effect": base_delta - neutral_delta,
                "flipped": is_flipped,
            }
        )
    _write_csv(
        run_dir / "condition_specificity.csv",
        rows,
        [
            "pair_id",
            "family",
            "twin_is_family_shared",
            "base_margin_delta",
            "twin_margin_delta",
            "neutral_margin_delta",
            "sign_flip_gap",
            "cue_effect",
            "flipped",
        ],
    )
    n = len(rows)
    summary = {
        "base_condition": base_condition,
        "twin_condition": twin_condition,
        "neutral_condition": neutral_condition,
        "n_pairs": n,
        "n_family_shared_twins": sum(shared_twin),
        "n_distinct_twins": n_distinct_twins,
        "n_dropped_without_twin": len(dropped),
        "mean_base_delta": base_effect["mean_margin_delta"],
        "mean_twin_delta": twin_effect["mean_margin_delta"],
        "mean_neutral_delta": neutral_effect["mean_margin_delta"],
        "mean_sign_flip_gap": sum(row["sign_flip_gap"] for row in rows) / n,
        "mean_cue_effect": sum(row["cue_effect"] for row in rows) / n,
        "frac_flipped": flipped / n,
    }
    _write_json(run_dir / "condition_specificity" / "summary.json", summary)
    return {
        "kind": "condition_specificity",
        "paper_csv": str(run_dir / "condition_specificity.csv"),
        **summary,
    }


def run_behavioral(
    model: Any,
    tokenizer: Any,
    splits: dict[str, Any],
    config: dict[str, Any],
    env: dict[str, Any],
    run_dir: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    info = state.get("study_feature")
    if info is None:
        raise RuntimeError("behavioral kind needs a discovered or pinned feature")
    feature = info["feature"]
    bcfg = table(config, "behavioral")
    coefficients = _float_list(bcfg.get("coefficients"), DEFAULT_STEER_COEFFICIENTS)
    max_new_tokens = int(bcfg.get("max_new_tokens", 16))
    max_cases = int(bcfg.get("max_cases", 40))
    token_position = str(bcfg.get("token_position", "all"))
    output_mode = str(bcfg.get("output_mode", "binary_choice"))
    cases = family_balanced_subset(splits["test"], max_cases=max_cases)

    _log(
        f"behavioral: {len(coefficients)} coefficients x {len(cases)} items "
        f"(baseline+steered, output_mode={output_mode})"
    )
    rows: list[dict[str, Any]] = []
    detail: list[dict[str, Any]] = []
    for coefficient in coefficients:
        _log(f"behavioral: coefficient {coefficient:g}")
        result = steer_generation_labels(
            model,
            tokenizer,
            cases,
            layer=int(feature["layer"]),
            sae=info["sae"],
            feature_id=int(feature["feature_id"]),
            coefficient=float(coefficient),
            max_new_tokens=max_new_tokens,
            token_position=token_position,
            output_mode=output_mode,
            progress=_log,
        )
        rows.append(
            {
                "coefficient": float(coefficient),
                "baseline_accuracy": result["baseline_summary"]["accuracy"],
                "steered_accuracy": result["steered_summary"]["accuracy"],
                "accuracy_delta": result["accuracy_delta"],
                "baseline_lure_rate": result["baseline_summary"]["lure_rate"],
                "steered_lure_rate": result["steered_summary"]["lure_rate"],
                "lure_rate_delta": result["lure_rate_delta"],
            }
        )
        detail.append(
            {
                "coefficient": float(coefficient),
                "output_mode": output_mode,
                "baseline_rows": result["baseline_rows"],
                "steered_rows": result["steered_rows"],
            }
        )

    _write_csv(
        run_dir / "behavioral.csv",
        rows,
        [
            "coefficient",
            "baseline_accuracy",
            "steered_accuracy",
            "accuracy_delta",
            "baseline_lure_rate",
            "steered_lure_rate",
            "lure_rate_delta",
        ],
    )
    _write_json(run_dir / "behavioral" / "generations.json", detail)
    png = _safe_plot(
        lambda: _plot_behavioral(rows, run_dir / "behavioral.png"), run_dir / "behavioral.png"
    )
    return {
        "kind": "behavioral",
        "paper_csv": str(run_dir / "behavioral.csv"),
        "png": png,
        "n_cases": len(cases),
        "output_mode": output_mode,
    }


MARGIN_RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "phenomenon": run_phenomenon,
    "discover": run_discover,
    "causal_heldout": run_causal_heldout,
    "control_specificity": run_control_specificity,
    "condition_specificity": run_condition_specificity,
}
GEN_RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "behavioral": run_behavioral,
}


def _expand_kind(kind: str) -> list[str]:
    if kind in META_KINDS:
        return list(META_KINDS[kind])
    if kind in MARGIN_RUNNERS or kind in GEN_RUNNERS:
        return [kind]
    valid = ", ".join(sorted(set(MARGIN_RUNNERS) | set(GEN_RUNNERS) | set(META_KINDS)))
    raise ValueError(f"Unknown [experiment].kind={kind!r}. Choose one of: {valid}")


# ----------------------------------------------------------------------- main


def run(config_path: Path, output_root: Path) -> Path:
    import torch

    config = load_toml(config_path)
    name = run_name(config)
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    kind = str(table(config, "experiment").get("kind", "")).strip()
    if not kind:
        raise ValueError("[experiment].kind is required")
    kinds = _expand_kind(kind)

    env = _resolve_env(config)
    profile = env["profile"]
    splits = _load_splits(config)

    margin_kinds = [k for k in kinds if k in MARGIN_KINDS]
    gen_kinds = [k for k in kinds if k in GEN_KINDS]

    # A feature-dependent kind with no pin and no discovery needs discovery first.
    pinned = table(config, "feature").get("feature_id") is not None
    needs_feature = any(k in FEATURE_KINDS for k in kinds)
    if needs_feature and not pinned and "discover" not in margin_kinds:
        margin_kinds = ["discover", *margin_kinds]

    manifest: dict[str, Any] = {
        "run_name": name,
        "job": "research_experiments",
        "started_at": _timestamp(),
        "requested_kind": kind,
        "margin_kinds": margin_kinds,
        "gen_kinds": gen_kinds,
        "profile": profile.key,
        "model_id": env["model_id"],
        "sae_repo_id": env["repo_id"],
        "dataset": splits["dataset"],
        "n_all": len(splits["all"]),
        "n_train": len(splits["train"]),
        "n_test": len(splits["test"]),
        "train_frac": splits["train_frac"],
        "split_seed": splits["split_seed"],
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "git_commit": _git_value(["rev-parse", "HEAD"]),
    }
    _write_json(run_dir / "manifest.json", manifest)

    state: dict[str, Any] = {}
    fragments: list[dict[str, Any]] = []
    start = time.time()

    if margin_kinds:
        print(f"[margin phase] loading {env['model_id']}", flush=True)
        load_kwargs: dict[str, Any] = {}
        if env.get("max_memory"):
            load_kwargs["max_memory"] = env["max_memory"]
        lm = load_qwen_language_model(
            env["model_id"],
            device_map=env["device_map"],
            dtype=env["dtype"],
            dispatch=True,
            **load_kwargs,
        )
        try:
            for current in margin_kinds:
                print(f"=== kind: {current} (margin) ===", flush=True)
                fragments.append(MARGIN_RUNNERS[current](lm, splits, config, env, run_dir, state))
        finally:
            del lm
            clear_device_cache()

    if gen_kinds:
        print(f"[generation phase] loading {env['model_id']}", flush=True)
        model, tokenizer = load_qwen_text_generation_model(
            env["model_id"], device_map=env["device_map"], dtype=env["dtype"]
        )
        try:
            for current in gen_kinds:
                print(f"=== kind: {current} (generation) ===", flush=True)
                fragments.append(
                    GEN_RUNNERS[current](model, tokenizer, splits, config, env, run_dir, state)
                )
        finally:
            del model
            del tokenizer
            clear_device_cache()

    feature = state.get("study_feature")
    manifest.update(
        {
            "finished_at": _timestamp(),
            "elapsed_seconds": round(time.time() - start, 3),
            "study_feature": feature["feature"] if feature else None,
            "feature_source": feature.get("source") if feature else None,
            "results": fragments,
        }
    )
    _write_json(run_dir / "manifest.json", manifest)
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
