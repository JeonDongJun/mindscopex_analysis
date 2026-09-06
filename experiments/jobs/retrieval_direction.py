"""Does a retrieval *direction* exist where no single SAE latent did?

Three single-latent negatives (CRT, affordance cue, canonical traps) say the
lure behaviour is not one dictionary entry. This job tests the weaker and more
plausible claim directly: that a linear direction in the residual stream
carries "answer from memory rather than from the text", using the canonical
traps' own structure as supervision.

    direction   difference in means of last-token residuals, backgrounded minus
                focused, computed on TRAIN seeds only. The two surfaces share
                one answer mapping, so the difference cannot encode the answer;
                it can only encode whatever distinguishes retrieval-mode from
                checking-mode processing.
    causal test on HELD-OUT seeds, bidirectional:
                remove (projection) on backgrounded  -> famous margin should drop
                remove on original                   -> should HURT (famous is
                                                        correct there: sign flip)
                remove on focused                    -> should do little
                add (alpha * unit) on focused        -> should RE-INDUCE the lure
    nulls       the same protocol with matched random unit directions
    readout     margin deltas plus the cue-effect attenuation
                (margin_bg - margin_focused, baseline vs intervened)

Phases run independently and write incrementally, so a late failure keeps the
earlier artifacts. Everything is forward-only.

Usage (remote):
    python experiments/jobs/retrieval_direction.py --config <toml> --output-root <dir>
"""
# ruff: noqa: E402,I001

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from experiments.runners.config import load_toml, run_name, table
from mindscopex_analysis import (
    answer_logprob_margin,
    capture_residual_stream,
    get_qwen35_analysis_profile,
    instruct_lure_cases,
    load_qwen_language_model,
    load_qwen_scope_sae,
    lure_dataset_cases,
    recommended_dtype_name,
    condition_twin_lookup,
    split_lure_cases,
    stratum_from_note,
)
from mindscopex_analysis.qwen_scope import encode_qwen_scope_topk


def _log(message: str) -> None:
    print(f"[dim] {message}", flush=True)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def _sibling(case_id: str, base: str, other: str) -> str:
    assert case_id.endswith(f"_{base}")
    return case_id[: -len(base)] + other


def _load_cases(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = table(config, "data")
    dataset = str(data_cfg.get("dataset", "canonical_traps_v1"))
    base = str(data_cfg.get("base_condition", "backgrounded"))
    contrast = str(data_cfg.get("contrast_condition", "focused"))
    twin = str(data_cfg.get("twin_condition", "original"))

    cases = lure_dataset_cases(dataset)
    if bool(data_cfg.get("instruction", True)):
        cases = instruct_lure_cases(cases)
    by_id = {case.case_id: case for case in cases}

    # The stratum decides which seeds are held out. On canonical_traps_v1 the
    # committed `status` is a frontier label, so stratifying on it (or on the
    # hash alone) can hand the held-out split nothing but silent probes, where
    # there is no retrieval behaviour to steer. `note:qwen27b_status` stratifies
    # on the model actually under the electrode.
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

    base_cases = [c for c in cases if c.case_id.endswith(f"_{base}")]
    train, test = split_lure_cases(
        base_cases,
        train_frac=float(data_cfg.get("train_frac", 0.6)),
        seed=int(data_cfg.get("split_seed", 0)),
        stratify_by_family=stratify_by_family,
        group_key=str(data_cfg.get("group_key", "pair_id")),
        stratum_of=stratum_of,
        assignment=str(data_cfg.get("split_assignment", "quantile")),
    )
    find_twin = condition_twin_lookup(cases, twin)

    def bundle(rows: list[Any]) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {base: [], contrast: [], twin: []}
        shared = 0
        for case in rows:
            partner = by_id.get(_sibling(case.case_id, base, contrast))
            if partner is None:
                continue  # every seed has both bg and focused; guard anyway
            # The twin can belong to the family rather than the seed. Appending
            # it only when a per-seed one exists left the three lists unequal,
            # so the twin arm silently stopped being the matched set.
            original, is_shared = find_twin(case.case_id[: -len(base)], case.family)
            if original is None:
                continue
            out[base].append(case)
            out[contrast].append(partner)
            out[twin].append(original)
            shared += int(is_shared)
        _log(
            f"bundle: {len(out[base])} seeds x {{{base}, {contrast}, {twin}}} "
            f"({shared} family-shared {twin} surfaces)"
        )
        return out

    _log(
        f"split: train={len(train)} test={len(test)} "
        f"(stratify={stratify_by}); held-out={[c.case_id for c in test]}"
    )
    return {
        "dataset": dataset,
        "conditions": {"base": base, "contrast": contrast, "twin": twin},
        "train": bundle(train),
        "test": bundle(test),
    }


def _capture_last_token(lm: Any, cases: list[Any], layers: list[int]) -> dict[int, torch.Tensor]:
    """Stack last-token residuals for ``cases`` at every probe layer."""

    rows: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    for case in cases:
        captured = capture_residual_stream(lm, [case.prompt], layers, token_position="last")
        for layer in layers:
            rows[layer].append(captured[layer].reshape(-1).float().cpu())
    return {layer: torch.stack(vals) for layer, vals in rows.items()}


def _margin(lm: Any, case: Any, **kwargs: Any) -> float:
    return answer_logprob_margin(
        lm,
        case.prompt,
        correct_answer=case.correct_answer,
        lure_answer=case.lure_answer,
        **kwargs,
    ).margin


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    config = load_toml(args.config)
    run_dir = args.output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.toml").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")

    model_cfg = table(config, "model")
    profile = get_qwen35_analysis_profile(str(model_cfg.get("profile", "27b")))
    dtype = model_cfg.get("dtype", "auto")
    dtype = recommended_dtype_name() if dtype == "auto" else str(dtype)
    _log(f"loading {profile.analysis_model_id}")
    lm = load_qwen_language_model(
        profile.analysis_model_id,
        device_map=str(model_cfg.get("device_map", "auto")),
        dtype=dtype,
        dispatch=True,
    )

    dim_cfg = table(config, "dim")
    layers = [int(x) for x in dim_cfg.get("layers", [7, 15, 23, 31, 39, 47, 55, 63])]
    null_samples = int(dim_cfg.get("null_samples", 16))
    null_seed = int(dim_cfg.get("null_seed", 0))

    bundles = _load_cases(config)
    base = bundles["conditions"]["base"]
    contrast = bundles["conditions"]["contrast"]
    twin = bundles["conditions"]["twin"]
    train, test = bundles["train"], bundles["test"]
    _log(
        f"train {len(train[base])} {base} / {len(train[contrast])} {contrast}; "
        f"test {len(test[base])} {base} / {len(test[twin])} {twin}"
    )

    # ---------------------------------------------------------- phase 1+2: DIM
    _log(f"capturing last-token residuals at layers {layers}")
    acts = {
        ("train", cond): _capture_last_token(lm, train[cond], layers) for cond in (base, contrast)
    }
    acts[("test", base)] = _capture_last_token(lm, test[base], layers)
    acts[("test", contrast)] = _capture_last_token(lm, test[contrast], layers)

    directions: dict[int, torch.Tensor] = {}
    profile_rows = []
    for layer in layers:
        bg_train = acts[("train", base)][layer]
        fo_train = acts[("train", contrast)][layer]
        dim = bg_train.mean(0) - fo_train.mean(0)
        norm = float(dim.norm())
        unit = dim / max(norm, 1e-12)
        directions[layer] = unit

        def sep(bg: torch.Tensor, fo: torch.Tensor) -> dict[str, float]:
            pb, pf = bg @ unit, fo @ unit
            pooled = torch.cat([pb - pb.mean(), pf - pf.mean()]).std()
            threshold = (pb.mean() + pf.mean()) / 2
            acc = float(((pb > threshold).float().mean() + (pf <= threshold).float().mean()) / 2)
            return {
                "proj_gap": float(pb.mean() - pf.mean()),
                "d_prime": float((pb.mean() - pf.mean()) / pooled.clamp_min(1e-9)),
                "threshold_acc": acc,
            }

        profile_rows.append(
            {
                "layer": layer,
                "dim_norm": norm,
                "train": sep(bg_train, fo_train),
                "test": sep(acts[("test", base)][layer], acts[("test", contrast)][layer]),
            }
        )
        _log(
            f"layer {layer}: |dim|={norm:.2f} train d'={profile_rows[-1]['train']['d_prime']:+.2f} "
            f"test d'={profile_rows[-1]['test']['d_prime']:+.2f}"
        )
    _write_json(run_dir / "dim_profile.json", profile_rows)
    torch.save({layer: vec for layer, vec in directions.items()}, run_dir / "directions.pt")

    # ------------------------------------------------- phase 3: train selection
    _log("train-side removal scan")
    train_base_baselines = {c.case_id: _margin(lm, c) for c in train[base]}
    scan_rows = []
    for layer in layers:
        deltas = []
        for case in train[base]:
            edited = _margin(
                lm,
                case,
                layer=layer,
                direction=directions[layer],
                coefficient=1.0,
                intervention_mode="projection_remove",
            )
            deltas.append(train_base_baselines[case.case_id] - edited)
        scan_rows.append(
            {
                "layer": layer,
                "mean_delta": _mean(deltas),
                "frac_positive": _mean([1.0 if d > 0 else 0.0 for d in deltas]),
            }
        )
        _log(f"layer {layer}: train removal delta {scan_rows[-1]['mean_delta']:+.4f}")
    _write_json(run_dir / "train_scan.json", scan_rows)
    best = max(scan_rows, key=lambda r: r["mean_delta"])
    layer_star = int(best["layer"])
    unit = directions[layer_star]
    _log(f"selected layer {layer_star} (train delta {best['mean_delta']:+.4f})")

    # alpha: how far focused sits below backgrounded along the direction, on train
    alpha = float(
        (acts[("train", base)][layer_star] @ unit).mean()
        - (acts[("train", contrast)][layer_star] @ unit).mean()
    )
    _log(f"alpha (train projection gap at L{layer_star}) = {alpha:+.3f}")

    # --------------------------------------- phase 4: held-out bidirectional test
    def condition_deltas(cases: list[Any], *, mode: str, direction: torch.Tensor) -> dict:
        rows = []
        for case in cases:
            baseline = _margin(lm, case)
            edited = _margin(
                lm,
                case,
                layer=layer_star,
                direction=direction,
                intervention_mode=mode,
                coefficient=1.0,
            )
            rows.append(
                {
                    "case_id": case.case_id,
                    "baseline": baseline,
                    "intervened": edited,
                    "delta": baseline - edited,
                }
            )
        return {
            "mean_delta": _mean([r["delta"] for r in rows]),
            "frac_positive": _mean([1.0 if r["delta"] > 0 else 0.0 for r in rows]),
            "cases": rows,
        }

    _log("held-out: removal on base / twin / contrast, addition on contrast")
    heldout = {
        f"remove_{base}": condition_deltas(test[base], mode="projection_remove", direction=unit),
        f"remove_{twin}": condition_deltas(test[twin], mode="projection_remove", direction=unit),
        f"remove_{contrast}": condition_deltas(
            test[contrast], mode="projection_remove", direction=unit
        ),
        # Calibrated interventions: shift along the direction by the TRAIN projection
        # gap, in both directions. Unlike projection_remove, this leaves the large
        # shared component untouched and moves a prompt by exactly the amount that
        # separates the two modes on train.
        f"add_{contrast}": condition_deltas(
            test[contrast], mode="add_vector", direction=unit * alpha
        ),
        f"shift_{base}": condition_deltas(test[base], mode="add_vector", direction=unit * -alpha),
        f"shift_{twin}": condition_deltas(test[twin], mode="add_vector", direction=unit * -alpha),
    }

    # cue-effect attenuation: (margin_bg - margin_focused) baseline vs both-removed
    atten_rows = []
    focused_by_pair = {c.pair_id: c for c in test[contrast]}
    remove_bg = {r["case_id"]: r for r in heldout[f"remove_{base}"]["cases"]}
    remove_fo = {r["case_id"]: r for r in heldout[f"remove_{contrast}"]["cases"]}
    for case in test[base]:
        partner = focused_by_pair.get(case.pair_id)
        if partner is None:
            continue
        rb, rf = remove_bg[case.case_id], remove_fo[partner.case_id]
        atten_rows.append(
            {
                "pair_id": case.pair_id,
                "cue_effect_baseline": rb["baseline"] - rf["baseline"],
                "cue_effect_removed": rb["intervened"] - rf["intervened"],
            }
        )
    heldout["cue_effect"] = {
        "mean_baseline": _mean([r["cue_effect_baseline"] for r in atten_rows]),
        "mean_removed": _mean([r["cue_effect_removed"] for r in atten_rows]),
        "pairs": atten_rows,
    }
    _write_json(run_dir / "heldout.json", heldout)
    _log(
        f"held-out removal: {base} {heldout[f'remove_{base}']['mean_delta']:+.4f} | "
        f"{twin} {heldout[f'remove_{twin}']['mean_delta']:+.4f} | "
        f"{contrast} {heldout[f'remove_{contrast}']['mean_delta']:+.4f} | "
        f"add {heldout[f'add_{contrast}']['mean_delta']:+.4f}"
    )

    # ------------------------------------------------------------ phase 4b: nulls
    _log(f"random-direction nulls ({null_samples} draws)")
    generator = torch.Generator().manual_seed(null_seed)
    d_model = unit.numel()
    null_remove, null_add, null_shift = [], [], []
    for _ in range(null_samples):
        rand = torch.randn(d_model, generator=generator)
        rand = rand / rand.norm()
        null_remove.append(
            condition_deltas(test[base], mode="projection_remove", direction=rand)["mean_delta"]
        )
        null_add.append(
            condition_deltas(test[contrast], mode="add_vector", direction=rand * alpha)[
                "mean_delta"
            ]
        )
        null_shift.append(
            condition_deltas(test[base], mode="add_vector", direction=rand * -alpha)["mean_delta"]
        )
    observed_remove = heldout[f"remove_{base}"]["mean_delta"]
    observed_add = heldout[f"add_{contrast}"]["mean_delta"]
    observed_shift = heldout[f"shift_{base}"]["mean_delta"]
    nulls = {
        "remove_null_means": null_remove,
        "add_null_means": null_add,
        "shift_null_means": null_shift,
        "observed_remove": observed_remove,
        "observed_add": observed_add,
        "observed_shift": observed_shift,
        "remove_percentile": _mean([1.0 if observed_remove > x else 0.0 for x in null_remove]),
        "add_percentile": _mean([1.0 if observed_add < x else 0.0 for x in null_add]),
        "shift_percentile": _mean([1.0 if observed_shift > x else 0.0 for x in null_shift]),
    }
    _write_json(run_dir / "nulls.json", nulls)
    _log(
        f"null percentiles: removal {nulls['remove_percentile']:.2f}, "
        f"addition {nulls['add_percentile']:.2f}, shift {nulls['shift_percentile']:.2f}"
    )

    # ----------------------------- phase 5: SAE decomposition + differential screen
    sae_cfg = table(config, "sae")
    sae_layers = [int(x) for x in sae_cfg.get("layers", [])]
    if sae_layers:
        top_k = int(sae_cfg.get("top_k", 20))
        decomposition = []
        for layer in sae_layers:
            unit_l = directions.get(layer)
            if unit_l is None:
                continue
            _log(f"SAE decomposition at layer {layer}")
            sae = load_qwen_scope_sae(profile.sae_repo_id, layer, device="cpu")
            weight = sae.W_dec.float()
            decoder = weight if weight.shape[1] == unit_l.numel() else weight.T
            cosines = torch.nn.functional.cosine_similarity(decoder, unit_l.unsqueeze(0), dim=1)
            top = torch.topk(cosines.abs(), k=top_k)

            # Differential TopK-activation screen over ALL features, from the same
            # captured residuals: no ablation, no backward, no downstream repair.
            def mean_topk_activation(rows: torch.Tensor) -> torch.Tensor:
                total = torch.zeros(sae.d_sae)
                for row in rows:
                    values, indices = encode_qwen_scope_topk(row.unsqueeze(0), sae)
                    total.scatter_add_(
                        0, indices.reshape(-1).cpu(), values.reshape(-1).float().cpu()
                    )
                return total / rows.shape[0]

            diff = mean_topk_activation(acts[("train", base)][layer]) - mean_topk_activation(
                acts[("train", contrast)][layer]
            )
            top_diff = torch.topk(diff.abs(), k=top_k)
            decomposition.append(
                {
                    "layer": layer,
                    "max_abs_cosine": float(cosines.abs().max()),
                    "top_cosine_features": [
                        {"feature_id": int(i), "cosine": float(cosines[i])} for i in top.indices
                    ],
                    "top_differential_features": [
                        {"feature_id": int(i), "mean_activation_diff": float(diff[i])}
                        for i in top_diff.indices
                    ],
                }
            )
            del sae, decoder
        _write_json(run_dir / "sae_decomposition.json", decomposition)

    summary = {
        "timestamp": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "model": profile.analysis_model_id,
        "layers_probed": layers,
        "layer_star": layer_star,
        "alpha": alpha,
        "train_delta_at_star": best["mean_delta"],
        "heldout": {k: v["mean_delta"] for k, v in heldout.items() if k != "cue_effect"},
        "cue_effect_baseline": heldout["cue_effect"]["mean_baseline"],
        "cue_effect_removed": heldout["cue_effect"]["mean_removed"],
        "null_percentile_remove": nulls["remove_percentile"],
        "null_percentile_add": nulls["add_percentile"],
    }
    _write_json(run_dir / "summary.json", summary)
    _log("done")


if __name__ == "__main__":
    main()
