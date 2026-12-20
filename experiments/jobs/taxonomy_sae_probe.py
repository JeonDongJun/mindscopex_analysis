"""Fast prefill-only Qwen-Scope SAE survey across prespecified lure structures.

This does not generate answers or establish causal features.  A feature chosen
on one half is evaluated on disjoint scenario pairs in the other half; raw
condition differences may still reflect wording, position, or dataset identity.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activations import capture_residual_stream  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache, dtype_from_name, get_qwen35_analysis_profile,
    load_qwen_language_model, recommended_dtype_name,
)
from mindscopex_analysis.qwen_scope import (  # noqa: E402
    encode_qwen_scope_topk, load_qwen_scope_sae,
)
from mindscopex_analysis.taxonomy_probe import (  # noqa: E402
    build_taxonomy_pairs, sample_taxonomy_pairs,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _split(rows: list, seed: int) -> tuple[list, list]:
    import hashlib

    ordered = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{seed}:split:{row['pair'].pair_id}".encode()
        ).hexdigest(),
    )
    midpoint = len(ordered) // 2
    return ordered[:midpoint], ordered[midpoint:]


def _sparse_values(residuals: torch.Tensor, sae: object, batch_size: int) -> list[dict[int, float]]:
    out: list[dict[int, float]] = []
    with torch.no_grad():
        for start in range(0, len(residuals), batch_size):
            values, indices = encode_qwen_scope_topk(residuals[start:start + batch_size], sae)
            for value_row, index_row in zip(values.cpu().tolist(), indices.cpu().tolist(), strict=True):
                out.append({int(index): float(value) for index, value in zip(index_row, value_row, strict=True)})
    return out


def _mean_delta(rows: list[dict], feature: int) -> tuple[float, float]:
    deltas = [row["trap"].get(feature, 0.0) - row["comparison"].get(feature, 0.0) for row in rows]
    return sum(deltas) / len(deltas), sum(value > 0 for value in deltas) / len(deltas)


def summarize_layer(pair_rows: list[dict], layer: int, seed: int, top_n: int) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for row in pair_rows:
        groups.setdefault(row["pair"].stratum, []).append(row)
    summary: list[dict] = []
    for stratum, rows in sorted(groups.items()):
        fit, evaluate = _split(rows, seed)
        if not fit or not evaluate:
            continue
        candidate_ids = set().union(*(set(row["trap"]) | set(row["comparison"]) for row in fit))
        ranked = []
        for feature in candidate_ids:
            fit_mean, fit_sign = _mean_delta(fit, feature)
            support = sum(feature in row["trap"] for row in fit)
            if support >= 2 and fit_mean > 0:
                ranked.append((fit_mean, fit_sign, support, feature))
        ranked.sort(reverse=True)
        for rank, (fit_mean, fit_sign, support, feature) in enumerate(ranked[:top_n], start=1):
            eval_mean, eval_sign = _mean_delta(evaluate, feature)
            other_main = [row for row in pair_rows if row["pair"].stratum != stratum and row["pair"].status == "main"]
            other_mean, _ = _mean_delta(other_main, feature) if other_main else (0.0, 0.0)
            summary.append({
                "layer": layer, "stratum": stratum, "tag": rows[0]["pair"].primary_trap_structure,
                "status": rows[0]["pair"].status, "rank": rank, "feature_id": feature,
                "n_fit": len(fit), "n_eval": len(evaluate), "fit_support": support,
                "fit_mean_delta": fit_mean, "fit_positive_fraction": fit_sign,
                "eval_mean_delta": eval_mean, "eval_positive_fraction": eval_sign,
                "other_main_mean_delta": other_mean,
            })
    return summary


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    profile = get_qwen35_analysis_profile(str(table(config, "model").get("profile", "27b")))
    if profile.analysis_model_id != profile.behavior_model_id:
        raise ValueError("taxonomy SAE pilot requires an SAE matched to the behavior checkpoint")
    probe = table(config, "probe")
    layers = [int(layer) for layer in probe.get("layers", [15, 31])]
    seed = int(probe.get("seed", 42))
    pairs = sample_taxonomy_pairs(
        build_taxonomy_pairs(ROOT / "src" / "mindscopex_analysis" / "data"),
        main_per_stratum=int(probe.get("main_per_stratum", 10)),
        exploratory_per_stratum=int(probe.get("exploratory_per_stratum", 4)),
        seed=seed,
    )
    _write_json(run_dir / "selected_pairs.json", [asdict(pair) for pair in pairs])
    dtype = str(table(config, "model").get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    model = load_qwen_language_model(
        profile.analysis_model_id, dtype=dtype, device_map="auto", fp32_output_head=False,
    )
    started = time.time()
    try:
        # Both arms use exactly the same answer prefix; one forward pass per arm
        # collects all requested layers, with no slow autoregressive decoding.
        residuals: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
        prompt_rows: list[tuple[int, str]] = []
        for index, pair in enumerate(pairs):
            for arm, question in (("trap", pair.trap_question), ("comparison", pair.comparison_question)):
                captured = capture_residual_stream(
                    model, [question.rstrip() + "\nAnswer:"], layers,
                    block_path_template=profile.block_path_template, token_position="last",
                )
                for layer in layers:
                    residuals[layer].append(captured[layer][0])
                prompt_rows.append((index, arm))
            if (index + 1) % 10 == 0:
                print(f"[taxonomy] captured {index + 1}/{len(pairs)} pairs", flush=True)
        model = None
        clear_device_cache()
        torch.save(
            {layer: torch.stack(items) for layer, items in residuals.items()},
            run_dir / "prefill_residuals.pt",
        )
        all_summary: list[dict] = []
        for layer in layers:
            sae = load_qwen_scope_sae(
                profile.sae_repo_id, layer, device=str(table(config, "model").get("sae_device", "cpu")),
                dtype=dtype_from_name(dtype),
            )
            encoded = _sparse_values(torch.stack(residuals[layer]), sae, int(probe.get("sae_batch_size", 8)))
            pair_rows = [{"pair": pair, "trap": {}, "comparison": {}} for pair in pairs]
            for (index, arm), values in zip(prompt_rows, encoded, strict=True):
                pair_rows[index][arm] = values
            all_summary.extend(summarize_layer(pair_rows, layer, seed, int(probe.get("top_n", 5))))
            del sae
            _write_json(run_dir / f"layer_{layer}_summary.json", [r for r in all_summary if r["layer"] == layer])
        with (run_dir / "feature_trends.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_summary[0]) if all_summary else [])
            if all_summary:
                writer.writeheader()
                writer.writerows(all_summary)
        _write_json(run_dir / "summary.json", {
            "model_id": profile.analysis_model_id, "sae_repo_id": profile.sae_repo_id,
            "n_pairs": len(pairs), "layers": layers, "seed": seed,
            "elapsed_seconds": round(time.time() - started, 1), "feature_trends": all_summary,
            "interpretation_limit": "Prefill activation differences, not generated behavior or causal effects. Small held-out groups; control wording and dataset identity remain confounds. v2 is exploratory-only.",
            "finished_at": datetime.now(UTC).isoformat(),
        })
        print(f"ARTIFACT_DIR={run_dir}", flush=True)
        return run_dir
    finally:
        model = None
        clear_device_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", default=Path("outputs/experiments"), type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
